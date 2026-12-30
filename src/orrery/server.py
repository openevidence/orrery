"""Orrery FastAPI server: sub-10ms hybrid tile serving and live single-cell analytics."""
from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import csv
import io
import secrets
import shutil
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import orjson
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.staticfiles import StaticFiles

from . import analysis, copilot, facets, texture, wirepack, workflows
from . import viewport as spatial
from .bundle import Bundle
from .pyramid import LEAF, ZMAX, Atlas

WEB_DIR = Path(__file__).resolve().parent / "web"
MAX_WIRE = 244000


class ByteCache:
    """Thread-safe LRU cache bounded by both bytes and entry count."""

    def __init__(self, max_bytes: int, max_count: int = 256):
        self._lock = threading.RLock()
        self._data: OrderedDict[Any, tuple[Any, int]] = OrderedDict()
        self._total = 0
        self._cap = max_bytes
        self._count = max_count

    def get(self, key: Any) -> Any:
        with self._lock:
            if key not in self._data:
                return None
            self._data.move_to_end(key)
            return self._data[key][0]

    def put(self, key: Any, value: Any, size: int = 0, *, keep_newest: bool = False) -> Any:
        with self._lock:
            if key in self._data:
                self._total -= self._data.pop(key)[1]
            if size > self._cap and not keep_newest:
                raise ValueError("Selection is too large to keep in memory.")
            self._data[key] = (value, size)
            self._total += size
            limit = max(size, self._cap)
            while self._total > limit or len(self._data) > self._count:
                self._total -= self._data.popitem(last=False)[1][1]
        return value

    def clear(self) -> list[Any]:
        with self._lock:
            vals = [v for v, _ in self._data.values()]
            self._data.clear()
            self._total = 0
            return vals


class ServerState:
    """Isolated runtime state for one Orrery server instance."""

    def __init__(
        self,
        bundles: Sequence[Bundle],
        *,
        owned_bundles: Sequence[Bundle] | None = None,
        default_layout: str | None = None,
        default_color_by: str | None = None,
        default_space: str | None = None,
        workers: int = 4,
    ):
        if not bundles:
            raise ValueError("At least one .orrery bundle is required.")
        self.bundles: dict[str, Bundle] = {}
        self.order: list[str] = []
        for b in bundles:
            bid = b.id
            if bid in self.bundles:
                idx = 2
                while f"{bid}_{idx}" in self.bundles:
                    idx += 1
                bid = f"{bid}_{idx}"
            self.bundles[bid] = b
            self.order.append(bid)

        self._owned_bundles: list[Bundle] = list(owned_bundles) if owned_bundles is not None else []
        self._has_owned_bundles: bool = bool(self._owned_bundles)
        self._workers = max(1, min(int(workers), 8))
        self._closed = False
        self.default_layout = default_layout
        self.default_color_by = default_color_by
        self.default_space = default_space
        self.portal_root = Path(tempfile.mkdtemp(prefix="orrery-portals-"))
        self.tile_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=self._workers,
            thread_name_prefix="orrery-tile",
        )
        self.masks = ByteCache(256 << 20, 64)
        self.ordered_masks = ByteCache(256 << 20, 64)
        self.sets = ByteCache(512 << 20, 256)
        self.layers = ByteCache(512 << 20, 32)
        self.label_sets = ByteCache(256 << 20, 32)
        self.tile_bytes = ByteCache(192 << 20, 32000)
        self.portals = ByteCache(0, 48)
        self.portal_bundle: dict[str, str] = {}

    def reopen(self) -> None:
        if self._closed:
            if self._has_owned_bundles:
                raise RuntimeError("Cannot restart server after closing owned bundles; create a new app or pass caller-owned Bundle instances.")
            self.portal_root.mkdir(parents=True, exist_ok=True)
            self.tile_pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=self._workers,
                thread_name_prefix="orrery-tile",
            )
            self._closed = False

    def close(self) -> None:
        self._closed = True
        self.tile_pool.shutdown(wait=True, cancel_futures=True)
        for portal in self.portals.clear():
            portal.close()
        self.portal_bundle.clear()
        for b in self._owned_bundles:
            b.close()
        self._owned_bundles.clear()
        shutil.rmtree(self.portal_root, ignore_errors=True)

    def resolve_bundle_and_atlas(
        self,
        key: str | None,
        rev: str | None = None,
        layout: str | None = None,
    ) -> tuple[Bundle, Atlas]:
        atlas_key = key or self.order[0]
        portal = self.portals.get(atlas_key)
        if portal is not None and (not rev or rev == portal.rev):
            parent_id = self.portal_bundle[atlas_key]
            return self.bundles[parent_id], portal
        if atlas_key not in self.bundles:
            raise ValueError(f"Atlas {atlas_key!r} is not loaded.")
        b = self.bundles[atlas_key]
        return b, b.get_atlas(rev=rev, layout=layout)

    def root_atlas(self, bundle: Bundle, atlas: Atlas) -> Atlas:
        if not atlas.meta.get("source"):
            return atlas
        return bundle.primary_atlas()

    def make_mask(self, a: Atlas, filters: dict[str, list[int]] | None) -> Any:
        if not filters:
            return None
        if not isinstance(filters, dict) or any(not isinstance(v, list) for v in filters.values()):
            raise ValueError("Invalid filter selection")
        key = (a.rev, orjson.dumps(filters, option=orjson.OPT_SORT_KEYS))
        m = self.masks.get(key)
        if m is None:
            m = facets.match_sparse(a, filters)
            if m is None:
                m = spatial.source_mask(a, filters)
            self.masks.put(key, m, m.nbytes)
        return m

    def summary_fields(self, a: Atlas, by: str | None) -> list[str]:
        candidates = [by or a.default, a.default, *list(a.fields)[:6]]
        return list(dict.fromkeys(k for k in candidates if k in a.fields))

    def subset(self, a: Atlas, q: dict[str, Any], rows: np.ndarray | None = None, by: str | None = None) -> dict[str, Any]:
        by = by or q.get("by") or a.default
        n = a.n if rows is None else len(rows)
        cells = a.meta["cells"] if rows is None else n
        if rows is None:
            s = a.meta["summary"]
        else:
            s = a.stats(rows, self.summary_fields(a, by))
        return {
            "rows": int(n),
            "cells": int(cells),
            "groups": {k: len(v) for k, v in s.items()},
            "summary": {k: v[:64] for k, v in s.items()},
        }

    def viewport(self, a: Atlas, q: dict[str, Any]) -> dict[str, Any]:
        b = q.get("bounds", [0.0, 0.0, 1.0, 1.0])
        keep = self.make_mask(a, q.get("filters"))
        if keep is None and b[0] <= 0 and b[1] <= 0 and b[2] >= 1 and b[3] >= 1:
            return self.subset(a, q)
        if keep is None and a.weights is None and not a.meta.get("source"):
            indexed = spatial.query(a, self.summary_fields(a, q.get("by")), b)
            if indexed is not None:
                return indexed
        return self.subset(a, q, a.select(b, keep=keep))

    def select_set(self, a: Atlas, q: dict[str, Any]) -> dict[str, Any]:
        if q.get("row") is not None:
            j = int(q["row"])
            a.describe(j)
            rows = np.array([j], dtype="<u4")
        else:
            rows = a.select(q.get("bounds"), q.get("polygon"), self.make_mask(a, q.get("filters")))
        if not len(rows):
            return {"empty": True, "rows": 0, "cells": 0, "message": "No cells in that region. Draw around a denser area."}
        ident = secrets.token_urlsafe(18)
        self.sets.put(ident, (a.row_rev, rows), rows.nbytes)
        return {"selection": ident, **self.subset(a, q, rows)}

    def get_selected(self, a: Atlas, ident: str | None) -> np.ndarray:
        s = self.sets.get(ident)
        if s is None or s[0] != a.row_rev:
            raise ValueError("Select cells on this map first.")
        return s[1]

    def selection_rows(self, a: Atlas, q: dict[str, Any]) -> np.ndarray:
        if q.get("row") is not None:
            j = int(q["row"])
            a.describe(j)
            return np.array([j], dtype="<u4")
        return self.get_selected(a, q.get("selection"))

    def inspect_row(self, a: Atlas, q: dict[str, Any]) -> dict[str, Any]:
        if q.get("row") is not None:
            row = int(q["row"])
        else:
            x, y, r = float(q["x"]), float(q["y"]), float(q.get("radius", 0.002))
            if not (0 < r <= 0.1):
                raise ValueError("Invalid cursor radius")
            rows = a.select([x - r, y - r, x + r, y + r], keep=self.make_mask(a, q.get("filters")))
            if not len(rows):
                return {"found": False}
            d = ((a.xy[rows] - np.array([x, y], dtype=np.float32)) ** 2).sum(axis=1)
            idx = int(np.argmin(d))
            if float(d[idx]) > r * r:
                return {"found": False}
            row = int(rows[idx])
        pt = {"found": True, **a.describe(row)}
        if q.get("layer"):
            item = self.layers.get(q["layer"])
            if item and item[0] == a.row_rev:
                val = float(item[1][1][row])
                if item[2].get("kind") == "categorical":
                    pt["category"] = item[2]["names"][int(val)]
                else:
                    pt["value"] = val if np.isfinite(val) else None
                pt["quantity"] = item[2]["name"]
        return pt

    def catalog(self) -> dict[str, Any]:
        maps = []
        layouts_map: dict[str, list[dict[str, Any]]] = {}
        tours_map: dict[str, list[dict[str, Any]]] = {}
        for bid in self.order:
            b = self.bundles[bid]
            a = b.primary_atlas()
            m = a.meta
            maps.append(
                {
                    "id": bid,
                    "rev": a.rev,
                    "name": b.name,
                    "rows": b.rows,
                    "cells": b.cells,
                    "kind": "cells",
                    "space": b.default_space,
                    "default": self.default_color_by if (self.default_color_by in a.fields) else a.default,
                    "groups": {f: len(s) for f, s in m["summary"].items()},
                }
            )
            layouts_map[bid] = [
                {
                    "id": item["id"],
                    "name": item["name"],
                    "rev": item["rev"],
                    "source_key": item["source_key"],
                    "space": item["space"],
                    "dimensions": b.spaces[item["space"]].dimensions if item["space"] in b.spaces else None,
                }
                for item in b.layout_order
            ]
            tours_map[bid] = b.tours
        cfg = copilot.config()
        return {
            "maps": maps,
            "layouts": layouts_map,
            "tours": tours_map,
            "defaults": {
                "layout": self.default_layout,
                "color_by": self.default_color_by,
                "space": self.default_space,
            },
            "copilot": {
                "configured": cfg["configured"],
                "provider": cfg["provider"],
                "model": cfg["model"],
            },
            "version": 2,
            "maxLevel": ZMAX,
        }

    def manifest(self, bundle: Bundle, atlas: Atlas) -> dict[str, Any]:
        meta = dict(atlas.meta)
        if not meta.get("source"):
            # Expose bundle key as atlas id so client requests match bundle registry
            for bid, b in self.bundles.items():
                if b is bundle:
                    meta["id"] = bid
                    break
        if self.default_color_by and self.default_color_by in atlas.fields and not meta.get("source"):
            meta["default"] = self.default_color_by
        return {**meta, "capabilities": bundle.capabilities(), "version": 2}

    def render_context(self, a: Atlas, by: str, filters: dict[str, list[int]] | None, layer: str | None):
        if by not in a.layers and not layer:
            raise ValueError(f"Unknown color layer: {by}")
        keep = self.make_mask(a, filters)
        colors = None
        layer = layer or ""
        if layer:
            obj = self.layers.get(layer)
            if obj is None or obj[0] != a.row_rev:
                raise ValueError("Overlay expired. Run the analysis again.")
            colors = obj[1]
        stamp = (a.rev, by, orjson.dumps(filters or {}, option=orjson.OPT_SORT_KEYS), layer)
        spatial_mask = None
        if keep is not None and not isinstance(keep, facets.Sparse) and colors is None and getattr(a, "aligned", None) is not None:
            tag = (a.rev, stamp[2])
            spatial_mask = self.ordered_masks.get(tag)
            if spatial_mask is None:
                spatial_mask = a.aligned.mask(filters)
                if spatial_mask is not None:
                    self.ordered_masks.put(tag, spatial_mask, spatial_mask.nbytes)
        return a, by, keep, colors, stamp, spatial_mask

    def compact_tile(self, ctx, coord: tuple[int, int, int], tier: int = 0, uniform: bool = False, drawn=None):
        a, by, keep, colors, stamp, spatial_mask = ctx
        z, x, y = coord
        if not (0 <= z <= ZMAX and 0 <= x < (1 << z) and 0 <= y < (1 << z)):
            raise ValueError("Tile outside map")
        cache_key = (*stamp, z, x, y, tier, uniform)
        packet = self.tile_bytes.get(cache_key)
        if packet is None:
            if tier == -2:
                packet = texture.prototypes(a, by, z, x, y, keep)
                if packet is not None:
                    self.tile_bytes.put(cache_key, packet, len(packet))
                return packet
            saved = wirepack.ABSENT
            if colors is None and keep is None:
                saved = wirepack.get(a, by, z, x, y, tier, uniform)
            if saved is not wirepack.ABSENT:
                return saved
            packet = texture.compose(
                a, by, z, x, y, keep, colors, tier=tier, spatial_mask=spatial_mask, uniform=uniform, drawn=drawn
            )
            if packet is None:
                return None
            self.tile_bytes.put(cache_key, packet, len(packet))
        return packet

    def view_packet(self, ctx, tiles: list[list[int]], fmt: int = 6, have: list[int] | None = None) -> bytes:
        if (
            not isinstance(tiles, list)
            or not (1 <= len(tiles) <= 12)
            or any(not isinstance(t, list) or len(t) != 3 or any(type(x) is not int for x in t) for t in tiles)
        ):
            raise ValueError("Request 1 to 12 integer map tiles")
        if any(not (0 <= z <= ZMAX and 0 <= x < (1 << z) and 0 <= y < (1 << z)) for z, x, y in tiles):
            raise ValueError("Tile outside map")
        drawn: dict[Any, Any] = {}

        def _many(tier: int):
            tasks = [self.tile_pool.submit(self.compact_tile, ctx, tuple(t), tier, fmt >= 5, drawn) for t in tiles]
            return [f.result() for f in tasks]

        a = ctx[0]
        if fmt >= 5:
            def _sparse_view() -> bool:
                if a.weights is not None:
                    return False
                if a.point_map:
                    return True
                if isinstance(ctx[2], facets.Sparse) and len(ctx[2].rows) <= LEAF:
                    return True
                total = 0
                for z, x, y in tiles:
                    lo, hi = a.interval(z, x, y)
                    total += hi - lo
                    if total > LEAF:
                        return False
                return True

            detail = _sparse_view() or (a.weights is None and min(t[0] for t in tiles) >= 5)
            if isinstance(ctx[2], facets.Sparse) and len(ctx[2].rows) <= MAX_WIRE and ctx[1] in a.columns and ctx[3] is None:
                detail = True
            tiers = range(-1 if detail else 0, 4)
            for level in tiers:
                buf = _many(level)
                if None not in buf and sum(map(len, buf)) <= MAX_WIRE:
                    break
            else:
                raise ValueError("Too much map detail for one view")
            if have is not None:
                if not isinstance(have, list) or len(have) != len(buf):
                    raise ValueError("Invalid tile cache")
                same = texture.HEADER.pack(255, 0, 0, 0, 0)
                buf = [same if h == int.from_bytes(p[:2], "little") else p for h, p in zip(have, buf)]
            return b"".join(buf)

        buf = _many(-1 if fmt >= 4 else 0)
        for tier in (1, 2, 3):
            if sum(map(len, buf)) <= MAX_WIRE:
                break
            buf = _many(tier)
        return b"".join(buf)

    def dispatch(self, name: str, q: dict[str, Any]) -> Any:
        if name == "catalog":
            return self.catalog()
        if name == "job":
            j = workflows.lookup(q.get("job"))
            if q.get("wait"):
                j.completed.wait(timeout=3600)
            return j.snapshot(q.get("after"))

        bundle, atlas = self.resolve_bundle_and_atlas(q.get("atlas"), q.get("rev"), q.get("layout"))
        root = self.root_atlas(bundle, atlas)

        if name == "atlas":
            return self.manifest(bundle, atlas)
        if name == "viewport":
            return self.viewport(atlas, q)
        if name == "inspect":
            return self.inspect_row(atlas, q)
        if name == "select":
            return self.select_set(atlas, q)
        if name == "compare":
            return analysis.compare_selections(
                atlas,
                self.get_selected(atlas, q.get("selection")),
                self.get_selected(atlas, q.get("other")),
                q.get("by") or atlas.default,
            )
        if name == "genes":
            if bundle.genes is None:
                return {"results": [], "n_genes": 0, "covered_rows": 0, "total_rows": bundle.rows, "normalization": "None"}
            raw_q = q.get("q")
            query = "" if raw_q is None else str(raw_q)
            raw_limit = q.get("limit", 30)
            if isinstance(raw_limit, bool):
                raise ValueError("Choose a non-negative gene search limit.")
            limit = int(raw_limit)
            if limit < 0:
                raise ValueError("Choose a non-negative gene search limit.")
            return {
                "results": bundle.genes.search(query, limit=limit),
                "n_genes": bundle.genes.n_genes,
                "covered_rows": bundle.genes.n_obs,
                "total_rows": bundle.rows,
                "normalization": bundle.genes.normalization,
                "source_slot": bundle.genes.source_slot,
                "is_scaled": bundle.genes.is_scaled,
            }
        if name == "blast":
            rows = self.selection_rows(atlas, q)
            return analysis.blast(
                bundle,
                atlas,
                root,
                rows,
                space=q.get("space"),
                k=int(q.get("k", 20)),
                across=bool(q.get("across", False)),
                label_col=q.get("by") if q.get("by") in root.fields else None,
            )
        if name == "annotation":
            rows = self.selection_rows(atlas, q)
            return analysis.annotate(
                bundle,
                atlas,
                root,
                rows,
                space=q.get("space"),
                label_col=q.get("by") if q.get("by") in root.fields else None,
            )
        if name == "expression":
            def _overlay(report):
                report("Reading gene expression across atlas")
                layer, info = analysis.expression_overlay(bundle, atlas, q.get("genes", []), q.get("weights"))
                token = secrets.token_urlsafe(24)
                self.layers.put(token, (atlas.row_rev, layer, info), sum(x.nbytes for x in layer if hasattr(x, "nbytes")))
                return {**info, "token": token}
            return workflows.submit(name, atlas.rev, _overlay)
        if name == "labels":
            rows = self.selection_rows(atlas, q)
            def _transfer(report):
                layer, info, votes = analysis.transfer_labels(
                    bundle, atlas, root, rows, space=q.get("space"), progress=report
                )
                token = secrets.token_urlsafe(24)
                self.layers.put(token, (atlas.row_rev, layer, info), sum(x.nbytes for x in layer))
                src = analysis.original_rows(atlas, rows)
                names = root.fields[info["label_field"]]["names"]
                size = rows.nbytes + src.nbytes + sum(v.nbytes for v in votes.values())
                self.label_sets.put(token, (atlas, rows, src, names, votes), size, keep_newest=True)
                return {**info, "token": token}
            return workflows.submit(name, atlas.rev, _transfer)
        if name == "subcluster":
            rows = self.selection_rows(atlas, q)
            def _portal(report):
                res = analysis.subcluster(
                    bundle,
                    atlas,
                    rows,
                    self.portal_root,
                    space=q.get("space"),
                    method=q.get("method", "leiden"),
                    k=int(q.get("k", 6)),
                    resolution=float(q.get("resolution", 1.0)),
                    neighbors=int(q.get("neighbors", min(15, len(rows) - 1))),
                    min_dist=float(q.get("min_dist", 0.1)),
                    progress=report,
                )
                m = res.pop("manifest")
                pdir = res.pop("portal_dir")
                portal_atlas = Atlas(m, pdir, pdir)
                self.portals.put(m["id"], portal_atlas)
                for bid, b in self.bundles.items():
                    if b is bundle:
                        self.portal_bundle[m["id"]] = bid
                        break
                return res
            return workflows.submit(name, atlas.rev, _portal)
        if name == "markers":
            rows = self.selection_rows(atlas, q)
            other = self.get_selected(atlas, q["other"]) if q.get("other") else None
            return workflows.submit(
                name, atlas.rev, lambda report: analysis.markers(bundle, atlas, rows, other, progress=report)
            )
        if name == "programs":
            rows = self.selection_rows(atlas, q)
            n_prog = int(q.get("n", 5))
            return workflows.submit(
                name, atlas.rev, lambda report: analysis.programs(bundle, atlas, rows, n_programs=n_prog, progress=report)
            )
        if name == "jarvis":
            vp = self.viewport(atlas, q)
            ctx = {
                "atlas": bundle.name,
                "layout": atlas.meta.get("layout_name", atlas.meta.get("layout")),
                "total_cells": atlas.n,
                "viewport_cells": vp["cells"],
                "color_by": q.get("by", atlas.default),
                "fields": {k: f["name"] for k, f in atlas.fields.items()},
                "numeric": list(atlas.meta.get("numeric", {}).keys()),
                "top_groups": {
                    k: [
                        {"label": atlas.fields[k]["names"][g["id"]], "count": g["count"]}
                        for g in v[:8]
                    ]
                    for k, v in vp["summary"].items()
                },
                "has_genes": bundle.genes is not None,
                "spaces": list(bundle.spaces.keys()),
            }
            return copilot.ask(ctx, str(q.get("question", "")))
        raise ValueError(f"Unknown action: {name}")


def create_app(
    bundle_paths: Sequence[str | Path | Bundle],
    *,
    default_layout: str | None = None,
    default_color_by: str | None = None,
    default_space: str | None = None,
    workers: int = 4,
) -> FastAPI:
    bundles: list[Bundle] = []
    owned_bundles: list[Bundle] = []
    for item in bundle_paths:
        if isinstance(item, Bundle):
            bundles.append(item)
        else:
            b = Bundle(item)
            bundles.append(b)
            owned_bundles.append(b)
    missing = None
    if default_layout and not any(b.layout_id(default_layout) for b in bundles):
        missing = f"2D layout {default_layout!r}"
        names = {f"{x['id']} ({x['source_key']})" for b in bundles for x in b.layout_order}
    elif default_space and not any(b.space_id(default_space) for b in bundles):
        missing = f"Analysis space {default_space!r}"
        names = {f"{sid} ({s.source_key})" for b in bundles for sid, s in b.spaces.items()}
    if missing:
        for b in owned_bundles:
            b.close()
        raise ValueError(f"{missing} not found. Available: {', '.join(sorted(names)) or 'none'}.")
    state = ServerState(
        bundles,
        owned_bundles=owned_bundles,
        default_layout=default_layout,
        default_color_by=default_color_by,
        default_space=default_space,
        workers=workers,
    )

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        state.reopen()
        stop = asyncio.Event()

        async def _maintain():
            while not stop.is_set():
                try:
                    await asyncio.wait_for(stop.wait(), timeout=60.0)
                except asyncio.TimeoutError:
                    workflows.expire()

        warm_stop = threading.Event()

        def _warm():
            all_atlases = [a for b in state.bundles.values() for a in b.layouts.values()]
            spatial.warm(all_atlases, stop=warm_stop)

        warm_thread = threading.Thread(target=_warm, daemon=True, name="orrery-warm")
        warm_thread.start()
        task = asyncio.create_task(_maintain())
        try:
            yield
        finally:
            warm_stop.set()
            stop.set()
            await task
            await asyncio.to_thread(warm_thread.join, 10.0)
            await asyncio.to_thread(state.close)

    app = FastAPI(title="Orrery", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.orrery = state

    @app.exception_handler(ValueError)
    @app.exception_handler(KeyError)
    @app.exception_handler(TypeError)
    @app.exception_handler(IndexError)
    async def _bad_request(_request, exc):
        msg = str(exc) if isinstance(exc, ValueError) else "Check the map, region, and color layer."
        return JSONResponse({"error": msg}, status_code=400)

    @app.get("/")
    def index():
        return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/favicon.ico")
    def favicon():
        return Response(status_code=204)

    @app.get("/health")
    def health():
        return {"ok": True, "bundles": len(state.bundles)}

    @app.get("/events/{job}")
    async def events(job: str):
        work = workflows.lookup(job)
        return StreamingResponse(
            work.events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/labels/{token}.csv")
    def labels_export(token: str, rev: str | None = None):
        item = state.label_sets.get(token)
        if not item:
            raise ValueError("This label transfer is no longer available. Run it again.")
        atlas, rows, src, names, votes = item
        if rev and rev != atlas.rev:
            for b in state.bundles.values():
                if rev in b.by_rev and b.by_rev[rev].row_rev == atlas.row_rev:
                    atlas = b.by_rev[rev]
                    break
        stream = analysis.labels_csv_stream(atlas, rows, src, names, votes)
        return StreamingResponse(
            stream,
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="orrery-labels.csv"', "Cache-Control": "no-store"},
        )

    @app.get("/export/{key}/{rev}/{selection}.csv")
    def export_rows(key: str, rev: str, selection: str):
        _b, atlas = state.resolve_bundle_and_atlas(key, rev)
        rows = state.get_selected(atlas, selection)
        orig = analysis.original_rows(atlas, rows)

        def _chunks():
            out = io.StringIO()
            writer = csv.writer(out)
            fields = list(atlas.columns)
            numeric = list(atlas.meta.get("numeric", {}))
            safe_names = {k: [analysis._csv_safe(nm) for nm in atlas.fields[k]["names"]] for k in fields}
            writer.writerow(["atlas", "source_row", "view_row", "x", "y", *fields, *numeric])
            for i, j in enumerate(rows):
                x, y = atlas.xy[j]
                writer.writerow(
                    [
                        key,
                        int(orig[i]),
                        int(j),
                        float(x),
                        float(y),
                        *[safe_names[k][atlas.columns[k][j]] for k in fields],
                        *[float(atlas.layers[k][1][j]) for k in numeric],
                    ]
                )
                if i % 4096 == 4095:
                    yield out.getvalue()
                    out.seek(0)
                    out.truncate(0)
            yield out.getvalue()

        return StreamingResponse(
            _chunks(),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{key}-selection.csv"', "Cache-Control": "no-store"},
        )

    @app.post("/layout/state")
    def layout_state(q: dict[str, Any]):
        _b, atlas = state.resolve_bundle_and_atlas(q.get("atlas"), q.get("rev"), q.get("layout"))
        ids = q.get("rows", [])
        slots = q.get("selections", [])
        if (
            not isinstance(ids, list)
            or len(ids) > 1024
            or not isinstance(slots, list)
            or len(slots) > 2
            or any(type(i) is not int or not (0 <= i < atlas.n) for i in ids)
        ):
            raise ValueError("Invalid layout request.")
        selected_views = {}
        for slot in slots:
            token = slot["selection"]
            rows = state.get_selected(atlas, token)
            lo = np.full(2, np.inf)
            hi = -lo
            for start in range(0, len(rows), 1 << 18):
                xy = atlas.xy[rows[start : start + (1 << 18)]]
                lo = np.minimum(lo, xy.min(axis=0))
                hi = np.maximum(hi, xy.max(axis=0))
            selected_views[token] = {
                **state.subset(atlas, slot, rows),
                "bounds": [*lo.tolist(), *hi.tolist()],
                "anchor": analysis.anchor_for_rows(atlas, rows),
            }
        data = {
            "rev": atlas.rev,
            "positions": {str(i): atlas.xy[i].tolist() for i in ids},
            "selections": selected_views,
        }
        return Response(
            orjson.dumps(data, option=orjson.OPT_SERIALIZE_NUMPY),
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/call/{name}")
    def call(name: str, q: dict[str, Any]):
        data = state.dispatch(name, q)
        return Response(
            orjson.dumps(data, option=orjson.OPT_SERIALIZE_NUMPY),
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/tiles/batch")
    def batch(q: dict[str, Any]):
        _b, atlas = state.resolve_bundle_and_atlas(q.get("atlas"), q.get("rev"), q.get("layout"))
        ctx = state.render_context(atlas, q.get("by") or atlas.default, q.get("filters"), q.get("layer"))
        codec = int(q.get("codec", 6))
        data = state.view_packet(ctx, q.get("tiles"), codec, q.get("have"))
        return Response(
            data,
            media_type="application/octet-stream",
            headers={"Cache-Control": "private, no-store", "X-Orrery-Codec": str(codec)},
        )

    @app.get("/compact/{key}/{rev}/{by}/{z}/{x}/{y}.vtile")
    def compact_tile_ep(
        key: str,
        rev: str,
        by: str,
        z: int,
        x: int,
        y: int,
        filters: str = "",
        layer: str = "",
        codec: int = 4,
    ):
        _b, atlas = state.resolve_bundle_and_atlas(key, rev)
        if len(filters) > 16384:
            raise ValueError("Too many filter options")
        ctx = state.render_context(atlas, by, orjson.loads(filters) if filters else None, layer)
        data = state.compact_tile(ctx, (z, x, y), -1)
        return Response(
            data or b"",
            media_type="application/octet-stream",
            headers={
                "Cache-Control": "private, max-age=3600, immutable" if not layer else "no-store",
                "X-Orrery-Codec": str(codec),
            },
        )

    @app.get("/tiles/{key}/{rev}/{by}/{z}/{x}/{y}.vtile")
    def raw_tile_ep(key: str, rev: str, by: str, z: int, x: int, y: int, filters: str = "", layer: str = ""):
        _b, atlas = state.resolve_bundle_and_atlas(key, rev)
        if len(filters) > 16384:
            raise ValueError("Too many filter options")
        keep = state.make_mask(atlas, orjson.loads(filters) if filters else None)
        colors = None
        if layer:
            obj = state.layers.get(layer)
            if obj is None or obj[0] != atlas.row_rev:
                raise ValueError("Layer expired. Run the analysis again.")
            colors = obj[1]
        if by not in atlas.layers and colors is None:
            raise ValueError("Unknown color layer")
        data = atlas.tile(z, x, y, by, keep, colors)
        return Response(
            data or b"",
            media_type="application/octet-stream",
            headers={"Cache-Control": "private, max-age=3600, immutable" if not layer else "no-store"},
        )

    app.mount("/web", StaticFiles(directory=WEB_DIR), name="web")
    return app
