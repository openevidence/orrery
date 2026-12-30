"""Orrery spatial pyramid store.

Stores coordinates in a complete 48-bit Morton-ordered quadtree (15 zoom levels)
without subsampling. Row indices always refer to original dataset rows.
"""
from __future__ import annotations

import colorsys
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import _kernels as K

ZMAX = 14
PRECACHE = 5
LEAF = 32768
UINT_MAX = (1 << 32) - 1
KEY_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$")
VTX = np.dtype([("x", "<u2"), ("y", "<u2"), ("rgba", "<u4"), ("mass", "<u4"), ("row", "<u4")])

# Curated high-contrast dark-cosmos palette for common biological labels.
PALETTE_SEEDS = [
    "#58cffd", "#f8987d", "#b490ff", "#70eeba", "#f9cd72", "#f882c8",
    "#8ca0ff", "#52d5cf", "#e99cf9", "#99ee86", "#ffae7d", "#5be5fa",
    "#ff8b93", "#43e5bd", "#fc80c8", "#c5b0ff", "#ffca80", "#65e5c3",
    "#95adff", "#f68791", "#feaf66", "#76d9ff", "#ef92be", "#b5f978",
]

KNOWN_COLORS: dict[str, str] = {
    "other": "#8f9dbd",
    "unknown": "#6b7891",
    "unassigned": "#6b7891",
    "unlabeled": "#6b7891",
    "nan": "#6b7891",
    "na": "#6b7891",
}

CONTINUOUS_STOPS = ["#415593", "#347ed9", "#43c5df", "#92ebbc", "#ffee90", "#ff915a"]


def color_for_label(label: str, index: int | None = None) -> str:
    low = label.strip().lower()
    if low in KNOWN_COLORS:
        return KNOWN_COLORS[low]
    if index is not None and index < len(PALETTE_SEEDS):
        return PALETTE_SEEDS[index]
    h = int.from_bytes(hashlib.blake2s(label.encode("utf-8"), digest_size=3).digest(), "little") / (1 << 24)
    return "#" + "".join(f"{round(v * 255):02x}" for v in colorsys.hls_to_rgb(h, 0.68, 0.84))


def selection_colors(n: int) -> list[str]:
    """Golden-angle hues so consecutive cluster IDs stay visually distinct."""
    start = colorsys.rgb_to_hls(*(v / 255.0 for v in bytes.fromhex("58cffd")))[0]
    turn = (3.0 - math.sqrt(5.0)) / 2.0
    return [
        "#" + "".join(f"{round(c * 255):02x}" for c in colorsys.hls_to_rgb((start + i * turn) % 1.0, 0.68, 0.84))
        for i in range(n)
    ]


def palette_array(colors: list[str]) -> np.ndarray:
    return np.array([int.from_bytes(bytes.fromhex(c[1:] + "ff"), "little") for c in colors], dtype="<u4")


def pretty_field_name(key: str) -> str:
    return key.replace("_", " ").replace(".", " ").strip().capitalize() or key


def make_field(key: str, names: list[str], *, colors: list[str] | None = None, display_name: str | None = None) -> dict[str, Any]:
    str_names = [str(n) for n in names]
    if colors is None:
        colors = [color_for_label(n, i) for i, n in enumerate(str_names)]
    return {
        "name": display_name or pretty_field_name(key),
        "names": str_names,
        "colors": colors,
    }


def continuous_layer(
    values: np.ndarray,
    limits: tuple[float, float] | list[float] | None = None,
) -> tuple[tuple[np.ndarray, np.ndarray, float, float], dict[str, Any]]:
    arr = np.ascontiguousarray(values, dtype="<f4")
    table = np.array([list(bytes.fromhex(s[1:])) for s in CONTINUOUS_STOPS], dtype=np.float64)
    n_stops = len(table) - 1
    ramp = np.zeros((256, 4), dtype=np.uint8)
    ramp[:, 3] = 255
    xs = np.linspace(0, n_stops, 256)
    xp = np.arange(n_stops + 1)
    for ch in range(3):
        ramp[:, ch] = np.interp(xs, xp, table[:, ch]).astype(np.uint8)
    ramp_u4 = np.ascontiguousarray(ramp.view("<u4").ravel())
    if limits is not None:
        low, high = float(limits[0]), float(limits[1])
    else:
        fin = arr[np.isfinite(arr)]
        if len(fin) == 0:
            raise ValueError("No finite values in continuous layer")
        low = float(np.percentile(fin, 1)) if len(fin) > 100 else float(fin.min())
        high = float(np.percentile(fin, 99)) if len(fin) > 100 else float(fin.max())
        if high <= low:
            low, high = float(fin.min()), float(fin.max())
    if not math.isfinite(low + high):
        raise ValueError("No measured values in this layer")
    if high <= low:
        high = low + 1.0
    return (ramp_u4, arr, low, high), {"min": low, "max": high, "stops": list(CONTINUOUS_STOPS)}


def key_for(z: int, x: int, y: int) -> int:
    return sum((((x >> b) & 1) | (((y >> b) & 1) << 1)) << (2 * b) for b in range(z)) << (48 - 2 * z)


def validate_name(key: str) -> str:
    if not isinstance(key, str) or not KEY_RE.fullmatch(key):
        raise ValueError(f"Invalid identifier: {key!r}")
    return key


def summarize(
    xy: np.ndarray,
    values: np.ndarray,
    field_info: dict[str, Any],
    weights: np.ndarray | None = None,
    rows: np.ndarray | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    m = len(field_info["names"])
    stat = np.zeros((m, 6), dtype="<f8")
    nearest = np.zeros(m, dtype="<u4")
    n = len(xy) if rows is None else len(rows)
    if not n:
        return []
    K.summarize(xy, values, weights, rows, stat, nearest)
    order = np.argsort(-stat[:, 0], kind="stable")
    if limit is not None:
        order = order[:limit]
    ans: list[dict[str, Any]] = []
    for i in order:
        c, x, y, xx, yy, _ = stat[i]
        if c < 1:
            break
        j = int(nearest[i])
        spread = math.sqrt(max(0.0, xx + yy - x * x - y * y))
        ans.append(
            {
                "id": int(i),
                "count": int(c),
                "x": round(float(xy[j, 0]), 8),
                "y": round(float(xy[j, 1]), 8),
                "sd": round(spread, 7),
                "row": j,
            }
        )
    return ans


class IndexedFilter:
    """Base protocol for indexed spatial filter masks."""

    def block(self, lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


class Atlas:
    """One 2D spatial layout backed by memory-mapped Morton arrays and shared obs columns."""

    def __init__(self, meta: dict[str, Any], layout_dir: Path, row_dir: Path | None = None):
        self.meta = meta
        self.id: str = meta["id"]
        self.rev: str = meta["rev"]
        self.row_rev: str = meta.get("row_rev", self.rev)
        self.root = Path(layout_dir)
        self.row_root = Path(row_dir) if row_dir is not None else self.root
        self.n: int = int(meta["rows"])
        self.fields: dict[str, dict[str, Any]] = meta["fields"]
        self.default: str = meta["default"]

        def _mem(name: str, folder: Path = self.root) -> np.ndarray:
            return np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False)

        self.xy = _mem("xy", self.root)
        self.keys = _mem("keys", self.root)
        self.order = _mem("order", self.root)
        self.weights = _mem("weights", self.row_root) if meta.get("weighted") else None
        self.point_map = self.weights is None and self.n <= LEAF

        self.columns: dict[str, np.ndarray] = {}
        self.layers: dict[str, Any] = {}
        for key, f in self.fields.items():
            # Portal maps may store portal-only fields (like 'cluster') in layout root.
            col_path = self.root / f"col_{key}.npy"
            folder = self.root if col_path.is_file() else self.row_root
            self.columns[key] = _mem(f"col_{key}", folder)
            self.layers[key] = (palette_array(f["colors"]), self.columns[key])

        for key, scale in meta.get("numeric", {}).items():
            val_path = self.root / f"val_{key}.npy"
            folder = self.root if val_path.is_file() else self.row_root
            self.layers[key] = continuous_layer(_mem(f"val_{key}", folder), (scale["min"], scale["max"]))[0]

        self.packs: dict[str, tuple[np.ndarray, int]] = {}
        for k in meta.get("packed", []):
            vtile = self.root / f"{k}.vtile"
            offsets = self.root / f"{k}_offsets.npy"
            if vtile.is_file() and offsets.is_file():
                self.packs[k] = (_mem(f"{k}_offsets", self.root), os.open(vtile, os.O_RDONLY))

        self.aligned: Any = None
        self.ordered: dict[str, np.ndarray] = {}

    def close(self) -> None:
        for _idx, fd in getattr(self, "packs", {}).values():
            try:
                os.close(fd)
            except OSError:
                pass
        if hasattr(self, "packs"):
            self.packs.clear()
        # Drop the reference only so in-flight viewport queries keep a consistent Aligned object.
        self.aligned = None
        # Rebind instead of clearing in place so temporary Atlas chains keep their returned dict.
        self.columns, self.layers, self.ordered = {}, {}, {}
        for attr in ("xy", "keys", "order", "weights"):
            if hasattr(self, attr):
                delattr(self, attr)

    def __del__(self) -> None:
        self.close()

    def describe(self, row: int) -> dict[str, Any]:
        row = int(row)
        if row < 0 or row >= self.n:
            raise ValueError("Row outside atlas")
        attrs = {k: self.fields[k]["names"][int(col[row])] for k, col in self.columns.items()}
        nums: dict[str, float | None] = {}
        for k in self.meta.get("numeric", {}):
            v = float(self.layers[k][1][row])
            nums[k] = v if math.isfinite(v) else None
        return {
            "row": row,
            "x": float(self.xy[row, 0]),
            "y": float(self.xy[row, 1]),
            "attrs": attrs,
            "numeric": nums,
            "weight": int(self.weights[row]) if self.weights is not None else 1,
        }

    def interval(self, z: int, x: int, y: int) -> tuple[int, int]:
        start = key_for(z, x, y)
        stop = start + (1 << (48 - 2 * z))
        lo, hi = np.searchsorted(self.keys, np.array([start, stop], dtype="<u8"))
        return int(lo), int(hi)

    def tile(
        self,
        z: int,
        x: int,
        y: int,
        by: str | None = None,
        keep: Any = None,
        layer: Any = None,
        *,
        individual: bool = False,
    ) -> bytes | None:
        if not (0 <= z <= ZMAX and 0 <= x < (1 << z) and 0 <= y < (1 << z)):
            raise ValueError("Tile outside map")
        by = by or self.default
        if not individual and by in self.packs and keep is None and layer is None and z <= PRECACHE:
            idx, fd = self.packs[by]
            i = (4**z - 1) // 3 + (y << z) + x
            a, b = int(idx[i]), int(idx[i + 1])
            return os.pread(fd, b - a, a)
        lo, hi = self.interval(z, x, y)
        n = hi - lo
        if not n:
            return b""
        leaf = individual or self.point_map or (z >= 4 and n <= LEAF)
        values = layer if layer is not None else self.layers[by]
        colors, ids = values[:2]
        keys, rows = self.keys[lo:hi], self.order[lo:hi]
        if isinstance(keep, IndexedFilter):
            keys, rows = keep.block(lo, hi)
            n = len(rows)
            keep = None
            if not n:
                return b""
        if individual and n > 65535:
            return None
        if keep is not None and (keep.shape != (self.n,) or keep.dtype != np.uint8):
            raise ValueError("Filter length mismatch")
        if ids is not None and len(ids) != self.n:
            raise ValueError("Layer length mismatch")
        out = np.empty(n if leaf else min(n, 65536), dtype=VTX)
        if len(values) == 4:
            if ids.dtype != np.float32 or len(colors) != 256:
                raise ValueError("Invalid continuous layer")
            count = K.encode_numeric(
                keys, rows, self.xy, colors, ids, keep, self.weights, z, x, y, leaf, values[2], values[3], out
            )
        else:
            count = K.encode(keys, rows, self.xy, colors, ids, keep, self.weights, z, x, y, leaf, out)
        return out[:count].tobytes()

    def pack(self, key: str) -> None:
        offsets = [0]
        vtile_path = self.root / f"{key}.vtile"
        with vtile_path.open("wb") as stream:
            for z in range(PRECACHE + 1):
                for y in range(1 << z):
                    for x in range(1 << z):
                        data = self.tile(z, x, y, key)
                        if data:
                            stream.write(data)
                        offsets.append(stream.tell())
        np.save(self.root / f"{key}_offsets.npy", np.array(offsets, dtype="<u8"))
        packed = self.meta.setdefault("packed", [])
        if key not in packed:
            packed.append(key)

    def mask(self, filters: dict[str, list[int]] | None) -> np.ndarray | None:
        if not filters:
            return None
        keep = np.ones(self.n, dtype=np.uint8)
        for k, ids in filters.items():
            if k not in self.columns:
                raise ValueError(f"Unknown filter attribute: {k}")
            n_cat = len(self.fields[k]["names"])
            table = np.zeros(n_cat, dtype=np.uint8)
            if any(type(i) is not int or not (0 <= i < n_cat) for i in ids):
                raise ValueError(f"Unknown category index for {k}")
            table[ids] = 1
            K.refine_mask(self.columns[k], table, keep, first=False)
        return keep

    def select(
        self,
        bounds: list[float] | np.ndarray | None = None,
        polygon: list[list[float]] | np.ndarray | None = None,
        keep: Any = None,
    ) -> np.ndarray:
        poly_arr: np.ndarray | None = None
        if polygon is not None:
            poly_arr = np.ascontiguousarray(polygon, dtype="<f8")
            if (
                poly_arr.ndim != 2
                or poly_arr.shape[1] != 2
                or len(poly_arr) < 3
                or len(poly_arr) > 2048
                or not np.isfinite(poly_arr).all()
            ):
                raise ValueError("Draw a closed region with at least three corners")
            bounds = [*poly_arr.min(0).tolist(), *poly_arr.max(0).tolist()]
        b = np.ascontiguousarray(bounds if bounds is not None else [0.0, 0.0, 1.0, 1.0], dtype="<f8")
        if b.shape != (4,) or not np.isfinite(b).all() or np.any(b[:2] > b[2:]):
            raise ValueError("Invalid bounds")
        dx = float(b[2]) - float(b[0])
        dy = float(b[3]) - float(b[1])
        dim = max(dx, dy, 1.0 / 16384.0)
        z = 0 if dim >= 1.0 else min(ZMAX, math.floor(-math.log2(dim)))
        sparse = keep if isinstance(keep, IndexedFilter) and hasattr(keep, "source") else None
        if sparse is not None:
            keep = None
        elif isinstance(keep, IndexedFilter):
            # Convert predicate-style filter to a direct uint8 mask on small selections if needed
            keep = keep.to_row_mask()
        if z < 2:
            blocks = [(sparse.source, len(sparse.source))] if sparse is not None else [(None, self.n)]
        else:
            n_tiles = 1 << z
            left, top, right, bottom = np.clip(np.floor(b * n_tiles), 0.0, float(n_tiles - 1)).astype("i8").tolist()
            blocks = []
            for ty in range(top, bottom + 1):
                for tx in range(left, right + 1):
                    lo, hi = self.interval(z, tx, ty)
                    if hi > lo:
                        rows = sparse.block(lo, hi)[1] if sparse is not None else self.order[lo:hi]
                        if len(rows):
                            blocks.append((rows, len(rows)))
        out = np.empty(sum(n for _, n in blocks), dtype="<u4")
        used = 0
        for rows, _n in blocks:
            used += K.select_rows(self.xy, rows, keep, b, poly_arr, out[used:])
        return out[:used].copy() if used < len(out) // 3 else out[:used]

    def stats(
        self,
        rows: np.ndarray | None = None,
        fields: list[str] | None = None,
        limit: int | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        chosen = list(self.fields) if fields is None else fields
        return {k: summarize(self.xy, self.columns[k], self.fields[k], self.weights, rows, limit) for k in chosen}


def normalize_coords(
    xy: np.ndarray, out_path: Path, *, flip_y: bool = True
) -> tuple[np.ndarray, list[float], list[float], float]:
    """Normalize arbitrary 2D coordinates into [0, 1]^2 screen space, flipping Y if it points up."""
    n = len(xy)
    if not (0 < n < UINT_MAX) or xy.shape != (n, 2):
        raise ValueError("Expected 1 to 4,294,967,294 two-dimensional records")
    # Compute finite bounds cleanly in chunks
    low = np.array([np.inf, np.inf], dtype=np.float64)
    high = np.array([-np.inf, -np.inf], dtype=np.float64)
    for i in range(0, n, 1 << 20):
        chunk = np.asarray(xy[i : i + (1 << 20)], dtype=np.float64)
        if not np.isfinite(chunk).all():
            raise ValueError("Coordinates must be finite")
        low = np.minimum(low, chunk.min(axis=0))
        high = np.maximum(high, chunk.max(axis=0))
    center = (high + low) / 2.0
    scale = max(float((high - low).max()), 1e-12) * 1.025
    pts = np.lib.format.open_memmap(out_path, mode="w+", dtype="<f4", shape=(n, 2))
    b_lo = np.array([np.inf, np.inf], dtype=np.float64)
    b_hi = np.array([-np.inf, -np.inf], dtype=np.float64)
    flip = np.array([1.0, -1.0 if flip_y else 1.0], dtype=np.float64) / scale
    for i in range(0, n, 1 << 20):
        block = (np.asarray(xy[i : i + (1 << 20)], dtype=np.float64) - center) * flip + 0.5
        pts[i : i + (1 << 20)] = block.astype("<f4")
        b_lo = np.minimum(b_lo, block.min(axis=0))
        b_hi = np.maximum(b_hi, block.max(axis=0))
    pts.flush()
    return pts, [*b_lo.tolist(), *b_hi.tolist()], center.tolist(), scale


def build_layout_dir(
    layout_dir: Path,
    xy: np.ndarray,
    *,
    atlas_id: str,
    rev: str,
    row_rev: str,
    layout_id: str,
    layout_name: str,
    title: str,
    fields: dict[str, dict[str, Any]],
    default: str,
    row_dir: Path,
    numeric: dict[str, dict[str, Any]] | None = None,
    space: str | None = None,
    source: str | None = None,
    weighted: bool = False,
    cells: int | None = None,
    provenance: dict[str, Any] | None = None,
    pack_default: bool = True,
    flip_y: bool = True,
) -> dict[str, Any]:
    """Build Morton spatial pyramid files inside ``layout_dir`` sharing obs in ``row_dir``."""
    layout_dir.mkdir(parents=True, exist_ok=True)
    n = len(xy)
    pts, bounds, origin, span = normalize_coords(xy, layout_dir / "xy.npy", flip_y=flip_y)
    keys = np.lib.format.open_memmap(layout_dir / "keys.npy", mode="w+", dtype="<u8", shape=(n,))
    order = np.lib.format.open_memmap(layout_dir / "order.npy", mode="w+", dtype="<u4", shape=(n,))
    if K.build(pts, keys, order):
        raise MemoryError("Could not build Morton spatial order")
    keys.flush()
    order.flush()

    meta: dict[str, Any] = {
        "id": atlas_id,
        "rev": rev,
        "row_rev": row_rev,
        "layout": layout_id,
        "layout_name": layout_name,
        "name": title,
        "rows": n,
        "cells": cells if cells is not None else n,
        "kind": "cells",
        "weighted": weighted,
        "fields": fields,
        "default": default,
        "space": space,
        "source": source,
        "bounds": bounds,
        "origin": origin,
        "span": span,
        "created": int(time.time()),
        "provenance": provenance or {},
        "numeric": numeric or {},
        "format": 1,
    }
    atlas = Atlas(meta, layout_dir, row_dir)
    try:
        meta["summary"] = atlas.stats()
        if pack_default and n > LEAF:
            atlas.pack(default)
            for num_k in list(meta.get("numeric", {}))[:2]:
                atlas.pack(num_k)
    finally:
        atlas.close()
    (layout_dir / "manifest.json").write_text(
        json.dumps(meta, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    )
    return meta
