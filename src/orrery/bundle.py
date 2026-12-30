"""Memory-mapped .orrery bundle loader (layouts, spaces, and CSC gene store)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .pyramid import Atlas


class GeneStore:
    """Read-only memory-mapped CSC sparse gene expression store."""

    def __init__(self, genes_dir: Path):
        self.root = genes_dir
        self.meta = json.loads((genes_dir / "meta.json").read_text())
        self.n_obs: int = int(self.meta["n_obs"])
        self.n_genes: int = int(self.meta["n_genes"])
        self.var_names: list[str] = self.meta["var_names"]
        self.display_names: list[str] = self.meta["display_names"]
        self.nnz: list[int] = self.meta["nnz"]
        self.expressing_cells: list[int] = self.meta.get("expressing_cells", self.nnz)
        self.pct_expressing: list[float] = self.meta["pct_expressing"]
        self.mean_expr: list[float] = self.meta["mean_expr"]
        self.normalization: str = self.meta["normalization"]
        self.source_slot: str = str(self.meta.get("source_slot", "X"))
        self.is_scaled: bool = bool(self.meta.get("is_scaled", False))
        self.indptr = np.load(genes_dir / "indptr.npy", mmap_mode="r", allow_pickle=False)
        self.indices = np.load(genes_dir / "indices.npy", mmap_mode="r", allow_pickle=False)
        self.data = np.load(genes_dir / "data.npy", mmap_mode="r", allow_pickle=False)

        self._name_to_idx: dict[str, int] = {}
        first_idx, shared = self._name_to_idx.setdefault, set()
        for i, (vn, dn) in enumerate(zip(map(str.lower, self.var_names), map(str.lower, self.display_names))):
            if first_idx(vn, i) != i:
                shared.add(vn)
            if first_idx(dn, i) != i:
                shared.add(dn)

        # Gene symbols can be case-sensitive (fly dl/Dl), so keep exact spellings of names several genes share.
        self._exact_to_idx: dict[str, int] = {}
        if shared:
            for names in (self.var_names, self.display_names):
                for i, name in enumerate(names):
                    if name.lower() in shared:
                        self._exact_to_idx.setdefault(name, i)

        # Pre-sorted by expression frequency for default empty-query suggestions
        self._rank_counts: list[int] = self.nnz if self.is_scaled else self.expressing_cells
        self._top_order = np.argsort(-np.asarray(self._rank_counts, dtype=np.int64), kind="stable").tolist()

    def resolve(self, gene: str) -> int | None:
        name = gene.strip()
        idx = self._exact_to_idx.get(name)
        return self._name_to_idx.get(name.lower()) if idx is None else idx

    def close(self) -> None:
        for attr in ("indptr", "indices", "data"):
            if hasattr(self, attr):
                delattr(self, attr)

    def column(self, gene_idx: int) -> tuple[np.ndarray, np.ndarray]:
        a = int(self.indptr[gene_idx])
        b = int(self.indptr[gene_idx + 1])
        return self.indices[a:b], self.data[a:b]

    def dense_column(self, gene_idx: int) -> np.ndarray:
        out = np.zeros(self.n_obs, dtype=np.float32)
        rows, vals = self.column(gene_idx)
        if len(rows):
            out[rows] = vals
        return out

    def search(self, query: str = "", limit: int | None = 30) -> list[dict[str, Any]]:
        if limit is not None and limit <= 0:
            return []
        exact = (query or "").strip()
        q = exact.lower()
        hits: list[tuple[int, int, int]] = []
        if not q:
            for idx in self._top_order:
                if self._rank_counts[idx] > 0:
                    hits.append((0, -self._rank_counts[idx], idx))
                    if limit is not None and len(hits) >= limit:
                        break
        else:
            for idx in range(self.n_genes):
                dn = self.display_names[idx].lower()
                vn = self.var_names[idx].lower()
                if q == dn or q == vn:
                    rank = 0 if exact in (self.display_names[idx], self.var_names[idx]) else 1
                elif dn.startswith(q) or vn.startswith(q):
                    rank = 2
                elif q in dn or q in vn:
                    rank = 3
                else:
                    continue
                hits.append((rank, -self._rank_counts[idx], idx))
            hits.sort()
            hits = hits[:limit]
        return [
            {
                "gene": self.var_names[i],
                "display_name": self.display_names[i],
                "measured_cells": self.n_obs,
                "expressing_cells": None if self.is_scaled else int(self.expressing_cells[i]),
                "pct_expressing": None if self.is_scaled else float(self.pct_expressing[i]),
                "mean_expr": float(self.mean_expr[i]),
                "is_scaled": self.is_scaled,
            }
            for _, _, i in hits
        ]


class SpaceStore:
    """High-D unit-L2-normalized embedding store (with optional FAISS index)."""

    def __init__(self, spec: dict[str, Any], spaces_dir: Path):
        self.id: str = spec["id"]
        self.name: str = spec["name"]
        self.source_key: str = spec["source_key"]
        self.dimensions: int = int(spec["dimensions"])
        self.matrix = np.load(spaces_dir / spec["file"], mmap_mode="r", allow_pickle=False)
        self.faiss_path = (spaces_dir / spec["faiss_file"]) if spec.get("faiss") and spec.get("faiss_file") else None
        self._faiss_index: Any = None

    def vectors(self, rows: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(self.matrix[rows], dtype=np.float32)

    def close(self) -> None:
        if hasattr(self, "matrix"):
            delattr(self, "matrix")

    def faiss_index(self) -> Any:
        if self._faiss_index is None and self.faiss_path is not None and self.faiss_path.is_file():
            try:
                import faiss  # type: ignore[import-not-found]

                faiss.omp_set_num_threads(4)
                self._faiss_index = faiss.read_index(str(self.faiss_path))
            except Exception:
                self._faiss_index = False
        return self._faiss_index if self._faiss_index else None

    def search_cosine(
        self,
        query: np.ndarray,
        k: int,
        *,
        allowed_mask: np.ndarray | None = None,
        exclude_rows: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, str]:
        """Return (indices, similarities, method_note) for top-k cosine neighbors."""
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(q))
        if norm > 0:
            q = q / norm
        n = len(self.matrix)
        excl = set(int(r) for r in exclude_rows) if exclude_rows is not None and len(exclude_rows) <= 2048 else None
        excl_mask: np.ndarray | None = None
        if exclude_rows is not None and len(exclude_rows) > 2048:
            excl_mask = np.zeros(n, dtype=bool)
            excl_mask[exclude_rows] = True

        # Fast path: FAISS index when available and no restrictive mask
        idx_obj = self.faiss_index()
        if idx_obj is not None and allowed_mask is None and excl_mask is None:
            fetch = min(n, k + (len(excl) if excl else 0) + 32)
            scores, ids = idx_obj.search(q[None, :], fetch)
            ids_list = []
            sc_list = []
            for r, s in zip(ids[0].tolist(), scores[0].tolist()):
                if r < 0 or (excl and r in excl):
                    continue
                ids_list.append(r)
                sc_list.append(float(np.clip(s, -1.0, 1.0)))
                if len(ids_list) == k:
                    break
            return (
                np.array(ids_list, dtype=np.int64),
                np.array(sc_list, dtype=np.float32),
                f"FAISS IVF cosine ({self.name} · {self.dimensions}D)",
            )

        # Exact chunked BLAS cosine search (blazingly fast up to millions of rows on CPU!)
        best_scores = np.full(0, -np.inf, dtype=np.float32)
        best_ids = np.empty(0, dtype=np.int64)
        chunk = 131072
        for lo in range(0, n, chunk):
            hi = min(n, lo + chunk)
            sims = self.matrix[lo:hi] @ q
            if allowed_mask is not None:
                sims = np.where(allowed_mask[lo:hi], sims, -2.0)
            if excl_mask is not None:
                sims = np.where(excl_mask[lo:hi], -2.0, sims)
            elif excl:
                for r in excl:
                    if lo <= r < hi:
                        sims[r - lo] = -2.0
            kk = min(k, len(sims))
            if kk <= 0:
                continue
            if len(sims) > kk:
                part = np.argpartition(-sims, kk - 1)[:kk]
            else:
                part = np.arange(len(sims))
            cand_s = sims[part]
            valid = cand_s > -1.5
            if not np.any(valid):
                continue
            cand_s = cand_s[valid]
            cand_i = part[valid].astype(np.int64) + lo
            if len(best_scores) == 0:
                best_scores, best_ids = cand_s, cand_i
            else:
                comb_s = np.concatenate((best_scores, cand_s))
                comb_i = np.concatenate((best_ids, cand_i))
                if len(comb_s) > k:
                    top = np.argpartition(-comb_s, k - 1)[:k]
                    best_scores, best_ids = comb_s[top], comb_i[top]
                else:
                    best_scores, best_ids = comb_s, comb_i

        if len(best_scores) == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32), f"Exact cosine ({self.name} · {self.dimensions}D)"
        order = np.argsort(-best_scores, kind="stable")[:k]
        return (
            best_ids[order],
            np.clip(best_scores[order], -1.0, 1.0),
            f"Exact cosine ({self.name} · {self.dimensions}D)",
        )


class Bundle:
    """Loaded .orrery bundle containing one or more 2D layouts, shared obs, spaces, and genes."""

    def __init__(self, path: str | Path):
        self.root = Path(path).resolve()
        manifest = self.root / "bundle.json"
        if not manifest.is_file():
            raise FileNotFoundError(f"Not a valid .orrery bundle (missing bundle.json): {self.root}")
        self.meta: dict[str, Any] = json.loads(manifest.read_text())
        self.id: str = self.meta["id"]
        self.name: str = self.meta["name"]
        self.row_rev: str = self.meta["row_rev"]
        self.rows: int = int(self.meta["rows"])
        self.cells: int = int(self.meta["cells"])
        self.default_layout: str = self.meta["default_layout"]
        self.default_space: str | None = self.meta.get("default_space")
        self.tours: list[dict[str, Any]] = self.meta.get("tours", [])

        obs_dir = self.root / "obs"
        self.layouts: dict[str, Atlas] = {}
        self.by_rev: dict[str, Atlas] = {}
        self.layout_order: list[dict[str, Any]] = []
        for spec in self.meta["layouts"]:
            ldir = self.root / spec["dir"]
            lmeta = json.loads((ldir / "manifest.json").read_text())
            atlas = Atlas(lmeta, ldir, obs_dir)
            self.layouts[spec["id"]] = atlas
            self.by_rev[atlas.rev] = atlas
            self.layout_order.append(
                {
                    "id": spec["id"],
                    "name": spec["name"],
                    "rev": atlas.rev,
                    "source_key": spec.get("source_key", spec["id"]),
                    "space": spec.get("space") or self.default_space,
                }
            )

        spaces_dir = self.root / "spaces"
        self.spaces: dict[str, SpaceStore] = {
            sid: SpaceStore(spec, spaces_dir) for sid, spec in self.meta.get("spaces", {}).items()
        }

        genes_dir = self.root / "genes"
        self.genes: GeneStore | None = (
            GeneStore(genes_dir) if self.meta.get("genes") and (genes_dir / "meta.json").is_file() else None
        )

    def close(self) -> None:
        for atlas in self.layouts.values():
            atlas.close()
        for space in self.spaces.values():
            space.close()
        if self.genes is not None:
            self.genes.close()

    def get_atlas(self, rev: str | None = None, layout: str | None = None) -> Atlas:
        lid = self.layout_id(layout) if layout else None
        if lid is not None:
            a = self.layouts[lid]
            if rev and rev != a.rev:
                raise ValueError("Layout and revision disagree.")
            return a
        if rev and rev in self.by_rev:
            return self.by_rev[rev]
        if layout:
            raise ValueError(f"Layout {layout!r} is not available on this atlas.")
        return self.layouts[self.default_layout]

    def layout_id(self, name: str) -> str | None:
        """Id of the 2D layout called ``name``, given as its id or its ``obsm`` key."""
        if name in self.layouts:
            return name
        return next((x["id"] for x in self.layout_order if x["source_key"] == name), None)

    def space_id(self, name: str) -> str | None:
        """Id of the analysis space called ``name``, given as its id or its ``obsm`` key."""
        if name in self.spaces:
            return name
        return next((sid for sid, s in self.spaces.items() if s.source_key == name), None)

    def primary_atlas(self) -> Atlas:
        return self.layouts[self.default_layout]

    def capabilities(self) -> dict[str, Any]:
        tools: list[str] = []
        if self.spaces:
            tools.extend(["blast", "annotation", "labels", "subcluster"])
        if self.genes is not None:
            tools.extend(["expression", "markers", "programs"])
        return {
            "tools": tools,
            "spaces": list(self.spaces.keys()),
            "space_names": {sid: s.name for sid, s in self.spaces.items()},
            "space_keys": {sid: s.source_key for sid, s in self.spaces.items()},
            "dimensions": {sid: s.dimensions for sid, s in self.spaces.items()},
            "parent": self.id,
        }
