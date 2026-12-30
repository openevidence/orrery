"""Streaming AnnData (.h5ad) compiler -> self-contained memory-mapped .orrery bundle."""
from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import stat
import time
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import facets, viewport, wirepack
from .pyramid import (
    LEAF,
    Atlas,
    build_layout_dir,
    continuous_layer,
    make_field,
)

LAYOUT_LABELS: dict[str, str] = {
    "X_umap": "UMAP",
    "umap": "UMAP",
    "X_meridian": "MERIDIAN",
    "meridian": "MERIDIAN",
    "X_tsne": "t-SNE",
    "tsne": "t-SNE",
    "X_draw_graph_fa": "ForceAtlas2",
    "X_fa2": "ForceAtlas2",
    "X_phate": "PHATE",
    "X_pacmap": "PaCMAP",
    "X_trimap": "TriMAP",
    "spatial": "Spatial",
    "X_spatial": "Spatial",
    "X_pca2": "PCA 2D",
    "pca_2d": "PCA 2D",
}

SPACE_LABELS: dict[str, str] = {
    "X_pca": "PCA",
    "X_scvi": "scVI",
    "X_harmony": "Harmony",
    "X_ventris": "Ventris",
    "X_ventris_bio": "Ventris Bio",
    "X_panbiota": "Panbiota",
    "X_lsi": "LSI",
    "X_svd": "SVD",
    "X_scanorama": "Scanorama",
    "X_geneformer": "Geneformer",
    "X_scgpt": "scGPT",
}

DEFAULT_OBS_PRIORITY = [
    "cell_type",
    "celltype",
    "cell_type_c2",
    "author_cell_type",
    "subclass",
    "cluster",
    "leiden",
    "louvain",
    "seurat_clusters",
    "annotation",
    "label",
    "tissue",
    "organ",
    "species",
    "disease",
    "sample",
    "batch",
    "donor_id",
]

GENE_SYMBOL_COLS = [
    "feature_name",
    "gene_symbols",
    "gene_symbol",
    "gene_name",
    "gene_short_name",
    "symbol",
    "hgnc_symbol",
]

LAYOUT_PRIORITY = [
    "X_umap",
    "X_meridian",
    "X_tsne",
    "X_draw_graph_fa",
    "spatial",
    "X_spatial",
]


def _is_cat_obs_dtype(dtype: Any) -> bool:
    return isinstance(dtype, pd.CategoricalDtype) or any(
        fn(dtype) for fn in (pd.api.types.is_bool_dtype, pd.api.types.is_object_dtype, pd.api.types.is_string_dtype)
    )


def _is_missing_scalar(v: Any) -> bool:
    return v is None or v is pd.NA or v is pd.NaT or (isinstance(v, (float, np.floating)) and math.isnan(v))


def _get_X(adata: Any) -> Any:
    if getattr(adata, "isbacked", False) and getattr(adata, "file", None) is not None:
        if not adata.file.is_open:
            adata.file.open()
        if "X" not in adata.file:
            return None
    return adata.X


def _get_raw(adata: Any) -> tuple[Any, Any, list[str]] | None:
    if getattr(adata, "isbacked", False) and getattr(adata, "file", None) is not None:
        if not adata.file.is_open:
            adata.file.open()
    raw = getattr(adata, "raw", None)
    if raw is None:
        return None
    try:
        raw_x = raw.X
        raw_var = raw.var
        raw_names = [str(v) for v in raw.var_names.tolist()]
    except (AttributeError, KeyError):
        return None
    if raw_x is None or not raw_names:
        return None
    raw_shape = getattr(raw_x, "shape", None)
    if raw_shape is None or len(raw_shape) != 2 or int(raw_shape[0]) != int(adata.n_obs) or int(raw_shape[1]) == 0:
        return None
    return raw_x, raw_var, raw_names


def _sample_matrix_stats(mat: Any, n_obs: int) -> tuple[bool, float, float, float]:
    """Sample finite non-zero values uniformly across rows to classify raw/log/scaled matrices."""
    if n_obs <= 0:
        return False, 0.0, 0.0, 0.0
    if n_obs <= 4096:
        slices = [(0, n_obs)]
    else:
        n_blocks = 8
        block = 512
        starts = np.linspace(0, max(0, n_obs - block), n_blocks, dtype=np.int64)
        slices = [(int(s), int(min(n_obs, s + block))) for s in starts]

    chunks: list[np.ndarray] = []
    for lo, hi in slices:
        blk = mat[lo:hi]
        if sp.issparse(blk):
            vals = np.asarray(blk.data, dtype=np.float32)
            vals = vals[vals != 0]
        else:
            vals = np.asarray(blk, dtype=np.float32).ravel()
            vals = vals[vals != 0]
        if len(vals) > 0:
            if not np.isfinite(vals).all():
                vals = vals[np.isfinite(vals)]
            if len(vals) > 0:
                chunks.append(vals)
    if not chunks:
        return False, 0.0, 0.0, 0.0
    sample_vals = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
    mn = float(np.min(sample_vals))
    mx = float(np.max(sample_vals))
    frac_int = float(np.mean(np.abs(sample_vals - np.round(sample_vals)) < 1e-4))
    return True, mn, mx, frac_int


def _as_dense_f32(obj: Any) -> np.ndarray:
    if sp.issparse(obj):
        return obj.toarray().astype(np.float32, copy=False)
    return np.asarray(obj, dtype=np.float32)


def _slug(name: str, used: set[str]) -> str:
    s = re.sub(r"[^a-z0-9_]+", "_", name.strip().lower()).strip("_")
    if not s or not s[0].isalpha():
        s = "f_" + (s or "col")
    s = s[:60]
    base = s
    i = 2
    while s in used:
        s = f"{base}_{i}"
        i += 1
    used.add(s)
    return s


def _pretty_layout(key: str) -> str:
    if key in LAYOUT_LABELS:
        return LAYOUT_LABELS[key]
    clean = key[2:] if key.startswith("X_") else key
    return clean.replace("_", " ").upper() if len(clean) <= 5 else clean.replace("_", " ").title()


def _pretty_space(key: str) -> str:
    if key in SPACE_LABELS:
        return SPACE_LABELS[key]
    clean = key[2:] if key.startswith("X_") else key
    return clean.replace("_", " ").upper() if len(clean) <= 5 else clean.replace("_", " ").title()


def _space_rank(key: str) -> tuple[int, bool, str]:
    """Sort key for analysis spaces; the first one becomes the default.

    PCA, then known embeddings, then other ``X_*`` arrays, then everything else, since arrays
    such as cell-type abundances or fate probabilities are rarely stored under ``X_``.
    """
    low = key.lower()
    known = {k.lower() for k in SPACE_LABELS}
    x_key = low if low.startswith("x_") else f"x_{low}"
    if x_key == "x_pca":
        tier = 0
    elif x_key in known:
        tier = 1
    else:
        tier = 2 if low.startswith("x_") else 3
    return tier, not low.startswith("x_"), low


def _pick_default_field(fields: dict[str, dict[str, Any]], orig_names: dict[str, str]) -> str:
    lower_to_key = {orig.lower(): k for k, orig in orig_names.items() if k in fields}
    for pref in DEFAULT_OBS_PRIORITY:
        if pref in lower_to_key:
            k = lower_to_key[pref]
            if 2 <= len(fields[k]["names"]) <= 256:
                return k
    # Otherwise pick the column with nicest cardinality (2..64)
    scored = []
    for k, info in fields.items():
        m = len(info["names"])
        if 2 <= m <= 64:
            scored.append((abs(m - 12), k))
    if scored:
        scored.sort()
        return scored[0][1]
    # Fallback: first field with >= 2 categories, or very first field
    for k, info in fields.items():
        if len(info["names"]) >= 2:
            return k
    return next(iter(fields))


def _discover_obsm(
    adata: Any,
    requested_layouts: list[str] | None = None,
    requested_spaces: list[str] | None = None,
) -> tuple[list[tuple[str, str]], list[tuple[str, str, int]]]:
    n = adata.n_obs
    layouts: list[tuple[str, str]] = []
    spaces: list[tuple[str, str, int]] = []
    obsm_keys = list(adata.obsm.keys())
    for k in obsm_keys:
        try:
            arr = adata.obsm[k]
            shape = getattr(arr, "shape", None)
            if shape is None or len(shape) != 2 or shape[0] != n:
                continue
            d = int(shape[1])
        except Exception:
            continue
        if d == 2:
            if requested_layouts is None or k in requested_layouts:
                layouts.append((k, _pretty_layout(k)))
        elif d >= 4:
            if requested_spaces is None or k in requested_spaces:
                spaces.append((k, _pretty_space(k), d))

    def _layout_rank(item: tuple[str, str]) -> tuple[int, str]:
        k = item[0]
        return (LAYOUT_PRIORITY.index(k) if k in LAYOUT_PRIORITY else 999, k.lower())

    layouts.sort(key=_layout_rank)
    spaces.sort(key=lambda item: _space_rank(item[0]))
    return layouts, spaces


def _extract_obs(
    adata: Any,
    row_dir: Path,
    requested_obs: list[str] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, str]]:
    """Extract categorical and numeric obs columns into memmap .npy files."""
    obs_df = adata.obs
    n = adata.n_obs
    fields: dict[str, dict[str, Any]] = {}
    numeric: dict[str, dict[str, Any]] = {}
    orig_names: dict[str, str] = {}
    used_keys: set[str] = set()

    if requested_obs is None:
        col_indices = list(range(obs_df.shape[1]))
    else:
        col_indices = []
        seen_idx: set[int] = set()
        for req in requested_obs:
            for i, c in enumerate(obs_df.columns):
                if c == req and i not in seen_idx:
                    col_indices.append(i)
                    seen_idx.add(i)
    for col_idx in col_indices:
        col_name = str(obs_df.columns[col_idx])
        series = obs_df.iloc[:, col_idx]
        dtype = series.dtype
        is_cat = _is_cat_obs_dtype(dtype)
        if not is_cat and pd.api.types.is_numeric_dtype(dtype):
            vals = series.to_numpy(dtype=np.float32, na_value=np.nan)
            fin = vals[np.isfinite(vals)]
            if len(fin) == 0:
                continue
            lo, hi = float(fin.min()), float(fin.max())
            if hi <= lo:
                continue
            # Low-cardinality integer columns (e.g. cluster IDs 0..30) are often nicer as categorical
            if pd.api.types.is_integer_dtype(dtype) and len(np.unique(fin)) <= 48 and any(
                tok in col_name.lower() for tok in ("cluster", "leiden", "louvain", "batch", "lane", "group")
            ):
                is_cat = True
            else:
                key = _slug(col_name, used_keys)
                (_, arr, _, _), desc = continuous_layer(vals)
                np.save(row_dir / f"val_{key}.npy", arr)
                numeric[key] = {**desc, "name": col_name.replace("_", " ").strip(), "source_column": col_name}
                orig_names[key] = col_name
                continue

        if is_cat:
            if isinstance(dtype, pd.CategoricalDtype):
                cat = series.cat
                codes = cat.codes.to_numpy()
                categories = [str(c) for c in cat.categories]
                if (codes < 0).any():
                    if "Unassigned" in categories:
                        unassigned_idx = categories.index("Unassigned")
                    else:
                        unassigned_idx = len(categories)
                        categories.append("Unassigned")
                    codes = np.where(codes < 0, unassigned_idx, codes)
                # Drop unused categories so palettes and counts stay clean
                counts = np.bincount(codes, minlength=len(categories))
                keep_idx = np.flatnonzero(counts > 0)
                if len(keep_idx) == 0:
                    continue
                if len(keep_idx) < len(categories):
                    remap = np.full(len(categories), -1, dtype=np.int32)
                    remap[keep_idx] = np.arange(len(keep_idx), dtype=np.int32)
                    codes = remap[codes]
                    categories = [categories[i] for i in keep_idx]
            else:
                raw = series.astype(object).to_numpy()
                str_vals = np.array(["Unassigned" if (_is_missing_scalar(v) or str(v) == "") else str(v) for v in raw], dtype=object)
                categories_arr, codes = np.unique(str_vals, return_inverse=True)
                categories = [str(c) for c in categories_arr.tolist()]

            n_cat = len(categories)
            if n_cat == 0 or n_cat > 65536:
                continue
            # Skip obvious unique per-cell barcode/UUID columns unless explicitly requested
            if requested_obs is None and n_cat > 500 and n_cat > 0.8 * n:
                continue
            key = _slug(col_name, used_keys)
            np.save(row_dir / f"col_{key}.npy", np.ascontiguousarray(codes, dtype="<u2"))
            fields[key] = make_field(key, categories, display_name=(col_name.replace("_", " ").strip().capitalize() if col_name.islower() else col_name.replace("_", " ").strip()))
            fields[key]["source_column"] = col_name
            orig_names[key] = col_name

    if not fields:
        # Ensure at least one categorical layer exists even for an obs-less h5ad
        key = "all_cells"
        np.save(row_dir / f"col_{key}.npy", np.zeros(n, dtype="<u2"))
        fields[key] = make_field(key, ["All cells"], display_name="Dataset")
        orig_names[key] = "All cells"

    return fields, numeric, orig_names


def _backed_sparse_types() -> tuple[type, ...]:
    """Backed sparse dataset classes: ``anndata.abc`` (>=0.11) or ``anndata.experimental`` (0.10)."""
    ns = getattr(ad, "abc", None) or getattr(ad, "experimental")
    return (ns.CSRDataset, ns.CSCDataset)


def _pad_cols(arr: np.ndarray, n_components: int) -> np.ndarray:
    if arr.shape[1] >= n_components:
        return np.ascontiguousarray(arr[:, :n_components], dtype="<f4")
    out = np.zeros((arr.shape[0], n_components), dtype="<f4")
    out[:, : arr.shape[1]] = arr
    return out


def _quick_pca(
    X_or_space: Any,
    n_obs: int,
    n_components: int,
    chunk_size: int = 32768,
    *,
    normalize: bool = True,
) -> np.ndarray:
    """Compute a fast, deterministic PCA embedding using streaming/randomized SVD."""
    from scipy.sparse.linalg import svds

    if n_obs <= 1:
        return np.zeros((n_obs, n_components), dtype="<f4")

    backed_sparse = isinstance(X_or_space, _backed_sparse_types())
    if isinstance(X_or_space, np.ndarray) or (
        hasattr(X_or_space, "shape") and not sp.issparse(X_or_space) and not backed_sparse
    ):
        # Dense array or h5py dataset (e.g. X_pca or dense X)
        arr = np.asarray(X_or_space[:], dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        d = arr.shape[1]
        k = min(n_components, d, n_obs - 1)
        mean = arr.mean(axis=0, dtype=np.float64).astype(np.float32)
        centered = arr - mean
        if d <= 512:
            cov = centered.T @ centered
            _, eigvecs = np.linalg.eigh(cov.astype(np.float64))
            proj = centered @ eigvecs[:, -k:][:, ::-1].astype(np.float32)
            return _pad_cols(proj, n_components)
        u, s, _ = svds(centered, k=k, random_state=42)
        order = np.argsort(-s)
        return _pad_cols((u[:, order] * s[order]).astype("<f4"), n_components)

    # Sparse matrix or backed AnnData X: sample up to 40k rows to fit PCA basis, then project all rows
    rng = np.random.default_rng(42)
    sample_n = min(n_obs, 40000)
    idx = np.sort(rng.choice(n_obs, size=sample_n, replace=False)) if sample_n < n_obs else np.arange(n_obs)
    sub = X_or_space[idx].tocsr().astype(np.float32)
    if sub.nnz > 0 and not np.isfinite(sub.data).all():
        sub.data = np.nan_to_num(sub.data, nan=0.0, posinf=0.0, neginf=0.0)
    # Log1p normalize if looks like raw counts
    looks_raw = normalize and sub.nnz > 0 and float(sub.data.min()) >= 0.0 and float(sub.data.max()) > 30.0
    if looks_raw:
        row_sums = np.asarray(sub.sum(axis=1)).ravel()
        row_sums[row_sums <= 0] = 1.0
        sub = sub.multiply((1e4 / row_sums)[:, None]).tocsr()
        sub.data = np.log1p(np.maximum(sub.data, 0.0))
    # Select top 2000 variable genes for fast PCA
    n_vars = sub.shape[1]
    k = min(n_components, n_vars, sample_n - 1)
    mean_g = np.asarray(sub.mean(axis=0)).ravel()
    sq = sub.copy()
    sq.data **= 2
    var_g = np.asarray(sq.mean(axis=0)).ravel() - mean_g**2
    top_g = np.argsort(-var_g)[: min(2000, n_vars)]
    sub_top = sub[:, top_g].toarray()
    g_mean = sub_top.mean(axis=0, dtype=np.float64)
    sub_top -= g_mean
    _, _, vt = np.linalg.svd(sub_top, full_matrices=False)
    basis = vt[:k].T.astype(np.float32)

    out = np.zeros((n_obs, n_components), dtype="<f4")
    for lo in range(0, n_obs, chunk_size):
        hi = min(n_obs, lo + chunk_size)
        blk = X_or_space[lo:hi].tocsr().astype(np.float32)
        if blk.nnz > 0 and not np.isfinite(blk.data).all():
            blk.data = np.nan_to_num(blk.data, nan=0.0, posinf=0.0, neginf=0.0)
        if looks_raw and blk.nnz > 0:
            rs = np.asarray(blk.sum(axis=1)).ravel()
            rs[rs <= 0] = 1.0
            blk = blk.multiply((1e4 / rs)[:, None]).tocsr()
            blk.data = np.log1p(np.maximum(blk.data, 0.0))
        dense_blk = blk[:, top_g].toarray()
        dense_blk -= g_mean.astype(np.float32)
        out[lo:hi, :k] = dense_blk @ basis
    return out


def _write_space(
    arr_source: Any,
    out_path: Path,
    n_obs: int,
    dims: int,
    *,
    build_faiss: bool = False,
    chunk_size: int = 65536,
) -> dict[str, Any]:
    """Write unit-L2-normalized float32 feature vectors in streaming chunks."""
    mm = np.lib.format.open_memmap(out_path, mode="w+", dtype="<f4", shape=(n_obs, dims))
    for lo in range(0, n_obs, chunk_size):
        hi = min(n_obs, lo + chunk_size)
        blk = _as_dense_f32(arr_source[lo:hi])
        blk = np.nan_to_num(blk, nan=0.0, posinf=0.0, neginf=0.0)
        norms = np.linalg.norm(blk, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        mm[lo:hi] = blk / norms
    mm.flush()

    info: dict[str, Any] = {"dimensions": dims, "file": out_path.name, "faiss": False}
    if build_faiss and n_obs >= 8192:
        try:
            import faiss  # type: ignore[import-not-found]

            faiss.omp_set_num_threads(4)
            nlist = max(16, min(4096, int(math.sqrt(n_obs))))
            quantizer = faiss.IndexFlatIP(dims)
            index = faiss.IndexIVFFlat(quantizer, dims, nlist, faiss.METRIC_INNER_PRODUCT)
            train_n = min(n_obs, max(nlist * 40, 65536))
            rng = np.random.default_rng(42)
            train_idx = np.sort(rng.choice(n_obs, size=train_n, replace=False)) if train_n < n_obs else np.arange(n_obs)
            index.train(np.ascontiguousarray(mm[train_idx]))
            for lo in range(0, n_obs, chunk_size):
                hi = min(n_obs, lo + chunk_size)
                index.add(np.ascontiguousarray(mm[lo:hi]))
            index.nprobe = min(nlist, max(8, int(math.sqrt(nlist))))
            faiss_path = out_path.with_suffix(".faiss")
            faiss.write_index(index, str(faiss_path))
            info["faiss"] = True
            info["faiss_file"] = faiss_path.name
        except Exception:
            pass
    return info


def _build_gene_store(
    adata: Any,
    genes_dir: Path,
    chunk_size: int = 32768,
    *,
    gene_source: str = "auto",
) -> dict[str, Any] | None:
    """Stream adata.X or adata.raw.X into a compact memory-mapped CSC gene store."""
    if gene_source not in ("auto", "X", "raw"):
        raise ValueError(f"gene_source must be 'auto', 'X', or 'raw'; got {gene_source!r}")

    n_obs = int(adata.n_obs)
    if n_obs == 0:
        return None

    X = _get_X(adata)
    var = adata.var
    var_names = [str(v) for v in adata.var_names.tolist()]
    raw_bundle = _get_raw(adata)
    source_slot = "X"
    stats: tuple[bool, float, float, float] | None = None

    if gene_source == "raw":
        if raw_bundle is None:
            raise ValueError("Requested gene_source='raw', but AnnData has no valid raw.X.")
        X, var, var_names = raw_bundle
        source_slot = "raw.X"
    elif gene_source == "X":
        if X is None or len(var_names) == 0:
            return None
    else:
        if X is None or len(var_names) == 0:
            if raw_bundle is None:
                return None
            X, var, var_names = raw_bundle
            source_slot = "raw.X"
        elif raw_bundle is not None:
            stats = _sample_matrix_stats(X, n_obs)
            x_has, x_min, _, _ = stats
            x_is_scaled = x_has and (x_min < -1e-6)
            raw_x, raw_var, raw_names = raw_bundle
            if not x_has or x_is_scaled or len(raw_names) > len(var_names):
                raw_stats = _sample_matrix_stats(raw_x, n_obs)
                r_has, r_min, _, _ = raw_stats
                if r_has and (not x_has or not (r_min < -1e-6)):
                    X, var, var_names = raw_x, raw_var, raw_names
                    source_slot = "raw.X"
                    stats = raw_stats

    n_genes = len(var_names)
    if n_genes == 0:
        return None

    # Resolve human-readable display names (e.g. CELLxGENE var['feature_name'])
    display_names = list(var_names)
    symbol_col = None
    for cand in GENE_SYMBOL_COLS:
        if cand in var.columns:
            symbol_col = cand
            display_names = [
                vn if (_is_missing_scalar(s) or not str(s) or str(s).lower() == "nan") else str(s)
                for s, vn in zip(var[cand].tolist(), var_names)
            ]
            break

    if stats is None:
        stats = _sample_matrix_stats(X, n_obs)
    has_vals, mn, mx, frac_int = stats
    looks_raw = has_vals and (mn >= 0.0) and (mx > 30.0) and (frac_int > 0.98)
    is_scaled = has_vals and (mn < -1e-6)

    # Pass 1: count non-zeros per gene and detect exact sign across all rows
    nnz_per_gene = np.zeros(n_genes, dtype=np.int64)
    for lo in range(0, n_obs, chunk_size):
        hi = min(n_obs, lo + chunk_size)
        blk = X[lo:hi]
        if sp.issparse(blk):
            coo = blk.tocoo()
            fin = np.isfinite(coo.data)
            if not looks_raw and not is_scaled and np.any(fin & (coo.data < -1e-6)):
                is_scaled = True
            keep = fin & (coo.data > 0 if looks_raw else coo.data != 0)
            if np.any(keep):
                nnz_per_gene += np.bincount(coo.col[keep], minlength=n_genes)
        else:
            arr = np.asarray(blk, dtype=np.float32)
            fin = np.isfinite(arr)
            if not looks_raw and not is_scaled and np.any(fin & (arr < -1e-6)):
                is_scaled = True
            nz = fin & (arr > 0 if looks_raw else arr != 0)
            nnz_per_gene += nz.sum(axis=0, dtype=np.int64)

    total_nnz = int(nnz_per_gene.sum())
    if total_nnz == 0:
        return None

    genes_dir.mkdir(parents=True, exist_ok=True)
    indptr = np.zeros(n_genes + 1, dtype="<i8")
    indptr[1:] = np.cumsum(nnz_per_gene)
    np.save(genes_dir / "indptr.npy", indptr)

    indices_mm = np.lib.format.open_memmap(genes_dir / "indices.npy", mode="w+", dtype="<u4", shape=(total_nnz,))
    data_mm = np.lib.format.open_memmap(genes_dir / "data.npy", mode="w+", dtype="<f4", shape=(total_nnz,))
    cursors = indptr[:-1].copy()
    gene_sums = np.zeros(n_genes, dtype=np.float64)
    actual_pos = np.zeros(n_genes, dtype=np.int64)

    # Pass 2: scatter into CSC memmaps (with optional log1p CP10K normalization if raw counts)
    for lo in range(0, n_obs, chunk_size):
        hi = min(n_obs, lo + chunk_size)
        blk = X[lo:hi]
        if sp.issparse(blk):
            csr = blk.tocsr().astype(np.float32)
            if looks_raw and csr.nnz > 0:
                valid = np.isfinite(csr.data) & (csr.data > 0)
                if not np.all(valid):
                    csr.data = np.where(valid, csr.data, np.float32(0.0))
                    csr.eliminate_zeros()
                if csr.nnz > 0:
                    rs = np.asarray(csr.sum(axis=1)).ravel()
                    rs[rs <= 0] = 1.0
                    csr = csr.multiply((1e4 / rs)[:, None]).tocsr()
                    csr.data = np.log1p(csr.data).astype(np.float32)
            csc = csr.tocsc()
            for g in range(n_genes):
                a, b = int(csc.indptr[g]), int(csc.indptr[g + 1])
                if a == b:
                    continue
                vals = csc.data[a:b]
                rows = csc.indices[a:b].astype(np.uint32) + np.uint32(lo)
                mask = np.isfinite(vals) & (vals != 0)
                if not np.all(mask):
                    vals = vals[mask]
                    rows = rows[mask]
                k = len(vals)
                if k:
                    pos = int(cursors[g])
                    indices_mm[pos : pos + k] = rows
                    data_mm[pos : pos + k] = vals
                    cursors[g] += k
                    gene_sums[g] += float(vals.sum(dtype=np.float64))
                    actual_pos[g] += int(np.count_nonzero(vals > 0))
        else:
            if looks_raw:
                arr = np.array(blk, dtype=np.float32, copy=True)
                np.maximum(arr, np.float32(0.0), out=arr)
                if not np.isfinite(arr).all():
                    arr[~np.isfinite(arr)] = np.float32(0.0)
                rs = arr.sum(axis=1, keepdims=True)
                rs[rs <= 0] = 1.0
                arr *= np.float32(1e4) / rs
                np.log1p(arr, out=arr)
            else:
                arr = np.asarray(blk, dtype=np.float32)
            for g in range(n_genes):
                col = arr[:, g]
                mask = np.isfinite(col) & (col != 0)
                rows = np.flatnonzero(mask).astype(np.uint32) + np.uint32(lo)
                k = len(rows)
                if k:
                    vals = col[mask]
                    pos = int(cursors[g])
                    indices_mm[pos : pos + k] = rows
                    data_mm[pos : pos + k] = vals
                    cursors[g] += k
                    gene_sums[g] += float(vals.sum(dtype=np.float64))
                    actual_pos[g] += int(np.count_nonzero(vals > 0))

    indices_mm.flush()
    data_mm.flush()

    # Compact CSC arrays if normalization underflowed any counted entries to zero
    actual_nnz = (cursors - indptr[:-1]).astype(np.int64)
    if np.any(actual_nnz != nnz_per_gene):
        new_total = int(actual_nnz.sum())
        if new_total == 0:
            del indices_mm, data_mm
            shutil.rmtree(genes_dir, ignore_errors=True)
            return None
        new_indptr = np.zeros(n_genes + 1, dtype="<i8")
        new_indptr[1:] = np.cumsum(actual_nnz)
        idx_tmp = np.lib.format.open_memmap(genes_dir / "indices.tmp.npy", mode="w+", dtype="<u4", shape=(new_total,))
        dat_tmp = np.lib.format.open_memmap(genes_dir / "data.tmp.npy", mode="w+", dtype="<f4", shape=(new_total,))
        for g in range(n_genes):
            k = int(actual_nnz[g])
            if k:
                s0, d0 = int(indptr[g]), int(new_indptr[g])
                idx_tmp[d0 : d0 + k] = indices_mm[s0 : s0 + k]
                dat_tmp[d0 : d0 + k] = data_mm[s0 : s0 + k]
        idx_tmp.flush()
        dat_tmp.flush()
        del idx_tmp, dat_tmp, indices_mm, data_mm
        (genes_dir / "indices.tmp.npy").replace(genes_dir / "indices.npy")
        (genes_dir / "data.tmp.npy").replace(genes_dir / "data.npy")
        np.save(genes_dir / "indptr.npy", new_indptr)
        total_nnz = new_total
    expr_counts = actual_pos
    pct_expr = np.round(100.0 * expr_counts / max(1, n_obs), 2).tolist()
    mean_expr = np.round(gene_sums / max(1, n_obs), 4).tolist()

    meta = {
        "n_obs": n_obs,
        "n_genes": n_genes,
        "total_nnz": total_nnz,
        "source_slot": source_slot,
        "is_scaled": bool(is_scaled),
        "symbol_column": symbol_col,
        "normalization": (
            "log1p(CP10K) computed automatically from raw counts during ingest"
            if looks_raw
            else (
                "Scaled values preserved from source AnnData"
                if is_scaled
                else "Pre-normalized values preserved from source AnnData"
            )
        ),
        "var_names": var_names,
        "display_names": display_names,
        "nnz": actual_nnz.tolist(),
        "expressing_cells": expr_counts.tolist(),
        "pct_expressing": pct_expr,
        "mean_expr": mean_expr,
    }
    (genes_dir / "meta.json").write_text(json.dumps(meta, separators=(",", ":"), ensure_ascii=False))
    return {
        "n_genes": n_genes,
        "total_nnz": total_nnz,
        "normalization": meta["normalization"],
        "source_slot": source_slot,
        "is_scaled": bool(is_scaled),
        "symbol_column": symbol_col,
    }


def _build_tours(atlas_meta: dict[str, Any]) -> list[dict[str, Any]]:
    """Auto-generate guided flights from the largest distinct biological categories."""
    default = atlas_meta["default"]
    field = atlas_meta["fields"][default]
    summary = atlas_meta["summary"][default]
    glyphs = ["orbit", "cluster", "dna", "link", "focus"]
    tours = []
    for item in summary:
        label = field["names"][item["id"]]
        if label.strip().lower() in ("other", "unknown", "unassigned", "unlabeled", "nan", "na"):
            continue
        tours.append(
            {
                "name": label,
                "key": default,
                "term": label,
                "id": item["id"],
                "by": default,
                "count": item["count"],
                "glyph": glyphs[len(tours) % len(glyphs)],
                "desc": f"{item['count']:,} cells · {field['name']}",
            }
        )
        if len(tours) >= 5:
            break
    return tours


def build_bundle(
    source: str | Path | ad.AnnData,
    out_dir: str | Path,
    *,
    name: str | None = None,
    layouts: list[str] | None = None,
    spaces: list[str] | None = None,
    obs: list[str] | None = None,
    gene_index: bool = True,
    gene_source: str = "auto",
    build_faiss: bool = False,
    workers: int = 4,
    overwrite: bool = True,
) -> Path:
    """Compile an AnnData (.h5ad or in-memory object) into a self-contained .orrery bundle."""
    t0 = time.monotonic()
    out_path = Path(out_dir).resolve()
    try:
        st = out_path.stat()
    except FileNotFoundError:
        st = None
    if st is not None and (not overwrite or not stat.S_ISDIR(st.st_mode)):
        raise FileExistsError(f"Output path already exists: {out_path}")

    tmp_path = out_path.parent / f".{out_path.name}.{secrets.token_hex(4)}.building"
    tmp_path.mkdir(parents=True, exist_ok=True)
    obs_dir = tmp_path / "obs"
    layouts_dir = tmp_path / "layouts"
    spaces_dir = tmp_path / "spaces"
    genes_dir = tmp_path / "genes"
    obs_dir.mkdir()
    layouts_dir.mkdir()
    spaces_dir.mkdir()

    opened_backed = False
    source_name = "in-memory AnnData"
    source_sha256: str | None = None
    if isinstance(source, (str, Path)):
        src_path = Path(source).resolve()
        if not src_path.is_file():
            raise FileNotFoundError(f"Input file not found: {src_path}")
        source_name = src_path.name
        h = hashlib.sha256()
        with src_path.open("rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
        source_sha256 = h.hexdigest()
        adata = ad.read_h5ad(src_path, backed="r")
        opened_backed = True
    else:
        adata = source

    try:
        n_obs = int(adata.n_obs)
        if n_obs < 1:
            raise ValueError("AnnData contains zero observations")

        title = name or (Path(source_name).stem.replace("_", " ").replace("-", " ").strip().title() if isinstance(source, (str, Path)) else "Single-Cell Atlas")
        atlas_id = _slug(title, set())
        row_rev = f"{atlas_id}_{secrets.token_hex(8)}"

        # 1. Extract obs columns (categorical + numeric)
        fields, numeric, orig_names = _extract_obs(adata, obs_dir, requested_obs=obs)
        default_field = _pick_default_field(fields, orig_names)

        # 2. Discover 2D layouts and high-D analysis spaces
        found_layouts, found_spaces = _discover_obsm(adata, requested_layouts=layouts, requested_spaces=spaces)

        # 3. Write high-D spaces (unit-normalized float32 memmaps + optional FAISS)
        space_specs: dict[str, dict[str, Any]] = {}
        used_space_ids: set[str] = set()
        for raw_key, pretty_name, dims in found_spaces:
            sid = _slug(raw_key[2:] if raw_key.startswith("X_") else raw_key, used_space_ids)
            info = _write_space(
                adata.obsm[raw_key],
                spaces_dir / f"{sid}.npy",
                n_obs,
                dims,
                build_faiss=build_faiss,
            )
            space_specs[sid] = {
                "id": sid,
                "name": pretty_name,
                "source_key": raw_key,
                **info,
            }

        # 4. Lazily compute PCA-2D fallback and/or auto PCA-32 space without holding X alive into _build_gene_store
        need_fallback_xy = not found_layouts and not found_spaces
        need_auto_pca = not space_specs and n_obs >= 16
        fallback_xy: np.ndarray | None = None
        fallback_note: str | None = None
        if not found_layouts and found_spaces:
            first_space = found_spaces[0][0]
            fallback_xy = _quick_pca(adata.obsm[first_space], n_obs, 2, normalize=False)
            fallback_note = f"Auto-computed PCA 2D from obsm['{first_space}'] (no 2D layout found in obsm)."
            found_layouts = [("__pca2__", "PCA 2D")]

        if need_fallback_xy or need_auto_pca:
            expr_source = _get_X(adata)
            expr_n_vars = int(adata.n_vars)
            expr_from_raw = False
            if expr_source is None or expr_n_vars == 0:
                raw_bundle = _get_raw(adata)
                if raw_bundle is not None:
                    expr_source = raw_bundle[0]
                    expr_n_vars = len(raw_bundle[2])
                    expr_from_raw = True
                del raw_bundle

            if need_fallback_xy:
                if expr_source is not None and expr_n_vars > 0:
                    fallback_xy = _quick_pca(expr_source, n_obs, 2)
                    fallback_note = "Auto-computed PCA 2D from expression matrix (no 2D layout found in obsm)."
                    found_layouts = [("__pca2__", "PCA 2D")]
                else:
                    raise ValueError("AnnData has no 2D layout, embedding space, or expression matrix.")

            if need_auto_pca and expr_source is not None and expr_n_vars >= 4:
                try:
                    pca_n = min(32, expr_n_vars - 1, n_obs - 1)
                    if pca_n >= 4:
                        pca_arr = _quick_pca(expr_source, n_obs, pca_n)
                        info = _write_space(pca_arr, spaces_dir / "pca.npy", n_obs, pca_arr.shape[1], build_faiss=build_faiss)
                        space_specs["pca"] = {
                            "id": "pca",
                            "name": "PCA (auto)",
                            "source_key": "raw.X" if expr_from_raw else "X",
                            **info,
                        }
                except Exception:
                    pass
            del expr_source

        default_space = next(iter(space_specs), None)

        # 5. Build Morton spatial pyramid for every 2D layout
        layout_specs: list[dict[str, Any]] = []
        used_layout_ids: set[str] = set()
        first_meta: dict[str, Any] | None = None
        for idx, (raw_key, pretty_name) in enumerate(found_layouts):
            lid = _slug(raw_key[2:] if raw_key.startswith("X_") else raw_key.strip("_"), used_layout_ids)
            rev = row_rev if idx == 0 else f"{atlas_id}_{secrets.token_hex(8)}"
            xy = fallback_xy if raw_key == "__pca2__" else _as_dense_f32(adata.obsm[raw_key][:])
            # Replace any rare non-finite coordinates with column medians so ingest doesn't crash on dirty h5ads
            if not np.isfinite(xy).all():
                xy = xy.copy()
                for c in range(2):
                    col = xy[:, c]
                    fin = np.isfinite(col)
                    med = float(np.median(col[fin])) if np.any(fin) else 0.0
                    col[~fin] = med

            ldir = layouts_dir / lid
            prov = {
                "source": source_name,
                "sha256": source_sha256,
                "layout_key": raw_key,
                "method": pretty_name,
                "description": fallback_note or f"{n_obs:,} cells from {source_name} ({pretty_name} layout).",
            }
            meta = build_layout_dir(
                ldir,
                xy,
                atlas_id=atlas_id,
                rev=rev,
                row_rev=row_rev,
                layout_id=lid,
                layout_name=pretty_name,
                title=title,
                fields=fields,
                default=default_field,
                row_dir=obs_dir,
                numeric=numeric,
                space=default_space,
                provenance=prov,
                pack_default=(n_obs > LEAF),
            )
            atlas = Atlas(meta, ldir, obs_dir)
            try:
                # Build viewport index & sparse facet index for fast interaction
                if n_obs >= 2048:
                    viewport.build(atlas, list(atlas.fields))
                    meta["facets"] = facets.build_sparse_index(atlas)
                if n_obs > LEAF:
                    meta["packets"] = wirepack.build(atlas, [default_field], workers=max(1, min(workers, 4)))
            finally:
                atlas.close()
            (ldir / "manifest.json").write_text(
                json.dumps(meta, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
            )
            if first_meta is None:
                first_meta = meta
            layout_specs.append(
                {
                    "id": lid,
                    "name": pretty_name,
                    "source_key": raw_key,
                    "rev": rev,
                    "space": default_space,
                    "dir": f"layouts/{lid}",
                }
            )

        # 6. Build streaming CSC gene store if requested
        gene_meta = _build_gene_store(adata, genes_dir, gene_source=gene_source) if gene_index else None

        # 7. Auto-generate Guided Tours from largest groups
        tours = _build_tours(first_meta) if first_meta is not None else []

        bundle_meta = {
            "format": 1,
            "orrery_version": "0.1.2",
            "id": atlas_id,
            "name": title,
            "row_rev": row_rev,
            "rows": n_obs,
            "cells": n_obs,
            "n_vars": int(adata.n_vars),
            "default_field": default_field,
            "default_layout": layout_specs[0]["id"],
            "default_space": default_space,
            "layouts": layout_specs,
            "spaces": space_specs,
            "genes": gene_meta,
            "tours": tours,
            "source": source_name,
            "source_sha256": source_sha256,
            "build_seconds": round(time.monotonic() - t0, 3),
            "created": int(time.time()),
        }
        (tmp_path / "bundle.json").write_text(
            json.dumps(bundle_meta, indent=2, ensure_ascii=False)
        )

        backup_path: Path | None = None
        for _ in range(32):
            backup_path = None
            try:
                st = out_path.stat()
            except FileNotFoundError:
                st = None
            if st is not None:
                if not overwrite or not stat.S_ISDIR(st.st_mode):
                    raise FileExistsError(f"Output path already exists: {out_path}")
                try:
                    entries = os.listdir(out_path)
                except FileNotFoundError:
                    st = None
                    entries = []
                if st is not None and entries and "bundle.json" not in entries:
                    try:
                        st2 = out_path.stat()
                    except FileNotFoundError:
                        continue
                    if (st2.st_dev, st2.st_ino) != (st.st_dev, st.st_ino):
                        continue
                    raise FileExistsError(
                        f"Refusing to overwrite non-Orrery directory (missing bundle.json): {out_path}"
                    )
            if st is not None:
                backup_path = out_path.parent / f".{out_path.name}.{secrets.token_hex(4)}.old"
                try:
                    out_path.rename(backup_path)
                except FileNotFoundError:
                    backup_path = None
                except OSError as exc:
                    if exc.errno == errno.EXDEV:
                        # Non-atomic fallback for overlayfs lower-layer dirs where rename fails with EXDEV.
                        try:
                            shutil.rmtree(out_path)
                        except FileNotFoundError:
                            pass
                        backup_path = None
                    else:
                        raise
            try:
                tmp_path.rename(out_path)
                break
            except OSError as exc:
                if exc.errno in (errno.ENOTEMPTY, errno.EEXIST):
                    if not overwrite:
                        raise FileExistsError(f"Output path already exists: {out_path}") from exc
                    if backup_path is not None:
                        shutil.rmtree(backup_path, ignore_errors=True)
                    continue
                if backup_path is not None and backup_path.exists() and not out_path.exists():
                    try:
                        backup_path.rename(out_path)
                    except OSError:
                        if out_path.exists():
                            shutil.rmtree(backup_path, ignore_errors=True)
                        else:
                            raise
                elif backup_path is not None:
                    shutil.rmtree(backup_path, ignore_errors=True)
                raise
        else:
            raise FileExistsError(f"Could not atomically replace output path after 32 attempts: {out_path}")
        if backup_path is not None:
            shutil.rmtree(backup_path, ignore_errors=True)
        return out_path
    except Exception:
        shutil.rmtree(tmp_path, ignore_errors=True)
        raise
    finally:
        if opened_backed and getattr(adata, "file", None) is not None:
            try:
                adata.file.close()
            except Exception:
                pass


def cache_path_for(h5ad_path: Path, cache_dir: Path | None = None, *, gene_source: str = "auto") -> Path:
    st = h5ad_path.stat()
    suffix = "" if gene_source == "auto" else f"|gene_source={gene_source}"
    sig = f"{h5ad_path.resolve()}|{st.st_size}|{st.st_mtime_ns}|v0.1.2-spaces{suffix}".encode("utf-8")
    digest = hashlib.sha256(sig).hexdigest()[:16]
    base = Path(cache_dir) if cache_dir is not None else (Path.home() / ".cache" / "orrery")
    base.mkdir(parents=True, exist_ok=True)
    return base / f"{h5ad_path.stem}-{digest}.orrery"


def inspect_source(path: str | Path) -> dict[str, Any]:
    """Return a clean summary dictionary for either a .h5ad file or a .orrery bundle."""
    p = Path(path).resolve()
    if p.is_dir() and (p / "bundle.json").is_file():
        meta = json.loads((p / "bundle.json").read_text())
        first_layout = meta["layouts"][0]
        lmeta = json.loads((p / first_layout["dir"] / "manifest.json").read_text())
        return {
            "kind": "bundle",
            "path": str(p),
            "name": meta["name"],
            "n_cells": meta["cells"],
            "n_genes": (meta.get("genes") or {}).get("n_genes", 0),
            "layouts": [{"id": x["id"], "name": x["name"], "source_key": x["source_key"]} for x in meta["layouts"]],
            "spaces": [
                {"id": sid, "name": s["name"], "dimensions": s["dimensions"], "faiss": s.get("faiss", False)}
                for sid, s in meta.get("spaces", {}).items()
            ],
            "categorical_obs": [
                {"key": k, "name": f["name"], "n_categories": len(f["names"])}
                for k, f in lmeta["fields"].items()
            ],
            "numeric_obs": [
                {"key": k, "name": v["name"], "min": v["min"], "max": v["max"]}
                for k, v in lmeta.get("numeric", {}).items()
            ],
            "default_color_by": meta["default_field"],
            "genes_normalization": (meta.get("genes") or {}).get("normalization"),
            "genes_source_slot": (meta.get("genes") or {}).get("source_slot"),
        }

    if not p.is_file():
        raise FileNotFoundError(f"Path not found: {p}")
    adata = ad.read_h5ad(p, backed="r")
    try:
        found_layouts, found_spaces = _discover_obsm(adata)
        cat_obs = []
        num_obs = []
        for col_idx, col in enumerate(adata.obs.columns):
            s = adata.obs.iloc[:, col_idx]
            dt = s.dtype
            if _is_cat_obs_dtype(dt):
                cat_obs.append({"key": col, "n_unique": int(s.nunique(dropna=True))})
            elif pd.api.types.is_numeric_dtype(dt):
                num_obs.append({"key": col, "dtype": str(dt)})
        return {
            "kind": "h5ad",
            "path": str(p),
            "name": p.stem,
            "n_cells": int(adata.n_obs),
            "n_genes": int(adata.n_vars),
            "layouts": [{"key": k, "name": nm} for k, nm in found_layouts],
            "spaces": [{"key": k, "name": nm, "dimensions": d} for k, nm, d in found_spaces],
            "categorical_obs": cat_obs,
            "numeric_obs": num_obs,
            "has_expression": _get_X(adata) is not None or (_get_raw(adata) is not None),
        }
    finally:
        if getattr(adata, "file", None) is not None:
            adata.file.close()
