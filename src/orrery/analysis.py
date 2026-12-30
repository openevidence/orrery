"""Generic single-cell analytics operating on any .orrery Bundle."""
from __future__ import annotations

import csv
import io
import math
import secrets
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy import stats as sp_stats

from .bundle import Bundle, SpaceStore
from .pyramid import (
    Atlas,
    build_layout_dir,
    color_for_label,
    continuous_layer,
    make_field,
    palette_array,
    selection_colors,
)

GROUP_COL_CANDIDATES = ("species", "donor_id", "donor", "sample", "batch", "study", "dataset", "tissue", "organ")
LABEL_COL_CANDIDATES = ("cell_type", "celltype", "author_cell_type", "subclass", "cluster", "leiden", "louvain")


def original_rows(atlas: Atlas, rows: np.ndarray) -> np.ndarray:
    if not atlas.meta.get("source"):
        return rows
    parent_path = atlas.root / "parent.npy"
    if not parent_path.is_file():
        return rows
    parent = np.load(parent_path, mmap_mode="r", allow_pickle=False)
    return np.asarray(parent[rows], dtype="<u4")


def pick_group_column(atlas: Atlas) -> str | None:
    for cand in GROUP_COL_CANDIDATES:
        for k, f in atlas.fields.items():
            if k == cand or f.get("source_column", "").lower() == cand:
                if len(f["names"]) >= 2:
                    return k
    return None


def pick_label_column(atlas: Atlas, preferred: str | None = None) -> str:
    if preferred and preferred in atlas.fields:
        return preferred
    for cand in LABEL_COL_CANDIDATES:
        for k, f in atlas.fields.items():
            if k == cand or f.get("source_column", "").lower() == cand:
                if len(f["names"]) >= 2:
                    return k
    return atlas.default


def get_space(bundle: Bundle, space_id: str | None) -> SpaceStore:
    if not bundle.spaces:
        raise ValueError("No high-dimensional embedding space found in this atlas.")
    wanted = space_id or bundle.default_space or next(iter(bundle.spaces))
    sid = bundle.space_id(wanted)
    if sid is None:
        raise ValueError(f"Analysis space {wanted!r} is not available on this atlas.")
    return bundle.spaces[sid]


def anchor_for_rows(atlas: Atlas, rows: np.ndarray) -> dict[str, Any]:
    if len(rows) == 1:
        ident = int(rows[0])
    else:
        total = np.zeros(2, dtype=np.float64)
        for i in range(0, len(rows), 65536):
            total += atlas.xy[rows[i : i + 65536]].sum(axis=0, dtype=np.float64)
        mean = total / len(rows)
        best_d = float("inf")
        ident = int(rows[0])
        for i in range(0, len(rows), 65536):
            ix = rows[i : i + 65536]
            delta = atlas.xy[ix] - mean
            d = np.einsum("ij,ij->i", delta, delta)
            j = int(np.argmin(d))
            if float(d[j]) < best_d:
                best_d = float(d[j])
                ident = int(ix[j])
    x, y = map(float, atlas.xy[ident])
    return {"x": x, "y": y, "row": ident, "n": int(len(rows))}


def _format_hit(
    root: Atlas,
    row_idx: int,
    sim: float,
    rank: int,
    label_col: str,
    group_col: str | None,
    query_groups: set[int],
) -> dict[str, Any]:
    label_val = root.fields[label_col]["names"][int(root.columns[label_col][row_idx])]
    group_val = (
        root.fields[group_col]["names"][int(root.columns[group_col][row_idx])]
        if group_col is not None
        else (root.meta.get("name") or root.id)
    )
    same_group = (
        int(root.columns[group_col][row_idx]) in query_groups if (group_col is not None and query_groups) else True
    )
    hit: dict[str, Any] = {
        "row": int(row_idx),
        "rank": rank,
        "x": float(root.xy[row_idx, 0]),
        "y": float(root.xy[row_idx, 1]),
        "similarity": float(sim),
        "label": label_val,
        "cell_type": label_val,
        "group": group_val,
        "species": group_val,
        "same_group": bool(same_group),
        "same_species": bool(same_group),
    }
    for k in list(root.fields)[:4]:
        hit.setdefault(k, root.fields[k]["names"][int(root.columns[k][row_idx])])
    return hit


def blast(
    bundle: Bundle,
    atlas: Atlas,
    root: Atlas,
    rows: np.ndarray,
    *,
    space: str | None = None,
    k: int = 20,
    across: bool = False,
    label_col: str | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if not (1 <= k <= 200):
        raise ValueError("Choose between 1 and 200 displayed hits.")
    sp_store = get_space(bundle, space)
    src = original_rows(atlas, rows)
    vecs = sp_store.vectors(src)
    q = vecs.mean(axis=0, dtype=np.float64).astype(np.float32)
    q_norm = float(np.linalg.norm(q))
    if q_norm > 0:
        q /= q_norm

    lcol = pick_label_column(root, label_col)
    gcol = pick_group_column(root)
    query_groups = set(int(c) for c in np.unique(root.columns[gcol][src])) if gcol is not None else set()

    allowed_mask: np.ndarray | None = None
    if across and gcol is not None and query_groups:
        allowed_mask = ~np.isin(root.columns[gcol], list(query_groups))
        if not np.any(allowed_mask):
            allowed_mask = None

    ids, sims, method = sp_store.search_cosine(q, k, allowed_mask=allowed_mask, exclude_rows=src)
    hits = [
        _format_hit(root, int(r), float(s), rank + 1, lcol, gcol, query_groups)
        for rank, (r, s) in enumerate(zip(ids.tolist(), sims.tolist()))
    ]

    group_counts: dict[str, int] = {}
    label_counts: dict[str, int] = {}
    for h in hits:
        group_counts[h["group"]] = group_counts.get(h["group"], 0) + 1
        label_counts[h["label"]] = label_counts.get(h["label"], 0) + 1

    mean_sim = float(np.mean(sims)) if len(sims) else 0.0
    ans = {
        "space": sp_store.id,
        "space_name": sp_store.name,
        "dimensions": sp_store.dimensions,
        "label_field": lcol,
        "group_field": gcol,
        "group_field_name": root.fields[gcol]["name"] if gcol else None,
        "across": bool(across and gcol is not None),
        "target": {"atlas": root.id, "rev": root.rev},
        "anchor": anchor_for_rows(root, src),
        "hits": hits,
        "summary": {
            "mean_similarity": mean_sim,
            "n_groups_in_hits": len(group_counts),
            "n_labels_in_hits": len(label_counts),
            "group_counts": group_counts,
            "label_counts": label_counts,
        },
        "provenance": {"method": method},
        "ms": round((time.perf_counter() - t0) * 1e3, 3),
    }
    return ans


def annotate(
    bundle: Bundle,
    atlas: Atlas,
    root: Atlas,
    rows: np.ndarray,
    *,
    space: str | None = None,
    label_col: str | None = None,
    k: int = 30,
) -> dict[str, Any]:
    sp_store = get_space(bundle, space)
    src = original_rows(atlas, rows)
    lcol = pick_label_column(root, label_col)
    gcol = pick_group_column(root)
    names = root.fields[lcol]["names"]

    vecs = sp_store.vectors(src)
    q = vecs.mean(axis=0, dtype=np.float64).astype(np.float32)
    q_norm = float(np.linalg.norm(q))
    if q_norm > 0:
        q /= q_norm

    ids, sims, method = sp_store.search_cosine(q, min(k, max(1, root.n - len(src))), exclude_rows=src)
    if len(ids) == 0:
        raise ValueError("No reference cells outside the current selection.")

    weights = np.maximum(sims, 1e-4).astype(np.float64)
    codes = root.columns[lcol][ids]
    scores = np.bincount(codes, weights=weights, minlength=len(names))
    total = float(scores.sum()) or 1.0
    order = np.argsort(-scores, kind="stable")
    candidates = [
        {"label": names[int(i)], "code": int(i), "score": float(scores[i] / total)}
        for i in order
        if scores[i] > 0
    ]
    top = candidates[0] if candidates else {"label": "Unassigned", "code": -1, "score": 0.0}

    query_groups = set(int(c) for c in np.unique(root.columns[gcol][src])) if gcol is not None else set()
    hits = [
        _format_hit(root, int(r), float(s), rank + 1, lcol, gcol, query_groups)
        for rank, (r, s) in enumerate(zip(ids[:12].tolist(), sims[:12].tolist()))
    ]

    # Original labels on the queried cells
    q_codes = root.columns[lcol][src]
    q_counts = np.bincount(q_codes, minlength=len(names))
    q_order = np.argsort(-q_counts, kind="stable")
    source_types = [
        {"label": names[int(i)], "count": int(q_counts[i])}
        for i in q_order[:6]
        if q_counts[i] > 0
    ]

    return {
        "space": sp_store.id,
        "space_name": sp_store.name,
        "label_field": lcol,
        "label_field_name": root.fields[lcol]["name"],
        "target": {"atlas": root.id, "rev": root.rev},
        "anchor": anchor_for_rows(root, src),
        "prediction": {
            "primary_label": top["label"],
            "vote_share": top["score"],
            "n_neighbors": int(len(ids)),
            "mean_similarity": float(np.mean(sims)),
        },
        "candidates": candidates[:6],
        "source_labels": {
            "distinct": int(np.count_nonzero(q_counts)),
            "types": source_types,
        },
        "hits": hits,
        "provenance": {"method": method},
    }


def transfer_labels(
    bundle: Bundle,
    atlas: Atlas,
    root: Atlas,
    rows: np.ndarray,
    *,
    space: str | None = None,
    label_col: str | None = None,
    k: int = 15,
    progress: Callable[[str], None] = lambda _m: None,
) -> tuple[tuple[np.ndarray, np.ndarray], dict[str, Any], dict[str, np.ndarray]]:
    """Batch kNN label transfer for every cell in a selection."""
    sp_store = get_space(bundle, space)
    src = original_rows(atlas, rows)
    lcol = pick_label_column(root, label_col)
    names = root.fields[lcol]["names"]
    n_sel = len(src)
    n_cat = len(names)
    k_eff = min(k, max(1, root.n - 1))

    progress(f"Searching {k_eff} neighbors for {n_sel:,} selected cells")
    q_vecs = sp_store.vectors(src)
    idx_obj = sp_store.faiss_index()

    pred_labels = np.full(n_sel, -1, dtype=np.int32)
    vote_share = np.zeros(n_sel, dtype=np.float32)
    mean_sim = np.zeros(n_sel, dtype=np.float32)

    all_codes = root.columns[lcol]
    batch = 1024
    for lo in range(0, n_sel, batch):
        hi = min(n_sel, lo + batch)
        qb = q_vecs[lo:hi]
        if idx_obj is not None:
            sims_b, ids_b = idx_obj.search(qb, k_eff + 1)
        else:
            # Chunked BLAS top-(k+1) against reference matrix
            b_size = hi - lo
            best_s = np.full((b_size, k_eff + 1), -2.0, dtype=np.float32)
            best_i = np.full((b_size, k_eff + 1), -1, dtype=np.int64)
            ref_chunk = 65536
            for rlo in range(0, root.n, ref_chunk):
                rhi = min(root.n, rlo + ref_chunk)
                dot = qb @ sp_store.matrix[rlo:rhi].T
                kk = min(k_eff + 1, rhi - rlo)
                part = np.argpartition(-dot, kk - 1, axis=1)[:, :kk]
                rows_idx = np.arange(b_size)[:, None]
                cs = dot[rows_idx, part]
                ci = part.astype(np.int64) + rlo
                comb_s = np.concatenate((best_s, cs), axis=1)
                comb_i = np.concatenate((best_i, ci), axis=1)
                top = np.argpartition(-comb_s, k_eff, axis=1)[:, : k_eff + 1]
                best_s = comb_s[rows_idx, top]
                best_i = comb_i[rows_idx, top]
            order = np.argsort(-best_s, axis=1)
            rows_idx = np.arange(b_size)[:, None]
            sims_b = best_s[rows_idx, order]
            ids_b = best_i[rows_idx, order]

        for j in range(hi - lo):
            self_row = int(src[lo + j])
            nbr_ids = ids_b[j]
            nbr_s = sims_b[j]
            keep = (nbr_ids >= 0) & (nbr_ids != self_row)
            nbr_ids = nbr_ids[keep][:k_eff]
            nbr_s = np.clip(nbr_s[keep][:k_eff], 0.0, 1.0)
            if len(nbr_ids) == 0:
                continue
            w = np.maximum(nbr_s, 1e-4)
            c = all_codes[nbr_ids]
            votes = np.bincount(c, weights=w, minlength=n_cat)
            best_c = int(np.argmax(votes))
            pred_labels[lo + j] = best_c
            vote_share[lo + j] = float(votes[best_c] / max(1e-9, float(votes.sum())))
            mean_sim[lo + j] = float(np.mean(nbr_s))

    lookup = ["Outside selection", *names, "Unassigned"]
    colors = ["#27334d", *[color_for_label(nm, i) for i, nm in enumerate(names)], "#8f9dbd"]
    layer_codes = np.zeros(atlas.n, dtype="<u2")
    layer_codes[rows] = np.where(pred_labels < 0, len(names) + 1, pred_labels + 1)
    layer = (palette_array(colors), layer_codes)

    counts = np.bincount(np.where(pred_labels < 0, n_cat, pred_labels), minlength=n_cat + 1)
    groups = []
    for code in np.argsort(-counts, kind="stable"):
        cnt = int(counts[code])
        if cnt == 0:
            continue
        is_un = code == n_cat
        groups.append(
            {
                "code": -1 if is_un else int(code),
                "label": "Unassigned" if is_un else names[int(code)],
                "n": cnt,
                "color": colors[-1] if is_un else colors[int(code) + 1],
            }
        )

    orig_sel = all_codes[src]
    comparable = int(np.count_nonzero(pred_labels >= 0))
    identical = int(np.count_nonzero(pred_labels == orig_sel))

    info = {
        "name": f"Transferred {root.fields[lcol]['name']}",
        "kind": "categorical",
        "rows": atlas.n,
        "cells": n_sel,
        "assigned": comparable,
        "space": sp_store.id,
        "label_field": lcol,
        "names": lookup,
        "groups": groups,
        "agreement": {"identical": identical, "comparable": comparable},
    }
    votes_dict = {
        "label": pred_labels,
        "vote": vote_share,
        "similarity": mean_sim,
    }
    return layer, info, votes_dict


def _csv_safe(v: Any) -> str:
    s = str(v)
    return "'" + s if s.startswith(("=", "+", "-", "@", "\r", "\t")) else s


def labels_csv_stream(atlas: Atlas, rows: np.ndarray, src: np.ndarray, names: list[str], votes: dict[str, np.ndarray]):
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["source_row", "view_row", "x", "y", "transferred_label", "vote_share", "mean_cosine"])
    safe_names = [_csv_safe(nm) for nm in names]
    labels = votes["label"]
    shares = votes["vote"]
    sims = votes["similarity"]
    for i, r in enumerate(rows):
        x, y = atlas.xy[r]
        lbl = safe_names[int(labels[i])] if labels[i] >= 0 else "Unassigned"
        writer.writerow([int(src[i]), int(r), float(x), float(y), lbl, round(float(shares[i]), 5), round(float(sims[i]), 5)])
        if i % 4096 == 4095:
            yield out.getvalue()
            out.seek(0)
            out.truncate(0)
    yield out.getvalue()


def _knn_graph(X: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, str]:
    n, d = X.shape
    try:
        import faiss  # type: ignore[import-not-found]

        faiss.omp_set_num_threads(4)
        if n <= 4096:
            index = faiss.IndexFlatIP(d)
            method = "Exact cosine (FAISS)"
        else:
            buckets = max(4, math.ceil(math.sqrt(n)))
            quantizer = faiss.IndexFlatIP(d)
            index = faiss.IndexIVFFlat(quantizer, d, buckets, faiss.METRIC_INNER_PRODUCT)
            index.cp.max_points_per_centroid = n
            index.cp.spherical = True
            index.cp.seed = 42
            index.nprobe = min(buckets, math.ceil(math.sqrt(buckets)))
            index.train(X)
            method = f"IVF cosine ({index.nprobe} of {buckets} lists)"
        index.add(X)
        values, ids = index.search(X, k)
        if np.any(ids < 0):
            bad = np.flatnonzero((ids < 0).any(1))
            alt = faiss.IndexFlatIP(d)
            alt.add(X)
            values[bad], ids[bad] = alt.search(X[bad], k)
    except ImportError:
        # Pure NumPy/SciPy chunked exact cosine kNN
        ids = np.empty((n, k), dtype=np.int32)
        values = np.empty((n, k), dtype=np.float32)
        chunk = 1024
        for lo in range(0, n, chunk):
            hi = min(n, lo + chunk)
            sims = X[lo:hi] @ X.T
            part = np.argpartition(-sims, k - 1, axis=1)[:, :k]
            r = np.arange(hi - lo)[:, None]
            vals = sims[r, part]
            ord_k = np.argsort(-vals, axis=1)
            ids[lo:hi] = part[r, ord_k]
            values[lo:hi] = vals[r, ord_k]
        method = "Exact cosine (BLAS)"

    self_ids = np.arange(n, dtype=ids.dtype)
    bad_self = ids[:, 0] != self_ids
    for i in np.flatnonzero(bad_self):
        loc = np.flatnonzero(ids[i] == i)
        j = int(loc[0]) if len(loc) else k - 1
        ids[i, j], values[i, j] = ids[i, 0], values[i, 0]
        ids[i, 0] = i
    distances = np.clip(1.0 - values, 0.0, 2.0).astype(np.float32)
    distances[:, 0] = 0.0
    return np.ascontiguousarray(ids, dtype=np.int32), distances, method


def subcluster(
    bundle: Bundle,
    atlas: Atlas,
    rows: np.ndarray,
    portal_root: Path,
    *,
    space: str | None = None,
    method: str = "leiden",
    k: int = 6,
    resolution: float = 1.0,
    neighbors: int = 15,
    min_dist: float = 0.1,
    progress: Callable[[str], None] = lambda _m: None,
) -> dict[str, Any]:
    """Fit a fresh PCA-initialized UMAP + Leiden/k-means clustering on all selected cells."""
    t0 = time.perf_counter()
    n = len(rows)
    if n < 4:
        raise ValueError("Select at least 4 cells to fit a fresh UMAP.")
    neighbors = min(max(2, int(neighbors)), n - 1)
    if not (0.0 <= min_dist <= 1.0) or not math.isfinite(resolution) or resolution <= 0:
        raise ValueError("Check UMAP minimum distance and clustering resolution.")
    if method not in ("leiden", "kmeans"):
        raise ValueError("Clustering method must be 'leiden' or 'kmeans'.")
    if method == "kmeans" and not (2 <= k < n):
        raise ValueError("Number of clusters must be between 2 and one less than selection size.")

    try:
        from umap.umap_ import (  # type: ignore[import-not-found]
            find_ab_params,
            fuzzy_simplicial_set,
            simplicial_set_embedding,
        )
    except ImportError as exc:
        raise ValueError(
            "Fresh UMAP subclustering requires the analysis extras. Install with: pip install 'orrery-sc[analysis]'"
        ) from exc

    sp_store = get_space(bundle, space)
    src = original_rows(atlas, rows)
    progress(f"Reading {n:,} vectors from {sp_store.name} ({sp_store.dimensions}D)")
    X = sp_store.vectors(src)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    if not np.isfinite(X).all() or np.any(norms <= 0):
        norms[norms <= 0] = 1.0
        X = np.nan_to_num(X, nan=0.0) / norms

    progress("Finding cosine neighbors")
    idx, dist, nn_note = _knn_graph(X, neighbors)
    if float(dist.max()) == 0.0:
        raise ValueError("Selected vectors are identical; select cells with variation to map.")

    rng = np.random.RandomState(42)
    progress("Building UMAP neighborhood graph")
    graph, *_ = fuzzy_simplicial_set(
        X, neighbors, rng, "cosine", knn_indices=idx, knn_dists=dist, angular=True
    )

    progress("Discovering Leiden communities" if method == "leiden" else "Fitting k-means clusters")
    if method == "leiden":
        try:
            import igraph as ig  # type: ignore[import-not-found]
            import leidenalg as la  # type: ignore[import-not-found]
            from scipy.sparse import triu

            half = triu(graph, 1, format="coo")
            g = ig.Graph(n=n, edges=np.stack([half.row, half.col], axis=1).tolist(), directed=False)
            fit = la.find_partition(
                g,
                la.RBConfigurationVertexPartition,
                weights=half.data.tolist(),
                resolution_parameter=resolution,
                seed=42,
                n_iterations=-1,
            )
            labels = np.array(fit.membership, dtype=np.int32)
        except ImportError as exc:
            raise ValueError(
                "Leiden clustering requires igraph and leidenalg. Install with: pip install 'orrery-sc[analysis]' (or switch to k-means)."
            ) from exc
    else:
        try:
            from sklearn.cluster import KMeans  # type: ignore[import-not-found]

            labels = KMeans(n_clusters=k, n_init="auto", random_state=42).fit_predict(X)
        except ImportError as exc:
            raise ValueError(
                "k-means clustering requires scikit-learn. Install with: pip install 'orrery-sc[analysis]'"
            ) from exc

    progress("Optimizing fresh UMAP (exact PCA-2D initialization)")
    centered = X - X.mean(axis=0, dtype=np.float64).astype(np.float32)
    cov = centered.T @ centered
    _, eigvecs = np.linalg.eigh(cov.astype(np.float64))
    init = np.ascontiguousarray(centered @ eigvecs[:, -2:].astype(np.float32), dtype=np.float32)
    scale = float(np.max(np.abs(init)))
    if scale == 0.0:
        raise ValueError("Selected cells have no variance to project.")
    init *= 10.0 / scale
    a_p, b_p = find_ab_params(1.0, min_dist)
    raw, _ = simplicial_set_embedding(
        X,
        graph,
        2,
        1.0,
        a_p,
        b_p,
        1.0,
        5,
        None,
        init,
        rng,
        metric="cosine",
        metric_kwds={},
        densmap=False,
        densmap_kwds={},
        output_dens=False,
        parallel=False,
        verbose=False,
    )
    if not np.isfinite(raw).all():
        raise ValueError("UMAP failed to produce finite coordinates.")

    _, codes = np.unique(labels, return_inverse=True)
    n_clusters = int(codes.max()) + 1

    progress("Indexing selection UMAP portal")
    portal_id = f"region_{secrets.token_hex(8)}"
    portal_dir = portal_root / portal_id
    portal_dir.mkdir(parents=True, exist_ok=True)
    np.save(portal_dir / "parent.npy", np.ascontiguousarray(src, dtype="<u4"))

    portal_fields: dict[str, dict[str, Any]] = {}
    for col_k, f in atlas.fields.items():
        if col_k == "cluster":
            continue
        np.save(portal_dir / f"col_{col_k}.npy", np.ascontiguousarray(atlas.columns[col_k][rows], dtype="<u2"))
        portal_fields[col_k] = {**f}

    np.save(portal_dir / "col_cluster.npy", np.ascontiguousarray(codes, dtype="<u2"))
    cluster_names = [f"Cluster {i + 1}" for i in range(n_clusters)]
    portal_fields["cluster"] = make_field(
        "cluster", cluster_names, colors=selection_colors(n_clusters), display_name="Cluster"
    )

    portal_numeric: dict[str, dict[str, Any]] = {}
    for num_k, desc in atlas.meta.get("numeric", {}).items():
        vals = np.ascontiguousarray(atlas.layers[num_k][1][rows], dtype="<f4")
        np.save(portal_dir / f"val_{num_k}.npy", vals)
        portal_numeric[num_k] = dict(desc)

    meta = build_layout_dir(
        portal_dir,
        np.asarray(raw, dtype=np.float32),
        atlas_id=portal_id,
        rev=portal_id,
        row_rev=portal_id,
        layout_id="umap",
        layout_name="Selection UMAP",
        title="Selection UMAP",
        fields=portal_fields,
        default="cluster",
        row_dir=portal_dir,
        numeric=portal_numeric,
        space=sp_store.id,
        source=bundle.id,
        provenance={
            "method": "UMAP",
            "source": atlas.meta["name"],
            "nn_method": nn_note,
            "neighbors": neighbors,
            "min_dist": min_dist,
            "clustering": method,
            "clusters": n_clusters,
            "resolution": resolution if method == "leiden" else None,
            "description": f"Fresh UMAP of {n:,} selected cells using {sp_store.name} ({sp_store.dimensions}D).",
        },
        pack_default=False,
    )
    return {
        "manifest": meta,
        "portal_dir": portal_dir,
        "atlas": portal_id,
        "rev": portal_id,
        "parent": bundle.id,
        "clusters": n_clusters,
        "rows": n,
        "space": sp_store.id,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }


def expression_overlay(
    bundle: Bundle,
    atlas: Atlas,
    genes: list[str],
    weights: list[float] | None = None,
) -> tuple[tuple[np.ndarray, np.ndarray, float, float], dict[str, Any]]:
    if bundle.genes is None:
        raise ValueError("No gene expression matrix indexed in this bundle.")
    if not genes:
        raise ValueError("Choose at least one gene to map.")
    gstore = bundle.genes
    indices: list[int] = []
    matched_names: list[str] = []
    for g in genes:
        idx = gstore.resolve(g)
        if idx is not None:
            indices.append(idx)
            matched_names.append(gstore.display_names[idx])
    if not indices:
        raise ValueError(f"None of the requested genes were found: {', '.join(genes[:5])}")

    if weights is not None and len(weights) == len(genes):
        w = np.array([weights[i] for i, g in enumerate(genes) if gstore.resolve(g) is not None], dtype=np.float64)
    else:
        w = np.ones(len(indices), dtype=np.float64)
    w_sum = float(np.sum(np.abs(w))) or 1.0

    accum = np.zeros(gstore.n_obs, dtype=np.float64)
    for g_idx, weight in zip(indices, w):
        r, v = gstore.column(g_idx)
        if len(r):
            accum[r] += v.astype(np.float64) * weight
    accum /= w_sum

    if atlas.meta.get("source"):
        parent = original_rows(atlas, np.arange(atlas.n, dtype="<u4"))
        values = accum[parent].astype(np.float32)
    else:
        values = accum.astype(np.float32)

    max_v = float(np.max(values)) if len(values) else 0.0
    min_v = float(np.min(values)) if len(values) else 0.0
    if gstore.is_scaled:
        if len(values) > 100:
            lo = float(np.percentile(values, 1))
            hi = float(np.percentile(values, 99))
            if hi <= lo:
                lo, hi = min_v, max_v
        else:
            lo, hi = min_v, max_v
    else:
        lo = min(0.0, min_v)
        hi = float(np.percentile(values[values > 0], 99)) if np.any(values > 0) else max(1.0, max_v)
        if hi <= lo:
            hi = max(lo + 1.0, max_v)
    layer, scale = continuous_layer(values, (lo, hi))
    title = matched_names[0] if len(matched_names) == 1 else f"Gene program ({len(matched_names)} genes)"
    info = {
        **scale,
        "name": title,
        "measured": int(atlas.n),
        "expressing": None if gstore.is_scaled else int(np.count_nonzero(values > 0)),
        "is_scaled": gstore.is_scaled,
        "source_slot": gstore.source_slot,
        "rows": int(atlas.n),
        "genes": matched_names,
        "normalization": gstore.normalization,
    }
    return layer, info


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    if m == 0:
        return pvals
    order = np.argsort(pvals)
    ranked = pvals[order]
    adj = ranked * m / np.arange(1, m + 1, dtype=np.float64)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(m, dtype=np.float64)
    out[order] = adj
    return out


def markers(
    bundle: Bundle,
    atlas: Atlas,
    rows: np.ndarray,
    other_rows: np.ndarray | None = None,
    *,
    top_n: int = 25,
    progress: Callable[[str], None] = lambda _m: None,
) -> dict[str, Any]:
    """Fast vectorized Welch t-test + log2 fold-change + BH FDR across all indexed genes."""
    if bundle.genes is None:
        raise ValueError("No gene expression matrix indexed in this bundle.")
    gstore = bundle.genes
    src_a = original_rows(atlas, rows)
    # Check before indexing so empty float arrays raise ValueError; post-dedup check below handles duplicates.
    if len(src_a) < 2:
        raise ValueError("Select at least 2 cells for marker gene discovery.")
    in_a = np.zeros(gstore.n_obs, dtype=bool)
    in_a[src_a] = True
    n_a = int(np.count_nonzero(in_a))
    if n_a < 2:
        raise ValueError("Select at least 2 cells for marker gene discovery.")

    if other_rows is not None:
        src_b = original_rows(atlas, other_rows)
        if len(src_b) < 2:
            raise ValueError("Need at least 2 comparison cells outside the selection.")
        in_b = np.zeros(gstore.n_obs, dtype=bool)
        in_b[src_b] = True
        # Exclude overlap for clean A vs B contrast
        in_b &= ~in_a
        n_b = int(np.count_nonzero(in_b))
        mode = "A vs B"
    else:
        in_b = ~in_a
        n_b = int(gstore.n_obs - n_a)
        mode = "Selection vs rest"

    if n_b < 2:
        raise ValueError("Need at least 2 comparison cells outside the selection.")

    progress(f"Scanning {gstore.n_genes:,} genes ({mode})")
    n_g = gstore.n_genes
    mean_a_all = np.zeros(n_g, dtype=np.float64)
    var_a_all = np.zeros(n_g, dtype=np.float64)
    cnt_a = np.zeros(n_g, dtype=np.int64)
    pos_a = np.zeros(n_g, dtype=np.int64)
    mean_b_all = np.zeros(n_g, dtype=np.float64)
    var_b_all = np.zeros(n_g, dtype=np.float64)
    cnt_b = np.zeros(n_g, dtype=np.int64)
    pos_b = np.zeros(n_g, dtype=np.int64)

    indptr = gstore.indptr
    indices = gstore.indices
    data = gstore.data

    def _group_moments(vals: np.ndarray, n_total: int) -> tuple[float, float]:
        cnt = len(vals)
        if cnt == n_total and np.all(vals == vals[0]):
            return float(vals[0]), 0.0
        mu = float(vals.sum()) / n_total
        if not math.isfinite(mu):
            return mu, float("nan")
        vals -= mu
        ss = float(np.dot(vals, vals)) + (n_total - cnt) * (mu * mu)
        return mu, ss / (n_total - 1)

    for g in range(n_g):
        a0, a1 = int(indptr[g]), int(indptr[g + 1])
        if a0 == a1:
            continue
        r = indices[a0:a1]
        v = data[a0:a1].astype(np.float64)
        ma = in_a[r]
        ca = int(np.count_nonzero(ma))
        total_pos = 0 if (gstore.is_scaled or other_rows is not None) else int(np.count_nonzero(v > 0))
        if ca > 0:
            va = v[ma]
            cnt_a[g] = ca
            if not gstore.is_scaled:
                pos_a[g] = int(np.count_nonzero(va > 0))
            mean_a_all[g], var_a_all[g] = _group_moments(va, n_a)
        if other_rows is not None:
            mb = in_b[r]
            cb = int(np.count_nonzero(mb))
            if cb > 0:
                vb = v[mb]
                cnt_b[g] = cb
                if not gstore.is_scaled:
                    pos_b[g] = int(np.count_nonzero(vb > 0))
                mean_b_all[g], var_b_all[g] = _group_moments(vb, n_b)
        else:
            cb = (a1 - a0) - ca
            if cb > 0:
                cnt_b[g] = cb
                if not gstore.is_scaled:
                    pos_b[g] = total_pos - pos_a[g]
                if ca == 0:
                    mean_b_all[g], var_b_all[g] = _group_moments(v, n_b)
                elif cb == n_b:
                    mean_b_all[g], var_b_all[g] = _group_moments(v[~ma], n_b)
                else:
                    # Zero out group-A slots in place to avoid copying the large ~ma slice
                    # while keeping exact centered variance and zero NaN bleed from group A.
                    v[ma] = 0.0
                    mu_b = float(v.sum()) / n_b
                    if not math.isfinite(mu_b):
                        mean_b_all[g], var_b_all[g] = mu_b, float("nan")
                    else:
                        v -= mu_b
                        v[ma] = 0.0
                        ss_b = float(np.dot(v, v)) + (n_b - cb) * (mu_b * mu_b)
                        mean_b_all[g], var_b_all[g] = mu_b, ss_b / (n_b - 1)

    tested = (cnt_a + cnt_b) >= 3
    idx_t = np.flatnonzero(tested)
    if len(idx_t) == 0:
        raise ValueError("No expressed genes found in the selected cells.")

    mean_a = mean_a_all[idx_t]
    mean_b = mean_b_all[idx_t]
    var_a = var_a_all[idx_t]
    var_b = var_b_all[idx_t]

    sa = var_a / n_a
    sb = var_b / n_b
    se2 = sa + sb
    diff = mean_a - mean_b
    t_stat = np.zeros(len(idx_t), dtype=np.float64)
    pvals = np.ones(len(idx_t), dtype=np.float64)

    finite_both = np.isfinite(diff) & np.isfinite(se2)
    valid = finite_both & (se2 > 0.0)
    if np.any(valid):
        t_stat[valid] = diff[valid] / np.sqrt(se2[valid])
        # Scale-invariant Welch-Satterthwaite degrees of freedom
        wa = sa[valid] / se2[valid]
        wb = sb[valid] / se2[valid]
        df = 1.0 / (wa * wa / (n_a - 1) + wb * wb / (n_b - 1))
        pvals[valid] = 2.0 * sp_stats.t.sf(np.abs(t_stat[valid]), df)

    zero_var_diff = finite_both & (se2 == 0.0) & (diff != 0.0)
    if np.any(zero_var_diff):
        t_stat[zero_var_diff] = np.copysign(np.inf, diff[zero_var_diff])
        # Conservative two-sided label-permutation p-value for constant-within-group separation:
        # 2 / C(n_a + n_b, n_a) prevents spurious p=0 calls on tiny binary groups (e.g. 3 vs 3)
        # while underflowing to exact 0.0 for large groups.
        log_comb = math.lgamma(n_a + n_b + 1) - math.lgamma(n_a + 1) - math.lgamma(n_b + 1)
        pvals[zero_var_diff] = min(1.0, 2.0 * math.exp(-log_comb))

    fdr = _bh_fdr(pvals)
    # Approximate log2 fold change from natural-log scale means: (mean_a - mean_b) / ln(2)
    log2fc = diff / math.log(2.0)
    pct_a = pos_a[idx_t] / n_a
    pct_b = pos_b[idx_t] / n_b

    def _pack(indices_local: np.ndarray) -> list[dict[str, Any]]:
        out = []
        for j in indices_local[:top_n]:
            gi = int(idx_t[j])
            out.append(
                {
                    "gene": gstore.display_names[gi],
                    "var_name": gstore.var_names[gi],
                    "log2fc": None if gstore.is_scaled else float(log2fc[j]),
                    "mean_diff": float(diff[j]),
                    "t_stat": float(t_stat[j]),
                    "pval": float(pvals[j]),
                    "fdr": float(fdr[j]),
                    "pct_a": None if gstore.is_scaled else float(pct_a[j]),
                    "pct_b": None if gstore.is_scaled else float(pct_b[j]),
                    "mean_a": float(mean_a[j]),
                    "mean_b": float(mean_b[j]),
                }
            )
        return out

    up_mask = np.isfinite(diff) & (diff > 0)
    down_mask = np.isfinite(diff) & (diff < 0)
    up_idx = np.flatnonzero(up_mask)
    up_order = up_idx[np.lexsort((-diff[up_idx], fdr[up_idx]))]
    down_idx = np.flatnonzero(down_mask)
    down_order = down_idx[np.lexsort((diff[down_idx], fdr[down_idx]))]

    return {
        "mode": mode,
        "selected_rows": int(n_a),
        "other_rows": int(n_b),
        "covered_selected_rows": int(n_a),
        "covered_other_rows": int(n_b),
        "n_genes_tested": int(len(idx_t)),
        "markers": _pack(up_order),
        "downregulated": _pack(down_order),
        "normalization": gstore.normalization,
        "source_slot": gstore.source_slot,
        "is_scaled": gstore.is_scaled,
    }


def _nmf_numpy(V: np.ndarray, rank: int, max_iter: int = 80, seed: int = 42) -> tuple[np.ndarray, np.ndarray, int]:
    """Pure-NumPy Lee-Seung multiplicative update NMF fallback."""
    rng = np.random.default_rng(seed)
    n, m = V.shape
    scale = math.sqrt(float(V.mean()) / max(1, rank))
    W = np.maximum(rng.random((n, rank), dtype=np.float32) * scale, 1e-4)
    H = np.maximum(rng.random((rank, m), dtype=np.float32) * scale, 1e-4)
    eps = np.float32(1e-7)
    for it in range(1, max_iter + 1):
        H *= (W.T @ V) / (W.T @ W @ H + eps)
        W *= (V @ H.T) / (W @ (H @ H.T) + eps)
    return W, H, max_iter


def programs(
    bundle: Bundle,
    atlas: Atlas,
    rows: np.ndarray,
    *,
    n_programs: int = 5,
    max_genes: int = 1000,
    progress: Callable[[str], None] = lambda _m: None,
) -> dict[str, Any]:
    """Extract non-negative gene expression programs (NMF) from selected cells."""
    if bundle.genes is None:
        raise ValueError("No gene expression matrix indexed in this bundle.")
    gstore = bundle.genes
    src = original_rows(atlas, rows)
    n_sel = len(src)
    if n_sel < 6:
        raise ValueError("Select at least 6 cells to extract gene programs.")
    n_programs = max(1, min(int(n_programs), min(15, n_sel - 1)))

    # Cap sampled cells for NMF basis estimation at 12,000 for crisp interactive latency
    if n_sel > 12000:
        rng = np.random.default_rng(42)
        fit_rows = np.sort(rng.choice(src, size=12000, replace=False))
    else:
        fit_rows = np.sort(src)

    progress(f"Selecting informative genes across {len(fit_rows):,} cells")
    row_map = np.full(gstore.n_obs, -1, dtype=np.int32)
    row_map[fit_rows] = np.arange(len(fit_rows), dtype=np.int32)

    indptr = gstore.indptr
    indices = gstore.indices
    data = gstore.data

    # Compute per-gene variance within selection to pick top variable genes
    n_f = len(fit_rows)
    gene_var = np.zeros(gstore.n_genes, dtype=np.float64)
    gene_cnt = np.zeros(gstore.n_genes, dtype=np.int32)
    for g in range(gstore.n_genes):
        a0, a1 = int(indptr[g]), int(indptr[g + 1])
        if a0 == a1:
            continue
        loc = row_map[indices[a0:a1]]
        m = loc >= 0
        if not np.any(m):
            continue
        v = np.maximum(data[a0:a1][m].astype(np.float64), 0.0)
        cnt = len(v)
        gene_cnt[g] = cnt
        if cnt < 3:
            continue
        mean = float(v.sum()) / n_f
        gene_var[g] = float(np.dot(v, v)) / n_f - mean * mean

    elig = np.flatnonzero(gene_var > 1e-8)
    if len(elig) < n_programs + 2:
        raise ValueError("Not enough expressed variable genes in this selection for NMF.")
    top_g = elig[np.argsort(-gene_var[elig])[: min(max_genes, len(elig))]]

    V = np.zeros((n_f, len(top_g)), dtype=np.float32)
    for col_i, g in enumerate(top_g):
        a0, a1 = int(indptr[g]), int(indptr[g + 1])
        loc = row_map[indices[a0:a1]]
        m = loc >= 0
        V[loc[m], col_i] = np.maximum(data[a0:a1][m], 0.0)

    progress(f"Factorizing {n_programs} NMF programs over {len(top_g):,} genes")
    try:
        from sklearn.decomposition import NMF  # type: ignore[import-not-found]

        model = NMF(n_components=n_programs, init="nndsvda", max_iter=150, random_state=42)
        W = model.fit_transform(V)
        H = model.components_
        iters = int(model.n_iter_)
        method = "Coordinate-descent NMF (scikit-learn)"
    except ImportError:
        W, H, iters = _nmf_numpy(V, n_programs)
        method = "Multiplicative-update NMF (NumPy)"

    # Relative reconstruction R^2
    recon = W @ H
    ss_res = float(np.sum((V - recon) ** 2, dtype=np.float64))
    ss_tot = float(np.sum((V - V.mean(axis=0, dtype=np.float64)) ** 2, dtype=np.float64)) or 1.0
    r2 = max(0.0, 1.0 - ss_res / ss_tot)

    programs_out = []
    for p in range(n_programs):
        loadings = H[p]
        ord_g = np.argsort(-loadings)[:12]
        top_idx = [int(top_g[j]) for j in ord_g if loadings[j] > 0]
        top_w = [float(loadings[j]) for j in ord_g if loadings[j] > 0]
        if not top_idx:
            continue
        w_sum = sum(top_w) or 1.0
        top_w = [round(x / w_sum, 4) for x in top_w]
        gene_list = [gstore.display_names[i] for i in top_idx]
        scores = W[:, p]
        thresh = float(np.mean(scores) + 0.5 * np.std(scores)) if len(scores) else 0.0
        active_frac = float(np.mean(scores > max(1e-6, thresh)))
        programs_out.append(
            {
                "id": p + 1,
                "label": " / ".join(gene_list[:3]),
                "gene_list": gene_list,
                "gene_weights": top_w,
                "active_fraction": active_frac,
            }
        )

    return {
        "n_programs": len(programs_out),
        "selected_rows": int(n_sel),
        "covered_rows": int(n_f),
        "n_genes_used": int(len(top_g)),
        "method": method,
        "iterations": iters,
        "reconstruction_r2": r2,
        "normalization": gstore.normalization,
        "programs": programs_out,
    }


def compare_selections(atlas: Atlas, first: np.ndarray, second: np.ndarray, by: str) -> dict[str, Any]:
    if by not in atlas.fields:
        by = atlas.default
    n_cat = len(atlas.fields[by]["names"])
    x = np.bincount(atlas.columns[by][first], minlength=n_cat).astype(np.int64)
    y = np.bincount(atlas.columns[by][second], minlength=n_cat).astype(np.int64)
    p = x / max(1, int(x.sum()))
    q = y / max(1, int(y.sum()))
    m = 0.5 * (p + q)

    def _kl(r: np.ndarray) -> float:
        ok = r > 0
        return float(np.sum(r[ok] * np.log2(r[ok] / m[ok])))

    groups = []
    for i in np.argsort(-np.abs(p - q), kind="stable"):
        if x[i] + y[i] > 0:
            groups.append({"id": int(i), "a": int(x[i]), "b": int(y[i]), "diff": float(p[i] - q[i])})
    overlap = int(np.intersect1d(first, second, assume_unique=True).size)
    return {
        "by": by,
        "counts": [int(x.sum()), int(y.sum())],
        "groups": groups,
        "overlap": overlap,
        "js_divergence_bits": 0.5 * (_kl(p) + _kl(q)),
    }
