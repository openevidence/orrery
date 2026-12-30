from __future__ import annotations

import hashlib
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import orrery


@pytest.mark.parametrize("key", ["spatial", "X_spatial"])
def test_spatial_layout_is_not_mirrored(tmp_path: Path, key: str):
    xy = np.array([[0, 0], [10, 0], [0, 30], [10, 30]], dtype=np.float32)
    a = ad.AnnData(
        X=sp.csr_matrix((4, 4), dtype=np.float32),
        obs=pd.DataFrame({"cell_type": ["A", "B"] * 2}, index=[f"c{i}" for i in range(4)]),
        obsm={key: xy, "X_umap": xy},
    )
    out = orrery.build(a, tmp_path / "s.orrery", gene_index=False)

    spatial = np.load(out / "layouts" / "spatial" / "xy.npy")
    umap = np.load(out / "layouts" / "umap" / "xy.npy")

    assert spatial[0, 0] < spatial[1, 0] and spatial[0, 1] < spatial[2, 1]
    assert umap[0, 0] < umap[1, 0] and umap[0, 1] > umap[2, 1]


def test_cache_path_does_not_reuse_bundles_cached_by_0_1_2(tmp_path: Path):
    src = tmp_path / "a.h5ad"
    src.write_bytes(b"x")
    st = src.stat()
    old = hashlib.sha256(f"{src.resolve()}|{st.st_size}|{st.st_mtime_ns}|v0.1.2".encode()).hexdigest()[:16]

    assert orrery.cache_path_for(src, tmp_path).name != f"a-{old}.orrery"
