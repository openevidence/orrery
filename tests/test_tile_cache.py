from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from fastapi.testclient import TestClient

import orrery
from orrery import texture
from orrery.server import create_app


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    n = 40_000
    rng = np.random.default_rng(0)
    xy = np.r_[rng.normal(0.51, 1e-3, (n - 2, 2)), [[0, 0], [1, 1]]].astype(np.float32)
    adata = ad.AnnData(
        X=sp.random(n, 2, density=0.5, format="csr", dtype=np.float32, random_state=0),
        obs=pd.DataFrame(
            {"cell_type": np.where(np.arange(n) == 0, "single", "common"), "depth": rng.random(n)},
            index=np.arange(n).astype(str),
        ),
        var=pd.DataFrame(index=["G0", "G1"]),
        obsm={"X_umap": xy},
    )
    return orrery.build(adata, tmp_path_factory.mktemp("tiles") / "a.orrery")


def _gene(client: TestClient, name: str) -> str:
    job = client.post("/call/expression", json={"genes": [name]}).json()["job"]
    return client.post("/call/job", json={"job": job, "wait": True}).json()["result"]["token"]


def _tiles(client: TestClient, **query) -> bytes:
    r = client.post("/tiles/batch", json={"tiles": [[6, 32, 31], [6, 33, 31]], **query})
    assert r.status_code == 200
    return r.content


@pytest.mark.parametrize("color", ["gene", "numeric"])
def test_repeated_tiles_are_not_drawn_again(bundle, monkeypatch, color):
    draws = []
    draw_raw = texture.draw_raw

    def counted(*args, **kwargs):
        draws.append(args)
        return draw_raw(*args, **kwargs)

    monkeypatch.setattr(texture, "draw_raw", counted)
    with TestClient(create_app([bundle])) as client:
        query = {"by": "depth"} if color == "numeric" else {"by": "cell_type", "layer": _gene(client, "G0")}
        first = _tiles(client, **query)
        drawn = len(draws)
        assert drawn
        assert _tiles(client, **query) == first
        assert len(draws) == drawn


def test_missing_tier_is_remembered_per_layer_and_filter(bundle):
    with TestClient(create_app([bundle])) as client:
        layers = [_gene(client, "G0"), _gene(client, "G1"), ""]
        queries = [
            {"by": "cell_type", "layer": layer, "filters": filters}
            for layer in layers
            for filters in ({}, {"cell_type": [0]}, {"cell_type": [1]})
        ]
        shared = [_tiles(client, **q) for q in queries]
        again = [_tiles(client, **q) for q in queries]
        alone = []
        for q in queries:
            client.app.state.orrery.tile_bytes.clear()
            alone.append(_tiles(client, **q))
        assert [body[0] for body in alone] == [1, 1, 2, 1, 1, 2, 3, 3, 3]
        assert shared == again == alone
