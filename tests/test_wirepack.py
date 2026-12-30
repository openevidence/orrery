from __future__ import annotations

import weakref

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import orrery
from orrery import texture, wirepack
from orrery.bundle import Bundle


@pytest.fixture(scope="module")
def atlas(tmp_path_factory):
    n = 150_000
    rng = np.random.default_rng(0)
    xy = np.r_[rng.normal(0.51, 1e-3, (n - 2, 2)), [[0, 0], [1, 1]]].astype(np.float32)
    adata = ad.AnnData(
        obs=pd.DataFrame(
            {"cell_type": pd.Categorical.from_codes(rng.integers(0, 5, n), list("ABCDE")), "depth": rng.random(n)},
            index=np.arange(n).astype(str),
        ),
        obsm={"X_umap": xy},
    )
    bundle = Bundle(orrery.build(adata, tmp_path_factory.mktemp("packets") / "a.orrery"))
    yield bundle.primary_atlas()
    bundle.close()


@pytest.mark.parametrize("by", ["cell_type", "depth"])
def test_each_tile_is_drawn_once_and_then_released(atlas, monkeypatch, by):
    tiles, alive = [], []
    draw_raw = texture.draw_raw

    def tracked(a, by, z, x, y, *args, **kwargs):
        assert not [r for r in alive if r() is not None]
        chunks = draw_raw(a, by, z, x, y, *args, **kwargs)
        tiles.append((z, x, y))
        alive[:] = [weakref.ref(v) for v, _, _ in chunks]
        return chunks

    monkeypatch.setattr(texture, "draw_raw", tracked)
    wirepack.build_layer(atlas, by)
    assert tiles
    assert len(tiles) == len(set(tiles))


@pytest.mark.parametrize("by", ["cell_type", "depth"])
def test_packets_match_tiers_composed_separately(atlas, by):
    wirepack.build_layer(atlas, by)
    data, lookup = wirepack._open.__wrapped__(str(atlas.root), atlas.rev, by)
    assert max(z for z, *_ in lookup) >= 6
    for (z, x, y, tier, uniform), loc in lookup.items():
        packet = None if loc is None else data[loc[0] : sum(loc)].tobytes()
        assert packet == texture.compose(atlas, by, z, x, y, tier=tier, uniform=uniform)
