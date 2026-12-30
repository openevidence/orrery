"""Default analysis space, naming a layout or space by its obsm key, and drawing each tile once while pre-encoding."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

import orrery
from orrery import analysis, texture, wirepack
from orrery.cli import main
from orrery.ingest import _discover_obsm
from orrery.server import create_app


def _atlas(n: int = 1500) -> ad.AnnData:
    rng = np.random.default_rng(1)
    label = np.repeat([0, 1, 2], n // 3)
    expression = (6 * np.eye(3, 8)[label] + rng.normal(size=(n, 8))).astype(np.float32)
    return ad.AnnData(
        obs=pd.DataFrame(
            {"cell_type": pd.Categorical.from_codes(label, ["A", "B", "C"])},
            index=[f"cell{i}" for i in range(n)],
        ),
        obsm={
            "X_umap": expression[:, :2],
            "X_meridian": expression[:, 1:3],
            "X_scvi": expression,
            "fate_probs": rng.random((n, 6)).astype(np.float32),
        },
    )


@pytest.mark.parametrize(
    ("keys", "first"),
    [
        (["cell_abundance", "X_scvi"], "X_scvi"),
        (["X_diffmap", "X_scvi"], "X_scvi"),
        (["rheon_fate_probs", "X_intaglio", "X_panbiota"], "X_panbiota"),
        (["abundance", "X_custom"], "X_custom"),
        (["PCA", "X_harmony", "X_pca"], "X_pca"),
        (["abundance", "X_custom", "pca"], "pca"),
        (["b_scores", "a_scores"], "a_scores"),
    ],
)
def test_embeddings_come_before_other_arrays(keys: list[str], first: str):
    adata = ad.AnnData(obs=pd.DataFrame(index=["a", "b"]), obsm={k: np.ones((2, 5), np.float32) for k in keys})
    _, spaces = _discover_obsm(adata)
    assert spaces[0][0] == first
    assert {k for k, _, _ in spaces} == set(keys)


def test_labels_use_the_embedding_and_a_space_can_be_named_by_its_obsm_key(tmp_path: Path):
    path = orrery.build(_atlas(), tmp_path / "atlas.orrery")
    bundle = orrery.Bundle(path)
    try:
        assert bundle.default_space == "scvi"
        atlas = bundle.primary_atlas()
        rows = np.arange(atlas.n)
        for space in (None, "scvi", "X_scvi"):
            _, info, _ = analysis.transfer_labels(bundle, atlas, atlas, rows, space=space)
            assert info["space"] == "scvi"
            assert info["agreement"]["identical"] > 0.98 * atlas.n
        with pytest.raises(ValueError, match="nonsense"):
            analysis.get_space(bundle, "nonsense")
    finally:
        bundle.close()

    with TestClient(create_app([path], default_space="fate_probs")) as client:
        caps = client.post("/call/atlas", json={}).json()["capabilities"]
        assert caps["spaces"][0] == "scvi"
        assert caps["space_keys"] == {"scvi": "X_scvi", "fate_probs": "fate_probs"}


def test_a_layout_can_be_named_by_its_obsm_key(tmp_path: Path):
    path = orrery.build(_atlas(300), tmp_path / "atlas.orrery")
    with TestClient(create_app([path], default_layout="X_meridian")) as client:
        catalog = client.post("/call/catalog", json={}).json()
        options = catalog["layouts"][catalog["maps"][0]["id"]]
        meridian = next(o for o in options if o["source_key"] == catalog["defaults"]["layout"])
        assert options[0]["id"] == "umap" and meridian["id"] == "meridian"
        for name in ("meridian", "X_meridian"):
            assert client.post("/call/atlas", json={"layout": name}).json()["rev"] == meridian["rev"]
        assert client.post("/call/atlas", json={"layout": "nonsense"}).status_code == 400
    with pytest.raises(ValueError, match="X_meridian"):
        create_app([path], default_layout="nonsense")
    result = CliRunner().invoke(main, ["serve", str(path), "--layout", "nonsense"])
    assert result.exit_code == 1
    assert "nonsense" in result.output and "X_meridian" in result.output


def test_unknown_default_space_is_an_error(tmp_path: Path):
    path = orrery.build(_atlas(300), tmp_path / "atlas.orrery")
    for name in ("scvi", "X_scvi"):
        create_app([path], default_space=name).state.orrery.close()
    with pytest.raises(ValueError, match="X_scvi"):
        create_app([path], default_space="nonsense")
    result = CliRunner().invoke(main, ["serve", str(path), "--space", "nonsense"])
    assert result.exit_code == 1
    assert "nonsense" in result.output and "X_scvi" in result.output


def test_each_tile_is_drawn_once_and_packets_are_unchanged(tmp_path: Path, monkeypatch):
    rng = np.random.default_rng(2)
    n = 400_000
    label = rng.integers(0, 5, n)
    xy = (np.array([[0, 0], [9, 0], [0, 9], [9, 9], [4, 4]])[label] + rng.normal(0, 0.02, (n, 2))).astype(np.float32)
    adata = ad.AnnData(
        obs=pd.DataFrame(
            {
                "cell_type": pd.Categorical.from_codes(label, list("ABCDE")),
                "donor": pd.Categorical.from_codes(rng.integers(0, 3, n), ["x", "y", "z"]),
            },
            index=np.arange(n).astype(str),
        ),
        obsm={"X_umap": xy},
    )
    bundle = orrery.Bundle(orrery.build(adata, tmp_path / "atlas.orrery", gene_index=False))
    draws: Counter = Counter()
    draw_raw, compose = texture.draw_raw, texture.compose

    def counted(a, by, z, x, y, *args, **kwargs):
        draws[by, z, x, y] += 1
        return draw_raw(a, by, z, x, y, *args, **kwargs)

    def unshared(*args, drawn=None, **kwargs):
        return compose(*args, **kwargs)

    try:
        atlas = bundle.primary_atlas()
        monkeypatch.setattr(texture, "draw_raw", counted)
        for by in ("cell_type", "donor"):
            draws.clear()
            wirepack.build_layer(atlas, by)
            assert max(z for _, z, _, _ in draws) >= 6
            assert set(draws.values()) == {1}
            shared = [(atlas.root / f"{by}.{ext}").read_bytes() for ext in ("packets", "packet-index")]
            with monkeypatch.context() as m:
                m.setattr(texture, "compose", unshared)
                draws.clear()
                wirepack.build_layer(atlas, by)
            assert max(draws.values()) >= 4
            assert shared == [(atlas.root / f"{by}.{ext}").read_bytes() for ext in ("packets", "packet-index")]
    finally:
        bundle.close()
