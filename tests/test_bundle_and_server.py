"""End-to-end tests for .h5ad ingest, CLI, FastAPI server, analytics, and public hygiene."""
from __future__ import annotations

import contextlib
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from click.testing import CliRunner
from fastapi.testclient import TestClient

import orrery
from orrery.cli import main as cli_main
from orrery.server import create_app


def _make_synthetic_h5ad(path: Path, n_cells: int = 360, n_genes: int = 120, include_2d: bool = True) -> Path:
    rng = np.random.default_rng(7)
    n_types = 4
    types = np.repeat(np.arange(n_types), n_cells // n_types)
    centers_hd = rng.normal(0, 3.0, size=(n_types, 16)).astype(np.float32)
    X_pca = centers_hd[types] + rng.normal(0, 0.5, size=(n_cells, 16)).astype(np.float32)

    # Sparse counts with strong type-specific marker genes
    X_dense = rng.poisson(0.15, size=(n_cells, n_genes)).astype(np.float32)
    for t in range(n_types):
        mask = types == t
        X_dense[mask, t * 10 : t * 10 + 8] += rng.poisson(12.0, size=(int(mask.sum()), 8))
    X_sparse = sp.csr_matrix(X_dense)

    type_names = ["T cell", "B cell", "Macrophage", "Neuron"]
    donors = ["Donor_A", "Donor_B", "Donor_C"]
    obs = pd.DataFrame(
        {
            "cell_type": pd.Categorical([type_names[t] for t in types]),
            "donor_id": pd.Categorical([donors[i % len(donors)] for i in range(n_cells)]),
            "n_counts": X_dense.sum(axis=1),
            "pct_mito": rng.uniform(0.0, 0.15, size=n_cells).astype(np.float32),
        },
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    var = pd.DataFrame(
        {"feature_name": [f"GENE{g}" for g in range(n_genes)]},
        index=[f"ENSG{g:06d}" for g in range(n_genes)],
    )
    obsm: dict[str, np.ndarray] = {"X_pca": X_pca}
    if include_2d:
        centers_2d = np.array([[-3.0, -2.0], [3.0, -2.0], [-3.0, 2.5], [3.0, 2.5]], dtype=np.float32)
        obsm["X_umap"] = centers_2d[types] + rng.normal(0, 0.35, size=(n_cells, 2)).astype(np.float32)
        obsm["X_meridian"] = (centers_2d[types] * np.array([1.0, -1.0], dtype=np.float32)) + rng.normal(
            0, 0.3, size=(n_cells, 2)
        ).astype(np.float32)

    adata = ad.AnnData(X=X_sparse, obs=obs, var=var, obsm=obsm)
    adata.write_h5ad(path)
    return path


def _wait_job(client: TestClient, job_id: str, timeout: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        r = client.post("/call/job", json={"job": job_id})
        assert r.status_code == 200
        snap = r.json()
        if snap["state"] == "done":
            return snap["result"]
        if snap["state"] == "failed":
            raise AssertionError(f"Job failed: {snap.get('error')}")
        time.sleep(0.05)
    raise TimeoutError(f"Job {job_id} did not finish")


def test_build_and_full_server_roundtrip(tmp_path: Path):
    h5 = _make_synthetic_h5ad(tmp_path / "demo.h5ad")
    bundle_dir = orrery.build(h5, tmp_path / "demo.orrery", name="Demo Atlas")

    meta = orrery.info(bundle_dir)
    assert meta["n_cells"] == 360
    assert meta["n_genes"] == 120
    assert len(meta["layouts"]) == 2
    assert len(meta["spaces"]) == 1

    app = create_app([bundle_dir])
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/health").json()["ok"] is True

        cat = client.post("/call/catalog", json={}).json()
        assert len(cat["maps"]) == 1
        atlas_id = cat["maps"][0]["id"]
        layouts = cat["layouts"][atlas_id]
        assert {item["id"] for item in layouts} == {"umap", "meridian"}

        atlas = client.post("/call/atlas", json={"atlas": atlas_id}).json()
        rev = atlas["rev"]
        assert atlas["cells"] == 360
        assert "cell_type" in atlas["fields"]
        assert "n_counts" in atlas["numeric"]

        # Hybrid Codec 6 tile batch request
        tile_resp = client.post(
            "/tiles/batch",
            json={"atlas": atlas_id, "rev": rev, "by": "cell_type", "codec": 6, "tiles": [[0, 0, 0]]},
        )
        assert tile_resp.status_code == 200
        assert len(tile_resp.content) > 12

        # Inspect a cell
        pt = client.post("/call/inspect", json={"atlas": atlas_id, "rev": rev, "row": 0}).json()
        assert pt["found"] is True
        assert pt["attrs"]["cell_type"] == "T cell"

        # Select cluster 0 region via box bounds
        sel_a = client.post("/call/select", json={"atlas": atlas_id, "rev": rev, "bounds": [0.0, 0.5, 0.5, 1.0]}).json()
        assert sel_a["cells"] > 20
        tok_a = sel_a["selection"]

        sel_b = client.post("/call/select", json={"atlas": atlas_id, "rev": rev, "bounds": [0.5, 0.0, 1.0, 0.5]}).json()
        assert sel_b["cells"] > 20
        tok_b = sel_b["selection"]

        # Layout state switch preserves selection
        meridian_rev = next(x["rev"] for x in layouts if x["id"] == "meridian")
        lstate = client.post(
            "/layout/state",
            json={"atlas": atlas_id, "rev": meridian_rev, "rows": [0, 1], "selections": [{"selection": tok_a}]},
        ).json()
        assert lstate["rev"] == meridian_rev
        assert "0" in lstate["positions"]
        assert lstate["selections"][tok_a]["cells"] == sel_a["cells"]

        # Neighbor BLAST + kNN annotation
        blast = client.post("/call/blast", json={"atlas": atlas_id, "rev": rev, "row": 0, "k": 10}).json()
        assert len(blast["hits"]) == 10
        assert blast["hits"][0]["label"] == "T cell"

        ann = client.post("/call/annotation", json={"atlas": atlas_id, "rev": rev, "selection": tok_a}).json()
        assert ann["prediction"]["vote_share"] > 0.5

        # Compare A vs B
        cmp_res = client.post("/call/compare", json={"atlas": atlas_id, "rev": rev, "selection": tok_a, "other": tok_b}).json()
        assert cmp_res["js_divergence_bits"] > 0.1

        # Gene search + expression overlay
        genes = client.post("/call/genes", json={"atlas": atlas_id, "rev": rev, "q": "GENE0"}).json()
        assert any(g["display_name"] == "GENE0" for g in genes["results"])
        expr_job = client.post("/call/expression", json={"atlas": atlas_id, "rev": rev, "genes": ["GENE0"]}).json()
        expr_res = _wait_job(client, expr_job["job"])
        assert expr_res["expressing"] > 0

        # Differential markers (Selection A vs rest)
        m_job = client.post("/call/markers", json={"atlas": atlas_id, "rev": rev, "selection": tok_a}).json()
        m_res = _wait_job(client, m_job["job"])
        assert m_res["n_genes_tested"] > 10
        assert len(m_res["markers"]) > 0

        # NMF gene programs
        p_job = client.post("/call/programs", json={"atlas": atlas_id, "rev": rev, "selection": tok_a, "n": 3}).json()
        p_res = _wait_job(client, p_job["job"])
        assert p_res["n_programs"] == 3

        # Cellwise label transfer + CSV download
        l_job = client.post("/call/labels", json={"atlas": atlas_id, "rev": rev, "selection": tok_a}).json()
        l_res = _wait_job(client, l_job["job"])
        assert l_res["assigned"] == sel_a["cells"]
        l_csv = client.get(f"/labels/{l_res['token']}.csv")
        assert l_csv.status_code == 200
        assert "transferred_label" in l_csv.text

        # Selection CSV export
        csv_resp = client.get(f"/export/{atlas_id}/{rev}/{tok_a}.csv")
        assert csv_resp.status_code == 200
        assert "cell_type" in csv_resp.text

        # Subcluster UMAP portal (runs when [analysis] extras are installed)
        try:
            import igraph  # noqa: F401
            import leidenalg  # noqa: F401
            import umap  # noqa: F401
            has_analysis = True
        except ImportError:
            has_analysis = False
        if has_analysis:
            sub_job = client.post(
                "/call/subcluster",
                json={"atlas": atlas_id, "rev": rev, "selection": tok_a, "method": "leiden", "neighbors": 10},
            ).json()
            sub_res = _wait_job(client, sub_job["job"])
            assert sub_res["rows"] == sel_a["cells"]
            portal = client.post("/call/atlas", json={"atlas": sub_res["atlas"], "rev": sub_res["rev"]}).json()
            assert portal["rows"] == sel_a["cells"]


def test_h5ad_without_2d_layout_auto_pca_fallback(tmp_path: Path):
    h5 = _make_synthetic_h5ad(tmp_path / "no2d.h5ad", n_cells=120, n_genes=60, include_2d=False)
    bundle_dir = orrery.build(h5, tmp_path / "no2d.orrery")
    meta = orrery.info(bundle_dir)
    assert meta["n_cells"] == 120
    assert len(meta["layouts"]) == 1
    assert meta["layouts"][0]["name"] == "PCA 2D"


def test_cli_info_and_build(tmp_path: Path):
    h5 = _make_synthetic_h5ad(tmp_path / "cli.h5ad", n_cells=100, n_genes=40)
    runner = CliRunner()
    res_info = runner.invoke(cli_main, ["info", str(h5)])
    assert res_info.exit_code == 0
    assert "100 cells" in res_info.output

    out_bundle = tmp_path / "cli.orrery"
    res_build = runner.invoke(cli_main, ["build", str(h5), "-o", str(out_bundle)])
    assert res_build.exit_code == 0
    assert (out_bundle / "bundle.json").is_file()


def test_public_hygiene_no_hardcoded_paths_or_secrets():
    repo_root = Path(__file__).resolve().parents[1]
    forbidden = ["/home/", "/Users/", "/data/", "AIza" + "Sy", "sk-" + "proj-", "sk-" + "ant-"]
    checked = 0
    for sub in ("src", ".github"):
        for path in (repo_root / sub).rglob("*"):
            if not path.is_file() or path.suffix in (".woff2", ".so", ".pyd", ".png", ".jpg", ".pyc"):
                continue
            text = path.read_text(errors="ignore")
            checked += 1
            for token in forbidden:
                assert token not in text, f"Forbidden hardcoded path or key {token!r} found in {path}"
    assert checked > 10


def test_backed_sparse_h5ad_build_and_chunk_invariant_quick_pca(tmp_path: Path):
    import anndata as ad
    import pandas as pd
    import scipy.sparse as sp

    from orrery.ingest import _quick_pca

    rng = np.random.default_rng(0)
    n, g = 256, 40
    for fmt in ("csr", "csc"):
        X = sp.random(
            n, g, density=0.35, format=fmt, random_state=0,
            data_rvs=lambda k: rng.integers(1, 80, k),
        ).astype(np.float32)
        adata = ad.AnnData(
            X=X,
            obs=pd.DataFrame(
                {"cell_type": pd.Categorical(rng.choice(["A", "B", "C"], n))},
                index=[f"c{i}" for i in range(n)],
            ),
            var=pd.DataFrame(index=[f"G{j}" for j in range(g)]),
        )
        h5_path = tmp_path / f"sparse_{fmt}.h5ad"
        adata.write_h5ad(h5_path)
        bundle_dir = orrery.build(h5_path, tmp_path / f"sparse_{fmt}.orrery", gene_index=False)
        meta = orrery.info(bundle_dir)
        assert meta["n_cells"] == n
        assert any(lay["name"] == "PCA 2D" for lay in meta["layouts"])
        assert any(sp_m["id"] == "pca" for sp_m in meta["spaces"])

    deep = rng.poisson(3.0, (128, g)).astype(np.float32)
    deep[:, :8] *= 20
    shallow = np.minimum(rng.poisson(0.5, (128, g)).astype(np.float32), 30.0)
    X_mix = sp.csr_matrix(np.vstack([deep, shallow]))
    emb_chunked = _quick_pca(X_mix, n, 2, chunk_size=128)
    emb_single = _quick_pca(X_mix, n, 2, chunk_size=n)
    assert np.allclose(emb_chunked, emb_single, atol=1e-5)


def test_default_field_skips_numeric_priority_names(tmp_path: Path):
    a = ad.AnnData(X=np.ones((4, 2), dtype=np.float32))
    a.obsm["X_umap"] = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
    a.obs["donor_id"] = [1, 2, 1, 2]
    first = orrery.build(a, tmp_path / "only.orrery", gene_index=False)
    info = orrery.info(first)
    assert info["default_color_by"] == "all_cells"
    assert {x["key"] for x in info["numeric_obs"]} == {"donor_id"}

    a.obs["sample"] = [1, 1, 2, 2]
    a.obs["region"] = pd.Categorical(["a", "b", "c", "a"])
    a.obs["batch"] = pd.Categorical(["x", "x", "y", "y"])
    h5 = tmp_path / "mixed.h5ad"
    a.write_h5ad(h5)
    second = orrery.build(h5, tmp_path / "mixed.orrery", gene_index=False)
    info = orrery.info(second)
    assert info["default_color_by"] == "batch"
    assert {x["key"] for x in info["numeric_obs"]} == {"donor_id", "sample"}


def test_ingest_and_inspect_nullable_pandas_dtypes(tmp_path: Path):
    from orrery.bundle import Bundle
    from orrery.ingest import inspect_source

    n_obs = 12
    rng = np.random.default_rng(1)
    obs = pd.DataFrame({
        "cell_type": pd.Categorical(["A", "B"] * 6),
        "cluster_id": pd.array([1, 2, pd.NA] * 4, dtype="Int64"),
        "umi_count": pd.array([100, 200, pd.NA] * 4, dtype="Int64"),
        "flag": pd.array([True, False, pd.NA] * 4, dtype="boolean"),
        "donor": pd.array(["d1", "d2", pd.NA] * 4, dtype="string"),
    }, index=[f"c{i}" for i in range(n_obs)])
    var = pd.DataFrame({"feature_name": pd.array(["G0", pd.NA, "G2", "G3"], dtype="string")}, index=[f"ENSG{i}" for i in range(4)])
    adata = ad.AnnData(X=rng.integers(0, 50, size=(n_obs, 4)).astype(np.float32), obs=obs, var=var, obsm={"X_umap": rng.normal(size=(n_obs, 2)).astype(np.float32)})
    h5 = tmp_path / "nullable.h5ad"
    with (ad.settings.override(allow_write_nullable_strings=True) if hasattr(ad.settings, "allow_write_nullable_strings") else contextlib.nullcontext()):
        adata.write_h5ad(h5)

    info = inspect_source(h5)
    assert {x["key"] for x in info["numeric_obs"]} == {"cluster_id", "umi_count"}
    assert {"cell_type", "flag", "donor"} <= {x["key"] for x in info["categorical_obs"]}

    bundle = Bundle(orrery.build(h5, tmp_path / "nullable.orrery"))
    atlas = bundle.primary_atlas()
    assert atlas.fields["cluster_id"]["names"] == ["1", "2", "Unassigned"]
    assert atlas.fields["flag"]["names"] == ["False", "True", "Unassigned"]
    assert set(atlas.fields["donor"]["names"]) == {"d1", "d2", "Unassigned"}
    assert "umi_count" in atlas.meta["numeric"]
    assert bundle.genes is not None and bundle.genes.display_names == ["G0", "ENSG1", "G2", "G3"]

    adata.obs["score"] = pd.array([0.5, 1.5, pd.NA] * 4, dtype="Float64")
    adata.obs["donor_str"] = pd.array(["d1", "d2", pd.NA] * 4, dtype="string")
    mem_atlas = Bundle(orrery.build(adata, tmp_path / "nullable_mem.orrery", gene_index=False)).primary_atlas()
    assert "score" in mem_atlas.meta["numeric"]
    assert mem_atlas.fields["donor_str"]["names"] == ["Unassigned", "d1", "d2"]


def test_gene_store_raw_nan_and_underflow_compaction(tmp_path: Path):
    from orrery.bundle import Bundle

    n_obs, rng = 60, np.random.default_rng(2)
    X_base = np.zeros((n_obs, 4), dtype=np.float32)
    X_base[:, 0], X_base[:, 1] = 40.0, 10.0
    X_base[3, 2], X_base[4, 0], X_base[4, 1] = np.nan, np.float32(1e-20), np.float32(1e30)
    expected_g0 = float(np.log1p(1e4 * 40.0 / 50.0))

    for label, mat in [("sparse", sp.csr_matrix(X_base)), ("dense", X_base.copy())]:
        adata = ad.AnnData(X=mat, obs=pd.DataFrame({"cell_type": ["A", "B"] * 30}, index=[f"c{i}" for i in range(n_obs)]), var=pd.DataFrame(index=[f"G{j}" for j in range(4)]), obsm={"X_umap": rng.normal(size=(n_obs, 2)).astype(np.float32)})
        b = Bundle(orrery.build(adata, tmp_path / f"raw_{label}.orrery"))
        if label == "dense":
            np.testing.assert_array_equal(mat, X_base, strict=False)
        assert b.genes is not None
        rows0, _ = b.genes.column(0)
        dense0 = b.genes.dense_column(0)
        assert len(rows0) == b.genes.nnz[0] == n_obs - 1 and np.all(rows0[:-1] < rows0[1:])
        assert np.isclose(dense0[0], expected_g0, rtol=1e-4) and np.isclose(dense0[3], expected_g0, rtol=1e-4)
        assert dense0[4] == 0.0


def _gene_name_bundle(path: Path, var: pd.DataFrame, cells: list[int]):
    """Bundle whose gene j is expressed in the first cells[j] cells."""
    X = (np.arange(60)[:, None] < np.array(cells)).astype(np.float32)
    obs = pd.DataFrame({"cell_type": ["A", "B"] * 30}, index=[f"c{i}" for i in range(60)])
    xy = np.random.default_rng(3).normal(size=(60, 2)).astype(np.float32)
    return orrery.build(ad.AnnData(X=sp.csr_matrix(X), obs=obs, var=var, obsm={"X_umap": xy}), path)


def test_genes_differing_only_in_case_plot_their_own_expression(tmp_path: Path):
    # Fly dl (dorsal) / Dl (Delta) and H (Hairless) / h (hairy) are four different genes.
    cells = {"dl": 40, "Dl": 10, "H": 30, "h": 5}
    path = _gene_name_bundle(tmp_path / "fly.orrery", pd.DataFrame(index=list(cells)), list(cells.values()))
    with TestClient(create_app([path])) as client:
        for gene, n in cells.items():
            hits = client.post("/call/genes", json={"q": gene}).json()["results"]
            assert (hits[0]["gene"], hits[0]["expressing_cells"]) == (gene, n)
            job = client.post("/call/expression", json={"genes": [gene]}).json()["job"]
            overlay = _wait_job(client, job)
            assert (overlay["genes"], overlay["expressing"]) == ([gene], n)


def test_gene_resolve_prefers_exact_id_then_symbol_then_any_case(tmp_path: Path):
    from orrery.bundle import Bundle

    # g1's symbol is also the id of another gene, and two genes share the symbol Dup.
    var = pd.DataFrame({"feature_name": ["G2", "Actb", "Dup", "Dup", "ACTB"]}, index=["g1", "G2", "g3", "g4", "g5"])
    genes = Bundle(_gene_name_bundle(tmp_path / "ids.orrery", var, [9, 8, 7, 6, 5])).genes
    assert genes is not None
    assert [genes.resolve(v) for v in genes.var_names] == [0, 1, 2, 3, 4]
    assert [genes.resolve(s) for s in ("Actb", "ACTB", "Dup")] == [1, 4, 2]
    # A spelling no gene uses still matches case-insensitively, first gene first.
    assert [genes.resolve(s) for s in ("actb", " dUP ", "G1", "missing")] == [1, 2, 0, None]
