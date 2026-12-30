# Orrery — Interactive Billion-Scale Single-Cell Observatory

[![PyPI version](https://img.shields.io/pypi/v/orrery-sc.svg)](https://pypi.org/project/orrery-sc/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://pypi.org/project/orrery-sc/)

**Orrery** is an open-source, drop-in **`cellxgene` successor** for exploring any `.h5ad` single-cell atlas — from `10k` cells on a laptop to `100M+` cells on plain CPU — at **60 fps** with **zero subsampling**.

```bash
pip install orrery-sc
orrery launch my_atlas.h5ad
```

![Orrery Observatory Overview](https://raw.githubusercontent.com/openevidence/orrery/main/docs/images/orrery-overview.png)

## Why Orrery?

Most single-cell viewers either send raw coordinate arrays to the browser (stalling above a few hundred thousand cells) or silently subsample your atlas. **Orrery** compiles any AnnData `.h5ad` into a compact, memory-mapped **48-bit Morton spatial pyramid** served over a hybrid **WebP density + deflate-compressed point** wire protocol into a **WebGL 2** dark-cosmos renderer:

- **Every cell counts, at every zoom level:** Coarse tiles accumulate exact per-pixel cell density and mean color in C++17; zooming in transitions seamlessly to exact per-cell 8-byte point packets and Morton delta streams (`< 10 ms` p95 on plain CPU).
- **Zero-RAM-blowup streaming ingest:** `orrery build` and `orrery launch` stream backed-mode `.h5ad` files (`anndata.read_h5ad(..., backed="r")`) into memory-mapped spatial pyramids, prefix-sum viewport indexes, sparse facet indexes, and column-compressed (CSC) sparse gene stores.
- **Drop-in generic AnnData adapter:** Automatically discovers every 2D layout in `adata.obsm` (`X_umap`, `X_meridian`, `X_tsne`, `spatial`, …), every high-dimensional analysis space (`X_pca`, `X_scvi`, `X_harmony`, …), every categorical and numeric column in `adata.obs`, and sparse expression in `adata.X` / `adata.raw.X`.
- **Clean separation of 2D layout vs. analysis space:** Switch between `UMAP`, `MERIDIAN`, `t-SNE`, or `PCA 2D` instantaneously without losing selections, camera focus, or neighbor arcs — while Neighbor BLAST, kNN annotation, and fresh Leiden subclustering always operate in your true high-dimensional embedding space.
- **Built-in single-cell analysis workbench:**
  - **Neighbor BLAST** (cosine search in any high-D `obsm` space with glowing arcs and one-click fly-to)
  - **kNN annotation & cellwise label transfer** (with live overlay and CSV export)
  - **Lasso / Box Selection A & B** (composition diff + Jensen–Shannon divergence + CSV export)
  - **Differential marker genes** (vectorized Welch *t*-test, Δ log₂ fold-change, Benjamini–Hochberg FDR)
  - **NMF gene programs** (one-click `Map activity` across the full atlas)
  - **On-demand Selection UMAP** (fresh PCA-2D–initialized UMAP + Leiden or *k*-means portal with instant back navigation)
  - **Optional BYOK AI co-pilot (Jarvis):** Zero data leaves your machine by default; set `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY` if you want conversational navigation.

| Neighbor BLAST (High-D Cosine Arcs) | Live Gene Expression Overlay (`TYROBP`) |
|---|---|
| ![Orrery Neighbor BLAST](https://raw.githubusercontent.com/openevidence/orrery/main/docs/images/orrery-blast-arcs.png) | ![Orrery Gene Expression Overlay](https://raw.githubusercontent.com/openevidence/orrery/main/docs/images/orrery-gene-expression.png) |

## Installation

Requires Python `>= 3.10` (Linux or macOS; prebuilt wheels include the native C++17 accelerator, with an automatic pure-NumPy/SciPy fallback for source installs without a compiler).

```bash
# Core observatory (fast Morton pyramid, WebGL2 viewer, markers, NMF, BLAST, kNN transfer)
pip install orrery-sc

# Recommended: add optional FAISS IVF search + live Leiden/UMAP subclustering
pip install "orrery-sc[analysis]"
```

## Quickstart

### CLI (Drop-In `cellxgene` Workflow)

```bash
# 1. Launch straight on any .h5ad (auto-builds & caches a .orrery bundle)
orrery launch pbmc3k.h5ad

# 2. Pre-compile a large .h5ad into a portable, read-only .orrery bundle
orrery build atlas.h5ad -o atlas.orrery --faiss

# 3. Serve one or more prebuilt bundles (fast read-only mmap startup)
orrery serve atlas.orrery --port 8765

# 4. Inspect detected cells, 2D layouts, analysis spaces, obs columns, and genes
orrery info atlas.h5ad
```

Common `orrery launch` / `orrery serve` flags:

| Flag | Default | Description |
|---|---|---|
| `--host` | `127.0.0.1` | Bind address |
| `--port` | `8765` | HTTP port |
| `--layout` | auto | Initial 2D layout, by id or `obsm` key (e.g. `meridian` or `X_meridian`) |
| `--color-by` | auto | Initial `obs` column to color by |
| `--space` | auto | Initial high-D analysis space, by id or `obsm` key (e.g. `scvi` or `X_scvi`) |
| `--open / --no-open` | `--open` | Automatically open the browser on launch |
| `--cache-dir` | `~/.cache/orrery` | Directory for auto-compiled `.orrery` bundles |
| `--workers` | `4` | Worker threads for tile rendering |

### Python API

```python
import orrery

# Launch directly on a file path, .orrery bundle, or in-memory AnnData object
orrery.launch("pbmc3k.h5ad")

# Or pre-compile a bundle programmatically
bundle_path = orrery.build("atlas.h5ad", "atlas.orrery", faiss=True)
print(orrery.info(bundle_path))
orrery.serve(bundle_path, port=8765)
```

### Optional AI Co-Pilot (BYOK)

Orrery works **100% offline** by default. To enable the optional **Jarvis** co-pilot drawer, export any supported API key before launching:

```bash
export GEMINI_API_KEY="..."      # or OPENAI_API_KEY / ANTHROPIC_API_KEY
# Optional overrides:
# export ORRERY_LLM_PROVIDER="gemini"   # gemini | openai | anthropic
# export ORRERY_LLM_MODEL="gemini-2.5-flash"
orrery launch my_atlas.h5ad
```

Only viewport summary counts and active analysis metadata are sent to your chosen provider — never your raw `.h5ad` file.

## Keyboard Shortcuts

| Key | Action |
|---|---|
| `V` / `L` / `B` | Pan / Lasso selection / Box selection |
| `Shift` + Drag | Quick lasso selection |
| `+` / `−` / Wheel | Cursor-locked exponential zoom |
| `0` | Fit full atlas |
| `/` | Search categories and clusters |
| `G` | Search and plot gene expression |
| `⌘ K` / `Ctrl K` | Open Jarvis co-pilot |
| `Esc` | Clear menu, drawer, or active pin |

## Development

```bash
git clone https://github.com/openevidence/orrery.git
cd orrery
pip install -e ".[analysis,dev]"
ruff check src tests
pytest -q
ORRERY_PURE_PYTHON=1 pytest -q
```

## Citation

```bibtex
@software{tarashansky2026orrery,
  author  = {Tarashansky, Alexander and {OpenEvidence}},
  title   = {Orrery: Interactive Billion-Scale Single-Cell Observatory},
  year    = {2026},
  url     = {https://github.com/openevidence/orrery},
  note    = {Corresponding author: OpenEvidence}
}
```

See [`CITATION.cff`](CITATION.cff) for machine-readable metadata.

## License

MIT License — see [LICENSE](LICENSE). Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
