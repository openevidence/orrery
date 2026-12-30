"""Drop-in cellxgene-style command-line interface for Orrery."""
from __future__ import annotations

import json
import threading
import time
import webbrowser
from pathlib import Path

import click
import uvicorn

from . import __version__
from .ingest import build_bundle, cache_path_for, inspect_source
from .server import create_app


def _split_csv(val: str | None) -> list[str] | None:
    if not val:
        return None
    parts = [p.strip() for p in val.split(",") if p.strip()]
    return parts or None


def _open_browser_later(url: str) -> None:
    def _go():
        time.sleep(0.8)
        webbrowser.open(url)
    threading.Thread(target=_go, daemon=True).start()


def _create_app(*args, **kwargs):
    try:
        return create_app(*args, **kwargs)
    except ValueError as e:
        raise click.ClickException(str(e)) from e


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="orrery")
def main() -> None:
    """Orrery: interactive, billion-scale single-cell observatory for any .h5ad."""


@main.command("launch")
@click.argument("path", type=click.Path(exists=True, path_type=Path))
@click.option("--host", default="127.0.0.1", show_default=True, help="Bind address.")
@click.option("--port", default=8765, type=int, show_default=True, help="Port to listen on.")
@click.option("--layout", default=None, help="Initial 2D layout, by id or obsm key (e.g. umap or X_umap).")
@click.option("--color-by", "color_by", default=None, help="Initial obs column to color by.")
@click.option("--space", default=None, help="Initial high-D analysis space, by id or obsm key (e.g. scvi or X_scvi).")
@click.option("--open/--no-open", "open_browser", default=True, show_default=True, help="Open browser automatically.")
@click.option("--cache-dir", type=click.Path(path_type=Path), default=None, help="Directory for cached .orrery bundles.")
@click.option("--workers", default=4, type=int, show_default=True, help="Tile worker threads.")
@click.option("--name", default=None, help="Custom display title for the atlas.")
@click.option(
    "--gene-source",
    type=click.Choice(["auto", "X", "raw"]),
    default="auto",
    show_default=True,
    help="Expression matrix slot to index ('auto' prefers non-negative raw.X when X is scaled or subsetted).",
)
def cmd_launch(
    path: Path,
    host: str,
    port: int,
    layout: str | None,
    color_by: str | None,
    space: str | None,
    open_browser: bool,
    cache_dir: Path | None,
    workers: int,
    name: str | None,
    gene_source: str,
) -> None:
    """Launch Orrery directly on any .h5ad file or prebuilt .orrery bundle."""
    target = path.resolve()
    if target.is_dir() and (target / "bundle.json").is_file():
        bundle_path = target
    else:
        bundle_path = cache_path_for(target, cache_dir, gene_source=gene_source)
        if not (bundle_path / "bundle.json").is_file():
            click.echo(f"Building spatial bundle for {target.name} -> {bundle_path}")
            t0 = time.monotonic()
            build_bundle(target, bundle_path, name=name, gene_source=gene_source, workers=workers)
            click.echo(f"Built bundle in {time.monotonic() - t0:.2f}s")
        else:
            click.echo(f"Using cached bundle: {bundle_path}")

    app = _create_app(
        [bundle_path],
        default_layout=layout,
        default_color_by=color_by,
        default_space=space,
        workers=workers,
    )
    url = f"http://{host}:{port}"
    click.echo(f"Orrery observatory listening at {url}")
    if open_browser:
        _open_browser_later(url)
    uvicorn.run(app, host=host, port=port, access_log=False, log_level="warning")


@main.command("build")
@click.argument("h5ad", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", "out_dir", required=True, type=click.Path(path_type=Path), help="Output .orrery directory.")
@click.option("--layouts", default=None, help="Comma-separated obsm 2D layout keys to include.")
@click.option("--spaces", default=None, help="Comma-separated obsm high-D analysis space keys to include.")
@click.option("--obs", default=None, help="Comma-separated obs columns to include.")
@click.option("--gene-index/--no-gene-index", default=True, show_default=True, help="Index sparse gene expression matrix.")
@click.option(
    "--gene-source",
    type=click.Choice(["auto", "X", "raw"]),
    default="auto",
    show_default=True,
    help="Expression matrix slot to index ('auto' prefers non-negative raw.X when X is scaled or subsetted).",
)
@click.option("--faiss/--no-faiss", "use_faiss", default=False, show_default=True, help="Build FAISS IVF indexes for large spaces.")
@click.option("--name", default=None, help="Display title for the atlas.")
@click.option("--workers", default=4, type=int, show_default=True, help="Worker threads for wire packet pre-encoding.")
def cmd_build(
    h5ad: Path,
    out_dir: Path,
    layouts: str | None,
    spaces: str | None,
    obs: str | None,
    gene_index: bool,
    gene_source: str,
    use_faiss: bool,
    name: str | None,
    workers: int,
) -> None:
    """Compile an .h5ad file into a self-contained memory-mapped .orrery bundle."""
    t0 = time.monotonic()
    result = build_bundle(
        h5ad,
        out_dir,
        name=name,
        layouts=_split_csv(layouts),
        spaces=_split_csv(spaces),
        obs=_split_csv(obs),
        gene_index=gene_index,
        gene_source=gene_source,
        build_faiss=use_faiss,
        workers=workers,
    )
    summary = inspect_source(result)
    click.echo(
        f"Built {result} in {time.monotonic() - t0:.2f}s | "
        f"{summary['n_cells']:,} cells | "
        f"{len(summary['layouts'])} layout(s) | "
        f"{len(summary['spaces'])} space(s) | "
        f"{summary['n_genes']:,} genes"
    )


@main.command("serve")
@click.argument("bundles", nargs=-1, required=True, type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--host", default="127.0.0.1", show_default=True, help="Bind address.")
@click.option("--port", default=8765, type=int, show_default=True, help="Port to listen on.")
@click.option("--layout", default=None, help="Initial 2D layout, by id or obsm key.")
@click.option("--color-by", "color_by", default=None, help="Initial obs column to color by.")
@click.option("--space", default=None, help="Initial high-D analysis space, by id or obsm key.")
@click.option("--open/--no-open", "open_browser", default=False, show_default=True, help="Open browser automatically.")
@click.option("--workers", default=4, type=int, show_default=True, help="Tile worker threads.")
def cmd_serve(
    bundles: tuple[Path, ...],
    host: str,
    port: int,
    layout: str | None,
    color_by: str | None,
    space: str | None,
    open_browser: bool,
    workers: int,
) -> None:
    """Serve one or more prebuilt .orrery bundles in read-only mmap mode (fast read-only mmap startup)."""
    app = _create_app(
        list(bundles),
        default_layout=layout,
        default_color_by=color_by,
        default_space=space,
        workers=workers,
    )
    url = f"http://{host}:{port}"
    click.echo(f"Orrery serving {len(bundles)} bundle(s) at {url}")
    if open_browser:
        _open_browser_later(url)
    uvicorn.run(app, host=host, port=port, access_log=False, log_level="warning")


@main.command("info")
@click.argument("path", type=click.Path(exists=True, path_type=Path))
@click.option("--json", "as_json", is_flag=True, help="Emit machine-readable JSON.")
def cmd_info(path: Path, as_json: bool) -> None:
    """Inspect an .h5ad file or .orrery bundle."""
    data = inspect_source(path)
    if as_json:
        click.echo(json.dumps(data, indent=2))
        return
    click.echo(f"{data['name']} ({data['kind']}) — {data['n_cells']:,} cells × {data['n_genes']:,} genes")
    layouts_str = ", ".join(f"{x['name']} ({x.get('id') or x.get('key')})" for x in data["layouts"]) or "none (PCA 2D auto-fallback)"
    spaces_str = ", ".join(f"{x['name']} ({x['dimensions']}D)" for x in data["spaces"]) or "none"
    click.echo(f"  2D layouts:      {layouts_str}")
    click.echo(f"  Analysis spaces: {spaces_str}")
    click.echo(f"  Categorical obs: {len(data['categorical_obs'])} column(s)")
    click.echo(f"  Numeric obs:     {len(data['numeric_obs'])} column(s)")
    if data.get("default_color_by"):
        click.echo(f"  Default color:   {data['default_color_by']}")
    if data.get("genes_normalization"):
        slot = f" ({data['genes_source_slot']})" if data.get("genes_source_slot") else ""
        click.echo(f"  Expression:      {data['genes_normalization']}{slot}")
