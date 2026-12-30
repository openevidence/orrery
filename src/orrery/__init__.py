"""Orrery: interactive, billion-scale single-cell observatory for any .h5ad."""
from __future__ import annotations

import tempfile
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Sequence

from .bundle import Bundle
from .ingest import build_bundle, cache_path_for, inspect_source
from .pyramid import Atlas
from .server import create_app

__version__ = "0.1.3"

__all__ = [
    "__version__",
    "Atlas",
    "Bundle",
    "build",
    "create_app",
    "info",
    "launch",
    "serve",
]


def build(
    source: str | Path | Any,
    out_dir: str | Path,
    *,
    name: str | None = None,
    layouts: list[str] | None = None,
    spaces: list[str] | None = None,
    obs: list[str] | None = None,
    gene_index: bool = True,
    gene_source: str = "auto",
    faiss: bool = False,
    workers: int = 4,
    overwrite: bool = True,
) -> Path:
    """Compile an .h5ad file or AnnData object into a memory-mapped .orrery bundle."""
    return build_bundle(
        source,
        out_dir,
        name=name,
        layouts=layouts,
        spaces=spaces,
        obs=obs,
        gene_index=gene_index,
        gene_source=gene_source,
        build_faiss=faiss,
        workers=workers,
        overwrite=overwrite,
    )


def info(path: str | Path) -> dict[str, Any]:
    """Return metadata summary for an .h5ad file or .orrery bundle."""
    return inspect_source(path)


def serve(
    bundles: str | Path | Bundle | Sequence[str | Path | Bundle],
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    layout: str | None = None,
    color_by: str | None = None,
    space: str | None = None,
    open_browser: bool = False,
    workers: int = 4,
) -> None:
    """Serve one or more prebuilt .orrery bundles."""
    import uvicorn

    items = [bundles] if isinstance(bundles, (str, Path, Bundle)) else list(bundles)
    app = create_app(
        items,
        default_layout=layout,
        default_color_by=color_by,
        default_space=space,
        workers=workers,
    )
    if open_browser:
        url = f"http://{host}:{port}"
        threading.Thread(target=lambda: (time.sleep(0.8), webbrowser.open(url)), daemon=True).start()
    uvicorn.run(app, host=host, port=port, access_log=False, log_level="warning")


def launch(
    source: str | Path | Any,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    layout: str | None = None,
    color_by: str | None = None,
    space: str | None = None,
    open_browser: bool = True,
    cache_dir: str | Path | None = None,
    workers: int = 4,
    name: str | None = None,
    gene_source: str = "auto",
) -> None:
    """Launch Orrery directly on an .h5ad path, .orrery bundle, or in-memory AnnData."""
    if isinstance(source, (str, Path)):
        p = Path(source).resolve()
        if p.is_dir() and (p / "bundle.json").is_file():
            bundle_path = p
        else:
            bundle_path = cache_path_for(p, Path(cache_dir) if cache_dir else None, gene_source=gene_source)
            if not (bundle_path / "bundle.json").is_file():
                build_bundle(p, bundle_path, name=name, gene_source=gene_source, workers=workers)
        serve(
            bundle_path,
            host=host,
            port=port,
            layout=layout,
            color_by=color_by,
            space=space,
            open_browser=open_browser,
            workers=workers,
        )
        return

    with tempfile.TemporaryDirectory(prefix="orrery-mem-") as tmp:
        bundle_path = build_bundle(source, Path(tmp) / "atlas.orrery", name=name, gene_source=gene_source, workers=workers)
        serve(
            bundle_path,
            host=host,
            port=port,
            layout=layout,
            color_by=color_by,
            space=space,
            open_browser=open_browser,
            workers=workers,
        )
