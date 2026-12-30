"""Pre-encoded dense tile packet cache for sub-10ms CPU tile serving."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from .pyramid import LEAF, ZMAX, Atlas

FORMAT = 1
ABSENT = object()


def _dense_tiles(a: Atlas):
    stack = [(0, 0, 0)]
    while stack:
        z, x, y = stack.pop()
        lo, hi = a.interval(z, x, y)
        if hi - lo <= LEAF:
            continue
        mass = hi - lo if a.weights is None else int(a.weights[a.order[lo:hi]].sum())
        yield z, x, y, mass
        if z < ZMAX:
            stack.extend((z + 1, x * 2 + i, y * 2 + j) for i in (1, 0) for j in (1, 0))


def _variants(z: int):
    yield -1, False
    if z >= 5:
        yield -1, True
    for tier in range(4):
        yield tier, True


def build_layer(a: Atlas, by: str) -> str:
    from . import texture

    file = a.root / f"{by}.packets"
    info = a.root / f"{by}.packet-index"
    tmp = file.with_suffix(".writing")
    index = []
    with tmp.open("wb") as f:
        for z, x, y, mass in _dense_tiles(a):
            offsets: dict[bytes, list[int]] = {}
            frames = []
            drawn: dict = {}  # every variant encodes the same aggregated points
            for tier, uniform in _variants(z):
                p = texture.compose(a, by, z, x, y, tier=tier, uniform=uniform, drawn=drawn)
                if p is None:
                    frames.append(None)
                    continue
                _, _, _, represented, length = texture.HEADER.unpack_from(p)
                if represented != mass or len(p) != texture.HEADER.size + length:
                    raise ValueError(f"Inconsistent packet at {(by, z, x, y, tier)}")
                if p not in offsets:
                    offsets[p] = [f.tell(), len(p)]
                    f.write(p)
                frames.append(offsets[p])
            index.append([z, x, y, *frames])
        size = f.tell()
    meta = {"format": FORMAT, "rev": a.rev, "by": by, "size": size, "index": index}
    tmp.replace(file)
    tmp_info = info.with_suffix(".writing")
    tmp_info.write_text(json.dumps(meta, separators=(",", ":")))
    tmp_info.replace(info)
    return by


def build(a: Atlas, layers: list[str] | None = None, workers: int = 1) -> dict:
    keys = list(layers) if layers is not None else [a.default]
    if workers > 1 and len(keys) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(keys))) as pool:
            built = list(pool.map(lambda k: build_layer(a, k), keys))
    else:
        built = [build_layer(a, k) for k in keys]
    return {"format": FORMAT, "layers": built}


@lru_cache(maxsize=32)
def _open(root_str: str, rev: str, by: str):
    root = Path(root_str)
    m = json.loads((root / f"{by}.packet-index").read_text())
    if m["size"] == 0:
        data = np.empty(0, dtype=np.uint8)
    else:
        data = np.memmap(root / f"{by}.packets", mode="r", dtype=np.uint8)
    if (m["format"], m["rev"], m["by"], m["size"]) != (FORMAT, rev, by, len(data)):
        raise ValueError("Packed rendering does not match this map")
    lookup = {}
    for z, x, y, *frames in m["index"]:
        for (tier, uniform), loc in zip(_variants(z), frames):
            lookup[(z, x, y, tier, uniform)] = loc
    return data, lookup


def get(a: Atlas, by: str, z: int, x: int, y: int, tier: int, uniform: bool):
    info = a.meta.get("packets")
    if not info or info.get("format") != FORMAT or by not in info.get("layers", []):
        return ABSENT
    data, index = _open(str(a.root), a.rev, by)
    loc = index.get((z, x, y, tier, uniform), ABSENT)
    if loc is ABSENT or loc is None:
        return loc
    start, n = loc
    return data[start : start + n].tobytes()
