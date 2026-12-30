#!/usr/bin/env python3
"""Fast one-pass ink reading of a flattened surface volume.

    python read_ink.py surface.zarr model.pth ink.tif --overlap 0.5 --direction both

Input : a surface volume with axes (layers, height, width), uint8, at about 9.4 um: a Zarr array, a Zarr group
        (level --level is read), a .npy file or a multi-page .tif.
Output: an 8-bit TIFF, 0 to 255 = ink score 0 to 1; 0 where there is no papyrus. With --direction both, two files are
        written: one per layer order (_forward, _reverse). Keep the one where letters appear.

Works with checkpoints that share the reader-v3 architecture. The network comes from the `vesuvius` package of
https://github.com/ScrollPrize/villa (MIT). Also needs torch, numpy, tifffile, and zarr for Zarr input.
MIT licence.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

LAYERS, TILE = 17, 384


def open_volume(path, level):
    """Return an array-like with axes (layers, height, width). Zarr input is read piece by piece."""
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path, mmap_mode="r")
    if path.suffix in (".tif", ".tiff"):
        import tifffile
        return tifffile.imread(path)
    import zarr
    z = zarr.open(str(path), mode="r")
    return z if hasattr(z, "shape") else z[level]


def load_model(path, device):
    from vesuvius.ink_detection.models import checkpoint as C
    from vesuvius.ink_detection.models.model import make_model
    saved = C.load_checkpoint(path)
    _, weights = C.select_inference_weights(saved, source=path)
    try:
        config = C.config_from_checkpoint(saved, source=path, for_inference=True)
    except TypeError:                                                   # villa without pull request 2802
        config = C.config_from_checkpoint(saved, source=path)
    model = make_model(config)
    model.load_state_dict({k.removeprefix("module."): v for k, v in weights.items()})
    return model.to(device).eval()


def normalise(tile):
    """Robust normalisation of a uint8 tile: clip to percentiles 1-99, then (x - median) / (1.4826 * MAD).

    Same result as the official code. A uint8 tile has only 256 values, so a histogram gives exact percentiles
    without sorting the tile, and the result is a lookup table applied on the GPU.
    """
    counts = torch.bincount(tile.flatten().int(), minlength=256).double()
    values = torch.arange(256, device=tile.device).double()

    def percentile(cumulative, sorted_values, p):
        rank = (cumulative[-1] - 1) * p
        low, high = (sorted_values[torch.searchsorted(cumulative, r + 1)] for r in (rank.floor(), rank.ceil()))
        return low + (high - low) * (rank - rank.floor())

    total = counts.cumsum(0)
    clipped = values.clamp(percentile(total, values, 0.01), percentile(total, values, 0.99))
    median = percentile(total, clipped, 0.5)
    distance = (clipped - median).abs()
    order = distance.argsort()
    mad = percentile(counts[order].cumsum(0), distance[order], 0.5)
    return ((clipped - median) / (1.4826 * mad + 1e-6)).float()[tile.int()]


def starts(length, stride):
    return sorted({*range(0, length - TILE, stride), length - TILE})


@torch.inference_mode()
def read(model, volume, overlap=0.5, batch=1, reverse=False, device="cuda", progress=False):
    """Read a (layers, height, width) volume in one pass. Returns a float32 ink map, 0 to 1."""
    depth, height, width = volume.shape
    if depth < LAYERS or height < TILE or width < TILE:
        raise SystemExit(f"volume {volume.shape} is smaller than one tile ({LAYERS}, {TILE}, {TILE})")
    if volume.dtype != np.uint8:
        raise SystemExit(f"expected uint8 data, got {volume.dtype}")
    first = depth // 2 - LAYERS // 2                                    # centre layers, as in the official code
    stride = max(8, round(TILE * (1 - overlap) / 8) * 8)
    hann = torch.hann_window(TILE + 2, periodic=False, device=device)[1:-1]
    window = torch.outer(hann, hann).cpu()
    total, weight = torch.zeros(height, width), torch.full((height, width), 1e-6)
    rows = starts(height, stride)
    for n, y in enumerate(rows):
        strip = np.asarray(volume[first:first + LAYERS, y:y + TILE])
        strip = torch.from_numpy(np.ascontiguousarray(strip[::-1] if reverse else strip)).to(device)
        columns = [x for x in starts(width, stride) if (strip[:, :, x:x + TILE] > 0).float().mean() > 0.5]
        for i in range(0, len(columns), batch):
            part = columns[i:i + batch]
            tiles = torch.stack([normalise(strip[:, :, x:x + TILE]) for x in part])[:, None]
            with torch.autocast(device.split(":")[0], torch.bfloat16):
                out = model(tiles)
            out = out["ink"] if isinstance(out, dict) else out
            out = out[0] if isinstance(out, (list, tuple)) else out
            ink = torch.sigmoid(out.reshape(len(part), TILE, TILE).float()).cpu()
            for x, tile in zip(part, ink):
                total[y:y + TILE, x:x + TILE] += tile * window
                weight[y:y + TILE, x:x + TILE] += window
        if progress:
            print(f"\rrow {n + 1}/{len(rows)}", end="", flush=True)
    if progress:
        print()
    return (total / weight).numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("volume")
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--overlap", type=float, default=0.5, help="0.5 = precise (default), 0.15 = about 3 times faster")
    p.add_argument("--direction", choices=("forward", "reverse", "both"), default="forward", help="layer order")
    p.add_argument("--batch", type=int, default=1, help="tiles per GPU call (3 fits in 6 GB)")
    p.add_argument("--level", default="0", help="level to read in a Zarr group")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if not 0 <= a.overlap < 1:
        p.error("--overlap must be at least 0 and below 1")
    if a.batch < 1:
        p.error("--batch must be at least 1")
    import tifffile
    volume, model = open_volume(a.volume, a.level), load_model(a.model, a.device)
    for d in ("forward", "reverse") if a.direction == "both" else (a.direction,):
        start = time.time()
        ink = read(model, volume, a.overlap, a.batch, d == "reverse", a.device, progress=True)
        out = a.output.with_name(f"{a.output.stem}_{d}{a.output.suffix}") if a.direction == "both" else a.output
        tifffile.imwrite(out, (ink * 255).round().astype(np.uint8), compression="zlib")
        print(f"{out}  {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
