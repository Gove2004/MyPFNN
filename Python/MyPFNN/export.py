"""Weight export helpers (port of ``save_network`` from train_pfnn.py).

The original writes ``network.npz`` after every chunk and 50 precomputed
phase bins (6 raw float32 files each) into ``demo/network/pfnn``.  This
migration keeps the same file formats but writes them below
``Python/Output/network/pfnn`` so the C++ demo directory stays untouched.
"""

from pathlib import Path

import numpy as np

from .model import NSLICES


def save_network_npz(model, path):
    """Save in the original ``network.npz`` key layout (L000_W, ...)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp.npz")
    np.savez_compressed(str(tmp), **model.original_state_dict())
    # Atomic replace so a killed run never leaves a half-written checkpoint.
    tmp.replace(path)
    return path


def _cubic(y0, y1, y2, y3, mu):
    return ((-0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3) * mu * mu * mu +
            (y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3) * mu * mu +
            (-0.5 * y0 + 0.5 * y2) * mu +
            y1)


def precompute_phase_bins(model, bins=50):
    """Return a list of dicts with W0/W1/W2/b0/b1/b2 for each phase bin."""
    W0 = model.W0.detach().cpu().numpy().astype(np.float64)
    W1 = model.W1.detach().cpu().numpy().astype(np.float64)
    W2 = model.W2.detach().cpu().numpy().astype(np.float64)
    b0 = model.b0.detach().cpu().numpy().astype(np.float64)
    b1 = model.b1.detach().cpu().numpy().astype(np.float64)
    b2 = model.b2.detach().cpu().numpy().astype(np.float64)

    result = []
    for i in range(bins):
        pscale = NSLICES * (float(i) / bins)
        pamount = pscale % 1.0
        pindex_1 = int(pscale) % NSLICES
        pindex_0 = (pindex_1 - 1) % NSLICES
        pindex_2 = (pindex_1 + 1) % NSLICES
        pindex_3 = (pindex_1 + 2) % NSLICES

        result.append({
            "W0": _cubic(W0[pindex_0], W0[pindex_1], W0[pindex_2], W0[pindex_3], pamount),
            "W1": _cubic(W1[pindex_0], W1[pindex_1], W1[pindex_2], W1[pindex_3], pamount),
            "W2": _cubic(W2[pindex_0], W2[pindex_1], W2[pindex_2], W2[pindex_3], pamount),
            "b0": _cubic(b0[pindex_0], b0[pindex_1], b0[pindex_2], b0[pindex_3], pamount),
            "b1": _cubic(b1[pindex_0], b1[pindex_1], b1[pindex_2], b1[pindex_3], pamount),
            "b2": _cubic(b2[pindex_0], b2[pindex_1], b2[pindex_2], b2[pindex_3], pamount),
        })
    return result


def save_phase_bins(model, out_dir, bins=50):
    """Write W0_000.bin ... b2_049.bin exactly as the original save_network."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, arrays in enumerate(precompute_phase_bins(model, bins)):
        for name, value in arrays.items():
            value.astype(np.float32).tofile(str(out_dir / ("%s_%03i.bin" % (name, i))))
    return out_dir
