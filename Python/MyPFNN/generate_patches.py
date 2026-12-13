"""Terrain patch database generation (migrated from Orignal/generate_patches.py).

Algorithm is unchanged.  Only the SciPy API was updated:
`scipy.ndimage.interpolation.shift/rotate` -> `scipy.ndimage.shift/rotate`
(same functions, old namespace removed in SciPy >= 1.10) and the unused
`scipy.misc` import was dropped.

Usage (from Python):
    .venv/Scripts/python.exe -m MyPFNN.generate_patches
    .venv/Scripts/python.exe -m MyPFNN.generate_patches \
        --limit-per-map 50 --out Output/checks/patches_smoke/patches.npz
"""

import argparse
from pathlib import Path

import numpy as np
import scipy.ndimage as ndimage

from .paths import DEFAULT_DATA_ROOT, DEFAULT_PATCHES_PATH


def build_patches(heightmap_files, size=128, sparsity=15, seed=2,
                  limit_per_map=None, verbose=True):
    """Return (X, C) with X (N, size, size) float32 and C (N, 4) float32."""
    np.random.seed(seed)

    X, C = [], []

    for fi, filename in enumerate(heightmap_files):
        H = np.loadtxt(str(filename))
        nsamples = (H.shape[0] * H.shape[1]) // (sparsity * sparsity)
        if limit_per_map is not None:
            nsamples = min(nsamples, int(limit_per_map))

        if verbose:
            print("Processing %s (%i x %i) %i [%i]" %
                  (filename, H.shape[0], H.shape[1], len(X), nsamples))

        for si in range(nsamples):
            # Random location / rotation (original RNG usage preserved)
            xi = np.random.randint(-size, H.shape[0] - size)
            yi = np.random.randint(-size, H.shape[1] - size)
            r = np.degrees(np.random.uniform(-np.pi / 2, np.pi / 2))

            # Find patch
            S = ndimage.shift(H, (xi, yi), mode="reflect")[:size * 2, :size * 2]
            S = S[::-1, :] if np.random.uniform() > 0.5 else S
            S = S[:, ::-1] if np.random.uniform() > 0.5 else S
            S = ndimage.rotate(S, r, reshape=False, mode="reflect")

            # Extract patch area
            P = S[size // 2:size + size // 2, size // 2:size + size // 2]

            # Subtract mean value
            P -= P.mean()

            # Discard if height difference is too high
            if np.any(abs(P) > 50):
                continue

            X.append(P)
            C.append(np.array([fi, xi, yi, r]))

    X = np.array(X).astype(np.float32)
    C = np.array(C).astype(np.float32)
    return X, C


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_PATCHES_PATH)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--sparsity", type=int, default=15)
    parser.add_argument("--limit-per-map", type=int, default=None,
                        help="debug: cap samples per heightmap")
    args = parser.parse_args(argv)

    heightmaps = sorted((args.data_root / "heightmaps").glob("hmap_*_smooth.txt"))
    if not heightmaps:
        raise SystemExit("no heightmaps found under %s" % (args.data_root / "heightmaps"))

    X, C = build_patches(heightmaps, size=args.size, sparsity=args.sparsity,
                         seed=args.seed, limit_per_map=args.limit_per_map)

    print(X.shape, C.shape)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, X=X, C=C)
    print("saved", args.out)


if __name__ == "__main__":
    main()
