"""Database loading, statistics and normalisation.

Stats follow the original ``train_pfnn.py`` block-for-block (masking of
trajectory / joint / terrain stds).  The original hard-codes
``w = (60*2)//10 = 12``; here ``w`` is derived from the feature width and
verified.

Scalability additions (results unchanged within float rounding):

* a ``<database>_npy/`` sidecar (Xun.npy / Yun.npy / Pun.npy) written by
  ``generate_database --keep-npy`` is memmapped, so a 13 GB database does not
  have to sit in RAM;
* mean/std for very large arrays is accumulated in row blocks in float64
  (numpy's ``np.std`` would allocate a full-size temporary).
"""

from pathlib import Path

import numpy as np

from . import skeletondef as skd

TRAJECTORY_GAITS = 6          # stand/walk/jog-run/crouch-crawl/jump/unknown
TERRAIN_DIM = 36

# Arrays up to this size use the literal original X.mean()/X.std() path.
_STREAM_STATS_BYTES = 512 * 1024 * 1024


def load_database(path):
    """Return (X, Y, P) float32 arrays (memmapped when a sidecar exists)."""
    path = Path(path)
    npy_dir = path.parent / (path.stem + "_npy")
    if (npy_dir / "Xun.npy").exists():
        X = np.load(str(npy_dir / "Xun.npy"), mmap_mode="r")
        Y = np.load(str(npy_dir / "Yun.npy"), mmap_mode="r")
        P = np.load(str(npy_dir / "Pun.npy"), mmap_mode="r")
        return X, Y, P
    with np.load(str(path)) as database:
        # np.asarray avoids the full-size copy that .astype() would make.
        X = np.asarray(database["Xun"], dtype=np.float32)
        Y = np.asarray(database["Yun"], dtype=np.float32)
        P = np.asarray(database["Pun"], dtype=np.float32)
    return X, Y, P


def mean_std(A, block_rows=131072):
    """Mean/std per column, block-wise for huge arrays (same result)."""
    if A.nbytes <= _STREAM_STATS_BYTES:
        return A.mean(axis=0), A.std(axis=0)

    n = len(A)
    total = np.zeros(A.shape[1], np.float64)
    total_sq = np.zeros(A.shape[1], np.float64)
    for s in range(0, n, block_rows):
        b = np.asarray(A[s:s + block_rows], dtype=np.float64)
        total += b.sum(axis=0)
        total_sq += np.einsum("ij,ij->j", b, b)
    mean = total / n
    var = np.maximum(total_sq / n - mean * mean, 0.0)
    return mean.astype(np.float32), np.sqrt(var).astype(np.float32)


def trajectory_width(input_dim, joint_num=skd.JOINT_NUM):
    """Recover ``w`` from the feature dimension and verify the layout."""
    w = (int(input_dim) - joint_num * 3 * 2 - TERRAIN_DIM) // 10
    expected = w * 10 + joint_num * 3 * 2 + TERRAIN_DIM
    if expected != int(input_dim):
        raise ValueError("unexpected feature width %d (w=%d, joints=%d)"
                         % (input_dim, w, joint_num))
    return w


def compute_normalisation(X, Y, joint_num=skd.JOINT_NUM, verbose=True):
    """Compute Xmean/Xstd/Ymean/Ystd with the original masking scheme."""
    Xmean, Xstd = mean_std(X)
    Ymean, Ystd = mean_std(Y)

    j = int(joint_num)
    w = trajectory_width(X.shape[1], j)

    # --- input std -----------------------------------------------------
    Xstd[w * 0:w * 1] = Xstd[w * 0:w * 1].mean()   # Trajectory Past Positions
    Xstd[w * 1:w * 2] = Xstd[w * 1:w * 2].mean()   # Trajectory Future Positions
    Xstd[w * 2:w * 3] = Xstd[w * 2:w * 3].mean()   # Trajectory Past Directions
    Xstd[w * 3:w * 4] = Xstd[w * 3:w * 4].mean()   # Trajectory Future Directions
    Xstd[w * 4:w * 10] = Xstd[w * 4:w * 10].mean()  # Trajectory Gait

    joint_weights = np.array(skd.JOINT_WEIGHTS).repeat(3)
    Xstd[w * 10 + j * 3 * 0:w * 10 + j * 3 * 1] = \
        Xstd[w * 10 + j * 3 * 0:w * 10 + j * 3 * 1].mean() / (joint_weights * 0.1)
    Xstd[w * 10 + j * 3 * 1:w * 10 + j * 3 * 2] = \
        Xstd[w * 10 + j * 3 * 1:w * 10 + j * 3 * 2].mean() / (joint_weights * 0.1)
    Xstd[w * 10 + j * 3 * 2:] = Xstd[w * 10 + j * 3 * 2:].mean()  # Terrain

    # --- output std ----------------------------------------------------
    Ystd[0:2] = Ystd[0:2].mean()        # Translational Velocity
    Ystd[2:3] = Ystd[2:3].mean()        # Rotational Velocity
    Ystd[3:4] = Ystd[3:4].mean()        # Change in Phase
    Ystd[4:8] = Ystd[4:8].mean()        # Contacts

    Ystd[8 + w * 0:8 + w * 1] = Ystd[8 + w * 0:8 + w * 1].mean()
    Ystd[8 + w * 1:8 + w * 2] = Ystd[8 + w * 1:8 + w * 2].mean()

    Ystd[8 + w * 2 + j * 3 * 0:8 + w * 2 + j * 3 * 1] = \
        Ystd[8 + w * 2 + j * 3 * 0:8 + w * 2 + j * 3 * 1].mean()
    Ystd[8 + w * 2 + j * 3 * 1:8 + w * 2 + j * 3 * 2] = \
        Ystd[8 + w * 2 + j * 3 * 1:8 + w * 2 + j * 3 * 2].mean()
    Ystd[8 + w * 2 + j * 3 * 2:8 + w * 2 + j * 3 * 3] = \
        Ystd[8 + w * 2 + j * 3 * 2:8 + w * 2 + j * 3 * 3].mean()

    # The original would divide by zero on degenerate databases (e.g. a
    # single flat clip with no terrain variation).  Guard, and tell the user
    # to use more clips -- on the full 80-clip database this never triggers.
    for name, arr in (("Xstd", Xstd), ("Ystd", Ystd)):
        zeros = np.where(arr == 0)[0]
        if len(zeros):
            if verbose:
                print("WARNING: %s has %d zero entries %s; using 1.0"
                      % (name, len(zeros), zeros[:10]))
            arr[zeros] = 1.0

    return (Xmean.astype(np.float32), Xstd.astype(np.float32),
            Ymean.astype(np.float32), Ystd.astype(np.float32))


def normalise(X, Y, Xmean, Xstd, Ymean, Ystd):
    """Apply ``(X - mean) / std`` exactly like the original script."""
    Xn = ((X - Xmean) / Xstd).astype(np.float32)
    Yn = ((Y - Ymean) / Ystd).astype(np.float32)
    return Xn, Yn


def check_finite(*arrays):
    """Return the name of the first non-finite array, or None."""
    for name, a in arrays:
        if not np.isfinite(a).all():
            return name
    return None


def check_finite_chunked(*arrays, block_rows=262144):
    """Like check_finite, but reads huge (memmapped) arrays in blocks."""
    for name, a in arrays:
        for s in range(0, len(a), block_rows):
            if not np.isfinite(a[s:s + block_rows]).all():
                return name
    return None


def save_norm_npz(path, Xmean, Xstd, Ymean, Ystd):
    np.savez(str(path), Xmean=Xmean, Xstd=Xstd, Ymean=Ymean, Ystd=Ystd)


def save_norm_bins(out_dir, Xmean, Xstd, Ymean, Ystd):
    """Write the demo-format float32 .bin files (Xmean.bin etc.)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    Xmean.astype(np.float32).tofile(str(out_dir / "Xmean.bin"))
    Ymean.astype(np.float32).tofile(str(out_dir / "Ymean.bin"))
    Xstd.astype(np.float32).tofile(str(out_dir / "Xstd.bin"))
    Ystd.astype(np.float32).tofile(str(out_dir / "Ystd.bin"))
