"""Export a trained PFNN to the self-contained runtime format used by the
Unity 6 demo.

The Unity demo does not read ``network.npz`` or 300 individual ``*.bin``
files.  It reads one little-endian blob holding the four raw expert slices,
plus a small manifest (normalisation, joint hierarchy, rest pose) and a
reference input/output set used by the editor validation runner.  The 50
runtime phase bins are baked in memory from the four slices when the demo
loads, by ``PfnnModelData.BakeBins``.

Usage (from ``Python``):

    .venv/Scripts/python.exe -m MyPFNN.export_unity \
        --network Output/network/pfnn/network.npz \
        --norm Output/network/pfnn/norm.npz \
        --out ../Assets/StreamingAssets/PFNN

Packing layout of ``pfnn_runtime.bin`` (all values little-endian)::

    int32   magic      0x50464E4E ("PFNN")
    int32   version    3
    int32   bins       50
    int32   xdim       342
    int32   hdim       512
    int32   ydim       311
    int32   slices     4
    float32 xmean[xdim]
    float32 xstd[xdim]
    float32 ymean[ydim]
    float32 ystd[ydim]
    repeat slices times, in this order:
        float32 W0[hdim * xdim]
        float32 b0[hdim]
        float32 W1[hdim * hdim]
        float32 b1[hdim]
        float32 W2[ydim * hdim]
        float32 b2[ydim]

Rows are stored C-order: ``W0[row, col]`` with ``col`` the input feature.

Baking the bins at load time instead of shipping them costs one cubic
evaluation per weight at startup and keeps the shipped blob at ~9.6 MB
instead of ~120 MB.  The baked values are bit-identical to those of
``phase_bins`` because both evaluate the same float64 cubic expression and
round once to float32; ``_cubic`` below is the reference for that order of
operations.
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import List

import numpy as np

from .paths import (DEFAULT_NETWORK_DIR, DEFAULT_VALIDATION_DATABASE_PATH,
                    OUTPUT_DIR)

NSLICES = 4
BINS = 50
XDIM = 342
HDIM = 512
YDIM = 311
PHASE_INDEX = 3
UNIT_SCALE = 100.0

# Network joint order, hierarchy and the original demo's rest pose (metres,
# relative to the character root at ground level).  Extracted from
# ``Demo_Original.unity`` (Actor bone order); the values also match
# ``pfnn/skeletondef.py``.
JOINT_NAMES = [
    "Hips", "LHipJoint", "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
    "RHipJoint", "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase",
    "LowerBack", "Spine", "Spine1", "Neck", "Neck1", "Head",
    "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
    "LeftFingerBase", "LeftHandIndex1", "LThumb",
    "RightShoulder", "RightArm", "RightForeArm", "RightHand",
    "RightFingerBase", "RightHandIndex1", "RThumb",
]

JOINT_PARENTS = [
    -1, 0, 1, 2, 3, 4, 0, 6, 7, 8, 9, 0, 11, 12, 13, 14, 15,
    13, 17, 18, 19, 20, 21, 20, 13, 24, 25, 26, 27, 28, 27,
]

# World positions of the original scene's J1..J31 at load, extracted from
# Demo_Original.unity.  Character root is at the origin, so these are also
# the offsets from the character root.
REST_POSE = [
    [-0.00146, 0.98442, 0.00097],
    [-0.00146, 0.98442, 0.00097],
    [0.08303, 0.87775, 0.00263],
    [0.13076, 0.47537, 0.01036],
    [0.11829, 0.06942, -0.10543],
    [0.16390, 0.02347, 0.00972],
    [0.00098, 0.98442, 0.00006],
    [-0.08716, 0.88535, 0.00597],
    [-0.10377, 0.47836, 0.04247],
    [-0.07660, 0.07035, -0.06453],
    [-0.11290, 0.03001, 0.05820],
    [0.00237, 0.98442, 0.00372],
    [-0.00723, 1.09869, 0.01430],
    [-0.01423, 1.19749, 0.07210],
    [-0.01423, 1.19749, 0.07210],
    [-0.01330, 1.29423, 0.04871],
    [-0.01036, 1.39340, 0.04016],
    [-0.01423, 1.19749, 0.07210],
    [0.13320, 1.25324, -0.05344],
    [0.20750, 0.98211, -0.05608],
    [0.21782, 0.81178, 0.02238],
    [0.21782, 0.81178, 0.02238],
    [0.22677, 0.77523, 0.03612],
    [0.21782, 0.81178, 0.02238],
    [-0.01423, 1.19749, 0.07210],
    [-0.14299, 1.25869, -0.05888],
    [-0.21518, 0.97472, -0.05502],
    [-0.22095, 0.79309, 0.01131],
    [-0.22095, 0.79309, 0.01131],
    [-0.22550, 0.76010, 0.02090],
    [-0.22095, 0.79309, 0.01131],
]


def _cubic(y0, y1, y2, y3, mu):
    return ((-0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3) * mu * mu * mu +
            (y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3) * mu * mu +
            (-0.5 * y0 + 0.5 * y2) * mu +
            y1)


def phase_bins(network: dict) -> List[dict]:
    """50 bins of mixed parameters, exactly like MyPFNN.export.save_phase_bins.

    Only used to produce ``pfnn_reference.bin``; the runtime bakes the same
    numbers on load from the raw slices.
    """
    W0 = np.asarray(network["L000_W"], dtype=np.float64)
    W1 = np.asarray(network["L001_W"], dtype=np.float64)
    W2 = np.asarray(network["L002_W"], dtype=np.float64)
    b0 = np.asarray(network["L003_b"], dtype=np.float64)
    b1 = np.asarray(network["L004_b"], dtype=np.float64)
    b2 = np.asarray(network["L005_b"], dtype=np.float64)

    out = []
    for i in range(BINS):
        pscale = NSLICES * (float(i) / BINS)
        mu = pscale % 1.0
        k1 = int(pscale) % NSLICES
        k0, k2, k3 = (k1 - 1) % NSLICES, (k1 + 1) % NSLICES, (k1 + 2) % NSLICES
        out.append({
            "W0": _cubic(W0[k0], W0[k1], W0[k2], W0[k3], mu).astype(np.float32),
            "W1": _cubic(W1[k0], W1[k1], W1[k2], W1[k3], mu).astype(np.float32),
            "W2": _cubic(W2[k0], W2[k1], W2[k2], W2[k3], mu).astype(np.float32),
            "b0": _cubic(b0[k0], b0[k1], b0[k2], b0[k3], mu).astype(np.float32),
            "b1": _cubic(b1[k0], b1[k1], b1[k2], b1[k3], mu).astype(np.float32),
            "b2": _cubic(b2[k0], b2[k1], b2[k2], b2[k3], mu).astype(np.float32),
        })
    return out


def _elu(a):
    return np.where(a > 0, a, np.expm1(np.minimum(a, 0.0)))


def infer_reference(x, phase, bins, xmean, xstd, ymean, ystd):
    """Nearest-bin inference matching the Unity runtime (float64 reference)."""
    b = int(min(BINS - 1, max(0, np.floor(float(phase) * BINS))))
    nx = (np.asarray(x, dtype=np.float64) - xmean) / xstd
    h0 = bins[b]["W0"].astype(np.float64) @ nx + bins[b]["b0"]
    h1 = _elu(h0)
    h2 = bins[b]["W1"].astype(np.float64) @ h1 + bins[b]["b1"]
    h3 = _elu(h2)
    y = bins[b]["W2"].astype(np.float64) @ h3 + bins[b]["b2"]
    return y * ystd + ymean


SLICE_KEYS = ("W0", "b0", "W1", "b1", "W2", "b2")


def write_runtime_bin(path, slices, xmean, xstd, ymean, ystd):
    path = Path(path)
    with path.open("wb") as f:
        np.array([0x50464E4E, 3, BINS, XDIM, HDIM, YDIM, NSLICES],
                 dtype="<i4").tofile(f)
        np.asarray(xmean, dtype="<f4").tofile(f)
        np.asarray(xstd, dtype="<f4").tofile(f)
        np.asarray(ymean, dtype="<f4").tofile(f)
        np.asarray(ystd, dtype="<f4").tofile(f)
        for i in range(NSLICES):
            for key in SLICE_KEYS:
                np.asarray(slices[key][i], dtype="<f4").tofile(f)
    return path


def _bin_center(phase):
    """Snap a phase to the centre of its nearest-lookup bin so that float32
    serialisation cannot move the reference onto an adjacent bin."""
    b = int(min(BINS - 1, max(0, np.floor(float(phase) * BINS))))
    return (b + 0.5) / BINS


def write_reference(path, bins, xmean, xstd, ymean, ystd, db_path):
    """Cases: 50 synthetic (one per bin, x == Xmean) + 8 database rows."""
    rng = np.random.RandomState(7)
    cases = []
    for b in range(BINS):
        phase = (b + 0.5) / BINS
        x = np.asarray(xmean, dtype=np.float32)
        y = infer_reference(x, phase, bins, xmean, xstd, ymean, ystd)
        cases.append((phase, x, y))

    if db_path is not None and Path(db_path).exists():
        db = np.load(str(db_path))
        X, P = db["Xun"], db["Pun"]
        idx = np.unique(np.linspace(0, len(P) - 1, 8).astype(int))
        for i in idx:
            x = np.asarray(X[i], dtype=np.float32)
            phase = _bin_center(P[i])
            y = infer_reference(x, phase, bins, xmean, xstd, ymean, ystd)
            cases.append((phase, x, y))
    else:
        # Deterministic synthetic rows when the validation DB is absent.
        for k in range(8):
            x = np.asarray(xmean, dtype=np.float32) + rng.randn(XDIM) * 0.5
            phase = _bin_center(rng.rand())
            y = infer_reference(x, phase, bins, xmean, xstd, ymean, ystd)
            cases.append((phase, x, y))

    path = Path(path)
    with path.open("wb") as f:
        np.array([0x50524D31, 1, len(cases), XDIM, YDIM],
                 dtype="<i4").tofile(f)
        for phase, x, y in cases:
            np.array([phase], dtype="<f4").tofile(f)
            np.asarray(x, dtype="<f4").tofile(f)
            np.asarray(y, dtype="<f4").tofile(f)
    return path, len(cases)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--network", type=Path,
                    default=DEFAULT_NETWORK_DIR / "network.npz")
    ap.add_argument("--norm", type=Path,
                    default=DEFAULT_NETWORK_DIR / "norm.npz")
    ap.add_argument("--database", type=Path,
                    default=DEFAULT_VALIDATION_DATABASE_PATH)
    ap.add_argument("--out", type=Path, default=OUTPUT_DIR / "unity")
    args = ap.parse_args(argv)

    net = np.load(str(args.network))
    norm = np.load(str(args.norm))
    xmean = np.asarray(norm["Xmean"], dtype=np.float32)
    xstd = np.asarray(norm["Xstd"], dtype=np.float32)
    ymean = np.asarray(norm["Ymean"], dtype=np.float32)
    ystd = np.asarray(norm["Ystd"], dtype=np.float32)
    assert xmean.shape == (XDIM,) and xstd.shape == (XDIM,)
    assert ymean.shape == (YDIM,) and ystd.shape == (YDIM,)
    assert net["L000_W"].shape == (NSLICES, HDIM, XDIM)
    assert net["L001_W"].shape == (NSLICES, HDIM, HDIM)
    assert net["L002_W"].shape == (NSLICES, YDIM, HDIM)

    expert = {"W0": net["L000_W"], "W1": net["L001_W"], "W2": net["L002_W"],
              "b0": net["L003_b"], "b1": net["L004_b"], "b2": net["L005_b"]}

    args.out.mkdir(parents=True, exist_ok=True)
    runtime = write_runtime_bin(args.out / "pfnn_runtime.bin", expert,
                                xmean, xstd, ymean, ystd)
    bins = phase_bins({k: net[k] for k in
                       ("L000_W", "L001_W", "L002_W",
                        "L003_b", "L004_b", "L005_b")})
    reference, ncases = write_reference(
        args.out / "pfnn_reference.bin", bins, xmean, xstd, ymean, ystd,
        args.database)

    manifest = {
        "format": 3,
        "network": {
            "source": str(args.network),
            "bins": BINS,
            "slices": NSLICES,
            "xdim": XDIM,
            "hdim": HDIM,
            "ydim": YDIM,
            "phase_index": PHASE_INDEX,
            "unit_scale": UNIT_SCALE,
            "note": "4 raw expert slices; 50 uniform phase bins baked in "
                    "memory on load by cubic parameter mixing; nearest-bin "
                    "lookup at runtime",
        },
        "normalisation": {
            "xmean": [float(v) for v in xmean],
            "xstd": [float(v) for v in xstd],
            "ymean": [float(v) for v in ymean],
            "ystd": [float(v) for v in ystd],
        },
        "joints": {
            "count": len(JOINT_NAMES),
            "names": JOINT_NAMES,
            "parents": JOINT_PARENTS,
            "rest_pose": REST_POSE,
            "rest_pose_flat": [float(v) for row in REST_POSE for v in row],
        },
        "files": {
            "pfnn_runtime.bin": {
                "bytes": runtime.stat().st_size,
                "sha256": _sha256(runtime),
            },
            "pfnn_reference.bin": {
                "bytes": reference.stat().st_size,
                "cases": ncases,
                "sha256": _sha256(reference),
            },
        },
    }
    manifest_path = args.out / "pfnn_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("wrote", runtime, "(%.1f MB)" % (runtime.stat().st_size / 1e6))
    print("wrote", reference, "(%d cases)" % ncases)
    print("wrote", manifest_path)
    print("runtime sha256", manifest["files"]["pfnn_runtime.bin"]["sha256"])


if __name__ == "__main__":
    main()
