"""Footstep / phase label generation (migrated from Orignal/preprocess_footstep_phase.py).

Port is algorithmically identical (author: Crazii / Xiaofeng), with:
* SciPy compatibility (`scipy.ndimage` namespace, no unused imports)
* outputs written into an output directory instead of next to the source
  BVHs, so the original data stays untouched
* optional clip subsetting for smoke tests

Usage (from Python):
    .venv/Scripts/python.exe -m MyPFNN.preprocess_footstep_phase \
        --clips LocomotionFlat01_000 --out-dir Output/checks/labels
"""

import argparse
from pathlib import Path

import numpy as np

from .motion import Animation, BVH
from .paths import DEFAULT_DATA_ROOT, OUTPUT_DIR, default_clips

to_meters = 5.6444
njoints = 31

lfoot = 4
rfoot = 9
ltoe = 5
rtoe = 10


def compute_labels(bvh_path, out_dir):
    bvh_path = Path(bvh_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = bvh_path.stem

    print("Processing Clip %s" % bvh_path)
    footsteps = []

    # Load data
    anim, names, _ = BVH.load(str(bvh_path))
    anim.offsets *= to_meters
    anim.positions *= to_meters
    global_xforms = Animation.transforms_global(anim)
    global_positions = global_xforms[:, :, :3, 3] / global_xforms[:, :, 3:, 3]
    tlen = len(global_positions)

    AVG_WINDOW = 5
    AVG_RANGE = int((AVG_WINDOW - 1) / 2)

    LR = 0
    for i in range(AVG_RANGE, tlen - AVG_RANGE - 1, 1):
        ACC_EPSILON = 0.175
        MULTIPLIER = 2.875
        LHEEL_SPEED_EPSILON = 0.375
        RHEEL_SPEED_EPSILON = 0.375
        LTOE_SPEED_EPSILON = 0.0875
        RTOE_SPEED_EPSILON = 0.0875

        LFS = np.linalg.norm(global_positions[i, lfoot] - global_positions[i - 1, lfoot])
        LTS = np.linalg.norm(global_positions[i, ltoe] - global_positions[i - 1, ltoe])
        RFS = np.linalg.norm(global_positions[i, rfoot] - global_positions[i - 1, rfoot])
        RTS = np.linalg.norm(global_positions[i, rtoe] - global_positions[i - 1, rtoe])

        if LR != -1:
            OLD_LFS = np.linalg.norm(global_positions[i - 1, lfoot] - global_positions[i - 2, lfoot])
            OLD_LTS = np.linalg.norm(global_positions[i - 1, ltoe] - global_positions[i - 2, ltoe])
            NEW_LFS = np.linalg.norm(global_positions[i + 1, lfoot] - global_positions[i, lfoot])
            NEW_LTS = np.linalg.norm(global_positions[i + 1, ltoe] - global_positions[i, ltoe])

            dLFS = NEW_LFS - LFS
            dLTS = NEW_LTS - LTS
            dOLD_LFS = LFS - OLD_LFS
            dOLD_LTS = LTS - OLD_LTS

            if (LFS < LHEEL_SPEED_EPSILON and LTS < LTOE_SPEED_EPSILON
                or ((LFS < LHEEL_SPEED_EPSILON * MULTIPLIER and LTS < LTOE_SPEED_EPSILON * MULTIPLIER)
                    and ((dLFS >= ACC_EPSILON and dOLD_LFS <= -ACC_EPSILON)
                         or (dLTS >= ACC_EPSILON and dOLD_LTS < -ACC_EPSILON)))):
                if LR == 0:
                    LR = -1
                if len(footsteps) > 0:  # R must start first
                    if LR != -1:
                        LR = -1
                        print("L %d: " % (i))
                        footsteps.append(i)

        elif LR != 1:
            OLD_RFS = np.linalg.norm(global_positions[i - 1, rfoot] - global_positions[i - 2, rfoot])
            OLD_RTS = np.linalg.norm(global_positions[i - 1, rtoe] - global_positions[i - 2, rtoe])
            NEW_RFS = np.linalg.norm(global_positions[i + 1, rfoot] - global_positions[i, rfoot])
            NEW_RTS = np.linalg.norm(global_positions[i + 1, rtoe] - global_positions[i, rtoe])
            dRFS = NEW_RFS - RFS
            dRTS = NEW_RTS - RTS
            dOLD_RFS = RFS - OLD_RFS
            dOLD_RTS = RTS - OLD_RTS

            if (RFS < RHEEL_SPEED_EPSILON and RTS < RTOE_SPEED_EPSILON
                or (RFS < RHEEL_SPEED_EPSILON * MULTIPLIER and RTS < RTOE_SPEED_EPSILON * MULTIPLIER
                    and ((dRFS >= ACC_EPSILON and dOLD_RFS < -ACC_EPSILON)
                         or (dRTS >= ACC_EPSILON and dOLD_RTS < -ACC_EPSILON)))):
                LR = 1
                print("R %d: " % (i))
                footsteps.append(i)

    # Remove redundant frames
    i = 0
    deleted = 0
    while i < len(footsteps):
        c = 0
        while i + c < len(footsteps) - 1 and footsteps[i + c + 1] - footsteps[i + c] <= 5:
            c = c + 1
        if c > 0:
            c = c + 1
        if c % 2 == 1 and deleted > 0:
            i = i + 1

        while i < len(footsteps) - 1 and footsteps[i + 1] - footsteps[i] <= 5:
            del footsteps[i]
            del footsteps[i]
            deleted = deleted + 1
        i = i + 1

    flen = len(footsteps)

    with open(out_dir / (stem + "_footsteps.txt"), "w") as f:
        for i in range(0, int(flen / 2), 1):
            f.writelines("%d %d\n" % (footsteps[i * 2], footsteps[i * 2 + 1]))
        if flen % 2 == 1:
            f.writelines("%d " % footsteps[flen - 1])

    with open(out_dir / (stem + ".phase"), "w") as f:
        for i in range(0, footsteps[0]):
            f.writelines("%f\n" % float(0))

        for i in range(0, flen - 2, 2):
            d = float(footsteps[i + 1] - footsteps[i])
            for j in range(footsteps[i], footsteps[i + 1], 1):
                f.writelines("%f\n" % (float(j - footsteps[i]) / d * 0.5))

            d = float(footsteps[i + 2] - footsteps[i + 1])
            for j in range(footsteps[i + 1], footsteps[i + 2], 1):
                f.writelines("%f\n" % (float(j - footsteps[i + 1]) / d * 0.5 + 0.5))

        if (flen - 3) % 2 == 1:
            d = float(footsteps[flen - 1] - footsteps[flen - 2])
            for j in range(footsteps[flen - 2], footsteps[flen - 1], 1):
                f.writelines("%f\n" % (float(j - footsteps[flen - 2]) / d * 0.5))

        for i in range(footsteps[flen - 1], tlen, 1):
            f.writelines("%f\n" % float(0))

    return footsteps


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--clips", nargs="*", default=None)
    parser.add_argument("--limit-clips", type=int, default=None)
    args = parser.parse_args(argv)

    all_clips = default_clips()
    if args.clips:
        clips = [c for c in all_clips if any(p == c or p in c for p in args.clips)]
    else:
        clips = all_clips
    if args.limit_clips:
        clips = clips[:args.limit_clips]

    out_dir = args.out_dir or (OUTPUT_DIR / "checks" / "labels")
    for clip in clips:
        compute_labels(args.data_root / "animations" / (clip + ".bvh"), out_dir)


if __name__ == "__main__":
    main()
