"""Gait label generation (migrated from Orignal/gait_v3.py).

The original used pandas DataFrames purely as an 8-column float table.  This
port reproduces the same segment logic with NumPy and writes the identical
space-separated, 5-decimal format, avoiding the extra pandas dependency.
Outputs go to a user-specified directory; the original anim data is untouched.

Notes reproduced from the original:
* only base clips are converted; the same table is written to both
  `<clip>.gait` and `<clip>_mirror.gait` (the shipped mirror .gait files are
  byte-identical to their base counterparts)
* `WalkingUpSteps10_000_gait.txt` has a special scol-index adjustment.

Usage (from Python):
    .venv/Scripts/python.exe -m MyPFNN.gait_v3 --clips LocomotionFlat01_000 \
        --out-dir Output/checks/labels
"""

import argparse
import re
from pathlib import Path

import numpy as np

from .paths import DEFAULT_DATA_ROOT, OUTPUT_DIR, default_clips

COLUMNS = ["stand", "walk", "jog", "run", "crouch", "jump", "crawl", "unknown"]
FEATURE_ORDER = {"stand": 1, "walk": 2, "jog": 4, "run": 5,
                 "crouch": 6, "jump": 7, "crawl": 8}


def parse_gait_txt(txt_path):
    list1, list2, list3, list4 = [], [], [], []
    with open(txt_path) as f:
        for line in f.readlines():
            if line and line[0].isdigit():
                if line.endswith("scol\n") or line.endswith("ecol\n") or line.endswith("ecol"):
                    list4 += re.findall(r"\d+", line)
                    list3 += re.findall(r"[a-z]+", line)
                else:
                    list2 += re.findall(r"\d+", line)
                    list1 += re.findall(r"[a-z]+", line)
    return list1, list2, list3, list4


def frame_count(bvh_path):
    with open(bvh_path) as f:
        for line in f.readlines():
            if line.startswith("Frames"):
                return int(re.split(r": |:\t", line)[1])
    raise ValueError("no Frames line in %s" % bvh_path)


def compute_gait(bvh_path, txt_path):
    list1, list2, list3, list4 = parse_gait_txt(txt_path)
    frames = frame_count(bvh_path)

    # (frames, 8) table, rows 1..frames mapped to index frame-1
    A = np.zeros((frames, 8), dtype=np.float64)
    col = {name: i for i, name in enumerate(COLUMNS)}

    # gait segments
    for i in range(len(list1) - 1):
        s0, s1 = int(list2[i]), int(list2[i + 1])
        c0 = col[list1[i]]
        if list1[i] == list1[i + 1]:
            # pandas .loc[s0:s1-1] on a column, inclusive
            A[s0 - 1:s1 - 1, c0] += 1
        else:
            n = s1 - s0
            ramp_down = np.linspace(1, 0, n, endpoint=True)
            ramp_up = np.linspace(0, 1, n, endpoint=True)
            A[s0 - 1:s1 - 1, c0] = ramp_down
            A[s0 - 1:s1 - 1, col[list1[i + 1]]] = ramp_up
    c_last = col[list1[-1]]
    A[int(list2[-1]) - 1:, c_last] += 1

    # unknown (scol) segments
    if list3 and Path(txt_path).name != "WalkingUpSteps10_000_gait.txt":
        ivs = list(range(len(list3) - 1))[::2]
    else:
        list3 = list3[:16] + list3[18:]
        list4 = list4[:16] + list4[18:]
        ivs = list(range(len(list3) - 1))[::2]

    for i in ivs:
        s0, s1 = int(list4[i]), int(list4[i + 1])
        A[s0 - 1:s1 - 1, col["unknown"]] += 1

    return A


def write_gait(A, out_path):
    with open(out_path, "w", newline="\n") as f:
        for row in A:
            f.write(" ".join("%.5f" % v for v in row) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--clips", nargs="*", default=None)
    parser.add_argument("--limit-clips", type=int, default=None)
    args = parser.parse_args(argv)

    all_clips = [c for c in default_clips() if not c.endswith("_mirror")]
    if args.clips:
        clips = [c for c in all_clips if any(p == c or p in c for p in args.clips)]
    else:
        clips = all_clips
    if args.limit_clips:
        clips = clips[:args.limit_clips]

    out_dir = args.out_dir or (OUTPUT_DIR / "checks" / "labels")
    out_dir.mkdir(parents=True, exist_ok=True)

    for clip in clips:
        bvh = args.data_root / "animations" / (clip + ".bvh")
        txt = args.data_root / "animations" / (clip + "_gait.txt")
        print("gait:", bvh)
        A = compute_gait(str(bvh), str(txt))
        write_gait(A, out_dir / (clip + ".gait"))
        write_gait(A, out_dir / (clip + "_mirror.gait"))


if __name__ == "__main__":
    main()
