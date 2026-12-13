"""Paths and clip definitions shared by the migrated PFNN pipeline.

The project is self-contained below ``Python/``: raw animation data lives in
``Data/raw`` (copied from the reference checkout once).  ``Orignal/`` is kept
as a read-only reference copy; nothing in the pipeline depends on it.
"""

from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent          # .../Python/MyPFNN
PYTHON_DIR = PKG_DIR.parent                        # .../Python
PROJECT_DIR = PYTHON_DIR.parent                    # .../MyPFNN (Unity project)

# Input data (self-contained; Orignal/ is only a historical reference)
DATA_DIR = PYTHON_DIR / "Data"
DEFAULT_DATA_ROOT = DATA_DIR / "raw"               # animations/ + heightmaps/

# Converted / generated data
DEFAULT_PATCHES_PATH = DATA_DIR / "patches" / "patches.npz"
DEFAULT_DATABASE_PATH = DATA_DIR / "database" / "database.npz"
DEFAULT_VALIDATION_DATABASE_PATH = DATA_DIR / "validation" / "database.npz"

# Artefacts produced by training (logs, checkpoints, exported weights)
OUTPUT_DIR = PYTHON_DIR / "Output"
DEFAULT_OUTPUT_DIR = OUTPUT_DIR
DEFAULT_NETWORK_DIR = OUTPUT_DIR / "network" / "pfnn"
DEFAULT_LOG_DIR = OUTPUT_DIR / "logs"

# Exact clip list and order of the original generate_database.py.  Order
# matters because `prev_rotations` (quaternion pole handling) is carried
# across clips, and the 'beam' terrain fit consumes the shared RNG stream.
_BASE_GROUPS = {
    "LocomotionFlat": [
        "01_000", "02_000", "02_001", "03_000", "04_000", "05_000",
        "06_000", "06_001", "07_000", "08_000", "08_001", "09_000",
        "10_000", "11_000", "12_000",
    ],
    "WalkingUpSteps": [
        "01_000", "02_000", "03_000", "04_000", "04_001", "05_000",
        "06_000", "07_000", "08_000", "09_000", "10_000", "11_000",
        "12_000",
    ],
    "NewCaptures": [
        "01_000", "02_000", "03_000", "03_001", "03_002", "04_000",
        "05_000", "07_000", "08_000", "09_000", "10_000", "11_000",
    ],
}


def default_clips():
    """Return the 80 clip basenames exactly in original list order."""
    clips = []
    for prefix, suffixes in _BASE_GROUPS.items():
        clips += ["%s%s" % (prefix, s) for s in suffixes]
    for prefix, suffixes in _BASE_GROUPS.items():
        clips += ["%s%s_mirror" % (prefix, s) for s in suffixes]
    return clips


def clip_type(name):
    """Per-clip terrain fitting type, copied from generate_database.py."""
    if "LocomotionFlat12_000" in name:
        return "jumpy"
    if "NewCaptures01_000" in name:
        return "flat"
    if "NewCaptures02_000" in name:
        return "flat"
    if "NewCaptures03_000" in name:
        return "jumpy"
    if "NewCaptures03_001" in name:
        return "jumpy"
    if "NewCaptures03_002" in name:
        return "jumpy"
    if "NewCaptures04_000" in name:
        return "jumpy"
    if "WalkingUpSteps06_000" in name:
        return "beam"
    if "WalkingUpSteps09_000" in name:
        return "flat"
    if "WalkingUpSteps10_000" in name:
        return "flat"
    if "WalkingUpSteps11_000" in name:
        return "flat"
    if "Flat" in name:
        return "flat"
    return "rocky"
