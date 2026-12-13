"""PFNN training database generation (migrated from Orignal/generate_database.py).

The feature/target construction, quaternion handling, terrain fitting and
window sampling are a line-by-line port of the original NumPy/SciPy code.
Backend changes are compatibility-only:

* `scipy.ndimage.filters` -> `scipy.ndimage`
* `np.float` -> `float`
* motion imports use the ported `MyPFNN.motion` package
* the active skeleton is the 31-joint definition that matches the BVH data
  (see MyPFNN/skeletondef.py migration note)

Additions are limited to CLI/paths, *subsetting* switches used for smoke
tests (`--clips`, `--limit-clips`, `--max-cycles`), and two scalability
options that leave the produced rows bit-identical:

* ``--stream`` writes one chunk per clip and assembles the final ``.npz``
  through on-disk memmaps, so peak RAM is one clip instead of the whole
  database (the original concatenates ~13 GB in RAM).
* ``--jobs N`` fits terrain cycles (the expensive part) in parallel worker
  processes.  Clips themselves stay strictly sequential because the
  quaternion pole handling carries state across clip boundaries; beam clips
  also stay serial because they consume the shared RNG stream.

Usage (from Python):
    .venv/Scripts/python.exe -m MyPFNN.generate_database
    .venv/Scripts/python.exe -m MyPFNN.generate_database \
        --clips LocomotionFlat01_000 LocomotionFlat01_000_mirror \
        --max-cycles 8 --out Data/validation/database.npz

    # full, memory-safe build
    .venv/Scripts/python.exe -m MyPFNN.generate_database --stream --jobs 6
"""

import argparse
import multiprocessing as mp
import pickle
import shutil
import time
from pathlib import Path

import numpy as np
import scipy.ndimage as ndimage

from . import skeletondef as skd
from .motion import Animation, BVH
from .motion.Learning import RBF
from .motion.Pivots import Pivots
from .motion.Quaternions import Quaternions
from .paths import (DEFAULT_DATA_ROOT, DEFAULT_DATABASE_PATH,
                    DEFAULT_PATCHES_PATH, clip_type, default_clips)


def filter_joints(anim, names):
    """Remove joints whose names contain a FILTER_OUT substring (verbatim)."""
    indices = []
    for j in range(len(skd.FILTER_OUT)):
        for i in range(len(names)):
            if skd.FILTER_OUT[j] in names[i]:
                indices.append(i)
    indices = sorted(indices, reverse=True)

    anim2 = anim.copy()
    anim2.orients = np.delete(anim2.orients, indices, 0)
    anim2.offsets = np.delete(anim2.offsets, indices, 0)
    anim2.parents = np.delete(anim2.parents, indices, 0)
    anim2.rotations = Quaternions(np.delete(anim2.rotations, indices, 1))
    anim2.positions = np.delete(anim2.positions, indices, 1)

    names2 = names.copy()
    for i in indices:
        del names2[i]
        for j in range(len(anim2.parents)):
            if anim2.parents[j] >= i:
                anim2.parents[j] -= 1

    return anim2, names2


def process_data(anim, phase, gait, window, state, type="flat"):
    """Original process_data(); returns (Pc, Xc, Yc) for one clip."""
    njoints = skd.JOINT_NUM

    # Do FK
    global_xforms = Animation.transforms_global(anim)
    global_positions = global_xforms[:, :, :3, 3] / global_xforms[:, :, 3:, 3]
    global_rotations = Quaternions.from_transforms(global_xforms)

    # Extract forward direction
    across = (
        (global_positions[:, skd.SDR_L] - global_positions[:, skd.SDR_R]) +
        (global_positions[:, skd.HIP_L] - global_positions[:, skd.HIP_R]))
    across = across / np.sqrt((across ** 2).sum(axis=-1))[..., np.newaxis]

    # Smooth forward direction
    direction_filterwidth = 20
    forward = ndimage.gaussian_filter1d(
        np.cross(across, np.array([[0, 1, 0]])), direction_filterwidth,
        axis=0, mode="nearest")
    forward = forward / np.sqrt((forward ** 2).sum(axis=-1))[..., np.newaxis]

    root_rotation = Quaternions.between(
        forward, np.array([[0, 0, 1]]).repeat(len(forward), axis=0))[:, np.newaxis]

    # Local space
    local_positions = global_positions.copy()
    local_positions[:, :, 0] = local_positions[:, :, 0] - local_positions[:, 0:1, 0]
    local_positions[:, :, 2] = local_positions[:, :, 2] - local_positions[:, 0:1, 2]

    local_positions = root_rotation[:-1] * local_positions[:-1]
    local_velocities = root_rotation[:-1] * (global_positions[1:] - global_positions[:-1])
    local_rotations = (root_rotation[:-1] * global_rotations[:-1])

    root_velocity = root_rotation[:-1] * (global_positions[1:, 0:1] - global_positions[:-1, 0:1])
    root_rvelocity = Pivots.from_quaternions(root_rotation[1:] * -root_rotation[:-1]).ps

    # Foot contacts
    fid_l, fid_r = np.array(skd.FOOT_L), np.array(skd.FOOT_R)
    velfactor = np.array([0.02, 0.02])

    feet_l_x = (global_positions[1:, fid_l, 0] - global_positions[:-1, fid_l, 0]) ** 2
    feet_l_y = (global_positions[1:, fid_l, 1] - global_positions[:-1, fid_l, 1]) ** 2
    feet_l_z = (global_positions[1:, fid_l, 2] - global_positions[:-1, fid_l, 2]) ** 2
    feet_l = (((feet_l_x + feet_l_y + feet_l_z) < velfactor)).astype(float)

    feet_r_x = (global_positions[1:, fid_r, 0] - global_positions[:-1, fid_r, 0]) ** 2
    feet_r_y = (global_positions[1:, fid_r, 1] - global_positions[:-1, fid_r, 1]) ** 2
    feet_r_z = (global_positions[1:, fid_r, 2] - global_positions[:-1, fid_r, 2]) ** 2
    feet_r = (((feet_r_x + feet_r_y + feet_r_z) < velfactor)).astype(float)

    # Phase
    dphase = phase[1:] - phase[:-1]
    dphase[dphase < 0] = (1.0 - phase[:-1] + phase[1:])[dphase < 0]

    # Adjust crouching gait value
    if type == "flat":
        crouch_low, crouch_high = 80, 130
        head = skd.HEAD
        gait[:-1, 3] = 1 - np.clip((global_positions[:-1, head, 1] - 80) / (130 - 80), 0, 1)
        gait[-1, 3] = gait[-2, 3]

    # Load prev rotations across files (poles maybe adjusted)
    if state["prev_rotations"] is None:
        state["prev_rotations"] = local_rotations[window - 1]
    prev_rotations = state["prev_rotations"]

    # Start windows
    Pc, Xc, Yc = [], [], []

    for i in range(window, len(anim) - window - 1, 1):

        rootposs = root_rotation[i:i + 1, 0] * (global_positions[i - window:i + window:10, 0] - global_positions[i:i + 1, 0])
        rootdirs = root_rotation[i:i + 1, 0] * forward[i - window:i + window:10]
        rootgait = gait[i - window:i + window:10]

        Pc.append(phase[i])

        # Unify quaternions to a single pole between previous vs next keys
        # [Grassia1998]; exactly as in the original.
        antipode = prev_rotations.dot(local_rotations[i]) < 0
        local_rotations[i][antipode] = Quaternions(-local_rotations[i][antipode].qs)
        prev_rotations = local_rotations[i]

        Xc.append(np.hstack([
            rootposs[:, 0].ravel(), rootposs[:, 2].ravel(),   # Trajectory Pos
            rootdirs[:, 0].ravel(), rootdirs[:, 2].ravel(),   # Trajectory Dir
            rootgait[:, 0].ravel(), rootgait[:, 1].ravel(),   # Trajectory Gait
            rootgait[:, 2].ravel(), rootgait[:, 3].ravel(),
            rootgait[:, 4].ravel(), rootgait[:, 5].ravel(),
            local_positions[i - 1].ravel(),                   # Joint Pos
            local_velocities[i - 1].ravel(),                  # Joint Vel
        ]))

        rootposs_next = root_rotation[i + 1:i + 2, 0] * (global_positions[i + 1:i + window + 1:10, 0] - global_positions[i + 1:i + 2, 0])
        rootdirs_next = root_rotation[i + 1:i + 2, 0] * forward[i + 1:i + window + 1:10]

        Yc.append(np.hstack([
            root_velocity[i, 0, 0].ravel(),                   # Root Vel X
            root_velocity[i, 0, 2].ravel(),                   # Root Vel Z
            root_rvelocity[i].ravel(),                        # Root Rot Vel
            dphase[i],                                        # Change in Phase
            np.concatenate([feet_l[i], feet_r[i]], axis=-1),  # Contacts
            rootposs_next[:, 0].ravel(), rootposs_next[:, 2].ravel(),  # Next Traj Pos
            rootdirs_next[:, 0].ravel(), rootdirs_next[:, 2].ravel(),  # Next Traj Dir
            local_positions[i].ravel(),                       # Joint Pos
            local_velocities[i].ravel(),                      # Joint Vel
            local_rotations[i].log().ravel()                  # Joint Rot
        ]))

    state["prev_rotations"] = prev_rotations
    return np.array(Pc), np.array(Xc), np.array(Yc)


def patchfunc(P, Xp, hscale=3.937007874, vscale=3.0):
    """Sample heightmap patches (original patchfunc, verbatim)."""
    Xp = Xp / hscale + np.array([P.shape[1] // 2, P.shape[2] // 2])

    A = np.fmod(Xp, 1.0)
    X0 = np.clip(np.floor(Xp).astype(int), 0, np.array([P.shape[1] - 1, P.shape[2] - 1]))
    X1 = np.clip(np.ceil(Xp).astype(int), 0, np.array([P.shape[1] - 1, P.shape[2] - 1]))

    H0 = P[:, X0[:, 0], X0[:, 1]]
    H1 = P[:, X0[:, 0], X1[:, 1]]
    H2 = P[:, X1[:, 0], X0[:, 1]]
    H3 = P[:, X1[:, 0], X1[:, 1]]

    HL = (1 - A[:, 0]) * H0 + (A[:, 0]) * H2
    HR = (1 - A[:, 0]) * H1 + (A[:, 0]) * H3

    return (vscale * ((1 - A[:, 1]) * HL + (A[:, 1]) * HR))[..., np.newaxis]


# --- parallel terrain fitting ------------------------------------------------

_WORKER_PATCHES = None


def _init_worker(patches_path):
    """Load the patch database once per worker process."""
    global _WORKER_PATCHES
    with np.load(patches_path) as db:
        _WORKER_PATCHES = db["X"].astype(np.float32)


def _heights_task(task):
    """Worker entry point: one footstep cycle -> (H, Hmean)."""
    anim, window, nsamples, type_ = task
    return process_heights(anim, _WORKER_PATCHES, None, window,
                           nsamples=nsamples, type=type_)


def process_heights(anim, patches, rng, window, nsamples=10, type="flat"):
    """Original process_heights(): fit terrain for one footstep cycle."""

    # Do FK
    global_xforms = Animation.transforms_global(anim)
    global_positions = global_xforms[:, :, :3, 3] / global_xforms[:, :, 3:, 3]
    global_rotations = Quaternions.from_transforms(global_xforms)

    # Extract forward direction
    across = (
        (global_positions[:, skd.SDR_L] - global_positions[:, skd.SDR_R]) +
        (global_positions[:, skd.HIP_L] - global_positions[:, skd.HIP_R]))
    across = across / np.sqrt((across ** 2).sum(axis=-1))[..., np.newaxis]

    # Smooth forward direction
    direction_filterwidth = 20
    forward = ndimage.gaussian_filter1d(
        np.cross(across, np.array([[0, 1, 0]])), direction_filterwidth,
        axis=0, mode="nearest")
    forward = forward / np.sqrt((forward ** 2).sum(axis=-1))[..., np.newaxis]

    root_rotation = Quaternions.between(
        forward, np.array([[0, 0, 1]]).repeat(len(forward), axis=0))[:, np.newaxis]

    # Foot contacts
    fid_l, fid_r = np.array(skd.FOOT_L), np.array(skd.FOOT_R)
    velfactor = np.array([0.02, 0.02])

    feet_l_x = (global_positions[1:, fid_l, 0] - global_positions[:-1, fid_l, 0]) ** 2
    feet_l_y = (global_positions[1:, fid_l, 1] - global_positions[:-1, fid_l, 1]) ** 2
    feet_l_z = (global_positions[1:, fid_l, 2] - global_positions[:-1, fid_l, 2]) ** 2
    feet_l = (((feet_l_x + feet_l_y + feet_l_z) < velfactor))

    feet_r_x = (global_positions[1:, fid_r, 0] - global_positions[:-1, fid_r, 0]) ** 2
    feet_r_y = (global_positions[1:, fid_r, 1] - global_positions[:-1, fid_r, 1]) ** 2
    feet_r_z = (global_positions[1:, fid_r, 2] - global_positions[:-1, fid_r, 2]) ** 2
    feet_r = (((feet_r_x + feet_r_y + feet_r_z) < velfactor))

    feet_l = np.concatenate([feet_l, feet_l[-1:]], axis=0)
    feet_r = np.concatenate([feet_r, feet_r[-1:]], axis=0)

    # Toe and heel heights
    toe_h, heel_h = 4.0, 5.0

    # Foot down positions
    feet_down = np.concatenate([
        global_positions[feet_l[:, 0], fid_l[0]] - np.array([0, heel_h, 0]),
        global_positions[feet_l[:, 1], fid_l[1]] - np.array([0, toe_h, 0]),
        global_positions[feet_r[:, 0], fid_r[0]] - np.array([0, heel_h, 0]),
        global_positions[feet_r[:, 1], fid_r[1]] - np.array([0, toe_h, 0])
    ], axis=0)

    # Foot up positions
    feet_up = np.concatenate([
        global_positions[~feet_l[:, 0], fid_l[0]] - np.array([0, heel_h, 0]),
        global_positions[~feet_l[:, 1], fid_l[1]] - np.array([0, toe_h, 0]),
        global_positions[~feet_r[:, 0], fid_r[0]] - np.array([0, heel_h, 0]),
        global_positions[~feet_r[:, 1], fid_r[1]] - np.array([0, toe_h, 0])
    ], axis=0)

    # Down locations
    feet_down_xz = np.concatenate([feet_down[:, 0:1], feet_down[:, 2:3]], axis=-1)
    feet_down_xz_mean = feet_down_xz.mean(axis=0)
    feet_down_y = feet_down[:, 1:2]
    feet_down_y_mean = feet_down_y.mean(axis=0)
    feet_down_y_std = feet_down_y.std(axis=0)

    # Up locations
    feet_up_xz = np.concatenate([feet_up[:, 0:1], feet_up[:, 2:3]], axis=-1)
    feet_up_y = feet_up[:, 1:2]

    if len(feet_down_xz) == 0:
        # No contacts
        terr_func = lambda Xp: np.zeros_like(Xp)[:, :1][np.newaxis].repeat(nsamples, axis=0)

    elif type == "flat":
        # Flat
        terr_func = lambda Xp: np.zeros_like(Xp)[:, :1][np.newaxis].repeat(nsamples, axis=0) + feet_down_y_mean

    else:
        # Terrain heights
        terr_down_y = patchfunc(patches, feet_down_xz - feet_down_xz_mean)
        terr_down_y_mean = terr_down_y.mean(axis=1)
        terr_down_y_std = terr_down_y.std(axis=1)
        terr_up_y = patchfunc(patches, feet_up_xz - feet_down_xz_mean)

        # Fitting error
        terr_down_err = 0.1 * ((
            (terr_down_y - terr_down_y_mean[:, np.newaxis]) -
            (feet_down_y - feet_down_y_mean)[np.newaxis]) ** 2)[..., 0].mean(axis=1)

        terr_up_err = (np.maximum(
            (terr_up_y - terr_down_y_mean[:, np.newaxis]) -
            (feet_up_y - feet_down_y_mean)[np.newaxis], 0.0) ** 2)[..., 0].mean(axis=1)

        # Jumping error
        if type == "jumpy":
            terr_over_minh = 5.0
            terr_over_err = (np.maximum(
                ((feet_up_y - feet_down_y_mean)[np.newaxis] - terr_over_minh) -
                (terr_up_y - terr_down_y_mean[:, np.newaxis]), 0.0) ** 2)[..., 0].mean(axis=1)
        else:
            terr_over_err = 0.0

        # Fitting terrain to walking on beam
        if type == "beam":
            beam_samples = 1
            beam_min_height = 40.0

            beam_c = global_positions[:, 0]
            beam_c_xz = np.concatenate([beam_c[:, 0:1], beam_c[:, 2:3]], axis=-1)
            beam_c_y = patchfunc(patches, beam_c_xz - feet_down_xz_mean)

            beam_o = (
                beam_c.repeat(beam_samples, axis=0) + np.array([50, 0, 50]) *
                rng.normal(size=(len(beam_c) * beam_samples, 3)))

            beam_o_xz = np.concatenate([beam_o[:, 0:1], beam_o[:, 2:3]], axis=-1)
            beam_o_y = patchfunc(patches, beam_o_xz - feet_down_xz_mean)

            beam_pdist = np.sqrt(((beam_o[:, np.newaxis] - beam_c[np.newaxis, :]) ** 2).sum(axis=-1))
            beam_far = (beam_pdist > 15).all(axis=1)

            terr_beam_err = (np.maximum(beam_o_y[:, beam_far] -
                (beam_c_y.repeat(beam_samples, axis=1)[:, beam_far] -
                 beam_min_height), 0.0) ** 2)[..., 0].mean(axis=1)
        else:
            terr_beam_err = 0.0

        # Final fitting error
        terr = terr_down_err + terr_up_err + terr_over_err + terr_beam_err

        # Best fitting terrains
        terr_ids = np.argsort(terr)[:nsamples]
        terr_patches = patches[terr_ids]
        terr_basic_func = lambda Xp: (
            (patchfunc(terr_patches, Xp - feet_down_xz_mean) -
             terr_down_y_mean[terr_ids][:, np.newaxis]) + feet_down_y_mean)

        # Terrain fit editing
        terr_residuals = feet_down_y - terr_basic_func(feet_down_xz)
        terr_fine_func = [RBF(smooth=0.1, function="linear", epsilon=1e-10) for _ in range(nsamples)]
        for i in range(nsamples):
            terr_fine_func[i].fit(feet_down_xz, terr_residuals[i])
        terr_func = lambda Xp: (terr_basic_func(Xp) + np.array([ff(Xp) for ff in terr_fine_func]))

    # Get trajectory terrain heights
    root_offsets_c = global_positions[:, 0]
    root_offsets_r = (-root_rotation[:, 0] * np.array([[+25, 0, 0]])) + root_offsets_c
    root_offsets_l = (-root_rotation[:, 0] * np.array([[-25, 0, 0]])) + root_offsets_c

    root_heights_c = terr_func(root_offsets_c[:, np.array([0, 2])])[..., 0]
    root_heights_r = terr_func(root_offsets_r[:, np.array([0, 2])])[..., 0]
    root_heights_l = terr_func(root_offsets_l[:, np.array([0, 2])])[..., 0]

    # Find trajectory heights at each window
    root_terrains = []
    root_averages = []
    for i in range(window, len(anim) - window, 1):
        root_terrains.append(
            np.concatenate([
                root_heights_r[:, i - window:i + window:10],
                root_heights_c[:, i - window:i + window:10],
                root_heights_l[:, i - window:i + window:10]], axis=1))
        root_averages.append(root_heights_c[:, i - window:i + window:10].mean(axis=1))

    root_terrains = np.swapaxes(np.array(root_terrains), 0, 1)
    root_averages = np.swapaxes(np.array(root_averages), 0, 1)

    return root_terrains, root_averages


def _cycle_slices(cycles, window):
    out = []
    for curr, next_ in cycles:
        a = int(curr[0]) // 2 - window
        b = int(next_[0]) // 2 + window + 1
        slc = slice(int(curr[0]) // 2 - window,
                    int(next_[0]) // 2 - window + 1)
        out.append((a, b, slc))
    return out


def _assemble_stream(chunk_dir, manifest, out_path, compress=True,
                     keep_chunks=False, keep_npy=False):
    """Concatenate per-clip chunks through on-disk memmaps, then save the npz."""
    total = sum(n for n, _ in manifest)
    if total == 0:
        raise RuntimeError("no samples produced (check clips/footsteps)")

    with np.load(manifest[0][1]) as first:
        x_dim = first["X"].shape[1]
        y_dim = first["Y"].shape[1]
    print("Merging %d chunks, %d rows, X%d Y%d ..." %
          (len(manifest), total, x_dim, y_dim))

    x_mm = np.lib.format.open_memmap(
        chunk_dir / "X_all.npy", mode="w+", dtype=np.float32,
        shape=(total, x_dim))
    y_mm = np.lib.format.open_memmap(
        chunk_dir / "Y_all.npy", mode="w+", dtype=np.float32,
        shape=(total, y_dim))
    p_mm = np.lib.format.open_memmap(
        chunk_dir / "P_all.npy", mode="w+", dtype=np.float32,
        shape=(total,))

    off = 0
    for n, path in manifest:
        with np.load(path) as d:
            x_mm[off:off + n] = d["X"]
            y_mm[off:off + n] = d["Y"]
            p_mm[off:off + n] = d["P"]
        off += n
    assert off == total
    x_mm.flush()
    y_mm.flush()
    p_mm.flush()

    print("Saving Database (%s)..." % ("compressed" if compress else "raw"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if compress:
        np.savez_compressed(str(out_path), Xun=x_mm, Yun=y_mm, Pun=p_mm)
    else:
        np.savez(str(out_path), Xun=x_mm, Yun=y_mm, Pun=p_mm)
    del x_mm, y_mm, p_mm

    if keep_npy:
        # Sidecar .npy files let the trainer memmap X/Y instead of loading
        # ~11 GB of float32 into RAM.  data.load_database() picks them up.
        npy_dir = out_path.parent / (out_path.stem + "_npy")
        npy_dir.mkdir(parents=True, exist_ok=True)
        for src, dst in (("X_all.npy", "Xun.npy"),
                         ("Y_all.npy", "Yun.npy"),
                         ("P_all.npy", "Pun.npy")):
            target = npy_dir / dst
            if target.exists():
                target.unlink()
            (chunk_dir / src).replace(target)
        print("npy sidecar:", npy_dir)

    if not keep_chunks:
        shutil.rmtree(chunk_dir, ignore_errors=True)


def build_database(clips, data_root, patches, out_path, window=60, nsamples=10,
                   max_cycles=None, seed=1234, jointlist_path=None, verbose=True,
                   jobs=1, stream=False, keep_chunks=False, compress=True,
                   resume=False, patches_path=None, keep_npy=False):
    rng = np.random.RandomState(seed)
    state = {"prev_rotations": None}

    P, X, Y = [], [], []
    t_start = time.time()

    pool = None
    if jobs and jobs > 1:
        if patches_path is None:
            raise SystemExit("--jobs > 1 requires the --patches path")
        pool = mp.get_context("spawn").Pool(
            jobs, initializer=_init_worker, initargs=(str(patches_path),))

    chunk_dir = None
    manifest = []
    if stream:
        chunk_dir = out_path.parent / (out_path.stem + "_chunks")
        chunk_dir.mkdir(parents=True, exist_ok=True)

    total_rows = 0
    try:
        for ci, clip in enumerate(clips):
            data = data_root / "animations" / (clip + ".bvh")
            if not data.exists():
                raise FileNotFoundError(data)

            type_ = clip_type(clip)
            chunk_path = (chunk_dir / ("%03d_%s.npz" % (ci, clip))
                          if stream else None)

            if stream and resume and chunk_path.exists():
                with np.load(chunk_path, allow_pickle=False) as d:
                    n = len(d["P"])
                    prev_qs = d["prev_qs"]
                    rng_bytes = d["rng_state"].tobytes()
                state["prev_rotations"] = (
                    Quaternions(prev_qs) if prev_qs.size else None)
                rng.set_state(pickle.loads(rng_bytes))
                manifest.append((n, chunk_path))
                total_rows += n
                if verbose:
                    print("Skipping Clip %s (resumed, %d rows)" % (clip, n))
                continue

            if verbose:
                print("Processing Clip %s [%s] (%i/%i)" %
                      (data, type_, ci + 1, len(clips)))
                t0 = time.time()

            # Load data
            anim, names, _ = BVH.load(str(data))
            anim2, names2 = filter_joints(anim, names)

            # Dump joint list (same file name/behaviour as original)
            if jointlist_path is not None:
                with open(jointlist_path, "w") as f:
                    for j in range(len(names2)):
                        jname = names2[j]
                        p = anim.parents[names.index(jname)]
                        while p != -1:
                            jname = names[p] + "/" + jname
                            p = anim.parents[p]
                        f.writelines("\"" + jname + "\",\n")

            anim = anim2
            names = names2

            anim.offsets *= skd.JOINT_SCALE
            anim.positions *= skd.JOINT_SCALE
            anim = anim[::2]

            # Load phase / gait
            phase = np.loadtxt(str(data).replace(".bvh", ".phase"))[::2]
            gait = np.loadtxt(str(data).replace(".bvh", ".gait"))[::2]

            # Merge jog/run and crouch/crawl
            gait = np.concatenate([
                gait[:, 0:1],
                gait[:, 1:2],
                gait[:, 2:3] + gait[:, 3:4],
                gait[:, 4:5] + gait[:, 6:7],
                gait[:, 5:6],
                gait[:, 7:8]
            ], axis=-1)

            # Preprocess data
            Pc, Xc, Yc = process_data(anim, phase, gait, window, state,
                                      type=type_)

            with open(str(data).replace(".bvh", "_footsteps.txt"), "r") as f:
                footsteps = f.readlines()

            # Collect the valid cycles first (same filters/order as original)
            cycles = []
            for li in range(len(footsteps) - 1):
                curr = footsteps[li + 0].split(" ")
                next_ = footsteps[li + 1].split(" ")

                # Ignore cycles marked with '*' or not in range
                if len(curr) == 3 and curr[2].strip().endswith("*"):
                    continue
                if len(next_) == 3 and next_[2].strip().endswith("*"):
                    continue
                if len(next_) < 2:
                    continue
                if int(curr[0]) // 2 - window < 0:
                    continue
                if int(next_[0]) // 2 - window >= len(Xc):
                    continue
                if max_cycles is not None and len(cycles) >= max_cycles:
                    break
                cycles.append((curr, next_))

            slices = _cycle_slices(cycles, window)

            # Fit heightmaps.  Beam clips must stay serial (shared RNG);
            # other types are independent per cycle and can go to workers.
            if not slices:
                results = []
            elif type_ == "beam" or pool is None or len(slices) == 1:
                results = [process_heights(
                    anim[a:b], patches, rng if type_ == "beam" else None,
                    window, nsamples=nsamples, type=type_)
                    for (a, b, _) in slices]
            else:
                tasks = [(anim[a:b], window, nsamples, type_)
                         for (a, b, _) in slices]
                results = pool.map(_heights_task, tasks, chunksize=1)

            clip_p, clip_x, clip_y = [], [], []
            for (_, _, slc), (H, Hmean) in zip(slices, results):
                for h, hmean in zip(H, Hmean):
                    Xh, Yh = Xc[slc].copy(), Yc[slc].copy()

                    # Reduce heights in input/output to match
                    xo_s, xo_e = ((window * 2) // 10) * 10 + 1, ((window * 2) // 10) * 10 + skd.JOINT_NUM * 3 + 1
                    yo_s, yo_e = 8 + (window // 10) * 4 + 1, 8 + (window // 10) * 4 + skd.JOINT_NUM * 3 + 1
                    Xh[:, xo_s:xo_e:3] -= hmean[..., np.newaxis]
                    Yh[:, yo_s:yo_e:3] -= hmean[..., np.newaxis]
                    Xh = np.concatenate([Xh, h - hmean[..., np.newaxis]], axis=-1)

                    # Append to data
                    clip_p.append(np.hstack([0.0, Pc[slc][1:-1], 1.0]).astype(np.float32))
                    clip_x.append(Xh.astype(np.float32))
                    clip_y.append(Yh.astype(np.float32))

            if stream:
                cx = (np.concatenate(clip_x, axis=0) if clip_x else
                      np.zeros((0, Xc.shape[1] + 1), np.float32))
                cy = (np.concatenate(clip_y, axis=0) if clip_y else
                      np.zeros((0, Yc.shape[1]), np.float32))
                cp = (np.concatenate(clip_p, axis=0) if clip_p else
                      np.zeros((0,), np.float32))
                prev = state["prev_rotations"]
                np.savez(chunk_path, X=cx, Y=cy, P=cp,
                         prev_qs=(prev.qs if prev is not None
                                  else np.zeros((0, 4))),
                         rng_state=np.frombuffer(
                             pickle.dumps(rng.get_state()), dtype=np.uint8))
                manifest.append((len(cp), chunk_path))
                total_rows += len(cp)
            else:
                P.extend(clip_p)
                X.extend(clip_x)
                Y.extend(clip_y)

            if verbose:
                print("  windows/clip %i, cycles %i, rows %i, %.1fs" %
                      (len(Xc), len(cycles),
                       sum(len(p) for p in clip_p), time.time() - t0))
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    if stream:
        _assemble_stream(chunk_dir, manifest, out_path, compress=compress,
                         keep_chunks=keep_chunks, keep_npy=keep_npy)
        print("saved", out_path, "(%d rows, %.1fs total)" %
              (total_rows, time.time() - t_start))
        return None

    # Clip statistics
    if not X:
        raise RuntimeError("no samples produced (check clips/footsteps)")
    print("Total blocks: %i" % len(X))
    print("Shortest block: %i" % min(map(len, X)))
    print("Longest block: %i" % max(map(len, X)))
    print("Average block: %i" % np.mean(list(map(len, X))))

    # Merge clips
    print("Merging Clips...")
    Xun = np.concatenate(X, axis=0)
    Yun = np.concatenate(Y, axis=0)
    Pun = np.concatenate(P, axis=0)

    print(Xun.shape, Yun.shape, Pun.shape)

    print("Saving Database...")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, Xun=Xun, Yun=Yun, Pun=Pun)
    print("saved", out_path, "(%.1fs total)" % (time.time() - t_start))
    return Xun, Yun, Pun


def select_clips(all_clips, patterns, limit_clips):
    if patterns:
        selected = []
        for c in all_clips:
            if any(p == c or p in c for p in patterns):
                selected.append(c)
        missing = [p for p in patterns
                   if not any(p == c or p in c for c in all_clips)]
        if missing:
            raise SystemExit("unknown clip pattern(s): %s" % ", ".join(missing))
    else:
        selected = list(all_clips)
    if limit_clips is not None:
        selected = selected[:limit_clips]
    return selected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--patches", type=Path,
                        default=DEFAULT_PATCHES_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_DATABASE_PATH)
    parser.add_argument("--clips", nargs="*", default=None,
                        help="substring/exact clip names; default: original 80-clip list")
    parser.add_argument("--limit-clips", type=int, default=None)
    parser.add_argument("--max-cycles", type=int, default=None,
                        help="debug: only fit the first N footstep cycles per clip")
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--nsamples", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--jobs", type=int, default=1,
                        help="worker processes for terrain fitting (0/1 = serial)")
    parser.add_argument("--stream", action="store_true",
                        help="write per-clip chunks and assemble via memmaps "
                             "(memory-safe for the full 80-clip database)")
    parser.add_argument("--keep-chunks", action="store_true",
                        help="keep the per-clip chunk directory after assembly")
    parser.add_argument("--no-compress", action="store_true",
                        help="save the final npz uncompressed (faster writes)")
    parser.add_argument("--keep-npy", action="store_true",
                        help="also keep memmap-ready Xun/Yun/Pun .npy sidecars")
    parser.add_argument("--resume", action="store_true",
                        help="reuse existing per-clip chunks in --stream mode")
    args = parser.parse_args(argv)

    patches_db = np.load(args.patches)
    patches = patches_db["X"].astype(np.float32)
    print("patches", patches.shape)

    clips = select_clips(default_clips(), args.clips, args.limit_clips)
    print("clips", len(clips))

    jointlist_path = args.out.parent / "jointlist.txt"
    jointlist_path.parent.mkdir(parents=True, exist_ok=True)

    build_database(clips, args.data_root, patches, args.out,
                   window=args.window, nsamples=args.nsamples,
                   max_cycles=args.max_cycles, seed=args.seed,
                   jointlist_path=jointlist_path,
                   jobs=args.jobs, stream=args.stream,
                   keep_chunks=args.keep_chunks,
                   compress=not args.no_compress, resume=args.resume,
                   patches_path=args.patches, keep_npy=args.keep_npy)


if __name__ == "__main__":
    main()
