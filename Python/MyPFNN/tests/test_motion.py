"""Sanity checks for the ported NumPy motion library (no Theano/pandas)."""

import numpy as np

from MyPFNN import skeletondef as skd
from MyPFNN.motion import BVH, Animation
from MyPFNN.motion.Quaternions import Quaternions
from MyPFNN.motion.Pivots import Pivots
from MyPFNN.paths import DEFAULT_DATA_ROOT


def test_bvh_load_and_fk():
    path = DEFAULT_DATA_ROOT / "animations" / "LocomotionFlat01_000.bvh"
    anim, names, frametime = BVH.load(str(path))
    assert len(names) == skd.JOINT_NUM == 31
    assert anim.shape[0] == 8171
    assert np.isclose(frametime, 1.0 / 120.0, atol=1e-6)

    gx = Animation.transforms_global(anim)
    gp = gx[:, :, :3, 3] / gx[:, :, 3:, 3]
    assert gp.shape == (8171, 31, 3)
    assert np.isfinite(gp).all()

    # The root joint has explicit position channels, so FK root position must
    # equal the channel data (after the root offset, which is zero here).
    assert np.allclose(gp[:, 0], anim.positions[:, 0] + anim.offsets[0], atol=1e-5)

    # All skeleton indices used by the parameterisation must be in range.
    for idx in [skd.SDR_L, skd.SDR_R, skd.HIP_L, skd.HIP_R, skd.HEAD] + list(skd.FOOT_L) + list(skd.FOOT_R):
        assert 0 <= idx < len(names)
    assert len(skd.JOINT_WEIGHTS) == skd.JOINT_NUM


def test_quaternion_log_exp_roundtrip():
    rng = np.random.RandomState(0)
    qs = Quaternions(np.random.RandomState(0).normal(size=(100, 4)))
    qs = qs.normalized()
    logs = qs.log()
    back = Quaternions.exp(logs)
    dots = np.abs(np.sum(qs.qs * back.qs, axis=-1))
    assert np.allclose(dots, 1.0, atol=1e-9)

    # Pivots used for root angular velocity
    ps = Pivots(rng.uniform(-np.pi, np.pi, size=100))
    assert ps.ps.shape == (100,)


def test_transforms_multiply():
    anim, _, _ = BVH.load(str(DEFAULT_DATA_ROOT / "animations" / "LocomotionFlat01_000.bvh"),
                          start=0, end=32)
    locals_ = Animation.transforms_local(anim)
    gx = Animation.transforms_global(anim)
    # root
    assert np.allclose(gx[:, 0], locals_[:, 0])
    # one child joint: parent_global @ local must equal global
    child = 2  # LeftUpLeg (parent 1), parent 1 is child of root
    parent = anim.parents[child]
    manual = np.matmul(gx[:, parent], locals_[:, child])
    assert np.allclose(gx[:, child], manual, atol=1e-10)


if __name__ == "__main__":
    test_bvh_load_and_fk()
    test_quaternion_log_exp_roundtrip()
    test_transforms_multiply()
    print("motion tests OK")
