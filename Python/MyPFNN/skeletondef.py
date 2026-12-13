"""Skeleton definition used by the migrated PFNN preprocessing / training.

IMPORTANT (migration note)
--------------------------
The original file `Python/Orignal/skeletondef.py` (identical to upstream
sreyafrancis/PFNN) contains two skeleton definitions.  The *active* block at
the end of that file describes a 44-joint skeleton (Hip_R, HipPart1_R, ...),
but every BVH file shipped in `data/animations`, the helper script
`preprocess_footstep_phase.py` (njoints = 31, lfoot = 4, ...) and the C++
demo character (`demo/network/pfnn`, XDIM = 342, YDIM = 311) use the
31-joint Mixamo skeleton (Hips, LHipJoint, LeftUpLeg, ...).

With the 44-joint block active, `generate_database.py` raises IndexError
immediately (e.g. HIP_L = 35 while the loaded animation has 31 joints), so
it cannot process the data shipped with the repository.

This migrated package therefore makes the 31-joint definition active - the
one that matches the data, the preprocessing helpers and the demo network
dimensions.  The 44-joint definition is kept for reference below.

The 31-joint constants reproduce exactly the block contained in the
original skeletondef.py docstring, so the parameterisation (SDR/HIP/FOOT/
HEAD/JOINT_WEIGHTS/JOINT_SCALE) is unchanged.
"""

# ---------------------------------------------------------------------------
# Active skeleton: 31 joints (Mixamo), matches data/animations and the demo
# ---------------------------------------------------------------------------
#
# ROOT Hips
#   JOINT LHipJoint
#     JOINT LeftUpLeg
#       JOINT LeftLeg
#         JOINT LeftFoot
#           JOINT LeftToeBase
#   JOINT RHipJoint
#     JOINT RightUpLeg
#       JOINT RightLeg
#         JOINT RightFoot
#           JOINT RightToeBase
#   JOINT LowerBack
#     JOINT Spine
#       JOINT Spine1
#         JOINT Neck
#           JOINT Neck1
#             JOINT Head
#         JOINT LeftShoulder
#           JOINT LeftArm
#             JOINT LeftForeArm
#               JOINT LeftHand
#                 JOINT LeftFingerBase
#                   JOINT LeftHandIndex1
#                 JOINT LThumb
#         JOINT RightShoulder
#           JOINT RightArm
#             JOINT RightForeArm
#               JOINT RightHand
#                 JOINT RightFingerBase
#                   JOINT RightHandIndex1
#                 JOINT RThumb

JOINT_NUM = 31

SDR_L, SDR_R, HIP_L, HIP_R = 18, 25, 2, 7
FOOT_L = [4, 5]
FOOT_R = [9, 10]
HEAD = 16
FILTER_OUT = []
JOINT_SCALE = 5.644

JOINT_WEIGHTS = [
    1,
    1e-10, 1, 1, 1, 1,
    1e-10, 1, 1, 1, 1,
    1e-10, 1, 1,
    1e-10, 1, 1,
    1e-10, 1, 1, 1, 1e-10, 1e-10, 1e-10,
    1e-10, 1, 1, 1, 1e-10, 1e-10, 1e-10 ]

# ---------------------------------------------------------------------------
# Reference only: 44-joint definition that is active in the original file.
# Not used by this package (see module docstring).
# ---------------------------------------------------------------------------
SKELETON_44 = {
    "JOINT_NUM": 44,
    "SDR_L": 28, "SDR_R": 15, "HIP_L": 35, "HIP_R": 1,
    "FOOT_L": [41, 43], "FOOT_R": [7, 9],
    "HEAD": 24,
    "FILTER_OUT": ["Cup", "Finger", "Head_rivet", "Teeth", "Tongue",
                   "Eye", "Pupil", "Iris", "muscleDriver"],
    "JOINT_SCALE": 1,
}
