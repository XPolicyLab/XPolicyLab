"""Physical facts of RoboDojo's two-arm table scene, from RoboDojo's public configuration.

The values come from these files of the RoboDojo repository (JOINT_RANGES excepted, see there):

- ``env_cfg/scene/default.yml``: the table, a box of scale [1.4, 1.1, 0.05] centred at [0, -0.05, 0.74];
- the same file's ``camera_stand`` and ``Assets/Object/RoboDojo/Geometry/camera_stand/00000/object.usd``: the stand of
  the head camera, whose meshes collide;
- ``env_cfg/robot/dual_x5.yml``: the arm bases (``default_root_pos``, ``default_root_rot``);
- ``Assets/Robots/x5/robot_config.yml``: the grasp point (``gripper_bias``) and the finger joint
  positions for gripper readings 0 and 1 (``gripper_scale``);
- ``Assets/Robots/x5/X5A.urdf`` and its meshes (drawn in ``assets/robot_model.npz``): the fingers;
- ``env/robot_manager/control_manager.py``: a gripper command is kept within ``gripper_eps`` = 0.2
  (of the reading's range) of the fingers' position, and ``env/observation_manager/obs_manager.py``
  reports the command applied as the gripper reading;
- ``env_cfg/arx_x5.yml`` (``collect_freq`` 25) and ``env_cfg/sim/sim_config.yml`` (``dt`` 0.004): one action.
"""

from __future__ import annotations

import math

ARMS = ("left", "right")

#: Height of the table top (world z, metres): 0.74 + 0.05 / 2.  The arm bases stand on it.
TABLE_Z = 0.765
#: Extent of the table top in world x and y (metres): 0 +- 1.4 / 2 and -0.05 +- 1.1 / 2.
TABLE_X = (-0.70, 0.70)
TABLE_Y = (-0.60, 0.50)

#: Each arm's base on the table: position and heading (rotation about world z, radians).
#: ``default_root_rot`` (w, x, y, z) = (0.707, 0, 0, 0.707) is a quarter turn about z.
_BASE_HEADING = 2.0 * math.atan2(0.707, 0.707)
ARM_BASES = {
    "left": ((-0.30, -0.45, 0.765), _BASE_HEADING),
    "right": ((0.30, -0.45, 0.765), _BASE_HEADING),
}

#: What stands fixed on the table, as upright boxes (lower corner, upper corner): the stand of the head camera - its base
#: plate, the block that holds the post, the post, the camera - and each arm's own foot with its shoulder joint (from
#: the meshes of ``base_link`` and ``link1``, which turns about z).  The plate is a centimetre thick; its box goes on down into
#: the table, so that how deep a point is in it is counted from its top.
FIXED = {
    "the stand of the head camera": (
        ((-0.150, -0.515, 0.735), (0.150, -0.425, 0.775)),
        ((-0.033, -0.503, 0.765), (0.033, -0.437, 0.818)),
        ((-0.015, -0.485, 0.765), (0.015, -0.455, 1.353)),
        ((-0.041, -0.490, 1.298), (0.089, -0.405, 1.353))),
    **{f"the foot of the {arm} arm": (
        ((x - 0.030, y - 0.030, z), (x + 0.030, y + 0.030, z + 0.063)),
        ((x - 0.038, y - 0.038, z + 0.061), (x + 0.038, y + 0.038, z + 0.118)))
       for arm, ((x, y, z), _) in ARM_BASES.items()},
}

#: Joint ranges the motions keep to (radians), joint1..joint6: those of the open-source RoboDojo
#: kinematics of PyRUA-Lean (``robodojo_kinematics.JOINT_LIMITS``), which turned each joint alone in
#: RoboDojo's simulator.  joint5 and the lower ends of joint2 and joint3 stopped at about these values; for
#: the other ends it names no stop, only how far the joint turned.  RoboDojo's own X5A.urdf and the ARX.usd
#: it loads limit joints 1-5 only to +-10 rad and joint6 to +-3.14 rad.
JOINT_RANGES = (
    (-3.1, 3.1),
    (-0.2, 3.1),
    (0.0, 3.1),
    (-1.75, 1.75),
    (-1.52, 1.52),
    (-3.1, 3.1),
)

#: Grasp point: this far along link6's x axis (between the finger pads); ``gripper_bias``.
GRASP_REACH = 0.145
#: Fingertips: this far along link6's x axis (the finger meshes end at 0.1576).
TIP_REACH = 0.1576

#: Finger joint position (m, each finger) at gripper readings 0 and 1 (``gripper_scale``).  The
#: joints themselves stop at 0 and 0.044.
GRIPPER_SCALE = (-0.01, 0.044)
#: A gripper command is kept within this share of the reading's range of the fingers' position
#: (``gripper_eps``).
GRIPPER_EPS = 0.2
#: Gap between the finger pads with both finger joints at 0 (from the finger meshes).
PAD_GAP_AT_JOINT_ZERO = 0.0008
#: Free (not squeezing) gap ~ FREE_GAP_AT_ZERO + FREE_GAP_PER_UNIT * reading: each finger moves
#: 0.054 m per unit of reading, from -0.01 at reading 0.
FREE_GAP_PER_UNIT = round(2.0 * (GRIPPER_SCALE[1] - GRIPPER_SCALE[0]), 6)
FREE_GAP_AT_ZERO = round(PAD_GAP_AT_JOINT_ZERO + 2.0 * GRIPPER_SCALE[0], 6)
#: While squeezing (command 0) an object, the fingers stop on it and the reading RoboDojo reports
#: sits GRIPPER_EPS below their position, so the object is
#: SQUEEZED_GAP_AT_ZERO + FREE_GAP_PER_UNIT * reading wide.
SQUEEZED_GAP_AT_ZERO = round(FREE_GAP_AT_ZERO + GRIPPER_EPS * FREE_GAP_PER_UNIT, 6)
#: The gap between the pads fully open (reading 1).
OPEN_GAP = round(FREE_GAP_AT_ZERO + FREE_GAP_PER_UNIT, 6)


def finger_gap(reading: float, squeezing: bool) -> float:
    """Metres between the finger pads for a gripper reading (an estimate)."""
    if squeezing:
        return max(0.0, SQUEEZED_GAP_AT_ZERO + FREE_GAP_PER_UNIT * reading)
    return max(0.0, FREE_GAP_AT_ZERO + FREE_GAP_PER_UNIT * reading)

#: One RoboDojo action: 1 / collect_freq = 10 physics steps of 0.004 s.
SECONDS_PER_ACTION = 0.04

DEG = math.pi / 180.0
