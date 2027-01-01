"""Properties of the simulated RoboDojo scene (two arms at a table) that the simulator fixes.

The hand geometry, the action period and the pad-gap model live in :mod:`RAASC.core.spec` and are re-exported here.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

from .spec import ACTION_SECONDS, GRASP_OFFSET, TIP_OFFSET, pad_gap  # noqa: F401 - re-exported
from .spec import TABLE_HEIGHT, TABLE_SPAN_X, TABLE_SPAN_Y

SIDES = ("left", "right")

#: the table top: its height and its extent in world x and y (m); the arms stand on it
TABLE = SimpleNamespace(height=TABLE_HEIGHT, span_x=TABLE_SPAN_X, span_y=TABLE_SPAN_Y)  # values in core/spec.py

#: each arm's base: RoboDojo env_cfg/robot/dual_x5.yml:6-7 (left: default_root_pos [-0.3, -0.45, 0.765],
#: default_root_rot [0.707, 0, 0, 0.707]) and :14-15 (right: [0.3, -0.45, 0.765], the same rotation)
MOUNT_POSITIONS = {"left": (-0.30, -0.45, 0.765), "right": (0.30, -0.45, 0.765)}
MOUNT_ROTATION_WXYZ = (0.707, 0.0, 0.0, 0.707)  #: a turn about world z only
#: heading about world z (rad) of that quaternion: 2 atan2(z, w) = pi / 2
MOUNT_HEADING = 2.0 * math.atan2(MOUNT_ROTATION_WXYZ[3], MOUNT_ROTATION_WXYZ[0])
#: arm -> (base position, heading about world z in radians)
MOUNTS = {side: (MOUNT_POSITIONS[side], MOUNT_HEADING) for side in SIDES}

#: joint 1..6 ranges (rad), the joint envelope of the collision-free arm: each joint's least and greatest angle over
#: configurations of the whole arm in which no pair of ARX.usd's collision bodies meets (arms/collision_hulls.py) and
#: nothing but the base meets the table top.  Joints 1-3 reach the whole turn (+-pi; RoboDojo: X5A.urdf:54,83,112
#: -10 .. 10 rad); joints 4-5 the envelope's stops (URDF :141,:170 -10 .. 10); joint 6 X5A.urdf:199, limit -3.14 .. 3.14
#: (ARX.usd +-179.909 deg).  A box, not the free set: inside it the arm can still fold into itself, which the planner
#: refuses (arms/self_collision.py).
JOINT_SPANS = ((-math.pi, math.pi), (-math.pi, math.pi), (-math.pi, math.pi), (-2.1497, 1.7357), (-1.5206, 1.5571),
               (-3.14, 3.14))
