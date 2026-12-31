"""RoboDojo absolute joint, gripper and end-effector coordinates.

The observed state and predicted actions use the same 32 channels.
Poses are expressed in the current head camera frame.

     0.. 5  left arm joint angles          rad, absolute
     6      left gripper opening          fraction in [0, 1]
     7..12  right arm joint angles         rad, absolute
    13      right gripper opening         fraction in [0, 1]
    14..16  left TCP xyz                   m, absolute, camera frame
    17..22  left TCP rotation 6D           unitless, first two columns of R
    23..25  right TCP xyz                  m, absolute, camera frame
    26..31  right TCP rotation 6D          unitless
"""

from __future__ import annotations

import numpy as np

ENCODING_NAME = "joints_eef_32_abs"
ACTION_DIM = 32
STATE_DIM = 32
JOINT_DIM = 14

#: Gripper/openness slots inside the 14-D joint block.
GRIPPER_DIMS = (6, 13)
#: Absolute TCP translation; a length in metres, so z-score is meaningful.
XYZ_DIMS = (14, 15, 16, 23, 24, 25)
# The rotation columns pass through without z-score scaling.
ROT6D_DIMS = tuple(range(17, 23)) + tuple(range(26, 32))

# Rotate the ARX link frame by +90 degrees about local X to align the end-effector axes.
ROLL_X_90 = np.asarray(
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float32
)


def normalizable_dims() -> tuple[int, ...]:
    """Dimensions that z-score normalization should touch."""

    excluded = set(ROT6D_DIMS)
    return tuple(dim for dim in range(ACTION_DIM) if dim not in excluded)
