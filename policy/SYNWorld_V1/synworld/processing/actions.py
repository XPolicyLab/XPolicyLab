"""Pack measured X5 histories and decode predicted joint targets."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .kinematics import FloatArray, pose_features
from .normalization import Normalization

if TYPE_CHECKING:
    from ..checkpoint import Checkpoint

ACTION_DIM = 71
GRIPPER_INDICES = (18, 43)
# Each arm uses six pose channels and one gripper. The final twelve slots hold joint angles.
_POSE_INDICES = (*range(9, 15), GRIPPER_INDICES[0], *range(34, 40), GRIPPER_INDICES[1])
_JOINT_START = 59
ACTIVE_INDICES = (*_POSE_INDICES, *range(_JOINT_START, ACTION_DIM))


@dataclass(frozen=True)
class ActionCodec:
    """Convert between physical measurements and the model's sparse action tokens."""

    motion: Normalization
    current_state: Normalization
    joint_relative: Normalization
    joint_absolute: Normalization

    @classmethod
    def load(cls, checkpoint: Checkpoint) -> ActionCodec:
        """Read all four normalization groups once when the policy starts."""
        stats = checkpoint.statistics()
        return cls(
            motion=Normalization.load(stats, "motion", 14),
            current_state=Normalization.load(stats, "current_state", 14),
            joint_relative=Normalization.load(stats, "joint_relative", 12),
            joint_absolute=Normalization.load(stats, "joint_absolute", 12),
        )

    def encode(self, joints: FloatArray, grippers: FloatArray) -> FloatArray:
        """Pack [ticks, 12] joints and [ticks, 2] grippers into [ticks, 71] tokens."""
        motion, current = pose_features(joints, grippers)
        tokens = np.zeros((len(joints), ACTION_DIM), dtype=np.float32)
        # The last token anchors both the pose and joint histories in absolute coordinates.
        tokens[:-1, _POSE_INDICES] = self.motion.normalize(motion)
        tokens[-1, _POSE_INDICES] = self.current_state.normalize(current)
        tokens[:-1, _JOINT_START:] = self.joint_relative.normalize(joints[:-1] - joints[-1])
        tokens[-1, _JOINT_START:] = self.joint_absolute.normalize(joints[-1])
        return tokens

    def decode(self, predictions: FloatArray, current_q: FloatArray) -> FloatArray:
        """Restore [steps, 14] absolute targets ordered as six joints and one gripper per arm."""
        joints = self.joint_relative.denormalize(predictions[..., _JOINT_START:]) + current_q
        # The seventh channel of each compact motion group holds the gripper command.
        grips = self.motion.denormalize(predictions[..., GRIPPER_INDICES], slice(6, None, 7))
        return np.concatenate((joints[..., :6], grips[..., :1], joints[..., 6:], grips[..., 1:]), axis=-1)
