"""Shared WAX action-format constants."""

from __future__ import annotations

from dataclasses import dataclass

WAX_ACTION_FORMAT = "robot"
WAX_JOINT_QPOS_ACTION_FORMAT = "robot_joint_qpos"
UNIFIED_ACTION_SCHEMA_VERSION = "unified_action_space_80D"


@dataclass(frozen=True)
class ActionField:
    """One semantic field in the fixed unified action space."""

    start: int
    size: int
    kind: str

    @property
    def stop(self) -> int:
        return self.start + self.size

    @property
    def indices(self) -> tuple[int, ...]:
        return tuple(range(self.start, self.stop))


UNIFIED_ACTION_FIELDS = {
    "left_arm_joint": ActionField(0, 7, "joint"),
    "left_eef_position": ActionField(7, 3, "eef_position"),
    "left_eef_rotation": ActionField(10, 6, "eef_rotation"),
    "left_gripper": ActionField(16, 1, "gripper"),
    "left_hand_joint": ActionField(17, 20, "joint"),
    "right_arm_joint": ActionField(37, 7, "joint"),
    "right_eef_position": ActionField(44, 3, "eef_position"),
    "right_eef_rotation": ActionField(47, 6, "eef_rotation"),
    "right_gripper": ActionField(53, 1, "gripper"),
    "right_hand_joint": ActionField(54, 20, "joint"),
    # Whole-body slots, shared by both arms rather than owned by either. Waist
    # is a 3-DOF torso and mobile is a planar base; both sit after the two 37D
    # per-side groups so the left/right blocks stay contiguous.
    "waist": ActionField(74, 3, "waist"),
    "mobile": ActionField(77, 3, "mobile"),
}
# Each dataset maps native joints and EEF source slots into this fixed layout;
# unavailable channels are masked. Arm and hand fields share the "joint" kind,
# while waist and mobile have separate kinds. EEF fields encode camera-frame
# fingertip/TCP poses in the same target slots across embodiments.
UNIFIED_ACTION_DIM = 80
if tuple(index for field in UNIFIED_ACTION_FIELDS.values() for index in field.indices) != tuple(
    range(UNIFIED_ACTION_DIM)
):
    raise RuntimeError("UNIFIED_ACTION_FIELDS must cover the fixed 80D action space")
UNIFIED_ACTION_COMPONENT_KINDS = tuple(field.kind for field in UNIFIED_ACTION_FIELDS.values() for _ in range(field.size))

WAX_ACTION_FORMAT_ALIASES = (WAX_ACTION_FORMAT, "robot_pose_8d")
WAX_ACTION_FORMATS = (
    WAX_ACTION_FORMAT,
    WAX_JOINT_QPOS_ACTION_FORMAT,
)


def normalize_action_format(action_format: object) -> str | None:
    """Normalize public action-format strings while preserving unknown values."""

    if action_format is None:
        return None
    normalized = str(action_format)
    if normalized in WAX_ACTION_FORMAT_ALIASES:
        return WAX_ACTION_FORMAT
    return normalized
