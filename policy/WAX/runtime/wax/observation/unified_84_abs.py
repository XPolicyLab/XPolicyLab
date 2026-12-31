# Copyright 2026 starVLA community. Licensed under the MIT License.
"""Opt-in 39+39+3+3 absolute layout, retaining 22 hand joints per side."""

from __future__ import annotations


from wax.constants import UNIFIED_ACTION_FIELDS, ActionField

ENCODING_NAME = "unified_84_abs"
SCHEMA_VERSION = "unified_action_space_84D"
ACTION_DIM = 84
FIELDS = {
    "left_arm_joint": ActionField(0, 7, "joint"),
    "left_eef_position": ActionField(7, 3, "eef_position"),
    "left_eef_rotation": ActionField(10, 6, "eef_rotation"),
    "left_gripper": ActionField(16, 1, "gripper"),
    "left_hand_joint": ActionField(17, 22, "joint"),
    "right_arm_joint": ActionField(39, 7, "joint"),
    "right_eef_position": ActionField(46, 3, "eef_position"),
    "right_eef_rotation": ActionField(49, 6, "eef_rotation"),
    "right_gripper": ActionField(55, 1, "gripper"),
    "right_hand_joint": ActionField(56, 22, "joint"),
    "waist": ActionField(78, 3, "waist"),
    "mobile": ActionField(81, 3, "mobile"),
}
FROM_80 = tuple(index for name, field in UNIFIED_ACTION_FIELDS.items() for index in FIELDS[name].indices[: field.size])
NATIVE_32_FIELDS = (
    ("left_arm_joint", 6),
    ("left_gripper", 1),
    ("right_arm_joint", 6),
    ("right_gripper", 1),
    ("left_eef_position", 3),
    ("left_eef_rotation", 6),
    ("right_eef_position", 3),
    ("right_eef_rotation", 6),
)
FROM_32 = tuple(index for name, size in NATIVE_32_FIELDS for index in FIELDS[name].indices[:size])
