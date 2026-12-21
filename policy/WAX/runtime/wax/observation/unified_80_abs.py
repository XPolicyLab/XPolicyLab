# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License; see LICENSE.
"""Map the 32 RoboDojo channels into the checkpoint's 80-dimensional layout.

The mapping preserves absolute poses and masks the unused slots.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from wax.constants import UNIFIED_ACTION_DIM, UNIFIED_ACTION_FIELDS, UNIFIED_ACTION_SCHEMA_VERSION
from wax.observation.zscore_normalization import JointsEEF32AbsNormalizer

ENCODING_NAME = "unified_80_abs"
# Source order is joints_eef_32_abs; target indices are resolved by semantic name.
JOINTS_EEF_32_FIELDS = (
    ("left_arm_joint", slice(0, 6)),
    ("left_gripper", slice(6, 7)),
    ("right_arm_joint", slice(7, 13)),
    ("right_gripper", slice(13, 14)),
    ("left_eef_position", slice(14, 17)),
    ("left_eef_rotation", slice(17, 23)),
    ("right_eef_position", slice(23, 26)),
    ("right_eef_rotation", slice(26, 32)),
)
JOINTS_EEF_32_POSITIONS = tuple(
    position
    for name, source in JOINTS_EEF_32_FIELDS
    for position in UNIFIED_ACTION_FIELDS[name].indices[: source.stop - source.start]
)


def pack_fields(fields: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Pack named absolute fields [...,D_field] into values/validity [...,80]."""
    if not fields:
        raise ValueError("Unified actions require at least one semantic field")
    shape = None
    values = valid = None
    for name, value in fields.items():
        if name not in UNIFIED_ACTION_FIELDS:
            raise ValueError(f"Unknown unified action field {name!r}")
        field = UNIFIED_ACTION_FIELDS[name]
        array = np.asarray(value, dtype=np.float32)
        if array.ndim < 1 or not 0 < array.shape[-1] <= field.size:
            raise ValueError(f"{name} expects 1..{field.size} channels, got {array.shape}")
        if not np.isfinite(array).all():
            raise ValueError(f"{name} contains NaN or infinity")
        if shape is None:
            shape = array.shape[:-1]
            values = np.zeros((*shape, UNIFIED_ACTION_DIM), dtype=np.float32)
            valid = np.zeros(values.shape, dtype=bool)
        if array.shape[:-1] != shape:
            raise ValueError("Unified action fields must have matching leading dimensions")
        target = slice(field.start, field.start + array.shape[-1])
        values[..., target] = array
        valid[..., target] = True
    return values, valid


def pack_joints_eef_32(values: Any) -> np.ndarray:
    """Place raw or already normalized [...,32] values into the same 80 slots."""
    array = np.asarray(values, dtype=np.float32)
    if array.ndim < 1 or array.shape[-1] != 32:
        raise ValueError(f"Expected joints_eef_32_abs [...,32], got {array.shape}")
    packed, _ = pack_fields({name: array[..., source] for name, source in JOINTS_EEF_32_FIELDS})
    return packed


def unpack_joints_eef_32(values: Any) -> np.ndarray:
    """Recover the 32 measured channels without interpreting unavailable slots."""
    array = np.asarray(values, dtype=np.float32)
    if array.ndim < 1 or array.shape[-1] != UNIFIED_ACTION_DIM or not np.isfinite(array).all():
        raise ValueError(f"Expected finite unified actions [...,80], got {array.shape}")
    return np.ascontiguousarray(array[..., JOINTS_EEF_32_POSITIONS])


class Unified80AbsNormalizer:
    """Serving bridge: raw native 32D state -> normalized 80D; outputs -> native32."""

    def __init__(self, stats, *, expected_dataset_name=None, horizon=1):
        self.native = JointsEEF32AbsNormalizer(stats, expected_dataset_name=expected_dataset_name, horizon=horizon)

    @property
    def metadata(self) -> dict:
        return {
            **self.native.metadata,
            "version": "unified_80_abs_zscore_v1",
            "schema": UNIFIED_ACTION_SCHEMA_VERSION,
            "action_dim": UNIFIED_ACTION_DIM,
            "native_encoding": "joints_eef_32_abs",
            "native_to_unified": list(JOINTS_EEF_32_POSITIONS),
            "normalizable_dims": [JOINTS_EEF_32_POSITIONS[i] for i in self.native.metadata["normalizable_dims"]],
            "rotation_passthrough_dims": [
                JOINTS_EEF_32_POSITIONS[i] for i in self.native.metadata["rotation_passthrough_dims"]
            ],
        }

    def normalize_state(self, raw_state: Any) -> np.ndarray:
        return pack_joints_eef_32(self.native.normalize_state(raw_state))

    def unnormalize_action(self, normalized_action: Any) -> np.ndarray:
        # Simulator control stays in native joint order, independent of slot layout.
        return self.native.unnormalize_action(unpack_joints_eef_32(normalized_action))
