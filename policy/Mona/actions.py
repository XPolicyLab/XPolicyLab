# Copyright (C) 2026 Xiaomi Corporation.
# Modified by Ola Dimensions.
# Licensed under Apache-2.0.

"""State packing and action decoding for Mona."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.spatial.transform import Rotation

# Padded feature widths of the checkpoint, independent of robot joint counts.
ACTION_DIM = 60
STATE_DIM = 60
ACTION_EPS = 1e-6


def validate_stats(
    mean: Sequence[Sequence[float]], std: Sequence[Sequence[float]], action_length: int
):
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)
    if mean.shape != (action_length, ACTION_DIM):
        raise ValueError(
            f"mean expected shape {(action_length, ACTION_DIM)}, got {mean.shape}"
        )
    if std.shape != (action_length, ACTION_DIM):
        raise ValueError(
            f"std expected shape {(action_length, ACTION_DIM)}, got {std.shape}"
        )
    return mean, std


def validate_quantiles(q01: Sequence[Sequence[float]], q99: Sequence[Sequence[float]]):
    q01 = np.asarray(q01, dtype=np.float32)
    q99 = np.asarray(q99, dtype=np.float32)
    if q01.ndim != 2 or q99.ndim != 2:
        raise ValueError(
            f"q01 and q99 must be two-dimensional, got {q01.shape} and {q99.shape}"
        )
    if q01.shape != q99.shape:
        raise ValueError(
            f"q01 and q99 must have the same shape, got {q01.shape} and {q99.shape}"
        )
    if q01.shape != (1, STATE_DIM):
        raise ValueError(
            f"q01 and q99 expected shape {(1, STATE_DIM)}, got {q01.shape}"
        )
    padding = (q01 == 0.0) & (q99 == 0.0)
    if np.any((q99 <= q01) & ~padding):
        raise ValueError("q99 must be greater than q01 outside zero-padded dimensions")
    return q01, q99


def compose_state(left_gripper, left_joint, right_gripper, right_joint) -> np.ndarray:
    state = np.zeros((1, STATE_DIM), dtype=np.float32)
    left_joint = np.asarray(left_joint, dtype=np.float32).reshape(1, -1)
    right_joint = np.asarray(right_joint, dtype=np.float32).reshape(1, -1)
    if left_joint.shape[1] > 7 or right_joint.shape[1] > 7:
        raise ValueError("arm joint state cannot exceed 7 dimensions")
    state[:, : left_joint.shape[1]] = left_joint
    state[:, 7:8] = np.asarray(left_gripper, dtype=np.float32).reshape(1, 1)
    state[:, 8 : 8 + right_joint.shape[1]] = right_joint
    state[:, 15:16] = np.asarray(right_gripper, dtype=np.float32).reshape(1, 1)
    return state


def denormalize_action(action, mean, std):
    return action * (std + ACTION_EPS) + mean


def build_action_mask(action_length):
    mask = np.zeros((action_length, ACTION_DIM), dtype=np.int32)
    mask[:, :7] = mask[:, 8:15] = mask[:, 16:20] = 1
    return mask


def decode_actions(chunk, state, axes):
    """Apply each relative action to the same observed pose in wxyz order."""
    result = [{} for _ in chunk]
    for arm, offset in (("left", 0), ("right", 8)):
        pose = arm + "_ee_pose"
        grip = arm + "_ee_joint_state"
        base = np.asarray(state[pose], dtype=float).reshape(7)
        rotation = Rotation.from_quat(base[[4, 5, 6, 3]]).as_matrix() @ axes
        opening = float(np.asarray(state[grip], dtype=np.float32).flat[0])
        for row, action in zip(result, chunk[:, offset : offset + 7]):
            xyz = base[:3] + rotation @ action[:3].astype(float)
            target = (
                rotation @ Rotation.from_rotvec(action[3:6].astype(float)).as_matrix()
            )
            q = Rotation.from_matrix(target @ axes.T).as_quat()[[3, 0, 1, 2]]
            row[pose] = np.concatenate([xyz, -q if q[0] < 0 else q]).astype(np.float32)
            row[grip] = np.array([opening + float(action[6])], dtype=np.float32)
    return result
