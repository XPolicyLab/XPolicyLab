"""Shared absolute EEF20 encoding; native geometry remains source-owned."""

from __future__ import annotations

import numpy as np


EEF20_ENCODING = "eef_gripper_shared_20_v1"
XYZ = (0, 1, 2, 10, 11, 12)
GRIPPER = (9, 19)
NORMALIZED_DIMS = XYZ + GRIPPER


class Joint12Normalizer:
    """The saved RoboTwin left/right z-score contract, including its epsilon."""

    def __init__(self, statistics, modes):
        fields = ("action.left_joints", "action.right_joints")
        if any(modes.get(key) != "zscore" for key in fields):
            raise ValueError("RoboTwin Joint12 requires saved z-score statistics")
        self.mean = np.concatenate([np.asarray(statistics[k]["mean"], np.float32) for k in fields])
        self.std = np.concatenate([np.asarray(statistics[k]["std"], np.float32) for k in fields])
        if self.mean.shape != (12,) or self.std.shape != (12,) or not np.isfinite([self.mean, self.std]).all() or (self.std < 0).any():
            raise ValueError("Expected twelve finite joint statistics")

    def normalize(self, values):
        return (np.asarray(values, np.float32) - self.mean) / (self.std + np.float32(1e-8))

    def denormalize(self, values):
        return np.asarray(values, np.float32) * (self.std + np.float32(1e-8)) + self.mean


class EEF20Normalizer:
    """Reuse Alpha affine statistics without claiming its TCP geometry contract."""

    def __init__(self, xyz_stats, gripper_stats, ego_gripper_endpoints):
        self.xyz_mean, self.xyz_std = [np.asarray(xyz_stats[key], np.float32) for key in ("mean", "std")]
        self.grip_mean, self.grip_std = [
            np.asarray(gripper_stats[key], np.float32) for key in ("mean", "std")
        ]
        for mean, std, size in ((self.xyz_mean, self.xyz_std, 6), (self.grip_mean, self.grip_std, 2)):
            if (
                mean.shape != (size,)
                or std.shape != (size,)
                or not np.isfinite([mean, std]).all()
                or (std <= 0).any()
            ):
                raise ValueError("EEF20 needs finite nondegenerate normalization statistics")
        self.scale_shift = np.stack(
            (np.r_[self.xyz_std, self.grip_std], np.r_[self.xyz_mean, self.grip_mean]), axis=-1
        )
        self.ego_closed, self.ego_open = [
            np.asarray(ego_gripper_endpoints[key], np.float32) for key in ("closed", "open")
        ]
        if (
            self.ego_closed.shape != (2,)
            or self.ego_open.shape != (2,)
            or not np.isfinite([self.ego_closed, self.ego_open]).all()
            or (self.ego_open <= self.ego_closed).any()
        ):
            raise ValueError("Ego gripper endpoints must be finite left/right distances with open > closed")

    def normalize(self, physical, valid):
        result = np.array(physical, dtype=np.float32, copy=True)
        valid = np.asarray(valid, bool)
        if result.shape != valid.shape or result.shape[-1] != 20 or not np.isfinite(result[valid]).all():
            raise ValueError("EEF20 physical values/mask must align and valid labels must be finite")
        scalars = result[..., NORMALIZED_DIMS]
        result[..., NORMALIZED_DIMS] = apply_scalar_scale_shift(
            scalars.reshape(-1, 8), self.scale_shift
        ).reshape(scalars.shape)
        return np.where(valid, result, 0).astype(np.float32)

    def denormalize(self, values, valid):
        result = np.array(values, dtype=np.float32, copy=True)
        scalars = result[..., NORMALIZED_DIMS]
        result[..., NORMALIZED_DIMS] = unapply_scalar_scale_shift(
            scalars.reshape(-1, 8), self.scale_shift
        ).reshape(scalars.shape)
        return np.where(valid, result, 0).astype(np.float32)


def apply_scalar_scale_shift(
    actions: np.ndarray,
    joint_scale_shift: np.ndarray,
) -> np.ndarray:
    """Normalize flat scalar actions, such as absolute qpos, per dimension."""

    actions = _validate_actions(actions)
    joint_scale_shift = _as_scale_shift(joint_scale_shift, actions.dtype)
    if actions.shape[-1] != joint_scale_shift.shape[0]:
        raise ValueError(
            f"Scalar action_dim={actions.shape[-1]} does not match joint_scale_shift slots={joint_scale_shift.shape[0]}."
        )
    scale = joint_scale_shift[:, 0]
    shift = joint_scale_shift[:, 1]
    return (actions - shift) / scale


def unapply_scalar_scale_shift(
    normalized_actions: np.ndarray,
    joint_scale_shift: np.ndarray,
) -> np.ndarray:
    """Invert :func:`apply_scalar_scale_shift`."""

    actions = _validate_actions(normalized_actions)
    joint_scale_shift = _as_scale_shift(joint_scale_shift, actions.dtype)
    if actions.shape[-1] != joint_scale_shift.shape[0]:
        raise ValueError(
            f"Scalar action_dim={actions.shape[-1]} does not match joint_scale_shift slots={joint_scale_shift.shape[0]}."
        )
    scale = joint_scale_shift[:, 0]
    shift = joint_scale_shift[:, 1]
    return actions * scale + shift


def _validate_actions(actions: np.ndarray) -> np.ndarray:
    actions = np.asarray(actions)
    if actions.ndim < 2:
        raise ValueError(f"Expected HoloBrain actions with shape [..., T, D] or [T, D], got {actions.shape}.")
    return actions


def _as_scale_shift(
    joint_scale_shift: np.ndarray,
    dtype: np.dtype,
) -> np.ndarray:
    value = np.asarray(joint_scale_shift, dtype=dtype)
    validate_joint_scale_shift(value)
    if np.any(value[:, 0] == 0):
        raise ValueError("joint_scale_shift contains a zero scale value.")
    return value


def validate_joint_scale_shift(array):
    if array.ndim != 2 or array.shape[1] != 2 or not np.isfinite(array).all():
        raise ValueError("Invalid scale/shift table")
