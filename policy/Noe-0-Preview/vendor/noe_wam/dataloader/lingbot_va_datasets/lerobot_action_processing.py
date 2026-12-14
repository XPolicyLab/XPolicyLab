# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
# Integrated for NOE by Wendi Chen.
"""Pure action-processing utilities for LingBot-VA.

All functions here are stateless and have no dependency on LeRobot dataset
classes, distributed collectives, or norm-stat file I/O. They can be imported
freely from any context.

Split out of ``lerobot_latent_dataset.py`` to keep that module focused on
dataset class logic.

Provenance:
    Internal source: archived NOE extraction (F031).
    Source SHA256: ad976737bf317f57fe1d7e330be5bc744720f5c9793f79787bd6618ce32e339c.
    Upstream comparison: Robbyant/lingbot-va revision 7c6ffa9bfc4b83582cafc860fab4c82cc7deeeeb,
        wan_va/dataset/lerobot_latent_dataset.py, includes Robbyant's
        get_relative_pose and corresponding pose-relative action usage.
        That revision does not contain a lerobot_action_processing.py file;
        the extended API here is attributed directly to the archived NOE source,
        not represented as an identical official LingBot-VA file.
    Copyright: Preserve the Robbyant Team header and Wendi Chen integration
        notice. See THIRD_PARTY_NOTICES.md for the Apache-2.0 terms on upstream
        code and PolyForm Noncommercial 1.0.0 terms on Noematrix's extensions.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F031 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

from __future__ import annotations

from typing import Literal, NamedTuple, cast

import numpy as np
import torch
from einops import rearrange

from noe_wam.utils.lingbot_va_chunking import (
    iter_chunk_slices,
    resolve_chunk_grouping_start_from_one,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_ACTION_CHUNK_SIZE_MIN = 1
DEFAULT_ACTION_CHUNK_SIZE_MAX = 4
DEFAULT_WINDOW_SIZE_MIN = 4
DEFAULT_WINDOW_SIZE_MAX = 64
# Cache-invalidation key for the baked norm-stats (q01/q99 in lingbot_action_norm_stats.json).
# relative_norm_stats.action_norm_stats_need_recompute() forces a recompute whenever this key
# (or any config-derived meta field) differs from the value baked into a dataset, so stale stats
# are never reused.
# This PR changes compute_action_norm_stats: develop computes q01/q99 over ALL aligned rows;
# we now compute them PER CHANNEL over only that channel's VALID rows (excluding slam-invalid
# frames and width-invalid gripper values). That shifts the distribution, so the key is renamed
# from develop's "chunk_relative_v5" to "chunk_relative_v6_per_channel_valid_masked" — v6
# increments the version number (per @WendiChen) AND states WHAT changed — old caches then
# recompute automatically, and the rename tells a reviewer exactly why. v7 adds the chunk
# grouping mode to the cache key, so offset grouping never reuses stats baked with 0-based
# chunk boundaries.
# v8 canonicalizes the relative quaternion to the w >= 0 hemisphere in BOTH the
# reference (get_relative_pose) and batched (_relative_pose_windows_from_first_valid)
# paths (quaternion double cover q == -q). This removes spurious sign spread in the
# relative-action quaternion channels caused by sign-flipped source quaternions, so
# old caches (baked without canonicalization) recompute. v9 switches relative pose/joint
# channels to observation.state chunk anchors when state is available.
ACTION_NORM_STATS_VERSION = "chunk_relative_v10_velocity_symmetric_scale"
NORM_STAT_COMPUTE_SAMPLE_RATE_KEY = "norm_stat_compute_sample_rate"
RelativePoseFrame = Literal["local_frame", "world_frame"]
RELATIVE_POSE_FRAMES = {"local_frame", "world_frame"}
QuaternionOrder = Literal["xyzw", "wxyz"]
QUATERNION_ORDERS = {"xyzw", "wxyz"}
# ``chunk`` re-anchors every chunk; ``episode`` anchors the whole window at its
# first valid pose (matches eval_robotwin.py --anchor_mode episode).
ActionAnchorMode = Literal["chunk", "episode"]
ACTION_ANCHOR_MODES = {"chunk", "episode"}
# v5 keeps source quaternion parsing configurable but fixes model/stat actions to xyzw.
ACTION_QUATERNION_ORDER: QuaternionOrder = "xyzw"
ActionGroupKind = Literal["pose", "joint", "velocity", "gripper"]


class _ActionGroupSpec(NamedTuple):
    """Retain the source ``_ActionGroupSpec`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_ActionGroupSpec; see module provenance (F031).
    """

    kind: ActionGroupKind
    primary_slice: tuple[int, int] | None
    gripper_slice: tuple[int, int] | None


# ---------------------------------------------------------------------------
# Quaternion helpers
# ---------------------------------------------------------------------------


def resolve_quaternion_order(config) -> QuaternionOrder:
    """Retain the source ``resolve_quaternion_order`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::resolve_quaternion_order; see module provenance
        (F031).
    """
    order = str(config.get("quaternion_order", "xyzw"))
    if order not in QUATERNION_ORDERS:
        raise ValueError(
            f"quaternion_order must be either 'xyzw' or 'wxyz', got {order!r}"
        )
    return cast(QuaternionOrder, order)


def _quat_to_xyzw(quat: torch.Tensor, order: QuaternionOrder) -> torch.Tensor:
    """Retain the source ``_quat_to_xyzw`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_quat_to_xyzw; see module provenance (F031).
    """
    if order == "xyzw":
        return quat
    return torch.cat([quat[:, 1:4], quat[:, 0:1]], dim=-1)


def _quat_from_xyzw(quat: torch.Tensor, order: QuaternionOrder) -> torch.Tensor:
    """Retain the source ``_quat_from_xyzw`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_quat_from_xyzw; see module provenance (F031).
    """
    if order == "xyzw":
        return quat
    return torch.cat([quat[:, 3:4], quat[:, :3]], dim=-1)


def _quat_to_xyzw_last_dim(quat: torch.Tensor, order: QuaternionOrder) -> torch.Tensor:
    """Retain the source ``_quat_to_xyzw_last_dim`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_quat_to_xyzw_last_dim; see module provenance
        (F031).
    """
    if order == "xyzw":
        return quat
    return torch.cat([quat[..., 1:4], quat[..., 0:1]], dim=-1)


def _quat_from_xyzw_last_dim(
    quat: torch.Tensor, order: QuaternionOrder
) -> torch.Tensor:
    """Retain the source ``_quat_from_xyzw_last_dim`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_quat_from_xyzw_last_dim; see module provenance
        (F031).
    """
    if order == "xyzw":
        return quat
    return torch.cat([quat[..., 3:4], quat[..., :3]], dim=-1)


# ---------------------------------------------------------------------------
# Relative pose transforms
# ---------------------------------------------------------------------------


def get_relative_pose(
    pose: np.ndarray | torch.Tensor,
    frame: RelativePoseFrame = "world_frame",
    quaternion_order: QuaternionOrder = "xyzw",
    output_quaternion_order: QuaternionOrder = "xyzw",
) -> np.ndarray | torch.Tensor:
    """Retain the source ``get_relative_pose`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::get_relative_pose; see module provenance (F031).
    """
    if frame not in RELATIVE_POSE_FRAMES:
        raise ValueError(
            f"frame must be either 'local_frame' or 'world_frame', got {frame!r}"
        )
    if quaternion_order not in QUATERNION_ORDERS:
        raise ValueError(
            "quaternion_order must be either 'xyzw' or 'wxyz', "
            f"got {quaternion_order!r}"
        )
    if output_quaternion_order not in QUATERNION_ORDERS:
        raise ValueError(
            "output_quaternion_order must be either 'xyzw' or 'wxyz', "
            f"got {output_quaternion_order!r}"
        )

    pose_tensor = pose if torch.is_tensor(pose) else torch.as_tensor(pose)
    if pose_tensor.ndim != 2 or pose_tensor.shape[-1] != 7:
        raise ValueError(f"pose must have shape [T, 7], got {tuple(pose_tensor.shape)}")

    work_dtype = (
        torch.float64
        if pose_tensor.dtype
        in {torch.float64, torch.float32, torch.bfloat16, torch.float16}
        else torch.float32
    )
    pose_work = pose_tensor.to(dtype=work_dtype)
    trans = pose_work[:, :3]
    quat = _quat_to_xyzw(pose_work[:, 3:7], quaternion_order)
    quat = quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    first_quat = quat[:1].expand_as(quat)
    first_quat_inv = torch.cat([-first_quat[:, :3], first_quat[:, 3:4]], dim=-1)

    relative_trans_world = trans - trans[:1]
    if frame == "local_frame":
        quat_vec = first_quat_inv[:, :3]
        quat_w = first_quat_inv[:, 3:4]
        uv = torch.cross(quat_vec, relative_trans_world, dim=-1)
        uuv = torch.cross(quat_vec, uv, dim=-1)
        relative_trans = relative_trans_world + 2 * (quat_w * uv + uuv)
    else:
        relative_trans = relative_trans_world

    relative_xyz = (
        first_quat_inv[:, 3:4] * quat[:, :3]
        + quat[:, 3:4] * first_quat_inv[:, :3]
        + torch.cross(first_quat_inv[:, :3], quat[:, :3], dim=-1)
    )
    relative_w = first_quat_inv[:, 3:4] * quat[:, 3:4] - (
        first_quat_inv[:, :3] * quat[:, :3]
    ).sum(dim=-1, keepdim=True)
    relative_quat = torch.cat([relative_xyz, relative_w], dim=-1)
    relative_quat = relative_quat / relative_quat.norm(dim=-1, keepdim=True).clamp_min(
        1e-12
    )
    # Canonicalize the relative quaternion to the w >= 0 hemisphere. A quaternion and
    # its negation encode the SAME rotation (double cover: q == -q). Source absolute
    # quaternions in teleop logs occasionally flip sign between frames (q_t -> -q_t);
    # since the relative action is q0^{-1} (x) q_t, that sign flips the entire relative
    # quaternion too, so per-channel norm stats span both signs (q01 ~ -1, q99 ~ +1)
    # for an unchanged rotation. Forcing w >= 0 picks one representative per rotation.
    # relative_quat is in xyzw order here (index 3 == w); applied before reordering.
    relative_quat = torch.where(
        relative_quat[:, 3:4] < 0, -relative_quat, relative_quat
    )
    relative_quat = _quat_from_xyzw(relative_quat, output_quaternion_order)

    relative_pose = torch.cat([relative_trans, relative_quat], dim=-1)
    if torch.is_tensor(pose):
        target_dtype = pose.dtype if pose.is_floating_point() else torch.float32
        return relative_pose.to(dtype=target_dtype, device=pose.device)
    return relative_pose.cpu().to(dtype=torch.float32).numpy()


def _get_relative_pose_groups(config) -> list[dict]:
    """Retain the source ``_get_relative_pose_groups`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_get_relative_pose_groups; see module provenance
        (F031).
    """
    groups = config.get("relative_pose_groups")
    if groups is not None:
        return list(groups)

    if config.get("env_type") == "robotwin_tshape":
        return [
            {"pose_slice": [0, 7], "gripper_slice": [7, 8]},
            {"pose_slice": [8, 15], "gripper_slice": [15, 16]},
        ]
    return []


def resolve_velocity_canonical_dims(config) -> list[int]:
    """Retain the source ``resolve_velocity_canonical_dims`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::resolve_velocity_canonical_dims; see module
        provenance (F031).
    """
    explicit_dims = config.get("velocity_canonical_dims")
    if explicit_dims is not None:
        return sorted({int(channel) for channel in explicit_dims})

    used_channel_ids = [
        int(channel) for channel in config.get("used_action_channel_ids", [])
    ]
    velocity_dims: set[int] = set()
    for group in _get_relative_pose_groups(config):
        bounds = group.get("velocity_slice") if isinstance(group, dict) else None
        if bounds is None:
            continue
        start, end = _normalize_slice_bounds(bounds, "velocity_slice")
        for source_channel in range(start, end):
            if 0 <= source_channel < len(used_channel_ids):
                velocity_dims.add(used_channel_ids[source_channel])
    return sorted(velocity_dims)


def _normalize_slice_bounds(
    bounds: list[int] | tuple[int, int], key_name: str
) -> tuple[int, int]:
    """Retain the source ``_normalize_slice_bounds`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_normalize_slice_bounds; see module provenance
        (F031).
    """
    if len(bounds) != 2:
        raise ValueError(f"{key_name} must contain exactly 2 integers, got {bounds}")
    start, end = int(bounds[0]), int(bounds[1])
    if end <= start:
        raise ValueError(f"{key_name} must be an increasing slice, got {bounds}")
    return start, end


def _normalize_relative_action_group(group: dict) -> _ActionGroupSpec:
    """Retain the source ``_normalize_relative_action_group`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_normalize_relative_action_group; see module
        provenance (F031).
    """
    keys = set(group.keys())
    allowed_keys = {"pose_slice", "joint_slice", "velocity_slice", "gripper_slice"}
    unknown_keys = keys - allowed_keys
    if unknown_keys:
        raise ValueError(
            "relative_pose_groups entry contains unsupported key(s): "
            f"{sorted(unknown_keys)}"
        )

    has_pose = "pose_slice" in group
    has_joint = "joint_slice" in group
    has_velocity = "velocity_slice" in group
    has_gripper = "gripper_slice" in group
    primary_count = int(has_pose) + int(has_joint) + int(has_velocity)
    if primary_count > 1:
        raise ValueError(
            "relative_pose_groups entry must contain at most one of pose_slice, "
            f"joint_slice, or velocity_slice, got keys={sorted(keys)}"
        )
    if not (has_pose or has_joint or has_velocity or has_gripper):
        raise ValueError(
            "Each relative_pose_groups entry must contain pose_slice, "
            f"joint_slice, velocity_slice, or gripper_slice, got keys={sorted(keys)}"
        )
    if has_gripper and has_velocity:
        raise ValueError(
            "relative_pose_groups entry cannot attach gripper_slice to "
            f"velocity_slice, got keys={sorted(keys)}"
        )
    if has_gripper and not (has_pose or has_joint) and keys != {"gripper_slice"}:
        raise ValueError(
            "A gripper-only relative_pose_groups entry must contain only "
            f"gripper_slice, got keys={sorted(keys)}"
        )

    gripper_slice = (
        _normalize_slice_bounds(group["gripper_slice"], "gripper_slice")
        if has_gripper
        else None
    )
    if has_pose:
        return _ActionGroupSpec(
            kind="pose",
            primary_slice=_normalize_slice_bounds(group["pose_slice"], "pose_slice"),
            gripper_slice=gripper_slice,
        )
    if has_joint:
        return _ActionGroupSpec(
            kind="joint",
            primary_slice=_normalize_slice_bounds(group["joint_slice"], "joint_slice"),
            gripper_slice=gripper_slice,
        )
    if has_velocity:
        return _ActionGroupSpec(
            kind="velocity",
            primary_slice=_normalize_slice_bounds(
                group["velocity_slice"],
                "velocity_slice",
            ),
            gripper_slice=None,
        )
    return _ActionGroupSpec(
        kind="gripper",
        primary_slice=None,
        gripper_slice=gripper_slice,
    )


def _normalize_relative_action_groups(groups: list[dict]) -> list[_ActionGroupSpec]:
    """Retain the source ``_normalize_relative_action_groups`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_normalize_relative_action_groups; see module
        provenance (F031).
    """
    return [_normalize_relative_action_group(group) for group in groups]


# ---------------------------------------------------------------------------
# Config resolution helpers
# ---------------------------------------------------------------------------


def resolve_action_chunk_size_bounds(config) -> tuple[int, int]:
    """Retain the source ``resolve_action_chunk_size_bounds`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::resolve_action_chunk_size_bounds; see module
        provenance (F031).
    """
    min_size = int(config.get("action_chunk_size_min", DEFAULT_ACTION_CHUNK_SIZE_MIN))
    max_size = int(config.get("action_chunk_size_max", DEFAULT_ACTION_CHUNK_SIZE_MAX))
    if min_size <= 0:
        raise ValueError(f"action_chunk_size_min must be positive, got {min_size}")
    if max_size < min_size:
        raise ValueError(
            "action_chunk_size_max must be >= action_chunk_size_min, "
            f"got min={min_size}, max={max_size}"
        )
    return min_size, max_size


def resolve_window_size_bounds(config) -> tuple[int, int]:
    """Retain the source ``resolve_window_size_bounds`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::resolve_window_size_bounds; see module provenance
        (F031).
    """
    min_size = int(config.get("window_size_min", DEFAULT_WINDOW_SIZE_MIN))
    max_size = int(config.get("window_size_max", DEFAULT_WINDOW_SIZE_MAX))
    if min_size <= 0:
        raise ValueError(f"window_size_min must be positive, got {min_size}")
    if max_size < min_size:
        raise ValueError(
            f"window_size_max must be >= window_size_min, got min={min_size}, max={max_size}"
        )
    return min_size, max_size


def resolve_max_action_chunk_size(config) -> int:
    """Retain the source ``resolve_max_action_chunk_size`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::resolve_max_action_chunk_size; see module
        provenance (F031).
    """
    return resolve_action_chunk_size_bounds(config)[1]


def resolve_relative_pose_frame(config) -> RelativePoseFrame:
    """Retain the source ``resolve_relative_pose_frame`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::resolve_relative_pose_frame; see module provenance
        (F031).
    """
    frame = config.get("relative_pose_frame", "world_frame")
    if frame not in RELATIVE_POSE_FRAMES:
        raise ValueError(
            "relative_pose_frame must be either 'local_frame' or 'world_frame', "
            f"got {frame!r}"
        )
    return frame


def resolve_action_anchor_mode(config) -> ActionAnchorMode:
    """Return ``action_anchor_mode`` from the config, defaulting to legacy ``chunk``.

    ``chunk`` keeps the existing per-chunk anchor (each chunk uses its own first
    valid pose). ``episode`` reuses the window's first valid pose as the anchor
    for every action in the window, which matches the inference-time convention
    used by ``examples/Robotwin/eval_files/lingbot_va/eval_robotwin.py`` when its
    CLI is launched with ``--anchor_mode episode``.

    Provenance:
        Extracted from archived NOE source::resolve_action_anchor_mode; see module provenance
        (F031).
    """
    mode = config.get("action_anchor_mode", "chunk")
    if mode not in ACTION_ANCHOR_MODES:
        raise ValueError(
            f"action_anchor_mode must be either 'chunk' or 'episode', got {mode!r}"
        )
    return cast(ActionAnchorMode, mode)


def _iter_action_chunk_slices(
    length: int,
    chunk_step_size: int | None,
    *,
    chunk_grouping_start_from_one: bool = False,
    prefix_step_size: int = 1,
):
    """Retain the source ``_iter_action_chunk_slices`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_iter_action_chunk_slices; see module provenance
        (F031).
    """
    yield from iter_chunk_slices(
        length,
        chunk_step_size,
        chunk_grouping_start_from_one=chunk_grouping_start_from_one,
        prefix_step_size=prefix_step_size,
    )


def _relative_pose_from_first_valid(
    pose: np.ndarray | torch.Tensor,
    valid_mask: np.ndarray | torch.Tensor | None,
    *,
    relative_pose_frame: RelativePoseFrame,
    quaternion_order: QuaternionOrder,
) -> np.ndarray | torch.Tensor:
    """Retain the source ``_relative_pose_from_first_valid`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_relative_pose_from_first_valid; see module
        provenance (F031).
    """
    if valid_mask is None:
        return get_relative_pose(
            pose,
            frame=relative_pose_frame,
            quaternion_order=quaternion_order,
            output_quaternion_order=ACTION_QUATERNION_ORDER,
        )

    if torch.is_tensor(valid_mask):
        valid_indices = torch.nonzero(valid_mask.to(dtype=torch.bool), as_tuple=False)
        if valid_indices.numel() == 0:
            return torch.zeros_like(pose)
        first_valid = int(valid_indices.flatten()[0].item())
    else:
        valid_indices = np.flatnonzero(np.asarray(valid_mask, dtype=bool))
        if valid_indices.size == 0:
            return np.zeros_like(pose, dtype=np.float32)
        first_valid = int(valid_indices[0])

    if torch.is_tensor(pose):
        output = torch.zeros_like(pose)
    else:
        output = np.zeros_like(pose, dtype=np.float32)
    output[first_valid:] = get_relative_pose(
        pose[first_valid:],
        frame=relative_pose_frame,
        quaternion_order=quaternion_order,
        output_quaternion_order=ACTION_QUATERNION_ORDER,
    )
    return output


def _first_valid_index(valid_mask: np.ndarray | torch.Tensor | None) -> int | None:
    """Retain the source ``_first_valid_index`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_first_valid_index; see module provenance (F031).
    """
    if valid_mask is None:
        return 0
    if torch.is_tensor(valid_mask):
        valid_indices = torch.nonzero(valid_mask.to(dtype=torch.bool), as_tuple=False)
        if valid_indices.numel() == 0:
            return None
        return int(valid_indices.flatten()[0].item())

    valid_indices = np.flatnonzero(np.asarray(valid_mask, dtype=bool))
    if valid_indices.size == 0:
        return None
    return int(valid_indices[0])


def _relative_pose_from_state_anchor(
    pose: np.ndarray | torch.Tensor,
    state_pose: np.ndarray | torch.Tensor,
    valid_mask: np.ndarray | torch.Tensor | None,
    *,
    relative_pose_frame: RelativePoseFrame,
    quaternion_order: QuaternionOrder,
) -> np.ndarray | torch.Tensor:
    """Retain the source ``_relative_pose_from_state_anchor`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_relative_pose_from_state_anchor; see module
        provenance (F031).
    """
    first_valid = _first_valid_index(valid_mask)
    if first_valid is None:
        if torch.is_tensor(pose):
            return torch.zeros_like(pose)
        return np.zeros_like(pose, dtype=np.float32)

    if torch.is_tensor(pose):
        output = torch.zeros_like(pose)
        anchor_and_targets = torch.cat(
            [state_pose[first_valid : first_valid + 1], pose[first_valid:]],
            dim=0,
        )
    else:
        output = np.zeros_like(pose, dtype=np.float32)
        anchor_and_targets = np.concatenate(
            [state_pose[first_valid : first_valid + 1], pose[first_valid:]],
            axis=0,
        )
    output[first_valid:] = get_relative_pose(
        anchor_and_targets,
        frame=relative_pose_frame,
        quaternion_order=quaternion_order,
        output_quaternion_order=ACTION_QUATERNION_ORDER,
    )[1:]
    return output


def _delta_from_state_anchor(
    values: np.ndarray | torch.Tensor,
    state_values: np.ndarray | torch.Tensor | None,
    valid_mask: np.ndarray | torch.Tensor | None,
) -> np.ndarray | torch.Tensor:
    """Retain the source ``_delta_from_state_anchor`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_delta_from_state_anchor; see module provenance
        (F031).
    """
    first_valid = _first_valid_index(valid_mask)
    if first_valid is None:
        if torch.is_tensor(values):
            return torch.zeros_like(values)
        return np.zeros_like(values, dtype=np.float32)

    anchor_values = values if state_values is None else state_values
    if torch.is_tensor(values):
        output = torch.zeros_like(values)
    else:
        output = np.zeros_like(values, dtype=np.float32)
    output[first_valid:] = (
        values[first_valid:] - anchor_values[first_valid : first_valid + 1]
    )
    return output


def _relative_pose_windows_from_first_valid(
    pose: torch.Tensor,
    valid_mask: torch.Tensor | None,
    *,
    relative_pose_frame: RelativePoseFrame,
    quaternion_order: QuaternionOrder,
) -> torch.Tensor:
    """Retain the source ``_relative_pose_windows_from_first_valid`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_relative_pose_windows_from_first_valid; see module
        provenance (F031).
    """
    if pose.ndim != 3 or pose.shape[-1] != 7:
        raise ValueError(f"pose must have shape [B, T, 7], got {tuple(pose.shape)}")
    batch_size, sequence_length, _ = pose.shape
    if sequence_length <= 0:
        return pose.clone()

    if valid_mask is not None and valid_mask.shape != pose.shape[:2]:
        raise ValueError(
            "valid_mask shape must match pose batch/time dims, "
            f"got {tuple(valid_mask.shape)} vs {tuple(pose.shape[:2])}"
        )

    if valid_mask is None:
        has_valid = torch.ones(batch_size, dtype=torch.bool, device=pose.device)
        first_valid = torch.zeros(batch_size, dtype=torch.long, device=pose.device)
    else:
        valid_bool = valid_mask.to(dtype=torch.bool, device=pose.device)
        has_valid = valid_bool.any(dim=1)
        first_valid = valid_bool.to(dtype=torch.long).argmax(dim=1)

    work_dtype = (
        torch.float64
        if pose.dtype in {torch.float64, torch.float32, torch.bfloat16, torch.float16}
        else torch.float32
    )
    pose_work = pose.to(dtype=work_dtype)
    trans = pose_work[..., :3]
    quat = _quat_to_xyzw_last_dim(pose_work[..., 3:7], quaternion_order)
    quat = quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    ref_index_3 = first_valid[:, None, None].expand(-1, 1, 3)
    ref_index_4 = first_valid[:, None, None].expand(-1, 1, 4)
    first_trans = trans.gather(1, ref_index_3)
    first_quat = quat.gather(1, ref_index_4).expand_as(quat)
    first_quat_inv = torch.cat(
        [-first_quat[..., :3], first_quat[..., 3:4]],
        dim=-1,
    )

    relative_trans_world = trans - first_trans
    if relative_pose_frame == "local_frame":
        quat_vec = first_quat_inv[..., :3]
        quat_w = first_quat_inv[..., 3:4]
        uv = torch.cross(quat_vec, relative_trans_world, dim=-1)
        uuv = torch.cross(quat_vec, uv, dim=-1)
        relative_trans = relative_trans_world + 2 * (quat_w * uv + uuv)
    else:
        relative_trans = relative_trans_world

    relative_xyz = (
        first_quat_inv[..., 3:4] * quat[..., :3]
        + quat[..., 3:4] * first_quat_inv[..., :3]
        + torch.cross(first_quat_inv[..., :3], quat[..., :3], dim=-1)
    )
    relative_w = first_quat_inv[..., 3:4] * quat[..., 3:4] - (
        first_quat_inv[..., :3] * quat[..., :3]
    ).sum(dim=-1, keepdim=True)
    relative_quat = torch.cat([relative_xyz, relative_w], dim=-1)
    relative_quat = relative_quat / relative_quat.norm(dim=-1, keepdim=True).clamp_min(
        1e-12
    )
    # Canonicalize to the w >= 0 hemisphere (quaternion double cover q == -q); mirrors
    # get_relative_pose() so the batched/sliding builders stay consistent with the
    # reference path and sign-flipped source quaternions never reach the norm stats.
    # relative_quat is xyzw on the last dim here (index 3 == w), before reordering.
    relative_quat = torch.where(
        relative_quat[..., 3:4] < 0, -relative_quat, relative_quat
    )
    relative_quat = _quat_from_xyzw_last_dim(
        relative_quat,
        ACTION_QUATERNION_ORDER,
    )

    relative_pose = torch.cat([relative_trans, relative_quat], dim=-1)
    row_index = torch.arange(sequence_length, device=pose.device)[None, :]
    active_rows = has_valid[:, None] & (row_index >= first_valid[:, None])
    relative_pose = relative_pose.masked_fill(~active_rows[..., None], 0.0)
    target_dtype = pose.dtype if pose.is_floating_point() else torch.float32
    return relative_pose.to(dtype=target_dtype, device=pose.device)


def _relative_pose_windows_from_state_anchor(
    pose: torch.Tensor,
    state_pose: torch.Tensor,
    valid_mask: torch.Tensor | None,
    *,
    relative_pose_frame: RelativePoseFrame,
    quaternion_order: QuaternionOrder,
) -> torch.Tensor:
    """Retain the source ``_relative_pose_windows_from_state_anchor`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_relative_pose_windows_from_state_anchor; see
        module provenance (F031).
    """
    if pose.ndim != 3 or pose.shape[-1] != 7:
        raise ValueError(f"pose must have shape [B, T, 7], got {tuple(pose.shape)}")
    if state_pose.shape != pose.shape:
        raise ValueError(
            "state_pose shape must match pose for state-anchored relative pose, "
            f"got {tuple(state_pose.shape)} vs {tuple(pose.shape)}"
        )
    batch_size, sequence_length, _ = pose.shape
    if sequence_length <= 0:
        return pose.clone()

    if valid_mask is not None and valid_mask.shape != pose.shape[:2]:
        raise ValueError(
            "valid_mask shape must match pose batch/time dims, "
            f"got {tuple(valid_mask.shape)} vs {tuple(pose.shape[:2])}"
        )

    if valid_mask is None:
        has_valid = torch.ones(batch_size, dtype=torch.bool, device=pose.device)
        first_valid = torch.zeros(batch_size, dtype=torch.long, device=pose.device)
    else:
        valid_bool = valid_mask.to(dtype=torch.bool, device=pose.device)
        has_valid = valid_bool.any(dim=1)
        first_valid = valid_bool.to(dtype=torch.long).argmax(dim=1)

    work_dtype = (
        torch.float64
        if pose.dtype in {torch.float64, torch.float32, torch.bfloat16, torch.float16}
        else torch.float32
    )
    pose_work = pose.to(dtype=work_dtype)
    state_work = state_pose.to(dtype=work_dtype, device=pose.device)
    trans = pose_work[..., :3]
    quat = _quat_to_xyzw_last_dim(pose_work[..., 3:7], quaternion_order)
    quat = quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    state_trans = state_work[..., :3]
    state_quat = _quat_to_xyzw_last_dim(state_work[..., 3:7], quaternion_order)
    state_quat = state_quat / state_quat.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    ref_index_3 = first_valid[:, None, None].expand(-1, 1, 3)
    ref_index_4 = first_valid[:, None, None].expand(-1, 1, 4)
    first_trans = state_trans.gather(1, ref_index_3)
    first_quat = state_quat.gather(1, ref_index_4).expand_as(quat)
    first_quat_inv = torch.cat(
        [-first_quat[..., :3], first_quat[..., 3:4]],
        dim=-1,
    )

    relative_trans_world = trans - first_trans
    if relative_pose_frame == "local_frame":
        quat_vec = first_quat_inv[..., :3]
        quat_w = first_quat_inv[..., 3:4]
        uv = torch.cross(quat_vec, relative_trans_world, dim=-1)
        uuv = torch.cross(quat_vec, uv, dim=-1)
        relative_trans = relative_trans_world + 2 * (quat_w * uv + uuv)
    else:
        relative_trans = relative_trans_world

    relative_xyz = (
        first_quat_inv[..., 3:4] * quat[..., :3]
        + quat[..., 3:4] * first_quat_inv[..., :3]
        + torch.cross(first_quat_inv[..., :3], quat[..., :3], dim=-1)
    )
    relative_w = first_quat_inv[..., 3:4] * quat[..., 3:4] - (
        first_quat_inv[..., :3] * quat[..., :3]
    ).sum(dim=-1, keepdim=True)
    relative_quat = torch.cat([relative_xyz, relative_w], dim=-1)
    relative_quat = relative_quat / relative_quat.norm(dim=-1, keepdim=True).clamp_min(
        1e-12
    )
    relative_quat = torch.where(
        relative_quat[..., 3:4] < 0, -relative_quat, relative_quat
    )
    relative_quat = _quat_from_xyzw_last_dim(
        relative_quat,
        ACTION_QUATERNION_ORDER,
    )

    relative_pose = torch.cat([relative_trans, relative_quat], dim=-1)
    row_index = torch.arange(sequence_length, device=pose.device)[None, :]
    active_rows = has_valid[:, None] & (row_index >= first_valid[:, None])
    relative_pose = relative_pose.masked_fill(~active_rows[..., None], 0.0)
    target_dtype = pose.dtype if pose.is_floating_point() else torch.float32
    return relative_pose.to(dtype=target_dtype, device=pose.device)


def _delta_windows_from_state_anchor(
    values: torch.Tensor,
    state_values: torch.Tensor | None,
    valid_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Retain the source ``_delta_windows_from_state_anchor`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_delta_windows_from_state_anchor; see module
        provenance (F031).
    """
    if values.ndim != 3:
        raise ValueError(f"values must have shape [B, T, D], got {tuple(values.shape)}")
    if state_values is not None and state_values.shape != values.shape:
        raise ValueError(
            "state_values shape must match values for state-anchored deltas, "
            f"got {tuple(state_values.shape)} vs {tuple(values.shape)}"
        )
    batch_size, sequence_length, width = values.shape
    if sequence_length <= 0:
        return values.clone()
    if valid_mask is not None and valid_mask.shape != values.shape[:2]:
        raise ValueError(
            "valid_mask shape must match values batch/time dims, "
            f"got {tuple(valid_mask.shape)} vs {tuple(values.shape[:2])}"
        )

    if valid_mask is None:
        has_valid = torch.ones(batch_size, dtype=torch.bool, device=values.device)
        first_valid = torch.zeros(batch_size, dtype=torch.long, device=values.device)
    else:
        valid_bool = valid_mask.to(dtype=torch.bool, device=values.device)
        has_valid = valid_bool.any(dim=1)
        first_valid = valid_bool.to(dtype=torch.long).argmax(dim=1)

    anchor_source = (
        values if state_values is None else state_values.to(device=values.device)
    )
    ref_index = first_valid[:, None, None].expand(-1, 1, width)
    anchor = anchor_source.gather(1, ref_index)
    delta = values - anchor
    row_index = torch.arange(sequence_length, device=values.device)[None, :]
    active_rows = has_valid[:, None] & (row_index >= first_valid[:, None])
    delta = delta.masked_fill(~active_rows[..., None], 0.0)
    target_dtype = values.dtype if values.is_floating_point() else torch.float32
    return delta.to(dtype=target_dtype, device=values.device)


def _transform_pose_slices_batched(
    pose: torch.Tensor,
    slices: list[slice],
    *,
    relative_pose_frame: RelativePoseFrame,
    quaternion_order: QuaternionOrder,
    valid_mask: torch.Tensor | None = None,
    state_pose: torch.Tensor | None = None,
) -> torch.Tensor:
    """Retain the source ``_transform_pose_slices_batched`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_transform_pose_slices_batched; see module
        provenance (F031).
    """
    if not slices:
        return pose.new_empty((0, pose.shape[-1]))
    if state_pose is not None and state_pose.shape != pose.shape:
        raise ValueError(
            "state_pose shape must match pose for state-anchored relative pose, "
            f"got {tuple(state_pose.shape)} vs {tuple(pose.shape)}"
        )

    outputs: list[torch.Tensor | None] = [None] * len(slices)
    by_length: dict[int, list[tuple[int, slice]]] = {}
    for index, cur_slice in enumerate(slices):
        start = 0 if cur_slice.start is None else int(cur_slice.start)
        stop = pose.shape[0] if cur_slice.stop is None else int(cur_slice.stop)
        length = max(0, stop - start)
        by_length.setdefault(length, []).append((index, slice(start, stop)))

    for length, entries in by_length.items():
        if length <= 0:
            empty = pose.new_empty((0, pose.shape[-1]))
            for output_index, _cur_slice in entries:
                outputs[output_index] = empty
            continue
        pose_windows = torch.stack([pose[cur_slice] for _idx, cur_slice in entries])
        state_windows = (
            None
            if state_pose is None
            else torch.stack([state_pose[cur_slice] for _idx, cur_slice in entries])
        )
        valid_windows = (
            None
            if valid_mask is None
            else torch.stack([valid_mask[cur_slice] for _idx, cur_slice in entries])
        )
        if state_windows is None:
            transformed = _relative_pose_windows_from_first_valid(
                pose_windows,
                valid_windows,
                relative_pose_frame=relative_pose_frame,
                quaternion_order=quaternion_order,
            )
        else:
            transformed = _relative_pose_windows_from_state_anchor(
                pose_windows,
                state_windows,
                valid_windows,
                relative_pose_frame=relative_pose_frame,
                quaternion_order=quaternion_order,
            )
        for local_index, (output_index, _cur_slice) in enumerate(entries):
            outputs[output_index] = transformed[local_index]

    return torch.cat([output for output in outputs if output is not None], dim=0)


def _transform_delta_slices_batched(
    values: torch.Tensor,
    slices: list[slice],
    *,
    valid_mask: torch.Tensor | None = None,
    state_values: torch.Tensor | None = None,
) -> torch.Tensor:
    """Retain the source ``_transform_delta_slices_batched`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_transform_delta_slices_batched; see module
        provenance (F031).
    """
    if not slices:
        return values.new_empty((0, values.shape[-1]))
    if state_values is not None and state_values.shape != values.shape:
        raise ValueError(
            "state_values shape must match values for state-anchored deltas, "
            f"got {tuple(state_values.shape)} vs {tuple(values.shape)}"
        )

    outputs: list[torch.Tensor | None] = [None] * len(slices)
    by_length: dict[int, list[tuple[int, slice]]] = {}
    for index, cur_slice in enumerate(slices):
        start = 0 if cur_slice.start is None else int(cur_slice.start)
        stop = values.shape[0] if cur_slice.stop is None else int(cur_slice.stop)
        length = max(0, stop - start)
        by_length.setdefault(length, []).append((index, slice(start, stop)))

    for length, entries in by_length.items():
        if length <= 0:
            empty = values.new_empty((0, values.shape[-1]))
            for output_index, _cur_slice in entries:
                outputs[output_index] = empty
            continue
        value_windows = torch.stack([values[cur_slice] for _idx, cur_slice in entries])
        state_windows = (
            None
            if state_values is None
            else torch.stack([state_values[cur_slice] for _idx, cur_slice in entries])
        )
        valid_windows = (
            None
            if valid_mask is None
            else torch.stack([valid_mask[cur_slice] for _idx, cur_slice in entries])
        )
        transformed = _delta_windows_from_state_anchor(
            value_windows,
            state_windows,
            valid_windows,
        )
        for local_index, (output_index, _cur_slice) in enumerate(entries):
            outputs[output_index] = transformed[local_index]

    return torch.cat([output for output in outputs if output is not None], dim=0)


def _transform_pose_sequence_reference(
    pose: np.ndarray | torch.Tensor,
    *,
    state_pose: np.ndarray | torch.Tensor | None = None,
    action_chunk_step_size: int | None = None,
    chunk_grouping_start_from_one: bool = False,
    prefix_step_size: int = 1,
    relative_pose_frame: RelativePoseFrame = "world_frame",
    quaternion_order: QuaternionOrder = "xyzw",
    valid_mask: np.ndarray | torch.Tensor | None = None,
) -> np.ndarray | torch.Tensor:
    """Retain the source ``_transform_pose_sequence_reference`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_transform_pose_sequence_reference; see module
        provenance (F031).
    """
    outputs = [
        (
            _relative_pose_from_first_valid(
                pose[cur_slice],
                None if valid_mask is None else valid_mask[cur_slice],
                relative_pose_frame=relative_pose_frame,
                quaternion_order=quaternion_order,
            )
            if state_pose is None
            else _relative_pose_from_state_anchor(
                pose[cur_slice],
                state_pose[cur_slice],
                None if valid_mask is None else valid_mask[cur_slice],
                relative_pose_frame=relative_pose_frame,
                quaternion_order=quaternion_order,
            )
        )
        for cur_slice in _iter_action_chunk_slices(
            len(pose),
            action_chunk_step_size,
            chunk_grouping_start_from_one=chunk_grouping_start_from_one,
            prefix_step_size=prefix_step_size,
        )
    ]
    if not outputs:
        if torch.is_tensor(pose):
            return pose.clone()
        return np.asarray(pose, dtype=np.float32)
    if torch.is_tensor(outputs[0]):
        return torch.cat(outputs, dim=0)
    return np.concatenate(outputs, axis=0).astype(np.float32)


def _transform_pose_sequence(
    pose: np.ndarray | torch.Tensor,
    *,
    state_pose: np.ndarray | torch.Tensor | None = None,
    action_chunk_step_size: int | None = None,
    chunk_grouping_start_from_one: bool = False,
    prefix_step_size: int = 1,
    relative_pose_frame: RelativePoseFrame = "world_frame",
    quaternion_order: QuaternionOrder = "xyzw",
    valid_mask: np.ndarray | torch.Tensor | None = None,
) -> np.ndarray | torch.Tensor:
    """Retain the source ``_transform_pose_sequence`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_transform_pose_sequence; see module provenance
        (F031).
    """
    if not torch.is_tensor(pose):
        return _transform_pose_sequence_reference(
            pose,
            state_pose=state_pose,
            action_chunk_step_size=action_chunk_step_size,
            chunk_grouping_start_from_one=chunk_grouping_start_from_one,
            prefix_step_size=prefix_step_size,
            relative_pose_frame=relative_pose_frame,
            quaternion_order=quaternion_order,
            valid_mask=valid_mask,
        )

    slices = list(
        _iter_action_chunk_slices(
            len(pose),
            action_chunk_step_size,
            chunk_grouping_start_from_one=chunk_grouping_start_from_one,
            prefix_step_size=prefix_step_size,
        )
    )
    tensor_valid_mask = None if valid_mask is None else torch.as_tensor(valid_mask)
    if tensor_valid_mask is not None:
        tensor_valid_mask = tensor_valid_mask.to(device=pose.device, dtype=torch.bool)
    tensor_state_pose = None
    if state_pose is not None:
        tensor_state_pose = torch.as_tensor(
            state_pose,
            dtype=torch.float32,
            device=pose.device,
        )
    return _transform_pose_slices_batched(
        pose,
        slices,
        relative_pose_frame=relative_pose_frame,
        quaternion_order=quaternion_order,
        valid_mask=tensor_valid_mask,
        state_pose=tensor_state_pose,
    )


def _transform_delta_sequence(
    values: np.ndarray | torch.Tensor,
    *,
    state_values: np.ndarray | torch.Tensor | None = None,
    action_chunk_step_size: int | None = None,
    chunk_grouping_start_from_one: bool = False,
    prefix_step_size: int = 1,
    valid_mask: np.ndarray | torch.Tensor | None = None,
) -> np.ndarray | torch.Tensor:
    """Retain the source ``_transform_delta_sequence`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_transform_delta_sequence; see module provenance
        (F031).
    """
    if not torch.is_tensor(values):
        outputs = [
            _delta_from_state_anchor(
                values[cur_slice],
                None if state_values is None else state_values[cur_slice],
                None if valid_mask is None else valid_mask[cur_slice],
            )
            for cur_slice in _iter_action_chunk_slices(
                len(values),
                action_chunk_step_size,
                chunk_grouping_start_from_one=chunk_grouping_start_from_one,
                prefix_step_size=prefix_step_size,
            )
        ]
        if not outputs:
            return np.asarray(values, dtype=np.float32)
        return np.concatenate(outputs, axis=0).astype(np.float32)

    slices = list(
        _iter_action_chunk_slices(
            len(values),
            action_chunk_step_size,
            chunk_grouping_start_from_one=chunk_grouping_start_from_one,
            prefix_step_size=prefix_step_size,
        )
    )
    tensor_valid_mask = None if valid_mask is None else torch.as_tensor(valid_mask)
    if tensor_valid_mask is not None:
        tensor_valid_mask = tensor_valid_mask.to(device=values.device, dtype=torch.bool)
    tensor_state_values = None
    if state_values is not None:
        tensor_state_values = torch.as_tensor(
            state_values,
            dtype=torch.float32,
            device=values.device,
        )
    return _transform_delta_slices_batched(
        values,
        slices,
        valid_mask=tensor_valid_mask,
        state_values=tensor_state_values,
    )


def transform_source_action(
    action: np.ndarray | torch.Tensor,
    config,
    *,
    action_chunk_step_size: int | None = None,
    chunk_grouping_start_from_one: bool | None = None,
    prefix_step_size: int = 1,
    action_valid_mask: np.ndarray | torch.Tensor | None = None,
    source_state: np.ndarray | torch.Tensor | None = None,
) -> np.ndarray | torch.Tensor:
    """Retain the source ``transform_source_action`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::transform_source_action; see module provenance
        (F031).
    """
    if torch.is_tensor(action):
        action = action.to(dtype=torch.float32)
        if source_state is not None:
            source_state = torch.as_tensor(
                source_state,
                dtype=torch.float32,
                device=action.device,
            )
    else:
        action = np.asarray(action, dtype=np.float32)
        if source_state is not None:
            source_state = np.asarray(source_state, dtype=np.float32)
    if source_state is not None and source_state.shape != action.shape:
        raise ValueError(
            "source_state shape must match action shape for state-anchored "
            f"relative transforms, got {tuple(source_state.shape)} vs "
            f"{tuple(action.shape)}"
        )

    groups = _get_relative_pose_groups(config)
    group_specs = _normalize_relative_action_groups(groups)
    passthrough_slices = list(config.get("action_passthrough_slices", []))

    if not groups and not passthrough_slices:
        return action

    relative_pose_frame = (
        resolve_relative_pose_frame(config) if groups else "local_frame"
    )
    quaternion_order = resolve_quaternion_order(config) if groups else "xyzw"
    anchor_mode = resolve_action_anchor_mode(config) if groups else "chunk"
    effective_chunk_step_size = (
        None if anchor_mode == "episode" else action_chunk_step_size
    )
    if chunk_grouping_start_from_one is None:
        chunk_grouping_start_from_one = resolve_chunk_grouping_start_from_one(config)
    outputs = []
    for group_spec in group_specs:
        primary_slice = group_spec.primary_slice
        if group_spec.kind == "pose":
            assert primary_slice is not None
            pose_start, pose_end = primary_slice
            pose = action[:, pose_start:pose_end]
            state_pose = (
                None if source_state is None else source_state[:, pose_start:pose_end]
            )
            outputs.append(
                _transform_pose_sequence(
                    pose,
                    state_pose=state_pose,
                    action_chunk_step_size=effective_chunk_step_size,
                    chunk_grouping_start_from_one=chunk_grouping_start_from_one,
                    prefix_step_size=prefix_step_size,
                    relative_pose_frame=relative_pose_frame,
                    quaternion_order=quaternion_order,
                    valid_mask=action_valid_mask,
                )
            )
        elif group_spec.kind == "joint":
            assert primary_slice is not None
            joint_start, joint_end = primary_slice
            joints = action[:, joint_start:joint_end]
            state_joints = (
                None if source_state is None else source_state[:, joint_start:joint_end]
            )
            outputs.append(
                _transform_delta_sequence(
                    joints,
                    state_values=state_joints,
                    action_chunk_step_size=effective_chunk_step_size,
                    chunk_grouping_start_from_one=chunk_grouping_start_from_one,
                    prefix_step_size=prefix_step_size,
                    valid_mask=action_valid_mask,
                )
            )
        elif group_spec.kind == "velocity":
            assert primary_slice is not None
            _append_action_slice(outputs, action, primary_slice)

        gripper_slice = group_spec.gripper_slice
        if gripper_slice is not None:
            _append_action_slice(outputs, action, gripper_slice)

    for passthrough_slice in passthrough_slices:
        _append_action_slice(
            outputs,
            action,
            _normalize_slice_bounds(passthrough_slice, "action_passthrough_slices"),
        )

    if not outputs:
        raise ValueError(
            "relative_pose_groups/action_passthrough_slices are configured but no output "
            "channels were produced."
        )

    if torch.is_tensor(outputs[0]):
        return torch.cat(outputs, dim=1)
    return np.concatenate(outputs, axis=1).astype(np.float32)


def _flat_indices_from_slices(
    slices: list[slice],
    *,
    device: torch.device,
) -> torch.Tensor:
    """Retain the source ``_flat_indices_from_slices`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_flat_indices_from_slices; see module provenance
        (F031).
    """
    if not slices:
        return torch.empty((0,), dtype=torch.long, device=device)
    return torch.cat(
        [
            torch.arange(
                0 if cur_slice.start is None else int(cur_slice.start),
                0 if cur_slice.stop is None else int(cur_slice.stop),
                dtype=torch.long,
                device=device,
            )
            for cur_slice in slices
        ],
        dim=0,
    )


def _append_action_slice(outputs: list, action, bounds: tuple[int, int]) -> None:
    """Retain the source ``_append_action_slice`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_append_action_slice; see module provenance (F031).
    """
    start, end = bounds
    outputs.append(action[:, start:end])


def _append_indexed_action_slice(
    outputs: list,
    action: torch.Tensor,
    row_indices: torch.Tensor,
    bounds: tuple[int, int],
) -> None:
    """Retain the source ``_append_indexed_action_slice`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_append_indexed_action_slice; see module provenance
        (F031).
    """
    start, end = bounds
    outputs.append(action.index_select(0, row_indices)[:, start:end])


def _transform_source_action_for_slices(
    action: torch.Tensor,
    config,
    *,
    action_slices: list[slice],
    row_indices: torch.Tensor,
    action_valid_mask: torch.Tensor | None = None,
    source_state: torch.Tensor | None = None,
) -> torch.Tensor:
    """Retain the source ``_transform_source_action_for_slices`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_transform_source_action_for_slices; see module
        provenance (F031).
    """
    action = action.to(dtype=torch.float32)
    if source_state is not None:
        source_state = source_state.to(dtype=torch.float32, device=action.device)
        if source_state.shape != action.shape:
            raise ValueError(
                "source_state shape must match action shape for state-anchored "
                f"relative transforms, got {tuple(source_state.shape)} vs "
                f"{tuple(action.shape)}"
            )
    row_indices = row_indices.to(device=action.device, dtype=torch.long)
    groups = _get_relative_pose_groups(config)
    group_specs = _normalize_relative_action_groups(groups)
    passthrough_slices = list(config.get("action_passthrough_slices", []))

    if not groups and not passthrough_slices:
        return action.index_select(0, row_indices)

    relative_pose_frame = (
        resolve_relative_pose_frame(config) if groups else "local_frame"
    )
    quaternion_order = resolve_quaternion_order(config) if groups else "xyzw"
    valid_mask = (
        None
        if action_valid_mask is None
        else action_valid_mask.to(device=action.device, dtype=torch.bool)
    )
    outputs = []
    for group_spec in group_specs:
        primary_slice = group_spec.primary_slice
        if group_spec.kind == "pose":
            assert primary_slice is not None
            pose_start, pose_end = primary_slice
            pose = action[:, pose_start:pose_end]
            state_pose = (
                None if source_state is None else source_state[:, pose_start:pose_end]
            )
            outputs.append(
                _transform_pose_slices_batched(
                    pose,
                    action_slices,
                    relative_pose_frame=relative_pose_frame,
                    quaternion_order=quaternion_order,
                    valid_mask=valid_mask,
                    state_pose=state_pose,
                )
            )
        elif group_spec.kind == "joint":
            assert primary_slice is not None
            joint_start, joint_end = primary_slice
            joints = action[:, joint_start:joint_end]
            state_joints = (
                None if source_state is None else source_state[:, joint_start:joint_end]
            )
            outputs.append(
                _transform_delta_slices_batched(
                    joints,
                    action_slices,
                    valid_mask=valid_mask,
                    state_values=state_joints,
                )
            )
        elif group_spec.kind == "velocity":
            assert primary_slice is not None
            _append_indexed_action_slice(outputs, action, row_indices, primary_slice)

        gripper_slice = group_spec.gripper_slice
        if gripper_slice is not None:
            _append_indexed_action_slice(outputs, action, row_indices, gripper_slice)

    gathered_action = None
    for passthrough_slice in passthrough_slices:
        if gathered_action is None:
            gathered_action = action.index_select(0, row_indices)
        _append_action_slice(
            outputs,
            gathered_action,
            _normalize_slice_bounds(passthrough_slice, "action_passthrough_slices"),
        )

    if not outputs:
        raise ValueError(
            "relative_pose_groups/action_passthrough_slices are configured but no output "
            "channels were produced."
        )
    return torch.cat(outputs, dim=1)


def align_action_channels(
    action: np.ndarray,
    action_mask: np.ndarray,
    config,
) -> tuple[np.ndarray, np.ndarray]:
    """Retain the source ``align_action_channels`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::align_action_channels; see module provenance
        (F031).
    """
    expected_source_dim = len(config.used_action_channel_ids)
    if action.shape[-1] != expected_source_dim:
        raise ValueError(
            "Action dimension mismatch after preprocessing: "
            f"expected {expected_source_dim} channels from used_action_channel_ids, "
            f"got {action.shape[-1]}."
        )

    if torch.is_tensor(action):
        action = action.to(dtype=torch.float32)
        action_mask = action_mask.to(dtype=torch.bool, device=action.device)
        pad_action = torch.zeros(
            (action.shape[0], 1),
            dtype=action.dtype,
            device=action.device,
        )
        pad_mask = torch.zeros(
            (action_mask.shape[0], 1),
            dtype=torch.bool,
            device=action_mask.device,
        )
        action_padded = torch.cat([action, pad_action], dim=1)
        action_mask_padded = torch.cat([action_mask, pad_mask], dim=1)
        reorder_idx = torch.as_tensor(
            config.inverse_used_action_channel_ids,
            dtype=torch.long,
            device=action.device,
        )
        return (
            action_padded.index_select(1, reorder_idx),
            action_mask_padded.index_select(1, reorder_idx),
        )

    action = np.asarray(action, dtype=np.float32)
    action_mask = np.asarray(action_mask, dtype=bool)
    action_padded = np.pad(action, ((0, 0), (0, 1)), mode="constant", constant_values=0)
    action_mask_padded = np.pad(
        action_mask, ((0, 0), (0, 1)), mode="constant", constant_values=False
    )
    action_aligned = action_padded[:, config.inverse_used_action_channel_ids]
    action_mask_aligned = action_mask_padded[:, config.inverse_used_action_channel_ids]
    return action_aligned, action_mask_aligned


# ---------------------------------------------------------------------------
# Temporal inference helpers
# ---------------------------------------------------------------------------


def infer_sampled_video_frames_per_latent(
    video_num_frames: int,
    latent_num_frames: int,
) -> int:
    """Retain the source ``infer_sampled_video_frames_per_latent`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::infer_sampled_video_frames_per_latent; see module
        provenance (F031).
    """
    if video_num_frames <= 0:
        raise ValueError(f"video_num_frames must be positive, got {video_num_frames}")
    if latent_num_frames <= 0:
        raise ValueError(f"latent_num_frames must be positive, got {latent_num_frames}")
    # LeRobot latent payloads store sampled video-frame ids, while `latent_num_frames`
    # is the VAE-compressed temporal length. These lengths are therefore often not
    # exactly divisible by the temporal downsample factor (for example 755 video frames
    # -> 189 latent frames with a factor of 4). Use a ceil ratio so temporal clipping
    # works for the actual latent payload format instead of assuming exact divisibility.
    return max(1, int(np.ceil(video_num_frames / latent_num_frames)))


def infer_frame_stride(
    frame_ids,
    original_video_fps: float | None = None,
    sampled_video_fps: float | None = None,
) -> int:
    """Retain the source ``infer_frame_stride`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::infer_frame_stride; see module provenance (F031).
    """
    frame_ids = np.asarray(frame_ids)
    if frame_ids.size > 1:
        return max(1, int(frame_ids[1] - frame_ids[0]))

    if (
        original_video_fps is not None
        and sampled_video_fps is not None
        and original_video_fps > 0
        and sampled_video_fps > 0
    ):
        return max(1, int(round(original_video_fps / sampled_video_fps)))
    return 1


# ---------------------------------------------------------------------------
# Action tensor builders
# ---------------------------------------------------------------------------


def prepare_raw_action_tensor(
    local_start_frame: int,
    latent_frame_ids,
    latent_frame_num: int,
    action,
    config,
    *,
    frame_stride_override: int | None = None,
    sampled_video_frames_per_latent_override: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Retain the source ``prepare_raw_action_tensor`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::prepare_raw_action_tensor; see module provenance
        (F031).
    """
    latent_frame_ids = np.asarray(latent_frame_ids)
    if latent_frame_ids.size == 0:
        raise ValueError("latent_frame_ids is empty")
    latent_frame_num = int(latent_frame_num)
    if latent_frame_num <= 0:
        raise ValueError(f"latent_frame_num must be positive, got {latent_frame_num}")

    action_tensor = action if torch.is_tensor(action) else torch.as_tensor(action)
    action_tensor = action_tensor.to(dtype=torch.float32)
    if action_tensor.ndim != 2:
        raise ValueError(
            f"action must have shape [T, D], got {tuple(action_tensor.shape)}"
        )

    # `actions_per_frame` is the true action density on the source-frame timeline.
    # The latent temporal compression factor is inferred separately from the payload.
    actions_per_frame = int(config.get("actions_per_frame", 1))
    if actions_per_frame <= 0:
        raise ValueError(f"actions_per_frame must be positive, got {actions_per_frame}")

    act_shift = max(0, int(latent_frame_ids[0] - local_start_frame))
    frame_stride = (
        int(frame_stride_override)
        if frame_stride_override is not None
        else infer_frame_stride(latent_frame_ids)
    )
    sampled_video_frames_per_latent = (
        int(sampled_video_frames_per_latent_override)
        if sampled_video_frames_per_latent_override is not None
        else infer_sampled_video_frames_per_latent(
            int(latent_frame_ids.size),
            latent_frame_num,
        )
    )
    actions_per_latent_frame = (
        frame_stride * sampled_video_frames_per_latent * actions_per_frame
    )

    action_tensor = action_tensor[act_shift * actions_per_frame :]
    valid_steps = torch.ones(
        action_tensor.shape[0],
        dtype=torch.bool,
        device=action_tensor.device,
    )

    head_pad = actions_per_latent_frame
    if head_pad > 0:
        head_action_pad = torch.zeros(
            (head_pad, action_tensor.shape[-1]),
            dtype=action_tensor.dtype,
            device=action_tensor.device,
        )
        head_valid_pad = torch.zeros(
            (head_pad,),
            dtype=torch.bool,
            device=valid_steps.device,
        )
        action_tensor = torch.cat([head_action_pad, action_tensor], dim=0)
        valid_steps = torch.cat([head_valid_pad, valid_steps], dim=0)

    required_action_num = latent_frame_num * actions_per_latent_frame
    if action_tensor.shape[0] < required_action_num:
        tail_pad = required_action_num - action_tensor.shape[0]
        tail_action_pad = torch.zeros(
            (tail_pad, action_tensor.shape[-1]),
            dtype=action_tensor.dtype,
            device=action_tensor.device,
        )
        tail_valid_pad = torch.zeros(
            (tail_pad,),
            dtype=torch.bool,
            device=valid_steps.device,
        )
        action_tensor = torch.cat([action_tensor, tail_action_pad], dim=0)
        valid_steps = torch.cat([valid_steps, tail_valid_pad], dim=0)
    else:
        action_tensor = action_tensor[:required_action_num]
        valid_steps = valid_steps[:required_action_num]

    raw_action = rearrange(
        action_tensor,
        "(f n) c -> f n c",
        f=latent_frame_num,
        n=actions_per_latent_frame,
    )
    step_valid_mask = rearrange(
        valid_steps,
        "(f n) -> f n",
        f=latent_frame_num,
        n=actions_per_latent_frame,
    )
    return raw_action, step_valid_mask


def next_state_anchor_from_action(
    action: np.ndarray | torch.Tensor,
) -> np.ndarray | torch.Tensor:
    """Synthesize current-state anchors from a next-state action stream.

    For datasets without an observation.state/state column, actions may already
    be next-state targets (action[t] == state[t + 1]). The current-state anchor
    for row t is therefore the previous action row. The first row has no
    previous action, so it is duplicated.

    Provenance:
        Extracted from archived NOE source::next_state_anchor_from_action; see module
        provenance (F031).
    """
    if torch.is_tensor(action):
        if action.shape[0] <= 1:
            return action.clone()
        return torch.cat([action[:1], action[:-1]], dim=0)
    arr = np.asarray(action)
    if arr.shape[0] <= 1:
        return arr.copy()
    return np.concatenate([arr[:1], arr[:-1]], axis=0)


def _validate_raw_action_and_mask(
    raw_action: torch.Tensor,
    step_valid_mask: torch.Tensor,
    *,
    raw_state: torch.Tensor | None = None,
) -> None:
    """Retain the source ``_validate_raw_action_and_mask`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_validate_raw_action_and_mask; see module
        provenance (F031).
    """
    if raw_action.ndim != 3:
        raise ValueError(
            f"raw_action must have shape [F, N, D], got {tuple(raw_action.shape)}"
        )
    if raw_state is not None and raw_state.shape != raw_action.shape:
        raise ValueError(
            "raw_state shape must match raw_action shape for state-anchored "
            f"relative transforms, got {tuple(raw_state.shape)} vs {tuple(raw_action.shape)}"
        )
    if step_valid_mask.shape != raw_action.shape[:2]:
        raise ValueError(
            "step_valid_mask shape must match raw_action frame/action dims, "
            f"got {tuple(step_valid_mask.shape)} vs {tuple(raw_action.shape[:2])}"
        )


def _build_aligned_chunk_relative_actions_reference(
    raw_action: torch.Tensor,
    step_valid_mask: torch.Tensor,
    config,
    *,
    chunk_size_frames: int,
    chunk_grouping_start_from_one: bool | None = None,
    raw_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Retain the source ``_build_aligned_chunk_relative_actions_reference`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_build_aligned_chunk_relative_actions_reference;
        see module provenance (F031).
    """
    _validate_raw_action_and_mask(raw_action, step_valid_mask, raw_state=raw_state)
    latent_frame_num, actions_per_latent_frame, _ = raw_action.shape
    flat_action = raw_action.reshape(latent_frame_num * actions_per_latent_frame, -1)
    flat_state = (
        None
        if raw_state is None
        else raw_state.reshape(latent_frame_num * actions_per_latent_frame, -1)
    )
    flat_valid = step_valid_mask.reshape(latent_frame_num * actions_per_latent_frame)
    chunk_step_size = int(chunk_size_frames) * actions_per_latent_frame
    if chunk_grouping_start_from_one is None:
        chunk_grouping_start_from_one = resolve_chunk_grouping_start_from_one(config)
    source_action = transform_source_action(
        flat_action,
        config,
        action_chunk_step_size=chunk_step_size,
        chunk_grouping_start_from_one=chunk_grouping_start_from_one,
        prefix_step_size=actions_per_latent_frame,
        action_valid_mask=flat_valid,
        source_state=flat_state,
    )
    source_mask = flat_valid[:, None].expand(-1, source_action.shape[-1])
    return align_action_channels(source_action, source_mask, config)


def build_aligned_chunk_relative_actions(
    raw_action: torch.Tensor,
    step_valid_mask: torch.Tensor,
    config,
    *,
    chunk_size_frames: int,
    chunk_grouping_start_from_one: bool | None = None,
    raw_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Retain the source ``build_aligned_chunk_relative_actions`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::build_aligned_chunk_relative_actions; see module
        provenance (F031).
    """
    _validate_raw_action_and_mask(raw_action, step_valid_mask, raw_state=raw_state)
    latent_frame_num, actions_per_latent_frame, _ = raw_action.shape
    flat_action = raw_action.reshape(latent_frame_num * actions_per_latent_frame, -1)
    flat_state = (
        None
        if raw_state is None
        else raw_state.reshape(latent_frame_num * actions_per_latent_frame, -1)
    )
    flat_valid = step_valid_mask.reshape(latent_frame_num * actions_per_latent_frame)
    if resolve_action_anchor_mode(config) == "episode":
        chunk_step_size = None
    else:
        chunk_step_size = int(chunk_size_frames) * actions_per_latent_frame
    if chunk_grouping_start_from_one is None:
        chunk_grouping_start_from_one = resolve_chunk_grouping_start_from_one(config)
    action_slices = list(
        _iter_action_chunk_slices(
            flat_action.shape[0],
            chunk_step_size,
            chunk_grouping_start_from_one=chunk_grouping_start_from_one,
            prefix_step_size=actions_per_latent_frame,
        )
    )
    row_indices = _flat_indices_from_slices(action_slices, device=flat_action.device)
    source_action = _transform_source_action_for_slices(
        flat_action,
        config,
        action_slices=action_slices,
        row_indices=row_indices,
        action_valid_mask=flat_valid,
        source_state=flat_state,
    )
    source_mask = flat_valid.index_select(0, row_indices)[:, None].expand(
        -1,
        source_action.shape[-1],
    )
    return align_action_channels(source_action, source_mask, config)


def sliding_chunk_flat_indices(
    latent_frame_num: int,
    actions_per_latent_frame: int,
    *,
    chunk_size_frames: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Retain the source ``sliding_chunk_flat_indices`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::sliding_chunk_flat_indices; see module provenance
        (F031).
    """
    latent_frame_num = int(latent_frame_num)
    actions_per_latent_frame = int(actions_per_latent_frame)
    chunk_size_frames = int(chunk_size_frames)
    if latent_frame_num <= 0:
        return torch.empty((0,), dtype=torch.long, device=device)
    if actions_per_latent_frame <= 0:
        raise ValueError(
            f"actions_per_latent_frame must be positive, got {actions_per_latent_frame}"
        )
    if chunk_size_frames <= 0:
        raise ValueError(f"chunk_size_frames must be positive, got {chunk_size_frames}")
    chunks = []
    for frame_start in range(latent_frame_num):
        frame_end = min(latent_frame_num, frame_start + chunk_size_frames)
        row_start = frame_start * actions_per_latent_frame
        row_end = frame_end * actions_per_latent_frame
        chunks.append(torch.arange(row_start, row_end, dtype=torch.long, device=device))
    return (
        torch.cat(chunks, dim=0)
        if chunks
        else torch.empty((0,), dtype=torch.long, device=device)
    )


def _sliding_action_chunk_slices(
    latent_frame_num: int,
    actions_per_latent_frame: int,
    *,
    chunk_size_frames: int,
    chunk_grouping_start_from_one: bool,
) -> list[slice]:
    """Retain the source ``_sliding_action_chunk_slices`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_sliding_action_chunk_slices; see module provenance
        (F031).
    """
    slices: list[slice] = []
    for frame_start in range(int(latent_frame_num)):
        frame_end = min(int(latent_frame_num), frame_start + int(chunk_size_frames))
        row_start = frame_start * int(actions_per_latent_frame)
        row_end = frame_end * int(actions_per_latent_frame)
        if not chunk_grouping_start_from_one:
            slices.append(slice(row_start, row_end))
            continue

        prefix_end = min(row_start + int(actions_per_latent_frame), row_end)
        slices.append(slice(row_start, prefix_end))
        if prefix_end < row_end:
            slices.append(slice(prefix_end, row_end))
    return slices


def build_sliding_aligned_chunk_relative_actions(
    raw_action: torch.Tensor,
    step_valid_mask: torch.Tensor,
    config,
    *,
    chunk_size_frames: int,
    chunk_grouping_start_from_one: bool | None = None,
    raw_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Retain the source ``build_sliding_aligned_chunk_relative_actions`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::build_sliding_aligned_chunk_relative_actions; see
        module provenance (F031).
    """
    _validate_raw_action_and_mask(raw_action, step_valid_mask, raw_state=raw_state)
    latent_frame_num, actions_per_latent_frame, _ = raw_action.shape
    if chunk_grouping_start_from_one is None:
        chunk_grouping_start_from_one = resolve_chunk_grouping_start_from_one(config)

    flat_action = raw_action.reshape(latent_frame_num * actions_per_latent_frame, -1)
    flat_state = (
        None
        if raw_state is None
        else raw_state.reshape(latent_frame_num * actions_per_latent_frame, -1)
    )
    flat_valid = step_valid_mask.reshape(latent_frame_num * actions_per_latent_frame)
    if resolve_action_anchor_mode(config) == "episode":
        action_slices = [slice(0, flat_action.shape[0])]
        row_indices = torch.arange(
            flat_action.shape[0], dtype=torch.long, device=flat_action.device
        )
    else:
        action_slices = _sliding_action_chunk_slices(
            latent_frame_num,
            actions_per_latent_frame,
            chunk_size_frames=chunk_size_frames,
            chunk_grouping_start_from_one=bool(chunk_grouping_start_from_one),
        )
        row_indices = sliding_chunk_flat_indices(
            latent_frame_num,
            actions_per_latent_frame,
            chunk_size_frames=chunk_size_frames,
            device=flat_action.device,
        )
    source_action = _transform_source_action_for_slices(
        flat_action,
        config,
        action_slices=action_slices,
        row_indices=row_indices,
        action_valid_mask=flat_valid,
        source_state=flat_state,
    )
    source_mask = flat_valid.index_select(0, row_indices)[:, None].expand(
        -1,
        source_action.shape[-1],
    )
    aligned_action, aligned_mask = align_action_channels(
        source_action,
        source_mask,
        config,
    )
    return aligned_action, aligned_mask, row_indices


def build_model_actions_from_raw(
    raw_action: torch.Tensor,
    step_valid_mask: torch.Tensor,
    config,
    *,
    q01,
    q99,
    chunk_size_frames: int,
    chunk_grouping_start_from_one: bool | None = None,
    raw_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Retain the source ``build_model_actions_from_raw`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::build_model_actions_from_raw; see module provenance
        (F031).
    """
    aligned_action, aligned_mask = build_aligned_chunk_relative_actions(
        raw_action,
        step_valid_mask,
        config,
        chunk_size_frames=chunk_size_frames,
        chunk_grouping_start_from_one=chunk_grouping_start_from_one,
        raw_state=raw_state,
    )
    latent_frame_num, actions_per_latent_frame, _ = raw_action.shape

    q01_tensor = torch.as_tensor(
        q01,
        dtype=aligned_action.dtype,
        device=aligned_action.device,
    )[None]
    q99_tensor = torch.as_tensor(
        q99,
        dtype=aligned_action.dtype,
        device=aligned_action.device,
    )[None]
    action_aligned = (aligned_action - q01_tensor) / (
        q99_tensor - q01_tensor + 1e-6
    ) * 2.0 - 1.0
    action_aligned = action_aligned.clamp(-1.5, 1.5)
    action_aligned = rearrange(
        action_aligned,
        "(f n) c -> c f n 1",
        f=latent_frame_num,
        n=actions_per_latent_frame,
    )
    action_mask_aligned = rearrange(
        aligned_mask,
        "(f n) c -> c f n 1",
        f=latent_frame_num,
        n=actions_per_latent_frame,
    )
    action_aligned = action_aligned * action_mask_aligned.to(dtype=action_aligned.dtype)
    return action_aligned.float(), action_mask_aligned.bool()
