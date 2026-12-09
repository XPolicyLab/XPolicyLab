"""SO(3) geometry, 80D bimanual joint+EEF slot encoding/decoding, and q01/q99 normalization."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

# Common Aloha-Agilex base convention: +world Y forward, -world X left, +world Z up.
WORLD_TO_FLU = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
BASE_ORIGIN_IN_SCENE = np.array([-0.65, 0.0, 0.0], dtype=np.float32)

# Active dimensions inside the 80D unified bimanual representation.
JOINT_SLOTS = (0, 1, 2, 3, 4, 5, 16, 29, 30, 31, 32, 33, 34, 45)
STATE_EEF_SLOTS = tuple(range(7, 16)) + tuple(range(36, 45))
ACTION_EEF_SLOTS = tuple(range(7, 13)) + tuple(range(36, 42))
STATE_SLOTS = tuple(sorted((*JOINT_SLOTS, *STATE_EEF_SLOTS)))
ACTION_SLOTS = tuple(sorted((*JOINT_SLOTS, *ACTION_EEF_SLOTS)))
STATE_PACK_SLOTS = (*JOINT_SLOTS, *STATE_EEF_SLOTS)   # 32 channels
ACTION_PACK_SLOTS = (*JOINT_SLOTS, *ACTION_EEF_SLOTS) # 26 channels
GRIPPER_SLOTS = (16, 45)
ROT6D_SLOTS = frozenset(range(10, 16)) | frozenset(range(39, 45))


def pose_matrices(eef: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert [..., 16] world EEF poses (left xyz+wxyz+grip, right xyz+wxyz+grip) to scene FLU positions & rotations."""
    eef = np.asarray(eef, dtype=np.float64)
    if eef.shape[-1:] != (16,) or not np.isfinite(eef).all():
        raise ValueError(f"Expected finite [..., 16] EEF poses, got {eef.shape}")
    q = eef[..., [3, 4, 5, 6, 11, 12, 13, 14]].reshape(*eef.shape[:-1], 2, 4)
    norms = np.linalg.norm(q, axis=-1)
    if np.any(np.abs(norms - 1.0) > 5e-3):
        raise ValueError("Invalid wxyz quaternion in EEF pose")
    q = q / np.maximum(norms[..., None], 1e-8)
    matrices = Rotation.from_quat(q[..., [1, 2, 3, 0]].reshape(-1, 4)).as_matrix()
    matrices = matrices.reshape(*q.shape[:-1], 3, 3)
    positions = eef[..., [0, 1, 2, 8, 9, 10]].reshape(*eef.shape[:-1], 2, 3)
    return np.einsum("ij,...aj->...ai", WORLD_TO_FLU, positions), WORLD_TO_FLU @ matrices


def physical_state(joint14: np.ndarray, world_ee16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack [..., 14] joint+gripper and [..., 16] world EEF poses into physical [..., 80] state in Aloha base frame."""
    joint = np.asarray(joint14, dtype=np.float32)
    if joint.shape[-1:] != (14,) or not np.isfinite(joint).all():
        raise ValueError(f"Expected finite [..., 14] joint states, got {joint.shape}")
    positions, rotations = pose_matrices(world_ee16)
    values = np.zeros((*joint.shape[:-1], 80), dtype=np.float32)
    values[..., list(JOINT_SLOTS)] = joint
    for arm, start in enumerate((7, 36)):
        values[..., start : start + 3] = positions[..., arm, :] - BASE_ORIGIN_IN_SCENE
        values[..., start + 3 : start + 6] = rotations[..., arm, :, 0]
        values[..., start + 6 : start + 9] = rotations[..., arm, :, 1]
    mask = np.zeros_like(values, dtype=bool)
    mask[..., list(STATE_SLOTS)] = True
    return values, mask


def _unpack_bounds(raw: dict[str, Any], kind: str, pack_slots: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    if "q01" not in raw or "q99" not in raw:
        raise ValueError(f"Missing 'q01' or 'q99' keys for {kind} normalization")
    low = np.asarray(raw["q01"], dtype=np.float32)
    high = np.asarray(raw["q99"], dtype=np.float32)
    expected = (len(pack_slots),)
    if low.shape != expected or high.shape != expected:
        raise ValueError(f"Expected {expected[0]}D normalization bounds for {kind}, got {low.shape} and {high.shape}")
    if not (np.isfinite(low).all() and np.isfinite(high).all()):
        raise ValueError(f"Non-finite normalization bounds for {kind}")
    if np.any(low > high):
        raise ValueError(f"Invalid normalization bounds for {kind}: q01 exceeds q99")
    full_low = np.zeros(80, dtype=np.float32)
    full_high = np.zeros(80, dtype=np.float32)
    full_low[list(pack_slots)] = low
    full_high[list(pack_slots)] = high
    return full_low, full_high


def load_norm_stats(path: str | Path) -> dict[str, Any]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if "state" not in raw or "action" not in raw:
        raise ValueError("Normalization JSON must contain 'state' and 'action' entries")
    s_low, s_high = _unpack_bounds(raw["state"], "state", STATE_PACK_SLOTS)
    a_low, a_high = _unpack_bounds(raw["action"], "action", ACTION_PACK_SLOTS)
    return {
        "state": {"q01": s_low, "q99": s_high},
        "action": {"q01": a_low, "q99": a_high},
    }


def normalize_q01_q99(
    values: np.ndarray,
    stats: dict[str, Any],
    kind: str,
    mask: np.ndarray | None = None,
    clip: bool = False,
) -> np.ndarray:
    """Linearly map [q01, q99] -> [-1, 1], zeroing inactive or constant dimensions."""
    values = np.asarray(values, dtype=np.float32)
    low = np.asarray(stats[kind]["q01"], dtype=np.float32)
    high = np.asarray(stats[kind]["q99"], dtype=np.float32)
    valid = np.ones(values.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    clean = np.where(valid, values, low)
    spread = high - low
    varying = spread > 0
    scaled = 2.0 * (clean - low) / np.where(varying, spread, 1.0) - 1.0
    result = np.where(varying, np.clip(scaled, -1.0, 1.0) if clip else scaled, 0.0)
    return np.where(valid, result, 0.0).astype(np.float32)


def denormalize_action(values: np.ndarray, stats: dict[str, Any], clip: bool = False) -> np.ndarray:
    """Invert q01/q99 normalization on [..., 80] normalized action predictions."""
    values = np.asarray(values, dtype=np.float32)
    low = np.asarray(stats["action"]["q01"], dtype=np.float32)
    high = np.asarray(stats["action"]["q99"], dtype=np.float32)
    clipped = np.clip(values, -1.0, 1.0) if clip else values
    return (((clipped + 1.0) * 0.5) * (high - low) + low).astype(np.float32)


def encode_state(joint14: np.ndarray, world_ee16: np.ndarray, stats: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    values, mask = physical_state(joint14, world_ee16)
    return normalize_q01_q99(values, stats, "state", mask, clip=False), mask


def decode_joints(packed_action: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
    """Extract 14D absolute joint + gripper targets from [..., 80] normalized actions."""
    return denormalize_action(packed_action, stats, clip=False)[..., list(JOINT_SLOTS)]


def active_action_dim_mask() -> np.ndarray:
    mask = np.zeros(80, dtype=bool)
    mask[list(ACTION_SLOTS)] = True
    return mask
