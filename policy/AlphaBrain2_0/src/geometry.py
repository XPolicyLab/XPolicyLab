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


def rotation_vectors(matrices: np.ndarray) -> np.ndarray:
    """Principal SO(3) logarithm: rotation matrices [..., 3, 3] -> axis-angle radians [..., 3]."""
    matrices = np.asarray(matrices, dtype=np.float64)
    flat = matrices.reshape(-1, 3, 3)
    cosine = np.clip((np.trace(flat, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cosine)
    skew = np.stack(
        (
            flat[:, 2, 1] - flat[:, 1, 2],
            flat[:, 0, 2] - flat[:, 2, 0],
            flat[:, 1, 0] - flat[:, 0, 1],
        ),
        axis=-1,
    )
    result = 0.5 * skew
    regular = (angle >= 1e-7) & (np.pi - angle >= 1e-5)
    result[regular] = skew[regular] * (angle[regular] / (2.0 * np.sin(angle[regular])))[:, None]
    for index in np.flatnonzero(np.pi - angle < 1e-5):
        symmetric = (flat[index] + np.eye(3)) / 2.0
        axis = np.sqrt(np.maximum(np.diag(symmetric), 0.0))
        largest = int(np.argmax(axis))
        if axis[largest] < 1e-8:
            raise ValueError("Cannot recover pi rotation axis")
        for other in range(3):
            if other != largest:
                axis[other] = symmetric[largest, other] / axis[largest]
        axis /= np.linalg.norm(axis)
        if np.dot(axis, skew[index]) < 0:
            axis = -axis
        result[index] = axis * angle[index]
    return result.reshape((*matrices.shape[:-2], 3))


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


def physical_action(
    joint14: np.ndarray,
    world_ee16: np.ndarray,
    anchor_ee16: np.ndarray,
    valid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack [..., H, 14] target joints and [..., H, 16] target EEFs relative to anchor [..., 16] into [..., H, 80]."""
    joint = np.asarray(joint14, dtype=np.float32)
    positions, rotations = pose_matrices(world_ee16)
    anchor_p, anchor_r = pose_matrices(anchor_ee16)
    values = np.zeros((*joint.shape[:-1], 80), dtype=np.float32)
    values[..., list(JOINT_SLOTS)] = joint
    for arm, start in enumerate((7, 36)):
        values[..., start : start + 3] = positions[..., arm, :] - anchor_p[..., None, arm, :]
        relative = rotations[..., arm, :, :] @ np.swapaxes(anchor_r[..., None, arm, :, :], -1, -2)
        values[..., start + 3 : start + 6] = rotation_vectors(relative)
    mask = np.zeros_like(values, dtype=bool)
    mask[..., list(ACTION_SLOTS)] = True
    if valid is not None:
        mask &= np.asarray(valid, dtype=bool)[..., None]
    return np.where(mask, values, 0.0).astype(np.float32), mask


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


def train_episode_range(info: dict[str, Any]) -> range:
    """LeRobot v3 represents the training split as a half-open episode range."""
    start, stop = info["splits"]["train"].split(":")
    return range(int(start), int(stop))


def compute_norm_stats(dataset_root: str | Path, horizon: int = 50) -> dict[str, dict[str, list[float]]]:
    """Compute minimal q01/q99 normalization bounds (32D state, 26D action) from a LeRobot v3.0 dataset."""
    import pyarrow.parquet as pq

    root = Path(dataset_root)
    episodes = train_episode_range(json.loads((root / "meta/info.json").read_text(encoding="utf-8")))
    filters = [("episode_index", ">=", episodes.start), ("episode_index", "<", episodes.stop)]
    parquets = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    if not parquets:
        raise FileNotFoundError(f"No parquet files found under {root / 'data'}")

    ep_ids, obs_states, obs_ees, acts, act_ees = [], [], [], [], []
    cols = ["episode_index", "observation.state", "observation.state_ee", "action", "action_ee"]
    for path in parquets:
        table = pq.read_table(path, columns=cols, filters=filters)
        if not table.num_rows:
            continue
        ep_ids.append(table["episode_index"].to_numpy(zero_copy_only=False))
        obs_states.append(np.stack(table["observation.state"].to_numpy(zero_copy_only=False)))
        obs_ees.append(np.stack(table["observation.state_ee"].to_numpy(zero_copy_only=False)))
        acts.append(np.stack(table["action"].to_numpy(zero_copy_only=False)))
        act_ees.append(np.stack(table["action_ee"].to_numpy(zero_copy_only=False)))

    if not ep_ids:
        raise ValueError(f"No training frames in {root}")
    ep_ids = np.concatenate(ep_ids)
    obs_states = np.concatenate(obs_states).astype(np.float32)
    obs_ees = np.concatenate(obs_ees).astype(np.float32)
    acts = np.concatenate(acts).astype(np.float32)
    act_ees = np.concatenate(act_ees).astype(np.float32)

    pos_s, rot_s = pose_matrices(obs_ees)
    pos_a, rot_a = pose_matrices(act_ees)
    s_q01 = np.zeros(80, dtype=np.float64)
    s_q99 = np.zeros(80, dtype=np.float64)
    gripper_set = frozenset(GRIPPER_SLOTS)
    for j, slot in enumerate(JOINT_SLOTS):
        if slot in gripper_set:
            s_q01[slot], s_q99[slot] = 0.0, 1.0
        else:
            s_q01[slot], s_q99[slot] = np.quantile(obs_states[:, j], [0.01, 0.99])
    for slot in ROT6D_SLOTS:
        s_q01[slot], s_q99[slot] = -1.0, 1.0
    # Translate the quantiles to the robot base before rounding to float32.
    for arm, start in enumerate((7, 36)):
        bounds = np.quantile(pos_s[:, arm], [0.01, 0.99], axis=0) - BASE_ORIGIN_IN_SCENE
        s_q01[start : start + 3], s_q99[start : start + 3] = bounds

    anchors, targets = [], []
    for offset in range(horizon):
        if offset == 0:
            idx = np.arange(len(ep_ids), dtype=np.int64)
            anchors.append(idx)
            targets.append(idx)
        else:
            valid = ep_ids[:-offset] == ep_ids[offset:]
            a_idx = np.flatnonzero(valid)
            anchors.append(a_idx)
            targets.append(a_idx + offset)
    a_all = np.concatenate(anchors)
    t_all = np.concatenate(targets)

    a_q01 = np.zeros(80, dtype=np.float64)
    a_q99 = np.zeros(80, dtype=np.float64)
    for j, slot in enumerate(JOINT_SLOTS):
        if slot in gripper_set:
            a_q01[slot], a_q99[slot] = 0.0, 1.0
        else:
            a_q01[slot], a_q99[slot] = np.quantile(acts[t_all, j], [0.01, 0.99])

    chunk = 2_000_000
    for arm, start in enumerate((7, 36)):
        dp_all = np.empty((len(a_all), 3), dtype=np.float32)
        dr_all = np.empty((len(a_all), 3), dtype=np.float32)
        for i in range(0, len(a_all), chunk):
            a_c = a_all[i : i + chunk]
            t_c = t_all[i : i + chunk]
            dp_all[i : i + chunk] = (pos_a[t_c, arm] - pos_s[a_c, arm]).astype(np.float32)
            rel_r = np.matmul(rot_a[t_c, arm], np.swapaxes(rot_s[a_c, arm], -1, -2))
            dr_all[i : i + chunk] = rotation_vectors(rel_r).astype(np.float32)
        for k in range(3):
            a_q01[start + k], a_q99[start + k] = np.quantile(dp_all[:, k], [0.01, 0.99])
            a_q01[start + 3 + k], a_q99[start + 3 + k] = np.quantile(dr_all[:, k], [0.01, 0.99])

    return {
        "state": {
            "q01": [float(s_q01[s]) for s in STATE_PACK_SLOTS],
            "q99": [float(s_q99[s]) for s in STATE_PACK_SLOTS],
        },
        "action": {
            "q01": [float(a_q01[s]) for s in ACTION_PACK_SLOTS],
            "q99": [float(a_q99[s]) for s in ACTION_PACK_SLOTS],
        },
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


def encode_actions(
    joint14: np.ndarray,
    world_ee16: np.ndarray,
    anchor_ee16: np.ndarray,
    stats: dict[str, Any],
    valid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    values, mask = physical_action(joint14, world_ee16, anchor_ee16, valid=valid)
    return normalize_q01_q99(values, stats, "action", mask, clip=False), mask


def decode_joints(packed_action: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
    """Extract 14D absolute joint + gripper targets from [..., 80] normalized actions."""
    return denormalize_action(packed_action, stats, clip=False)[..., list(JOINT_SLOTS)]


def active_action_dim_mask() -> np.ndarray:
    mask = np.zeros(80, dtype=bool)
    mask[list(ACTION_SLOTS)] = True
    return mask
