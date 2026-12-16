"""Absolute, right-first ARX X5 targets and inference bounds."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class EEFContract:
    urdf_sha256: str
    horizon: int = 32
    stride_frames: int = 1
    source_fps: float = 25.0
    reference_point: str = "x5_link6_origin"
    representation: str = "absolute_each_arm_base_link_se3_row6d_right_first"
    gripper: str = "absolute_robodojo_normalized_opening_0_1"
    normalization: str = "affine_per_component"

    action_dim = 20
    gripper_indices = (9, 19)
    layout = (
        ("right_eef_pose9d", 9),
        ("right_gripper", 1),
        ("left_eef_pose9d", 9),
        ("left_gripper", 1),
    )

    @property
    def sha256(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()

    def validate_vector(self, value):
        x = np.asarray(value, dtype=np.float32)
        if x.shape[-1:] != (self.action_dim,) or not np.isfinite(x).all():
            raise ValueError("EEF requires finite [...,20] vectors")
        return x


def _bounds(path, contract):
    raw = path.read_bytes()
    obj = json.loads(raw)
    if set(obj) != {"low", "high"}:
        raise ValueError("expected only low and high bounds")
    low, high = (contract.validate_vector(obj[key]) for key in ("low", "high"))
    if low.shape != (20,) or high.shape != (20,) or np.any(high < low):
        raise ValueError("invalid EEF bounds")
    if np.any(low[[9, 19]] != 0) or np.any(high[[9, 19]] != 1):
        raise ValueError("gripper bounds must be [0,1]")
    return low, high, raw


class EEFNormalizer:
    def __init__(self, directory, urdf_sha256):
        self.contract = EEFContract(urdf_sha256)
        self.low, high, actions = _bounds(directory / "normalization_stats.json", self.contract)
        self.scale = np.maximum(high - self.low, np.float32(1e-06))
        self.state_low, high, states = _bounds(directory / "current_eef_statistics.json", self.contract)
        rotation = [3, 4, 5, 6, 7, 8, 13, 14, 15, 16, 17, 18]
        if np.any(high <= self.state_low) or np.any(self.state_low[rotation] != -1) or np.any(high[rotation] != 1):
            raise ValueError("invalid EEF state ranges")
        self.state_width = high - self.state_low
        self.sha256 = hashlib.sha256(actions + b"\x00" + states).hexdigest()

    def encode(self, physical):
        x = self.contract.validate_vector(physical)
        return (2 * (x - self.state_low) / self.state_width - 1).astype(np.float32)

    def decode(self, value):
        x = self.contract.validate_vector(value)
        return ((x + 1) * 0.5 * self.scale + self.low).astype(np.float32)
