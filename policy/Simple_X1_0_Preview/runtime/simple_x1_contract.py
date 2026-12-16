from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

EEF_MOTION_SPECIAL_TOKEN = "<|eef_motion|>"
EEF_BIMANUAL_ACTION_LAYOUT = (
    ("right_eef_pose9d", 9),
    ("right_eef_gripper", 1),
    ("left_eef_pose9d", 9),
    ("left_eef_gripper", 1),
)


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_sha256(value: Any, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any((character not in "0123456789abcdef" for character in value))
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


@dataclass(frozen=True)
class ActionTrajectoryContract:
    """Sealed trajectory semantics shared by the head and decoder."""

    contract_id: str
    horizon: int
    stride_frames: int
    pose_representation: str
    gripper_representation: str
    normalization: str
    normalizer_sha256: str | None = None
    source_fps: float = 25.0
    layout: tuple[tuple[str, int], ...] = EEF_BIMANUAL_ACTION_LAYOUT

    def __post_init__(self) -> None:
        if not self.contract_id.strip():
            raise ValueError("action contract_id must be non-empty")
        if self.horizon <= 0 or self.stride_frames <= 0 or self.source_fps <= 0:
            raise ValueError("action horizon, stride_frames, and source_fps must be positive")
        if not self.pose_representation.strip() or not self.gripper_representation.strip():
            raise ValueError("action representations must be non-empty")
        if not self.normalization.strip():
            raise ValueError("action normalization must be non-empty")
        if self.normalizer_sha256 is not None:
            _require_sha256(self.normalizer_sha256, label="action contract normalizer_sha256")
        if not self.layout or any((not name or int(width) <= 0 for name, width in self.layout)):
            raise ValueError("action layout must contain positive named slots")

    @property
    def action_dim(self) -> int:
        return sum((int(width) for _, width in self.layout))

    def payload(self) -> dict[str, Any]:
        return {
            "version": 1,
            "contract_id": self.contract_id,
            "horizon": self.horizon,
            "stride_frames": self.stride_frames,
            "source_fps": self.source_fps,
            "representation": {
                "pose": self.pose_representation,
                "rotation": "row_major_rotation6d",
                "gripper": self.gripper_representation,
            },
            "layout": [[name, int(width)] for name, width in self.layout],
            "normalization": self.normalization,
            "normalizer_sha256": self.normalizer_sha256,
        }

    @property
    def sha256(self) -> str:
        return _canonical_sha256(self.payload())

    def sealed_payload(self) -> dict[str, Any]:
        return {**self.payload(), "contract_sha256": self.sha256}


def validate_action_trajectory_contract(
    actual: Any, *, expected: ActionTrajectoryContract, label: str
) -> Mapping[str, Any]:
    """Require an exact self-consistent seal before decoding."""
    if not isinstance(actual, Mapping):
        raise TypeError(f"{label} must be a sealed action-contract mapping")
    expected_payload = expected.sealed_payload()
    if set(actual) != set(expected_payload):
        raise ValueError(
            f"{label} fields mismatch: expected={sorted(expected_payload)}, got={sorted(actual)}"
        )
    declared_sha256 = _require_sha256(actual["contract_sha256"], label=f"{label} contract_sha256")
    unsigned = {key: actual[key] for key in expected.payload()}
    actual_sha256 = _canonical_sha256(unsigned)
    if actual_sha256 != declared_sha256:
        raise ValueError(f"{label} payload does not match its contract_sha256")
    if declared_sha256 != expected.sha256:
        raise ValueError(
            f"{label} mismatch: expected={expected.contract_id}/{expected.sha256}, got={actual.get('contract_id')}/{declared_sha256}"
        )
    return actual
