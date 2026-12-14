# SPDX-License-Identifier: Apache-2.0
# Compliance lineage and changes: docs/submission_compliance.md.
"""Strict observation parser for RoboDojo.

Only whitelisted public observation fields are extracted:
- ``instruction``
- ``extra_info["detailed_instruction"]`` (when present)
- ``state``: ``{left,right}_{arm_joint_state,ee_pose,ee_joint_state}``
- ``vision``: ``{cam_head,cam_left_wrist,cam_right_wrist}["color"]``

All other fields (including any host metadata, step limits, task names, seeds, or depth)
are intentionally ignored to enforce strict RoboDojo observation boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from riemann_rua.robot.control.rig import ARMS
from riemann_rua.robot.geometry import pose_from_xyzwxyz

#: RoboDojo camera keys -> agent camera names.
CAMERA_KEYS = {
    "cam_head": "head",
    "cam_left_wrist": "left_wrist",
    "cam_right_wrist": "right_wrist",
}
CAMERAS = tuple(CAMERA_KEYS.values())


@dataclass
class ArmReading:
    joints: np.ndarray  # 6 joint angles (rad)
    flange: np.ndarray  # 4x4 world pose of link6 (RoboDojo's <arm>_ee_pose)
    gripper: float  # reported gripper value (0 closed .. 1 open)


@dataclass
class Snapshot:
    """Whitelisted robot state and RGB images at one observation step."""

    seq: int
    arms: dict[str, ArmReading]
    images: dict[str, np.ndarray]  # camera name -> RGB uint8 (H, W, 3)
    instruction: str
    detailed_instruction: str | None = None
    step: int = 0
    pictured_arms: dict[str, ArmReading] | None = None

    @property
    def arms_in_pictures(self) -> dict[str, ArmReading]:
        return self.pictured_arms or self.arms


def parse_obs(obs: dict[str, Any], seq: int, previous: Snapshot | None = None) -> Snapshot:
    """Parse strictly whitelisted public fields from a RoboDojo observation dict."""
    state = obs.get("state") or {}
    arms: dict[str, ArmReading] = {}
    for arm in ARMS:
        joints = np.asarray(state.get(f"{arm}_arm_joint_state", [0.0] * 6), float).reshape(-1)[:6]
        ee = state.get(f"{arm}_ee_pose")
        flange = pose_from_xyzwxyz(ee) if ee is not None and len(ee) >= 7 else np.eye(4)
        grip = state.get(f"{arm}_ee_joint_state", [1.0])
        try:
            g = float(np.asarray(grip, float).reshape(-1)[0])
        except (TypeError, ValueError, IndexError):
            g = 1.0
        arms[arm] = ArmReading(joints=joints, flange=flange, gripper=g)

    images: dict[str, np.ndarray] = {}
    vision = obs.get("vision") or {}
    for key, name in CAMERA_KEYS.items():
        cam_entry = vision.get(key) if isinstance(vision, dict) else None
        if not isinstance(cam_entry, dict) or "color" not in cam_entry:
            continue
        arr = np.asarray(cam_entry["color"])
        if arr.ndim == 3 and arr.shape[2] >= 3:
            images[name] = np.ascontiguousarray(arr[:, :, :3]).astype(np.uint8, copy=False)

    instruction = obs.get("instruction") or ""
    if isinstance(instruction, (list, tuple)):
        instruction = instruction[0] if instruction else ""

    extra_info = obs.get("extra_info") or {}
    detailed = extra_info.get("detailed_instruction") if isinstance(extra_info, dict) else None
    if isinstance(detailed, (list, tuple)):
        detailed = detailed[0] if detailed else None
    detailed_instruction = str(detailed).strip() if isinstance(detailed, str) and detailed.strip() else None
    if detailed_instruction is None and previous is not None:
        detailed_instruction = previous.detailed_instruction

    return Snapshot(
        seq=seq,
        arms=arms,
        images=images,
        instruction=str(instruction),
        detailed_instruction=detailed_instruction,
        step=int(seq),
    )
