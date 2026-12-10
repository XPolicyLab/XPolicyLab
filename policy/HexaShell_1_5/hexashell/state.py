"""One observation from RoboDojo, parsed into what the agent's tools use."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .geometry import pose_from_xyzwxyz
from .world import ARMS

#: RoboDojo camera keys -> the names the agent uses.
CAMERA_KEYS = {"cam_head": "head", "cam_left_wrist": "left_wrist", "cam_right_wrist": "right_wrist"}
CAMERAS = tuple(CAMERA_KEYS.values())


@dataclass
class ArmReading:
    joints: np.ndarray  # 6 joint angles (rad)
    flange: np.ndarray  # 4x4 world pose of link6 (RoboDojo's <arm>_ee_pose)
    gripper: float  # reported gripper value (0 closed .. 1 open): the command RoboDojo applied


@dataclass
class Snapshot:
    """The robot and its cameras at one observation."""

    seq: int
    arms: dict[str, ArmReading]
    images: dict[str, np.ndarray]  # camera name -> RGB uint8 (H, W, 3)
    instruction: str
    #: RoboDojo's official task text (Description + public Scoring), obs["extra_info"]["detailed_instruction"];
    #: None from an environment that does not supply it (RoboDojo before 2026-11-14)
    detailed_instruction: str | None = None
    #: the actions the policy has sent this episode (one simulator step each), counted by the policy
    step: int | None = None


def parse_obs(obs: dict[str, Any], seq: int, step: int | None = None) -> Snapshot:
    state = obs.get("state") or {}
    arms = {}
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
    images = {}
    for key, name in CAMERA_KEYS.items():
        try:
            color = obs["vision"][key]["color"]
        except (KeyError, TypeError):
            continue
        arr = np.asarray(color)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            images[name] = np.ascontiguousarray(arr[:, :, :3]).astype(np.uint8, copy=False)
    instruction = obs.get("instruction") or ""
    if isinstance(instruction, (list, tuple)):
        instruction = instruction[0] if instruction else ""
    detailed = (obs.get("extra_info") or {}).get("detailed_instruction")
    return Snapshot(
        seq=seq,
        arms=arms,
        images=images,
        instruction=str(instruction),
        detailed_instruction=str(detailed) if isinstance(detailed, str) and detailed.strip() else None,
        step=step,
    )
