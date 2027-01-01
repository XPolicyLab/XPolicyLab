"""RoboDojo observations turned into :class:`Frame` objects."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .frames import pose_from_reading
from .scene_facts import SIDES

#: our name of each camera -> RoboDojo's key
VISION_KEYS = {"head": "cam_head", "left_wrist": "cam_left_wrist", "right_wrist": "cam_right_wrist"}
CAMERA_NAMES = tuple(VISION_KEYS)
#: where the client loop puts the episode status inside obs["additional_info"]
STATUS_FIELD = "gigabrain_raasc"


@dataclass
class ArmState:
    joints: np.ndarray  #: six angles (rad)
    flange: np.ndarray  #: wrist pose in the world (4x4)
    gripper: float  #: the opening command RoboDojo applied, 0 closed .. 1 open


@dataclass
class _Readings:
    """What one observation read: its number, the arms, the pictures and the instruction (Frame's leading fields)."""

    seq: int
    arms: dict[str, ArmState]
    images: dict[str, np.ndarray]  #: camera name -> RGB uint8
    instruction: str


@dataclass
class Frame(_Readings):
    """One observation: arm readings, camera pictures and the episode status."""

    step: int | None = None  #: actions executed so far, as deploy.py counts them
    pictures_behind: int = 0
    info: dict[str, Any] = field(default_factory=dict)
    pictured_arms: dict[str, ArmState] | None = None  #: the arms as the pictures show them, when those run behind

    #: the arms as the pictures show them (the latest arms when the pictures are not behind)
    arms_in_pictures = property(lambda frame: frame.pictured_arms or frame.arms)


def _whole(value) -> int | None:
    with suppress(TypeError, ValueError):
        return int(value)
    return None


def _first(value, empty):
    """A text, or the first entry of a list of texts (``empty`` for an empty list)."""
    if isinstance(value, (list, tuple)):
        return value[0] if value else empty
    return value


def _opening(raw) -> float:
    try:
        return float(np.asarray(raw, float).reshape(-1)[0])
    except (TypeError, ValueError, IndexError):
        return 1.0


def _arm_state(state: dict, side: str) -> ArmState:
    wrist = state.get(f"{side}_ee_pose")
    return ArmState(
        joints=np.asarray(state.get(f"{side}_arm_joint_state", [0.0] * 6), float).reshape(-1)[:6],
        flange=np.eye(4) if wrist is None or len(wrist) < 7 else pose_from_reading(wrist),
        gripper=_opening(state.get(f"{side}_ee_joint_state", [1.0])))


def _pictures(obs: dict) -> dict[str, np.ndarray]:
    found = {}
    for name, key in VISION_KEYS.items():
        try:
            raw = np.asarray(obs["vision"][key]["color"])
        except (KeyError, TypeError):
            continue
        if raw.ndim == 3 and raw.shape[2] >= 3:
            found[name] = np.ascontiguousarray(raw[:, :, :3]).astype(np.uint8, copy=False)
    return found


def read_observation(obs: dict[str, Any], seq: int, previous: Frame | None = None) -> Frame:
    state = obs.get("state") or {}
    arms = {side: _arm_state(state, side) for side in SIDES}
    images = _pictures(obs)
    status = dict((obs.get("additional_info") or {}).get(STATUS_FIELD) or {})
    late = int(status.get("pictures_behind", 0) or 0)
    # the model gets the official detailed description, not the short instruction, and never the task's name
    detailed = _first((obs.get("extra_info") or {}).get("detailed_instruction"), None)
    short = _first(obs.get("instruction") or "", "")
    if not detailed and (seq == 0 or previous is None):
        print("[raasc] WARNING: no detailed_instruction in obs; keeping the short instruction", flush=True)
    frame = Frame(seq, arms, images, str(detailed or short), step=_whole(status.get("step")),
                  pictures_behind=late, info=status,
                  pictured_arms=previous.arms if late and previous is not None else None)
    frame.info.pop("task_name", None)
    return frame
