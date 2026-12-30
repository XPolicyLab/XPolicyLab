"""Public observation and wire-output compliance boundary for RoboDojo Agent Track."""
from __future__ import annotations

import os
import re
from typing import Any

import numpy as np

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
JOINTS = tuple(
    f"{side}_{joint}_joint_state"
    for side in ("left", "right")
    for joint in ("arm", "ee")
)

PRIVATE_KEY = re.compile(
    r"\b(?:"
    r"(?:native_|max_episode_|episode_)?(?:step|action)_(?:limit|budget)"
    r"|(?:remaining_(?:native_)?steps|(?:native_)?steps_(?:remaining|left))"
    r"|fits_remaining\w*"
    r"|within_(?:native_budget|remaining\w*)"
    r"|take_action_cnt"
    r"|step_lim"
    r"|native_progress"
    r"|vpp2_execute"
    r"|get_score"
    r"|TASK_ENV"
    r"|reward_manager"
    r"|episode_over"
    r"|check_success"
    r"|ground_truth"
    r"|actor_pose"
    r"|oracle_objects"
    r"|usd_prim"
    r"|gt_depth"
    r"|gt_mask"
    r"|is_grasping"
    r"|contact_force"
    r"|layout_id"
    r"|layout_json"
    r"|save_state"
    r"|restore_state"
    r")\b|\.usdz\b",
    re.IGNORECASE,
)

PRIVATE_PHRASES = (
    "tasks count as done only",
    "native-action budget",
    "exceeds remaining native steps",
)


def to_json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): to_json_safe(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [to_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def require_public(value: Any) -> None:
    """Reject private/budget fields in structured data and serialized model-facing text."""
    if isinstance(value, dict):
        for key, child in value.items():
            if isinstance(key, str) and PRIVATE_KEY.search(key):
                raise ValueError(f"Non-public robot field: {key}")
            require_public(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            require_public(child)
    elif isinstance(value, str) and not value.startswith("data:image/"):
        if PRIVATE_KEY.search(value):
            raise ValueError("Non-public robot field in string payload")
        lowered = value.casefold()
        for phrase in PRIVATE_PHRASES:
            if phrase in lowered:
                raise ValueError(f"Non-public evaluator hint in string payload: {phrase}")


def _is_encoded_image(raw_color: Any) -> bool:
    if isinstance(raw_color, (bytes, bytearray, memoryview)):
        return True
    arr = np.asarray(raw_color)
    return arr.ndim == 1 and arr.dtype == np.uint8


def filtered_observation(raw: dict[str, Any]) -> dict[str, Any]:
    """Filter a raw simulator observation down to public RoboDojo Agent Track fields."""
    instruction = (raw.get("extra_info") or {}).get("detailed_instruction")
    if (
        (not isinstance(instruction, str) or not instruction.strip())
        and str(os.environ.get("EVAL_ENV_TYPE") or "").lower() == "debug"
    ):
        instruction = raw.get("instruction") or raw.get("instructions")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("The observation must contain extra_info.detailed_instruction")
    raw_state = raw.get("state") or {}
    state = {}
    for arm in ("left", "right"):
        for field, size in (
            ("ee_pose", 7),
            ("arm_joint_state", 6),
            ("ee_joint_state", 1),
        ):
            key = f"{arm}_{field}"
            if key not in raw_state:
                continue
            values = np.asarray(raw_state[key], dtype=float)
            if values.shape != (size,) or not np.isfinite(values).all():
                raise ValueError(f"Invalid robot state: {key}")
            state[key] = values.copy()
    for req_key in JOINTS:
        if req_key not in state:
            raise ValueError(f"Missing required robot state: {req_key}")
    raw_vision = raw.get("vision") or {}
    vision = {}
    for camera in CAMERAS:
        cam_raw = raw_vision[camera]
        raw_color = cam_raw["color"]
        if _is_encoded_image(raw_color):
            color_out: Any = raw_color
        else:
            rgb = np.asarray(raw_color)
            if rgb.ndim != 3 or rgb.shape[2] not in (3, 4) or rgb.dtype != np.uint8:
                raise ValueError(f"Expected uint8 RGB for {camera}")
            color_out = rgb[:, :, :3].copy()
        cam_out: dict[str, Any] = {"color": color_out}
        for cal_key in ("intrinsic_matrix", "extrinsic_matrix", "extrinsics_matrix"):
            if cam_raw.get(cal_key) is not None:
                cam_out[cal_key] = np.asarray(cam_raw[cal_key], dtype=float).copy()
        vision[camera] = cam_out
    return {"instruction": instruction, "vision": vision, "state": state}


def hold_action(obs: dict[str, Any]) -> dict[str, list[float]]:
    """Return a neutral joint-holding action matching the latest measured joints."""
    state = obs["state"]
    return {key: [float(v) for v in state[key]] for key in JOINTS}
