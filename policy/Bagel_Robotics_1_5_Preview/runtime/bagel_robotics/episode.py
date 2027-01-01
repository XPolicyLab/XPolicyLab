"""Bagel-Robotics-1.5-Preview single-client episode protocol, independent of the GPU runtime."""
from __future__ import annotations

import os
import socket
from types import SimpleNamespace
from typing import Any
import uuid


def fast_exact_enabled() -> bool:
    return os.environ.get("BAGEL_DISABLE_FAST_EXACT", "0").strip().lower() not in {"1", "true", "yes", "on"}


def is_history_step_reachable(
    step: int,
    replan_steps: int,
    history_stride: int = 25,
    history_condition_frames: int = 8,
) -> bool:
    """Return True iff `step` can ever be selected at any future replan `R * k` or is a replan step itself."""
    if step <= 0 or step % replan_steps == 0:
        return True
    for m in range(history_condition_frames):
        if (step + history_stride * m) % replan_steps == 0:
            return True
    return False


CLIENT_ID_FIELD = "_bagel_client_id"
SKIP_VISION_FIELD = "_bagel_skip_vision"
HISTORY_FIELD = "_bagel_observation_history"
ENCODED_HISTORY_FIELD = "__xpolicylab_batch_observations__"
_CLIENT_ID = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"
_REQUIRED_STATE_KEYS = (
    "left_ee_pose",
    "left_ee_joint_state",
    "right_ee_pose",
    "right_ee_joint_state",
)
_REQUIRED_CAM_KEYS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


# Accept packets from earlier clients without duplicating camera data on the wire.
def client_id_from(obs: dict[str, Any]) -> Any:
    return obs.get(CLIENT_ID_FIELD, obs.get("_vpp2_client_id"))


def skips_vision(obs: dict[str, Any]) -> bool:
    return bool(obs.get(SKIP_VISION_FIELD, obs.get("_vpp2_skip_vision", False)))


def observation_history_from(obs: dict[str, Any]) -> list[dict[str, Any]] | None:
    return obs.get(ENCODED_HISTORY_FIELD) or obs.get(HISTORY_FIELD, obs.get("_vpp2_observation_history"))


def _with_client_id(obs: dict[str, Any]) -> dict[str, Any]:
    tagged = dict(obs)
    tagged[CLIENT_ID_FIELD] = _CLIENT_ID
    return tagged


def _slim_client_obs(obs: dict[str, Any], *, include_vision: bool) -> dict[str, Any]:
    slim: dict[str, Any] = {
        CLIENT_ID_FIELD: _CLIENT_ID,
        "env_idx": obs.get("env_idx", 0),
    }
    for ikey in ("task_instruction", "instruction", "instructions"):
        if ikey in obs:
            slim[ikey] = obs[ikey]
    raw_state = obs.get("state")
    if isinstance(raw_state, dict):
        slim["state"] = {k: raw_state[k] for k in _REQUIRED_STATE_KEYS if k in raw_state}
    if include_vision:
        raw_vis = obs["vision"]
        slim["vision"] = {ck: {"color": raw_vis[ck]["color"]} for ck in _REQUIRED_CAM_KEYS}
    else:
        slim[SKIP_VISION_FIELD] = True
    return slim


def _history_field(history: list[dict[str, Any]]) -> str:
    # Raw RGB uses the single-client envelope. Encoded streams need the
    # shared XPolicyLab RPC field so the server visits nested observations.
    # Decoding and the two supported byte formats belong to XPolicyLab.
    for obs in history:
        for camera in obs.get("vision", {}).values():
            if getattr(camera["color"], "ndim", None) != 3:
                return ENCODED_HISTORY_FIELD
    return HISTORY_FIELD


def ee_validation_env(env: Any) -> Any:
    """Supply the policy's EE schema without changing the simulator or its transport config."""
    # RoboDojo builds a separate client deploy_cfg without the server's action_type.
    # Passing that directly to the shared validator selects its joint-space default.
    cfg = getattr(env, "deploy_cfg", None) or {}
    for declared in (getattr(env, "action_type", None), cfg.get("action_type")):
        if declared and declared != "ee":
            raise ValueError("This policy requires end-effector actions (action_type='ee')")
    dims = getattr(env, "robot_action_dim_info", None)
    if dims is None:
        return env  # Preserve the shared validator's hooks for clients without a robot schema.
    return SimpleNamespace(robot_action_dim_info=dims, action_type="ee")


def eval_one_episode(TASK_ENV: Any, model_client: Any) -> None:
    """Send every state, with reachable RGB, in one request per action chunk."""
    from XPolicyLab.utils.action_chunks import validate_action_chunk

    model_client.call(func_name="reset")
    model_client.call(func_name="reset_client", obs={CLIENT_ID_FIELD: _CLIENT_ID})
    packed = fast_exact_enabled()
    env_step = 0
    pending = []
    while not TASK_ENV.is_episode_end():
        obs = TASK_ENV.get_obs()
        if packed:
            pending.append(_slim_client_obs(obs, include_vision=True))
            payload = {
                CLIENT_ID_FIELD: _CLIENT_ID,
                "env_idx": pending[-1]["env_idx"],
                _history_field(pending): pending,
            }
            pending = []
        else:
            model_client.call(func_name="update_obs", obs=_with_client_id(obs))
            payload = {CLIENT_ID_FIELD: _CLIENT_ID}
        actions = model_client.call(func_name="get_action", obs=payload)
        validate_action_chunk(actions, ee_validation_env(TASK_ENV))
        for index, action in enumerate(actions):
            if TASK_ENV.is_episode_end():
                break
            TASK_ENV.take_action(action)
            env_step += 1
            if index != len(actions) - 1 and not TASK_ENV.is_episode_end():
                obs = TASK_ENV.get_obs()
                if packed:
                    keep = is_history_step_reachable(env_step, len(actions))
                    pending.append(_slim_client_obs(obs, include_vision=keep))
                else:
                    model_client.call(func_name="update_obs", obs=_with_client_id(obs))
