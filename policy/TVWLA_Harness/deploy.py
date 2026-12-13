"""RoboDojo / XPolicyLab client-side episode loop for TVWLA_Harness v7.0.

100% Section 6 compliant (never accesses reward_manager, env.success, env.end_flag, or final_check):
  - Supports non-blocking VLM think-time polling ([{"tvwla_wait": True}]) without consuming sim steps.
  - On explicit finish signal ([{"tvwla_finish": True}]), retires VLM calls and sends stationary hold
    actions (current measured arm joints + last commanded gripper values) via TASK_ENV.take_action()
    until TASK_ENV.is_episode_end() returns True naturally.
  - Validates every real action chunk with XPolicyLab.utils.action_chunks.validate_action_chunk.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np

from XPolicyLab.utils.action_chunks import validate_action_chunk


def _is_wait(actions: Any) -> bool:
    return (
        isinstance(actions, (list, tuple))
        and len(actions) == 1
        and isinstance(actions[0], dict)
        and actions[0].get("tvwla_wait") is True
    )


def _is_finish(actions: Any) -> bool:
    return (
        isinstance(actions, (list, tuple))
        and len(actions) == 1
        and isinstance(actions[0], dict)
        and actions[0].get("tvwla_finish") is True
    )


def _build_hold_action(obs: Dict[str, Any], last_action: Optional[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    """Build a stationary hold action: current measured arm joints + last commanded gripper openings."""
    state = obs.get("state", {})
    hold: Dict[str, np.ndarray] = {}
    for side in ("left", "right"):
        arm_key = f"{side}_arm_joint_state"
        grip_key = f"{side}_ee_joint_state"
        q = np.asarray(state.get(arm_key, np.zeros(6, dtype=np.float32)), dtype=np.float32).reshape(6)
        if not np.isfinite(q).all():
            q = np.zeros(6, dtype=np.float32)
        if last_action is not None and grip_key in last_action:
            g = np.asarray(last_action[grip_key], dtype=np.float32).reshape(1)
        else:
            g = np.asarray(state.get(grip_key, [1.0]), dtype=np.float32).reshape(1)
        if not np.isfinite(g).all() or not all(math.isfinite(float(x)) for x in g):
            g = np.array([1.0], dtype=np.float32)
        hold[arm_key] = q
        hold[grip_key] = np.clip(g, 0.0, 1.0).astype(np.float32)
    return hold


def eval_one_episode(TASK_ENV: Any, model_client: Any) -> None:
    model_client.call(func_name="reset")
    last_obs: Optional[Dict[str, Any]] = None
    last_action: Optional[Dict[str, Any]] = None
    finished_by_policy = False

    try:
        while not TASK_ENV.is_episode_end():
            obs = TASK_ENV.get_obs()
            last_obs = obs

            if finished_by_policy:
                hold = _build_hold_action(obs, last_action)
                validate_action_chunk([hold], TASK_ENV)
                TASK_ENV.take_action(hold)
                last_action = hold
                continue

            model_client.call(func_name="update_obs", obs=obs)
            actions = model_client.call(func_name="get_action")
            while _is_wait(actions):
                actions = model_client.call(func_name="get_action")

            if _is_finish(actions):
                finished_by_policy = True
                hold = _build_hold_action(obs, last_action)
                validate_action_chunk([hold], TASK_ENV)
                TASK_ENV.take_action(hold)
                last_action = hold
                continue

            validate_action_chunk(actions, TASK_ENV)
            for action_idx, action in enumerate(actions):
                TASK_ENV.take_action(action)
                last_action = action
                if TASK_ENV.is_episode_end() or action_idx + 1 == len(actions):
                    break
                obs = TASK_ENV.get_obs()
                last_obs = obs
                model_client.call(func_name="update_obs", obs=obs)
    finally:
        try:
            model_client.call(func_name="on_trial_end")
        except Exception as exc:  # noqa: BLE001
            print(f"[TVWLA_Harness] on_trial_end notification skipped: {exc}", flush=True)


def eval_one_episode_batch(TASK_ENV: Any, model_client: Any) -> None:
    n = int(getattr(TASK_ENV, "num_envs", 1) or 1)
    if n > 1:
        raise RuntimeError(
            f"TVWLA_Harness runs one isolated episode per policy server (eval_batch: false); got num_envs={n}."
        )
    eval_one_episode(TASK_ENV, model_client)
