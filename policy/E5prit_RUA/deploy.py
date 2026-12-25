"""Single-environment XPolicyLab deployment loop for E5prit_RUA.

Only calls TASK_ENV.is_episode_end(), TASK_ENV.get_obs(), and TASK_ENV.take_action().
Keepalive {"wait": True} responses poll without advancing simulator ticks.
"""

from copy import deepcopy
import time

import numpy as np

from XPolicyLab.utils.action_chunks import validate_action_chunk


def _extract_hold_action(obs):
    state = obs.get("state", {})
    if not isinstance(state, dict):
        raise ValueError("observation missing state dictionary")
    hold = {}
    for key, val in state.items():
        if key.endswith("_arm_joint_state") or key.endswith("_ee_joint_state"):
            arr = np.asarray(val, dtype=np.float64).reshape(-1).copy()
            if arr.size == 0 or not np.isfinite(arr).all():
                raise ValueError(f"invalid joint field {key}")
            hold[key] = arr
    if not hold:
        raise ValueError("observation state contains no arm or gripper joint fields")
    return hold


def _normalize_step_dict(step):
    if not isinstance(step, dict) or not step:
        raise ValueError("expected non-empty action dictionary")
    out = {}
    for key, val in step.items():
        arr = np.asarray(val, dtype=np.float64).reshape(-1).copy()
        if arr.size == 0 or not np.isfinite(arr).all():
            raise ValueError(f"invalid action value for {key}")
        out[key] = arr
    return out


def eval_episode(TASK_ENV, model_client, *, poll_s=0.02):
    model_client.call(func_name="reset")
    hold = None
    try:
        while not TASK_ENV.is_episode_end():
            obs = TASK_ENV.get_obs()
            model_client.call(func_name="update_obs", obs=obs)
            if hold is None:
                actions = model_client.call(func_name="get_action")
                while isinstance(actions, dict) and actions.get("wait") is True:
                    if TASK_ENV.is_episode_end():
                        return
                    time.sleep(poll_s)
                    actions = model_client.call(func_name="get_action")
                if isinstance(actions, dict) and actions.get("finish") is True:
                    hold = _extract_hold_action(obs)
            if hold is not None:
                actions = [deepcopy(hold)]
            if isinstance(actions, dict) or not actions:
                raise ValueError("expected non-empty action chunk")
            validate_action_chunk(actions, TASK_ENV)
            checked = [_normalize_step_dict(step) for step in actions]
            for idx, action in enumerate(checked):
                if TASK_ENV.is_episode_end():
                    return
                if idx > 0:
                    model_client.call(func_name="update_obs", obs=TASK_ENV.get_obs())
                TASK_ENV.take_action(action)
    finally:
        model_client.call(func_name="reset")


def eval_one_episode(TASK_ENV, model_client):
    return eval_episode(TASK_ENV, model_client, poll_s=0.02)


def eval_one_episode_batch(TASK_ENV, model_client):
    del model_client
    raise NotImplementedError(
        "E5prit_RUA supports single-environment evaluation only; keep eval_batch: false in deploy.yml."
    )
