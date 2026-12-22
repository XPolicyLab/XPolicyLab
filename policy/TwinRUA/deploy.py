"""Official environment bridge for TwinRUA.

Strictly obeys the RoboDojo Agent Track unstarred boundary:
- Calls ONLY TASK_ENV.is_episode_end(), TASK_ENV.get_obs(), and TASK_ENV.take_action().
- Never reads or mutates private simulator scoring, step-budget, or termination fields.
- On early agent finish (empty action chunk []), holds the latest validated observed
  joint state via TASK_ENV.take_action() until TASK_ENV.is_episode_end().
"""

from __future__ import annotations

import numpy as np

from XPolicyLab.utils.action_chunks import validate_action_batch, validate_action_chunk
from XPolicyLab.utils.process_data import get_robot_action_dim_info, get_robot_state_schema

_WAIT_SENTINEL = [{"twin_rua": "wait"}]


def _state_dims(task_env):
    robots = getattr(task_env, "robot_list", None)
    if robots and all(getattr(robot, "arm_joints_name", None) is not None for robot in robots):
        info = {"arm_dim": [len(robot.arm_joints_name) for robot in robots], "ee_dim": [1] * len(robots)}
    else:
        info = get_robot_action_dim_info("arx_x5")
    return get_robot_state_schema("joint", info)


def _is_wait_message(actions) -> bool:
    return (
        isinstance(actions, list)
        and len(actions) == 1
        and isinstance(actions[0], dict)
        and actions[0] == _WAIT_SENTINEL[0]
    )


def _extract_passive_hold(obs, dims) -> dict[str, np.ndarray] | None:
    """Build a stationary joint hold solely from validated obs['state']."""
    if not isinstance(obs, dict):
        return None
    state = obs.get("state")
    if not isinstance(state, dict):
        return None
    hold: dict[str, np.ndarray] = {}
    for key, expected_dim in dims.items():
        if key not in state:
            return None
        raw = np.asarray(state[key])
        if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
            return None
        vec = np.asarray(raw, dtype=np.float32).reshape(-1)
        if vec.size != expected_dim or not np.isfinite(vec).all():
            return None
        if key.endswith("_ee_joint_state"):
            vec = np.clip(vec, 0.0, 1.0)
        hold[key] = vec.copy()
    return hold


def eval_one_episode(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    try:
        dims = _state_dims(TASK_ENV)
        while not TASK_ENV.is_episode_end():
            obs = TASK_ENV.get_obs()
            last_valid_hold = _extract_passive_hold(obs, dims)
            model_client.call(func_name="update_obs", obs=obs)
            actions = model_client.call(func_name="get_action")
            while _is_wait_message(actions):
                actions = model_client.call(func_name="get_action")

            if isinstance(actions, list) and len(actions) == 0:
                if last_valid_hold is None:
                    raise ValueError(
                        "Cannot enter passive joint hold on empty action chunk "
                        "without a validated observed joint state"
                    )
                validate_action_chunk([last_valid_hold], TASK_ENV)
                while not TASK_ENV.is_episode_end():
                    TASK_ENV.take_action(last_valid_hold)
                break

            validate_action_chunk(actions, TASK_ENV)
            for action_idx, action in enumerate(actions):
                last_valid_hold = None
                TASK_ENV.take_action(action)
                if TASK_ENV.is_episode_end() or action_idx + 1 == len(actions):
                    break
                obs = TASK_ENV.get_obs()
                last_valid_hold = _extract_passive_hold(obs, dims)
                model_client.call(func_name="update_obs", obs=obs)
    except BaseException:
        try:
            model_client.call(func_name="trial_end", obs={})
        except Exception:
            pass
        raise
    else:
        model_client.call(func_name="trial_end", obs={})


def eval_one_episode_batch(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    while not TASK_ENV.is_episode_end():
        env_idx_list = TASK_ENV.get_running_env_idx_list()
        if len(env_idx_list) == 0:
            break
        obs_list = TASK_ENV.get_obs_batch(env_idx_list)
        model_client.call(func_name="update_obs_batch", obs=obs_list)
        actions = model_client.call(func_name="get_action_batch", obs=env_idx_list)
        chunk_size = validate_action_batch(actions, len(env_idx_list), TASK_ENV)
        for action_idx in range(chunk_size):
            current_action_list = [env_actions[action_idx] for env_actions in actions]
            TASK_ENV.take_action_batch(current_action_list, env_idx_list)
            if TASK_ENV.is_episode_end() or action_idx + 1 == chunk_size:
                break
            running = set(TASK_ENV.get_running_env_idx_list())
            active_batch_idx = [i for i, env_idx in enumerate(env_idx_list) if env_idx in running]
            actions = [actions[i] for i in active_batch_idx]
            env_idx_list = [env_idx_list[i] for i in active_batch_idx]
            if not env_idx_list:
                break
            model_client.call(func_name="update_obs_batch", obs=TASK_ENV.get_obs_batch(env_idx_list))
