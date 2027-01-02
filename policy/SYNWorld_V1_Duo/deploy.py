"""RoboDojo control loops for the XPolicyLab WebSocket client."""

import os
from typing import Any

from XPolicyLab.policy.SYNWorld_V1_Duo.synworld import CONTROL_HZ
from XPolicyLab.utils.action_chunks import validate_action_batch, validate_action_chunk


def _observation(env: Any, obs: dict) -> dict:
    """Attach the control tick and a stable episode identity for sampling diffusion noise."""
    index = int(obs["env_idx"])
    if hasattr(env, "env_seeds"):
        frequency = obs.get("additional_info", {}).get("frequency")
        if frequency is not None and frequency != CONTROL_HZ:
            raise ValueError(f"SYNWorld-V1-Duo requires {CONTROL_HZ} Hz observations, got {frequency}")
        task = str(env.task_name)
        seed = int(env.eval_seed)
        layout = int(env.env_seeds[index])
        tick = int(env.take_action_cnt[index])
    elif os.getenv("EVAL_ENV_TYPE") == "debug" and hasattr(env, "episode_step"):
        task, seed, layout = str(env.deploy_cfg["task_name"]), 0, index
        tick = int(env.episode_step)
    else:
        # External clients must supply their own episode metadata.
        return obs

    # The layout seed follows the episode even when the active batch changes order.
    identity = {
        "task_id": task,
        "eval_seed": seed,
        "layout_id": layout,
        "episode_id": f"{task}/{seed}/{layout}",
    }
    return dict(obs, synworld_episode=identity, synworld_tick=tick)


def eval_one_episode(TASK_ENV: Any, model_client: Any) -> None:
    """Execute one episode and send measured state and images on every control tick."""
    model_client.call(func_name="reset")
    while not TASK_ENV.is_episode_end():
        obs = _observation(TASK_ENV, TASK_ENV.get_obs())
        model_client.call(func_name="update_obs", obs=obs)
        actions = model_client.call(func_name="get_action")
        validate_action_chunk(actions, TASK_ENV)

        # The next planning request supplies the observation after the final action.
        for step, action in enumerate(actions):
            TASK_ENV.take_action(action)
            if TASK_ENV.is_episode_end() or step + 1 == len(actions):
                break
            obs = _observation(TASK_ENV, TASK_ENV.get_obs())
            model_client.call(func_name="update_obs", obs=obs)


def _update_batch(env: Any, client: Any, indices: list[int]) -> None:
    """Forward one simultaneous observation per active environment in request order."""
    observations = env.get_obs_batch(indices)
    if [int(obs["env_idx"]) for obs in observations] != indices:
        raise ValueError("Observation batch does not match active environment IDs")
    client.call(
        func_name="update_obs_batch",
        obs=[_observation(env, obs) for obs in observations],
    )


def eval_one_episode_batch(TASK_ENV: Any, model_client: Any) -> None:
    """Validate the full response before advancing any environment in the batch."""
    model_client.call(func_name="reset")
    while not TASK_ENV.is_episode_end():
        indices = list(TASK_ENV.get_running_env_idx_list())
        if not indices:
            break
        _update_batch(TASK_ENV, model_client, indices)
        actions = model_client.call(func_name="get_action_batch", obs=indices)
        horizon = validate_action_batch(actions, len(indices), TASK_ENV)

        for step in range(horizon):
            TASK_ENV.take_action_batch([chunk[step] for chunk in actions], indices)
            if TASK_ENV.is_episode_end() or step + 1 == horizon:
                break

            # Preserve the original chunk order when an environment finishes mid-plan.
            running = set(TASK_ENV.get_running_env_idx_list())
            keep = [i for i, index in enumerate(indices) if index in running]
            if not keep:
                return
            indices = [indices[i] for i in keep]
            actions = [actions[i] for i in keep]
            _update_batch(TASK_ENV, model_client, indices)
