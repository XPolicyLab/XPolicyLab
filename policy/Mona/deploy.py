# Modified by Ola Dimensions.
# Licensed under Apache-2.0.

"""Single and batched evaluation loops for Mona."""

from types import SimpleNamespace

from XPolicyLab.utils.action_chunks import validate_action_batch, validate_action_chunk


def _validation_env(env):
    # Some RoboDojo clients forward only transport settings in deploy_cfg.
    cfg = getattr(env, "deploy_cfg", None) or {}
    action_type = getattr(env, "action_type", None) or cfg.get("action_type")
    if action_type and action_type != "ee":
        raise ValueError(f"Mona requires ee actions, got {action_type!r}")
    if action_type or not hasattr(env, "robot_action_dim_info"):
        return env
    return SimpleNamespace(
        robot_action_dim_info=env.robot_action_dim_info, action_type="ee"
    )


def eval_one_episode(TASK_ENV, model_client):
    validation_env = _validation_env(TASK_ENV)
    model_client.call(func_name="reset")

    while not TASK_ENV.is_episode_end():
        obs = TASK_ENV.get_obs()
        model_client.call(func_name="update_obs", obs=obs)
        actions = model_client.call(func_name="get_action")
        validate_action_chunk(actions, validation_env)

        for action_idx, action in enumerate(actions):
            TASK_ENV.take_action(action)

            if TASK_ENV.is_episode_end() or action_idx + 1 == len(actions):
                break

            obs = TASK_ENV.get_obs()
            model_client.call(func_name="update_obs", obs=obs)


def _batch_observations(env, indices):
    # Keep per-environment histories separate as the active batch shrinks.
    observations = env.get_obs_batch(indices)
    return [
        dict(obs, env_idx=idx) for obs, idx in zip(observations, indices, strict=True)
    ]


def eval_one_episode_batch(TASK_ENV, model_client):
    validation_env = _validation_env(TASK_ENV)
    model_client.call(func_name="reset")

    while not TASK_ENV.is_episode_end():
        env_idx_list = TASK_ENV.get_running_env_idx_list()
        if len(env_idx_list) == 0:
            break
        obs_list = _batch_observations(TASK_ENV, env_idx_list)
        model_client.call(func_name="update_obs_batch", obs=obs_list)
        actions = model_client.call(func_name="get_action_batch", obs=env_idx_list)

        chunk_size = validate_action_batch(actions, len(env_idx_list), validation_env)
        for action_idx in range(chunk_size):
            current_action_list = [env_actions[action_idx] for env_actions in actions]
            TASK_ENV.take_action_batch(current_action_list, env_idx_list)

            if TASK_ENV.is_episode_end() or action_idx + 1 == chunk_size:
                break

            running = set(TASK_ENV.get_running_env_idx_list())
            active_batch_idx = [
                i for i, env_idx in enumerate(env_idx_list) if env_idx in running
            ]

            actions = [actions[i] for i in active_batch_idx]
            env_idx_list = [env_idx_list[i] for i in active_batch_idx]
            if not env_idx_list:
                break
            model_client.call(
                func_name="update_obs_batch",
                obs=_batch_observations(TASK_ENV, env_idx_list),
            )
