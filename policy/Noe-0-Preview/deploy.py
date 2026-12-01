import numpy as np


ACTION_COMPONENTS = {
    "left_ee_pose": 7,
    "left_ee_joint_state": 1,
    "right_ee_pose": 7,
    "right_ee_joint_state": 1,
}


def _validate_actions(actions):
    if not isinstance(actions, (list, tuple)) or not actions:
        raise ValueError("Policy must return a nonempty EEF action chunk")
    for action in actions:
        if not isinstance(action, dict) or set(action) != set(ACTION_COMPONENTS):
            raise ValueError("Policy action must contain the four EEF components")
        for name, dimension in ACTION_COMPONENTS.items():
            value = np.asarray(action[name])
            if (
                value.shape != (dimension,)
                or not np.issubdtype(value.dtype, np.number)
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"Invalid policy action component: {name}")
    return actions


def eval_one_episode(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    while not TASK_ENV.is_episode_end():
        obs = TASK_ENV.get_obs()
        model_client.call(func_name="update_obs", obs=obs)
        actions = _validate_actions(model_client.call(func_name="get_action"))
        for action_idx, action in enumerate(actions):
            TASK_ENV.take_action(action)
            if TASK_ENV.is_episode_end() or action_idx + 1 == len(actions):
                break
            model_client.call(func_name="update_obs", obs=TASK_ENV.get_obs())


def eval_one_episode_batch(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    while not TASK_ENV.is_episode_end():
        env_idx_list = TASK_ENV.get_running_env_idx_list()
        if not env_idx_list:
            break
        model_client.call(
            func_name="update_obs_batch", obs=TASK_ENV.get_obs_batch(env_idx_list)
        )
        actions = model_client.call(func_name="get_action_batch", obs=env_idx_list)
        if not isinstance(actions, (list, tuple)) or len(actions) != len(env_idx_list):
            raise ValueError(
                "Policy batch must contain one action chunk per environment"
            )
        actions = [_validate_actions(chunk) for chunk in actions]
        if len({len(chunk) for chunk in actions}) != 1:
            raise ValueError("Policy batch action chunks must have equal lengths")
        chunk_size = len(actions[0])
        for action_idx in range(chunk_size):
            TASK_ENV.take_action_batch(
                [env_actions[action_idx] for env_actions in actions], env_idx_list
            )
            if TASK_ENV.is_episode_end() or action_idx + 1 == chunk_size:
                break
            running = set(TASK_ENV.get_running_env_idx_list())
            active = [
                index
                for index, env_idx in enumerate(env_idx_list)
                if env_idx in running
            ]
            actions = [actions[index] for index in active]
            env_idx_list = [env_idx_list[index] for index in active]
            if not env_idx_list:
                break
            model_client.call(
                func_name="update_obs_batch", obs=TASK_ENV.get_obs_batch(env_idx_list)
            )
