"""Standard evaluation loops for the absolute EEF adapter."""

from XPolicyLab.utils.action_chunks import validate_action_batch, validate_action_chunk


def eval_one_episode(TASK_ENV, model_client):
    if not getattr(TASK_ENV, "action_type", None):
        TASK_ENV.action_type = "ee"
    model_client.call(func_name="reset")
    while not TASK_ENV.is_episode_end():
        model_client.call(func_name="update_obs", obs=TASK_ENV.get_obs())
        actions = model_client.call(func_name="get_action")
        validate_action_chunk(actions, TASK_ENV)
        for step, action in enumerate(actions):
            TASK_ENV.take_action(action)
            if TASK_ENV.is_episode_end() or step + 1 == len(actions):
                break
            model_client.call(func_name="update_obs", obs=TASK_ENV.get_obs())


def eval_one_episode_batch(TASK_ENV, model_client):
    if not getattr(TASK_ENV, "action_type", None):
        TASK_ENV.action_type = "ee"
    model_client.call(func_name="reset")
    while not TASK_ENV.is_episode_end():
        indices = TASK_ENV.get_running_env_idx_list()
        if len(indices) == 0:
            break
        model_client.call(func_name="update_obs_batch", obs=TASK_ENV.get_obs_batch(indices))
        actions = model_client.call(func_name="get_action_batch", obs=indices)
        size = validate_action_batch(actions, len(indices), TASK_ENV)
        for step in range(size):
            TASK_ENV.take_action_batch([row[step] for row in actions], indices)
            if TASK_ENV.is_episode_end() or step + 1 == size:
                break
            running = set(TASK_ENV.get_running_env_idx_list())
            keep = [i for i, index in enumerate(indices) if index in running]
            indices = [indices[i] for i in keep]
            actions = [actions[i] for i in keep]
            if len(indices) == 0:
                break
            model_client.call(func_name="update_obs_batch", obs=TASK_ENV.get_obs_batch(indices))
