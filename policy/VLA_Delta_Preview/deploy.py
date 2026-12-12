"""XPolicyLab evaluation loops with per-step gripper postprocessing."""

from .pose_grip import PoseGripController


def eval_one_episode(TASK_ENV, model_client):
    gripper = PoseGripController()
    model_client.call(func_name="reset")

    while not TASK_ENV.is_episode_end():
        obs = TASK_ENV.get_obs()
        model_client.call(func_name="update_obs", obs=obs)
        actions = model_client.call(func_name="get_action")
        if not actions:
            raise ValueError("Policy returned an empty action chunk")

        for action_idx, action in enumerate(actions):
            TASK_ENV.take_action(gripper.apply(action, obs["state"], obs.get("env_idx", 0)))

            if TASK_ENV.is_episode_end() or action_idx + 1 == len(actions):
                break

            obs = TASK_ENV.get_obs()
            model_client.call(func_name="update_obs", obs=obs)


def eval_one_episode_batch(TASK_ENV, model_client):
    gripper = PoseGripController()
    model_client.call(func_name="reset")

    while not TASK_ENV.is_episode_end():
        env_indices = list(TASK_ENV.get_running_env_idx_list())
        if not env_indices:
            break
        observations = TASK_ENV.get_obs_batch(env_indices)
        model_client.call(func_name="update_obs_batch", obs=observations)
        chunks = model_client.call(func_name="get_action_batch", obs=env_indices)
        if len(chunks) != len(env_indices) or not chunks[0]:
            raise ValueError("Policy returned an empty or incomplete action batch")
        chunk_size = len(chunks[0])
        if any(len(chunk) != chunk_size for chunk in chunks):
            raise ValueError("Policy action chunks must have equal lengths")
        chunks_by_env = dict(zip(env_indices, chunks))

        for action_idx in range(chunk_size):
            obs_by_env = {obs["env_idx"]: obs for obs in observations}
            actions = [
                gripper.apply(chunks_by_env[idx][action_idx], obs_by_env[idx]["state"], idx)
                for idx in env_indices
            ]
            TASK_ENV.take_action_batch(actions, env_indices)

            if TASK_ENV.is_episode_end() or action_idx + 1 == chunk_size:
                break

            running = set(TASK_ENV.get_running_env_idx_list())
            env_indices = [idx for idx in env_indices if idx in running]
            if not env_indices:
                break
            observations = TASK_ENV.get_obs_batch(env_indices)
            model_client.call(func_name="update_obs_batch", obs=observations)
