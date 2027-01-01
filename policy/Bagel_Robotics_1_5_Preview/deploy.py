"""Load the single-client loop without importing the server's torch dependencies."""
from importlib import import_module
from pathlib import Path

from XPolicyLab.utils.action_chunks import validate_action_batch


_policy_name = Path(__file__).resolve().parent.name
_episode = import_module(f"XPolicyLab.policy.{_policy_name}.runtime.bagel_robotics.episode")
eval_one_episode = _episode.eval_one_episode


def eval_one_episode_batch(TASK_ENV, model_client):

    model_client.call(func_name="reset")

    while not TASK_ENV.is_episode_end():
        env_idx_list = TASK_ENV.get_running_env_idx_list()
        if len(env_idx_list) == 0:
            break
        obs_list = TASK_ENV.get_obs_batch(env_idx_list)
        model_client.call(func_name="update_obs_batch", obs=obs_list)
        actions = model_client.call(func_name="get_action_batch", obs=env_idx_list)

        chunk_size = validate_action_batch(actions, len(env_idx_list), _episode.ee_validation_env(TASK_ENV))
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
