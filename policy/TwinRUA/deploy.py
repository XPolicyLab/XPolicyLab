"""WebSocket deployment loops for TwinRUA."""
import numpy as np

from XPolicyLab.utils.action_chunks import validate_action_batch, validate_action_chunk


def eval_one_episode(TASK_ENV, model_client):
    last_dispatched_action = None
    try:
        model_client.call(func_name="reset")
        while not TASK_ENV.is_episode_end():
            obs = TASK_ENV.get_obs()
            model_client.call(func_name="update_obs", obs=obs)
            answer = model_client.call(func_name="get_action")
            while answer == [{"twin_rua": "wait"}]:
                answer = model_client.call(func_name="get_action")
            if answer == [{"twin_rua": "hold"}]:
                hold = last_dispatched_action
                if hold is None:
                    try:
                        hold = {
                            key: np.array(obs["state"][key], dtype=np.float32, copy=True)
                            for arm in ("left", "right")
                            for key in (f"{arm}_arm_joint_state", f"{arm}_ee_joint_state")
                        }
                    except (KeyError, TypeError, OverflowError) as error:
                        raise ValueError("TwinRUA hold requires valid observed joint state") from error
                    validate_action_chunk([hold], TASK_ENV)
                while not TASK_ENV.is_episode_end():
                    TASK_ENV.take_action(hold)
                break
            validate_action_chunk(answer, TASK_ENV)
            for action in answer:
                TASK_ENV.take_action(action)
                last_dispatched_action = action
                if TASK_ENV.is_episode_end():
                    break
    except BaseException:
        try:
            model_client.call(func_name="trial_end", obs={})
        except Exception:
            pass
        raise
    else:
        model_client.call(func_name="trial_end", obs={})


def eval_one_episode_batch(TASK_ENV, model_client):
    try:
        model_client.call(func_name="reset")
        while not TASK_ENV.is_episode_end():
            env_idx_list = TASK_ENV.get_running_env_idx_list()
            if not env_idx_list:
                break
            model_client.call(func_name="update_obs_batch", obs=TASK_ENV.get_obs_batch(env_idx_list))
            actions = model_client.call(func_name="get_action_batch", obs=env_idx_list)
            chunk_size = validate_action_batch(actions, len(env_idx_list), TASK_ENV)
            for action_idx in range(chunk_size):
                TASK_ENV.take_action_batch([chunk[action_idx] for chunk in actions], env_idx_list)
                if TASK_ENV.is_episode_end() or action_idx + 1 == chunk_size:
                    break
                running = set(TASK_ENV.get_running_env_idx_list())
                active = [i for i, idx in enumerate(env_idx_list) if idx in running]
                if not active:
                    break
                actions = [actions[i] for i in active]
                env_idx_list = [env_idx_list[i] for i in active]
                model_client.call(func_name="update_obs_batch", obs=TASK_ENV.get_obs_batch(env_idx_list))
    except BaseException:
        try:
            model_client.call(func_name="trial_end", obs={})
        except Exception:
            pass
        raise
    else:
        model_client.call(func_name="trial_end", obs={})
