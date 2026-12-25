"""XPolicyLab evaluation loops with unified action postprocessing for gripper commands."""

import os
from .unified_action_postprocessing import UnifiedActionPostprocessor

try:
    from XPolicyLab.utils.action_chunks import validate_action_batch, validate_action_chunk
except ModuleNotFoundError as exc:
    if exc.name != "XPolicyLab.utils.action_chunks":
        raise
    # Older XPolicyLab revisions predate the shared validators.
    import numpy as np

    def validate_action_chunk(actions, env):
        if not isinstance(actions, (list, tuple)) or not actions:
            raise ValueError("Expected a nonempty action chunk")
        for action in actions:
            for side in ("left", "right"):
                for field, width in (("ee_pose", 7), ("ee_joint_state", 1)):
                    value = np.asarray(action[f"{side}_{field}"])
                    if value.shape != (width,) or not np.isfinite(value).all():
                        raise ValueError(f"Invalid {side} {field}")
            if callable(getattr(env, "validate_action_dict", None)):
                env.validate_action_dict(action)

    def validate_action_batch(chunks, count, env):
        if not count or len(chunks) != count:
            raise ValueError("Incomplete action batch")
        for chunk in chunks:
            validate_action_chunk(chunk, env)
            if len(chunk) != len(chunks[0]):
                raise ValueError("Inconsistent action horizons")
        return len(chunks[0])


def eval_one_episode(TASK_ENV, model_client):
    postprocessor = UnifiedActionPostprocessor() if os.environ.get("VLA_DELTA_POSTPROCESS", "1") == "1" else None
    model_client.call(func_name="reset")

    while not TASK_ENV.is_episode_end():
        obs = TASK_ENV.get_obs()
        model_client.call(func_name="update_obs", obs=obs)
        actions = model_client.call(func_name="get_action")
        validate_action_chunk(actions, TASK_ENV)

        for action_idx, action in enumerate(actions):
            TASK_ENV.take_action(postprocessor.apply(action, obs["state"], obs.get("env_idx", 0))
                                 if postprocessor else action)

            if TASK_ENV.is_episode_end() or action_idx + 1 == len(actions):
                break

            obs = TASK_ENV.get_obs()
            model_client.call(func_name="update_obs", obs=obs)


def eval_one_episode_batch(TASK_ENV, model_client):
    postprocessor = UnifiedActionPostprocessor() if os.environ.get("VLA_DELTA_POSTPROCESS", "1") == "1" else None
    model_client.call(func_name="reset")

    while not TASK_ENV.is_episode_end():
        env_indices = list(TASK_ENV.get_running_env_idx_list())
        if not env_indices:
            break
        observations = TASK_ENV.get_obs_batch(env_indices)
        model_client.call(func_name="update_obs_batch", obs=observations)
        chunks = model_client.call(func_name="get_action_batch", obs=env_indices)
        chunk_size = validate_action_batch(chunks, len(env_indices), TASK_ENV)
        chunks_by_env = dict(zip(env_indices, chunks))

        for action_idx in range(chunk_size):
            obs_by_env = {obs["env_idx"]: obs for obs in observations}
            actions = [
                postprocessor.apply(chunks_by_env[idx][action_idx], obs_by_env[idx]["state"], idx)
                if postprocessor else chunks_by_env[idx][action_idx]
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
