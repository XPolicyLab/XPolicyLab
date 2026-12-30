"""Drive the public client one acknowledged joint action per observation."""
from pathlib import Path
import sys

_POLICY_DIR = Path(__file__).resolve().parent
if str(_POLICY_DIR) not in sys.path:
    sys.path.insert(0, str(_POLICY_DIR))

from XPolicyLab.utils.action_chunks import validate_action_chunk
from galbot_rua.boundary import filtered_observation
from galbot_rua.runtime.hosts.xpolicylab_bridge import STATUS_KEY, WAIT


def _pictures_behind() -> int:
    try:
        from env.camera_manager.capture import render_sync  # noqa: F401
    except Exception:
        return 1
    return 0


def eval_one_episode(TASK_ENV, model_client):
    env, client = TASK_ENV, model_client
    client.call(func_name="reset")
    pic_behind = _pictures_behind()
    try:
        while not env.is_episode_end():
            raw = env.get_obs()
            obs = filtered_observation(raw)
            obs["additional_info"] = {STATUS_KEY: {"pictures_behind": pic_behind}}
            client.call(func_name="update_obs", obs=obs)
            actions = client.call(func_name="get_action")
            while actions == WAIT:
                actions = client.call(func_name="get_action")
            if isinstance(actions, list) and not actions:
                # RoboDojo runs the terminal check after the policy returns.
                break
            validate_action_chunk(actions, env)
            for action in actions:
                env.take_action(action)
                if env.is_episode_end():
                    break
    finally:
        client.call(func_name="trial_end", obs={})


def eval_one_episode_batch(TASK_ENV, model_client):
    num_envs = max(
        int(getattr(TASK_ENV, "num_envs", 1) or 1),
        int(getattr(TASK_ENV, "batch_size", 1) or 1),
    )
    if num_envs > 1:
        raise RuntimeError(
            f"RoboDojo started {num_envs} environments; Galbot_RUA drives one episode per "
            "conversation. Keep eval_batch: false in deploy.yml."
        )
    eval_one_episode(TASK_ENV, model_client)
