"""XPolicyLab debug/SDK rollout dispatch; native RoboTwin uses its official bridge."""

from .hwm.runtime.robodojo import client as robodojo
from .hwm.runtime.robotwin import client as robotwin


def _client(env):
    return robotwin if getattr(env, "deploy_cfg", {}).get("bench_name") == "RoboTwin" else robodojo


def eval_one_episode(TASK_ENV, model_client):
    return _client(TASK_ENV).eval_one_episode(TASK_ENV, model_client)


def eval_one_episode_batch(TASK_ENV, model_client):
    return _client(TASK_ENV).eval_one_episode_batch(TASK_ENV, model_client)

__all__ = ["eval_one_episode", "eval_one_episode_batch"]
