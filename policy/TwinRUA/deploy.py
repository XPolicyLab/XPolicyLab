"""Run native RoboDojo episodes or the WebSocket joint echo in debug mode."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

from XPolicyLab.utils.action_chunks import validate_action_chunk

POLICY_DIR = Path(__file__).resolve().parent


def eval_one_episode(TASK_ENV, model_client):
    if os.environ.get("EVAL_ENV_TYPE") == "debug" or not hasattr(TASK_ENV, "robot_manager"):
        model_client.call(func_name="reset")
        while not TASK_ENV.is_episode_end():
            model_client.call(func_name="update_obs", obs=TASK_ENV.get_obs())
            actions = model_client.call(func_name="get_action")
            validate_action_chunk(actions, TASK_ENV)
            TASK_ENV.take_action(actions[0])
        model_client.call(func_name="trial_end", obs={})
        return

    from . import submission

    with (POLICY_DIR / "deploy.yml").open(encoding="utf-8") as stream:
        deploy_cfg = yaml.safe_load(stream)
    return submission.eval_one_episode(TASK_ENV, model_client, policy_dir=POLICY_DIR, deploy_cfg=deploy_cfg)


def eval_one_episode_batch(TASK_ENV, model_client):
    if int(getattr(TASK_ENV, "num_envs", 1)) != 1:
        raise ValueError("TwinRUA requires eval_batch=false")
    return eval_one_episode(TASK_ENV, model_client)
