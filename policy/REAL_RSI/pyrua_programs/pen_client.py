from __future__ import annotations

from typing import Any

from ..deploy import _status, _waiting
from .pen_observation import public_obs


def eval_one_episode(TASK_ENV: Any, model_client: Any) -> None:
    model_client.call(func_name="reset")
    try:
        while not TASK_ENV.is_episode_end():
            obs = TASK_ENV.get_obs()
            obs["additional_info"] = {"pyrualean": _status(TASK_ENV)}
            obs = public_obs(obs)
            model_client.call(func_name="update_obs", obs=obs)
            actions = model_client.call(func_name="get_action")
            while _waiting(actions):
                actions = model_client.call(func_name="get_action")
            if not actions:
                hold = {k: v for k, v in obs["state"].items() if k.endswith("_joint_state")}
                while not TASK_ENV.is_episode_end():
                    TASK_ENV.take_action(hold)
                break
            for action in actions:
                TASK_ENV.take_action(action)
                if TASK_ENV.is_episode_end():
                    break
    finally:
        verdict = dict(_status(TASK_ENV))
        try:
            model_client.call(func_name="trial_end", obs=verdict)
        except Exception as exc:
            print(f"[REAL_RSI] the verdict did not reach the policy server: {exc}", flush=True)


def eval_one_episode_batch(TASK_ENV, model_client):
    raise ValueError("fill_pen_holder requires eval_batch=false")
