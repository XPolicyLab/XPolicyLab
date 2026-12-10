"""XPolicyLab deployment adapter for KnowinAgent.

Aligned with ``policy/demo_policy/deploy.py``: every observation is forwarded over
``model_client.call(func_name="update_obs", obs=obs)``, every action chunk is requested
through ``model_client.call(func_name="get_action")`` and validated with
``validate_action_chunk``, and ``TASK_ENV`` is accessed strictly through its public
``is_episode_end()``, ``get_obs()``, and ``take_action()`` methods.
"""

from __future__ import annotations

from typing import Any

from XPolicyLab.utils.action_chunks import validate_action_chunk


def eval_one_episode(TASK_ENV: Any, model_client: Any) -> None:
    model_client.call(func_name="reset")
    try:
        while not TASK_ENV.is_episode_end():
            obs = TASK_ENV.get_obs()
            model_client.call(func_name="update_obs", obs=obs)
            actions = model_client.call(func_name="get_action")
            validate_action_chunk(actions, TASK_ENV)

            for action_idx, action in enumerate(actions):
                TASK_ENV.take_action(action)

                if TASK_ENV.is_episode_end() or action_idx + 1 == len(actions):
                    break

                obs = TASK_ENV.get_obs()
                model_client.call(func_name="update_obs", obs=obs)
    finally:
        try:
            model_client.call(func_name="reset")
        except Exception:  # noqa: BLE001
            pass


def eval_one_episode_batch(TASK_ENV: Any, model_client: Any) -> None:
    if int(getattr(TASK_ENV, "num_envs", 1) or 1) > 1:
        raise RuntimeError("KnowinAgent runs one agent per environment; keep eval_batch: false in deploy.yml")
    eval_one_episode(TASK_ENV, model_client)
