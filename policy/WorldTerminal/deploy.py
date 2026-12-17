"""RoboDojo evaluation loop for WorldTerminal API v1."""

from __future__ import annotations

from typing import Any


def eval_one_episode(TASK_ENV: Any, model_client: Any) -> None:
    model_client.call(func_name="reset")
    try:
        while not TASK_ENV.is_episode_end():
            obs = TASK_ENV.get_obs()
            model_client.call(func_name="update_obs", obs=obs)
            reply = model_client.call(func_name="get_action")
            while reply["status"] == "waiting":
                reply = model_client.call(func_name="get_action")
            if reply["status"] == "done":
                break  # the program has finished
            for action in reply["actions"]:
                TASK_ENV.take_action(action)
                if TASK_ENV.is_episode_end():
                    break
    finally:
        try:
            model_client.call(func_name="trial_end", obs={})
        except Exception as exc:  # noqa: BLE001 - the trial stands whether or not it was heard
            print(f"[WorldTerminal] episode end notification failed: {exc}", flush=True)


def eval_one_episode_batch(TASK_ENV: Any, model_client: Any) -> None:
    num_envs = int(getattr(TASK_ENV, "num_envs", 1) or 1)
    if num_envs > 1:
        raise RuntimeError(
            f"RoboDojo started {num_envs} environments; WorldTerminal drives one conversation per "
            "environment.  Keep eval_batch: false in deploy.yml."
        )
    eval_one_episode(TASK_ENV, model_client)
