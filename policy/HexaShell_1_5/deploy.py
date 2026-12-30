"""RoboDojo-side episode loop for HexaShell (runs in the simulator's Python; stdlib only).

The policy is a language model that writes and runs code while the episode is on, so this loop
differs from a plain policy loop in four ways:

1. ``get_action`` may answer "wait" (the model is still thinking): ask again, the simulation
   stands still meanwhile.
2. An empty answer means the agent is done: the robot holds still, the last action repeated, until
   RoboDojo ends the episode.
3. When the episode is over, ``trial_end`` tells the policy server.
4. ``validate_action_chunk`` is not called: it reads more of the environment than the three calls below.
   An answer is one action, built by the policy's own motion code.

Of the environment the loop uses ``get_obs``, ``take_action`` and ``is_episode_end`` only.  The
observations go to the policy server as RoboDojo returns them; nothing is added to them.
"""

from __future__ import annotations

from typing import Any

#: get_action's answer while the model is still thinking: [{"hexashell": "wait"}]
WAIT_KEY = "hexashell"


def _is_wait(answer: Any) -> bool:
    return (isinstance(answer, (list, tuple)) and len(answer) == 1 and isinstance(answer[0], dict)
            and answer[0].get(WAIT_KEY) == "wait")


def _as_observed(obs: Any) -> dict[str, list[float]]:
    """An action that keeps every joint and gripper where the observation has them."""
    return {key: [float(v) for v in values] for key, values in obs["state"].items()
            if key.endswith(("_arm_joint_state", "_ee_joint_state"))}


def eval_one_episode(TASK_ENV: Any, model_client: Any) -> None:
    model_client.call(func_name="reset")
    last = None  # the last action taken
    try:
        while not TASK_ENV.is_episode_end():
            obs = TASK_ENV.get_obs()
            model_client.call(func_name="update_obs", obs=obs)
            answer = model_client.call(func_name="get_action")
            while _is_wait(answer):
                answer = model_client.call(func_name="get_action")
            if not answer:
                hold = last or _as_observed(obs)
                while not TASK_ENV.is_episode_end():
                    TASK_ENV.take_action(hold)
                break
            for action in answer:
                TASK_ENV.take_action(action)
                last = action
                if TASK_ENV.is_episode_end():
                    break
    finally:
        try:
            model_client.call(func_name="trial_end")
        except Exception as exc:  # noqa: BLE001 - the trial stands either way
            print(f"[HexaShell] the end of the episode did not reach the policy server: {exc}", flush=True)


def eval_one_episode_batch(TASK_ENV: Any, model_client: Any) -> None:
    n = int(getattr(TASK_ENV, "num_envs", 1) or 1)
    if n > 1:
        raise RuntimeError(f"HexaShell runs one conversation per environment; got {n} environments. "
                           "Set eval_batch: false in deploy.yml.")
    eval_one_episode(TASK_ENV, model_client)
