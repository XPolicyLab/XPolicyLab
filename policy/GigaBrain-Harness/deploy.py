"""Client half of a GigaBrain-Harness episode, executed by the RoboDojo evaluator (standard library only).

An LLM agent writes and runs code while the simulation is live, which changes three things compared with a plain
action-replay client.  A ``get_action`` reply of WAIT means no action is ready yet; the loop simply asks again,
and the simulator does not advance in between.  An empty action list signals that the agent has stopped, so the loop exits
and RoboDojo scores the scene in whatever state it is in.  Each observation sent up is tagged with the number of actions this
loop has executed so far (counted here; the evaluator's step counter and step limit are never read), and a closing status goes to the
policy server through ``trial_end``.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
from typing import Any

STATUS_KEY = "gigabrain_raasc"
_ONE_ENV_ONLY = ("GigaBrain-Harness holds one conversation for each environment, but {} environments came in; turn batching off "
                 "in deploy.yml (eval_batch: false).")


@functools.lru_cache(maxsize=None)
def _pictures_behind() -> int:
    """How many frames the camera images lag the state: 0 when this RoboDojo build has the render-sync capture module, else 1."""
    try:
        importlib.import_module("env.camera_manager.capture.render_sync")
    except Exception:  # noqa: BLE001
        return 1
    return 0


def _whole(value: Any) -> int | None:
    """int(value), or None where it has none."""
    with contextlib.suppress(TypeError, ValueError):
        return int(value)
    return None


def _first_whole(values: Any) -> int | None:
    """The first of values (one per environment), where there is one."""
    try:
        first = values[0]
    except (TypeError, IndexError, ValueError):
        return None
    return _whole(first)


def _episode_status(env: Any, step: int) -> dict:
    """The status sent with an observation: ``step`` is this loop's own count of the actions it has executed; task name, seed
    and layout only name the records folder."""
    status = {"step": step, **{name: getattr(env, name, None) for name in ("task_name", "eval_seed")}}
    if getattr(env, "env_seeds", None) is not None:
        status["layout"] = _first_whole(env.env_seeds)
    return {"pictures_behind": _pictures_behind(), **{key: value for key, value in status.items() if value is not None}}


def _sole(answer: Any) -> Any:
    """The one item of a one-item list or tuple; None for anything else."""
    if isinstance(answer, (list, tuple)) and len(answer) == 1:
        (item,) = answer
        return item
    return None


def _is_wait(answer: Any) -> bool:
    only = _sole(answer)
    return isinstance(only, dict) and only.get(STATUS_KEY) == "wait"


def _send_observation(env: Any, client: Any, step: int) -> None:
    obs = env.get_obs()
    obs["additional_info"] = {**(obs.get("additional_info") or {}), STATUS_KEY: _episode_status(env, step)}
    client.call(func_name="update_obs", obs=obs)


def _next_actions(client: Any):
    answer = client.call(func_name="get_action")
    while _is_wait(answer):
        answer = client.call(func_name="get_action")
    return answer


def _verdict(env: Any, step: int) -> dict:
    """What the policy is told when the episode has ended: the actions executed only (no success flag, no score)."""
    return _episode_status(env, step)


def eval_one_episode(TASK_ENV: Any, model_client: Any) -> None:
    model_client.call(func_name="reset")
    executed = 0  #: actions this loop has passed to take_action
    try:
        while not TASK_ENV.is_episode_end():
            _send_observation(TASK_ENV, model_client, executed)
            actions = _next_actions(model_client)
            if not actions:
                break
            for action in actions:
                TASK_ENV.take_action(action)
                executed += 1
                if TASK_ENV.is_episode_end():
                    break
    finally:
        verdict = _verdict(TASK_ENV, executed)
        try:
            model_client.call(func_name="trial_end", obs=verdict)
        except Exception as exc:  # noqa: BLE001 - the trial stands either way
            print(f"[GigaBrain-Harness] the policy server did not receive the verdict: {exc}", flush=True)


def eval_one_episode_batch(TASK_ENV: Any, model_client: Any) -> None:
    envs = _env_count(TASK_ENV)
    if envs <= 1:
        eval_one_episode(TASK_ENV, model_client)
        return
    raise RuntimeError(_ONE_ENV_ONLY.format(envs))


def _env_count(env: Any) -> int:
    return int(getattr(env, "num_envs", 1) or 1)
