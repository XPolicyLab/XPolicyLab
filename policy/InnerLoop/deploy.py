# Copyright 2026 Qoo Tech (Q0-Preview) and RPent-RSI contributors.
# Licensed under the Apache License, Version 2.0; see third_party/LICENSE.Q0-Preview.Apache-2.0.
# Derived from Q0-Preview XPolicyLab/policy/Q0_Preview/deploy.py.
# Changes: get_action is asked again while the policy answers "wait" (no action, no simulator step), so that the
# client's request timeout holds while the planner thinks; every observation carries the episode's control-step
# limit under additional_info["innerloop"] and nothing else of the environment object (no step counter, task name,
# seed, layout or success flag).
# Both changes follow the XPolicyLab adapter of PyRUA-Lean (integrations/xpolicylab/PyRUA_Lean/deploy.py,
# https://github.com/DAGroup-PKU/PyRUA-Lean, Apache-2.0, Copyright 2026 PyRUA-Lean Contributors): the re-ask loop
# (_waiting and the inner loop of eval_one_episode) and the step status block (_status) are written after it. Its
# block also carries the task name, the seed and the layout, and its loop reports the verdict; neither is taken.
# See third_party/NOTICE.md.
"""Official environment bridge: observations/actions only; scoring stays in the client."""

STATUS_KEY = "innerloop"


def _status(task_env):
    """The one thing read from the environment object besides its observation: the episode's control-step limit.
    The policy counts the steps it has taken itself."""
    info = {}
    for name in ("step_lim", "episode_step_limit"):
        try:
            info["step_limit"] = int(getattr(task_env, name))
            break
        except (TypeError, ValueError, AttributeError):
            continue
    return info


def _observe(task_env):
    obs = task_env.get_obs()
    info = dict(obs.get("additional_info") or {})
    info[STATUS_KEY] = _status(task_env)
    obs["additional_info"] = info
    return obs


def _waiting(actions):
    return (isinstance(actions, (list, tuple)) and len(actions) == 1 and isinstance(actions[0], dict)
            and actions[0].get(STATUS_KEY) == "wait")


def eval_one_episode(TASK_ENV, model_client):
    model_client.call(func_name="reset")
    try:
        while not TASK_ENV.is_episode_end():
            model_client.call(func_name="update_obs", obs=_observe(TASK_ENV))
            actions = model_client.call(func_name="get_action")
            while _waiting(actions):
                actions = model_client.call(func_name="get_action")
            for action in actions:
                TASK_ENV.take_action(action)
                if TASK_ENV.is_episode_end():
                    break
    except BaseException:
        # Cleanup must not hide the original evaluator/transport error.
        try:
            model_client.call(func_name="trial_end", obs={})
        except Exception:
            pass
        raise
    else:
        # Standard lifecycle notification, with no score/success payload.
        model_client.call(func_name="trial_end", obs={})


def eval_one_episode_batch(TASK_ENV, model_client):
    if int(TASK_ENV.num_envs) != 1:
        raise ValueError("InnerLoop supports one environment per policy server")
    eval_one_episode(TASK_ENV, model_client)
