"""Evaluator-side loop using official XPolicyLab observation and action calls."""

from __future__ import annotations

import os
from typing import Any

from longmech.protocol.robodojo.native import joint_action
from longmech.protocol.robodojo.xpolicylab_robodojo import action_receipt, policy_observation
from longmech.protocol.types import STATE_FIELDS


def eval_one_episode(TASK_ENV: Any, model_client: Any) -> str | None:
    debug = os.environ.get("EVAL_ENV_TYPE", "").lower() == "debug"
    pictures_behind = int(os.environ.get("LONGMECH_PICTURES_BEHIND", "0"))
    if pictures_behind not in (0, 1):
        raise ValueError("LONGMECH_PICTURES_BEHIND must be 0 or 1")
    model_client.call(func_name="reset")
    try:
        _drive_episode(TASK_ENV, model_client, debug, pictures_behind)
    finally:
        # Unblock the producer without reporting the evaluator's judgment.
        episode_id = model_client.call(func_name="close_episode")
    return episode_id


def _drive_episode(TASK_ENV: Any, model_client: Any, debug: bool, pictures_behind: int) -> None:
    step = 0
    while not TASK_ENV.is_episode_end():
        receipt = action_receipt(TASK_ENV, step=step, pictures_behind=pictures_behind)
        obs = policy_observation(TASK_ENV.get_obs(), receipt, debug=debug)
        model_client.call(func_name="update_obs", obs=obs)
        actions = model_client.call(func_name="get_action")
        while actions is None:
            if TASK_ENV.is_episode_end():
                return
            actions = model_client.call(func_name="get_action")
        if actions == []:
            # RoboDojo finalizes through is_episode_end, which evaluates the reward
            # and applies its own step limit. Returning early would leave the
            # evaluator's initial success flag set on an unfinished episode.
            _hold_until_end(TASK_ENV, obs["state"], receipt)
            return
        if not isinstance(actions, list) or len(actions) != 1:
            raise ValueError("expected a single action from the policy")
        TASK_ENV.take_action(joint_action(actions[0]))
        step += 1


def _hold_until_end(env: Any, state: dict, receipt: dict[str, int]) -> None:
    if env.is_episode_end():
        return
    if "step_limit" not in receipt:
        raise RuntimeError("the evaluator did not provide a finite action budget")
    hold = joint_action({name: state[name] for name in STATE_FIELDS if "joint_state" in name})
    for _ in range(receipt["step"], receipt["step_limit"]):
        env.take_action(hold)
        if env.is_episode_end():
            return
    raise RuntimeError("the evaluator did not finalize at its action limit")


def eval_one_episode_batch(TASK_ENV: Any, model_client: Any) -> str | None:
    """Use the single-episode evaluator entry point for a one-environment batch."""
    if getattr(TASK_ENV, "num_envs", 1) != 1:
        raise ValueError("LongMech requires num_envs == 1")
    return eval_one_episode(TASK_ENV, model_client)
