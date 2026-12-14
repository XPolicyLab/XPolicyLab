"""RoboDojo client for the bound staged profile and native episode termination."""
from __future__ import annotations

import math
import os
from numbers import Integral
from typing import Any


class UnscoredBatchStop(SystemExit):
    """Nonzero CLI exit; RoboDojo main catches ordinary Exceptions and advances the seed."""


def _staged_picture_lag():
    """Recognize the two RoboDojo capture implementations; other clients supply no evidence."""
    from importlib import import_module
    try:
        import_module("env.camera_manager")
    except Exception:  # An unavailable client cannot identify its capture contract.
        return None
    try:
        import_module("env.camera_manager.capture.render_sync")
    except ModuleNotFoundError as exc:
        if exc.name in {"env.camera_manager.capture", "env.camera_manager.capture.render_sync"}:
            return 1
        return None
    except Exception:  # Broken optional dependencies do not establish a frame age.
        return None
    return 0


def _native_count(task_env, env_idx=0):
    taken = getattr(task_env, "take_action_cnt", None)
    try:
        count = taken[env_idx]
    except (TypeError, IndexError, KeyError):
        count = getattr(task_env, "episode_step", None)
    if isinstance(count, Integral) and not isinstance(count, bool) and count >= 0:
        return int(count)
    return None


def _waiting(actions: Any) -> bool:
    return (
        isinstance(actions, (list, tuple))
        and len(actions) == 1
        and isinstance(actions[0], dict)
        and actions[0].get("betaharness") == "wait"
    )


def _build_hold_action(obs, last_action):
    """Hold measured arm joints and preserve the last commanded gripper openings."""
    import numpy as np

    def vector(source, key, size):
        values = np.asarray(source[key])
        if values.shape != (size,) or values.dtype.kind not in "iuf":
            raise ValueError(f"Expected {size} numeric joint values in {key}")
        result = [float(value) for value in values]
        if not all(math.isfinite(value) for value in result):
            raise ValueError(f"Non-finite joint value in {key}")
        return result

    state = obs["state"]
    hold = {}
    for side in ("left", "right"):
        arm = f"{side}_arm_joint_state"
        gripper = f"{side}_ee_joint_state"
        hold[arm] = vector(state, arm, 6)
        measured_grip = vector(state, gripper, 1)
        hold[gripper] = measured_grip if last_action is None else vector(last_action, gripper, 1)
    return hold


def eval_one_episode(TASK_ENV: Any, model_client: Any) -> None:
    if os.environ.get("BETAHARNESS_ALLOCATOR_TOKEN"):
        from .episode_client import run_pair
        return run_pair(TASK_ENV, model_client, _run_episode)
    return _run_episode(TASK_ENV, model_client, os.environ.get("BETAHARNESS_EPISODE_BINDING"))


def _run_episode(TASK_ENV: Any, model_client: Any, binding: str | None, *, picture_lag=None) -> None:
    if not binding:
        raise UnscoredBatchStop("Unscored batch: dedicated episode binding required")
    packet = {"binding": binding}

    def watchdog_retired(error):
        call_failed = type(error) is RuntimeError or getattr(error, "code", None) == "call_failed"
        if not call_failed or str(error) != "episode binding has retired":
            return False
        receipt = model_client.call(func_name="staged_retirement", obs=packet)
        if not isinstance(receipt, dict) or receipt.get("closed") is not True:
            return False
        if receipt.get("reason") == "worker_failed":
            raise UnscoredBatchStop("Unscored batch: episode worker failed and retired") from error
        return receipt.get("reason") == "timeout"

    native_terminal = False
    timeout_verified = False
    request_finish = False
    finish_retired = False
    last_obs = None
    last_action = None
    try:
        model_client.call(func_name="staged_begin", obs=dict(packet, step=_native_count(TASK_ENV)))
        try:
            if picture_lag is None:
                picture_lag = _staged_picture_lag()
            while True:
                native_terminal = bool(TASK_ENV.is_episode_end())
                if native_terminal:
                    break
                last_obs = dict(TASK_ENV.get_obs(), binding=binding)
                last_obs["additional_info"] = {
                    "betaharness": {"step": _native_count(TASK_ENV), "pictures_behind": picture_lag}
                }
                try:
                    model_client.call(func_name="update_obs", obs=last_obs)
                    actions = model_client.call(func_name="staged_poll", obs=packet)
                    while _waiting(actions):
                        actions = model_client.call(func_name="staged_poll", obs=packet)
                except Exception as exc:
                    if not watchdog_retired(exc):
                        raise
                    timeout_verified = True
                    actions = []
                if not actions:
                    native_terminal = bool(TASK_ENV.is_episode_end())
                    request_finish = not native_terminal and not timeout_verified
                    break
                for action in actions:
                    TASK_ENV.take_action(action)
                    last_action = action
                    native_terminal = bool(TASK_ENV.is_episode_end())
                    if native_terminal:
                        break
                if native_terminal:
                    break
        finally:
            if not timeout_verified:
                try:
                    ack = model_client.call(func_name="staged_end", obs=dict(
                        packet, step=_native_count(TASK_ENV), native_terminal=native_terminal,
                        accept_policy_finish=request_finish))
                    finish_retired = (request_finish and ack == {"closed": True, "reason": "policy_finished"}
                                      and ack["closed"] is True)
                    if ack is not True and not finish_retired:
                        raise RuntimeError("episode retirement unconfirmed")
                except Exception as exc:
                    if not watchdog_retired(exc):
                        raise
                    timeout_verified = True
        if finish_retired:
            native_terminal = bool(TASK_ENV.is_episode_end())
            if not native_terminal:
                hold_action = _build_hold_action(last_obs, last_action)
                while not native_terminal:
                    TASK_ENV.take_action(hold_action)
                    native_terminal = bool(TASK_ENV.is_episode_end())
    except Exception as exc:
        raise UnscoredBatchStop("Unscored batch: bound client, retirement or native actuation failed") from exc
    if timeout_verified:
        raise UnscoredBatchStop("Unscored batch: watchdog timed out and retired")
    if not native_terminal:
        raise UnscoredBatchStop("Unscored batch: policy stopped without a confirmed native terminal")


def eval_one_episode_batch(TASK_ENV: Any, model_client: Any) -> None:
    num_envs = int(getattr(TASK_ENV, "num_envs", 1) or 1)
    if num_envs > 1:
        raise UnscoredBatchStop(
            f"RoboDojo started {num_envs} environments; BetaHarness drives one conversation per "
            "environment.  Keep eval_batch: false in deploy.yml."
        )
    eval_one_episode(TASK_ENV, model_client)
