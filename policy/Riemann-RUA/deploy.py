# SPDX-License-Identifier: Apache-2.0
"""RoboDojo client-side episode loop for Riemann-RUA (stdlib only).

Strict observation and execution boundary compliance:
- Calls only ``TASK_ENV.is_episode_end()``, ``TASK_ENV.get_obs()``, and
  ``TASK_ENV.take_action(action)`` on the simulator environment.
- Never reads or mutates simulator internals (``success``, ``reward_manager``,
  ``step_lim``, ``take_action_cnt``, ``task_name``, ``eval_seed``, ``env_seeds``).
- Never injects metadata into ``obs``.
- Sends an empty ``{}`` payload to ``trial_end``.
- If the agent requests an early stop (empty action chunk), passively holds the
  robot's last observed joint state until ``TASK_ENV.is_episode_end()`` is True.
"""

from __future__ import annotations

from typing import Any

_WAIT_KEY = "riemann_rua"


def _is_wait(answer: Any) -> bool:
    return (
        isinstance(answer, (list, tuple))
        and len(answer) == 1
        and isinstance(answer[0], dict)
        and answer[0].get(_WAIT_KEY) == "wait"
    )


_HOLD_DIMS: dict[str, int] = {
    "left_arm_joint_state": 6,
    "left_ee_joint_state": 1,
    "right_arm_joint_state": 6,
    "right_ee_joint_state": 1,
}


def _record_valid_hold(cache: dict[str, list[float]], obs: dict[str, Any] | None) -> None:
    """Update cached last validated finite joint vectors from a public observation."""
    import math

    state = (obs or {}).get("state") or {}
    for key, dim in _HOLD_DIMS.items():
        raw = state.get(key)
        if raw is None:
            continue
        try:
            values = raw.tolist() if hasattr(raw, "tolist") else list(raw)
            if not isinstance(values, (list, tuple)) or len(values) != dim:
                continue
            floats = [float(v) for v in values]
        except (TypeError, ValueError):
            continue
        if all(math.isfinite(v) for v in floats):
            cache[key] = floats


def _hold_position(
    obs: dict[str, Any] | None,
    last_valid: dict[str, list[float]] | None = None,
) -> dict[str, list[float]]:
    """Build a passive hold-still joint action using only validated observed poses.

    Uses the current observation when valid and falls back per-key to ``last_valid``
    (the most recent validated observation in this episode). Never invents zero-arm
    or open-gripper targets when a joint vector has never been validly observed.
    """
    merged: dict[str, list[float]] = {k: list(v) for k, v in (last_valid or {}).items()}
    _record_valid_hold(merged, obs)
    missing = [key for key in _HOLD_DIMS if key not in merged]
    if missing:
        raise RuntimeError(
            f"Cannot construct passive hold action without validated observed joint state for: {missing}"
        )
    return {key: list(merged[key]) for key in _HOLD_DIMS}


def eval_one_episode(TASK_ENV: Any, model_client: Any) -> None:
    model_client.call(func_name="reset")
    last_obs: dict[str, Any] | None = None
    last_valid_hold: dict[str, list[float]] = {}
    try:
        while not TASK_ENV.is_episode_end():
            obs = TASK_ENV.get_obs()
            last_obs = obs
            _record_valid_hold(last_valid_hold, obs)
            model_client.call(func_name="update_obs", obs=obs)
            answer = model_client.call(func_name="get_action")
            while _is_wait(answer):
                answer = model_client.call(func_name="get_action")
            if not answer:
                # Agent finished early: hold last validated observed joint pose passively until evaluator ends.
                hold = _hold_position(last_obs, last_valid_hold)
                while not TASK_ENV.is_episode_end():
                    TASK_ENV.take_action(hold)
                break
            for action in answer:
                TASK_ENV.take_action(action)
                # Motion invalidates prior cached poses; fresh valid obs is required for any subsequent hold.
                last_valid_hold.clear()
                if TASK_ENV.is_episode_end():
                    break
    finally:
        try:
            model_client.call(func_name="trial_end", obs={})
        except Exception as exc:  # noqa: BLE001
            print(f"[Riemann-RUA] trial_end notification failed: {exc}", flush=True)


def eval_one_episode_batch(TASK_ENV: Any, model_client: Any) -> None:
    del TASK_ENV, model_client
    raise NotImplementedError(
        "Riemann-RUA runs one agent session per environment; set `eval_batch: false` in deploy.yml."
    )
