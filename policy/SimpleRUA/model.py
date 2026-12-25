"""No-op XPolicyLab policy-server Model for the client-side SimpleRUA agent.

RoboDojo's XPolicyLab harness instantiates `XPolicyLab.policy.<policy_name>.model.Model`
on the policy-server side while Agent Track policies execute inside the client process via
`deploy.eval_one_episode(TASK_ENV, model_client)`.
"""
from __future__ import annotations

import os
from typing import Any

try:
    from XPolicyLab.model_template import ModelTemplate as _BaseModel  # type: ignore[import-not-found]
except Exception:
    _BaseModel = object  # type: ignore[assignment]


def _hold_still_action(obs: dict[str, Any]) -> dict[str, list[float]]:
    """Build a hold-still joint dict for XPolicyLab's EVAL_ENV_TYPE=debug smoke test."""
    state = obs.get("state") or {}
    action: dict[str, list[float]] = {}
    for key, value in state.items():
        if key.endswith("_arm_joint_state") or key.endswith("_ee_joint_state"):
            values = value.tolist() if hasattr(value, "tolist") else list(value)
            action[key] = [float(v) for v in values]
    return action


class Model(_BaseModel):
    """XPolicyLab contract adapter for SimpleRUA Agent Track (zero VLA / zero server-side actions)."""

    def __init__(self, model_cfg: dict[str, Any] | None = None) -> None:
        self.model_cfg: dict[str, Any] = dict(model_cfg or {})
        self._debug_mode: bool = str(os.environ.get("EVAL_ENV_TYPE") or "").strip().lower() == "debug"
        self._last_obs: dict[str, Any] = {}

    def reset(self) -> None:
        self._last_obs = {}
        return None

    def update_obs(self, obs: dict[str, Any]) -> None:
        self._last_obs = dict(obs) if isinstance(obs, dict) else {}

    def update_obs_batch(self, obs_list: list[dict[str, Any]]) -> None:
        del obs_list

    def get_action(self) -> Any:
        if self._debug_mode:
            return [_hold_still_action(self._last_obs)]
        raise RuntimeError(
            "SimpleRUA has no server-side VLA policy. Actions are produced by the "
            "Codex CLI VLM agent inside deploy.eval_one_episode(TASK_ENV, model_client)."
        )

    def get_action_batch(self, env_idx_list: list[int] | None = None) -> Any:
        del env_idx_list
        raise RuntimeError(
            "SimpleRUA does not support batched VLA actions; set eval_batch: false."
        )
