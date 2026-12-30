"""Unit tests for Galbot_RUA deploy.py protocol and observation boundary."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types
from typing import Any

import numpy as np
import pytest

from galbot_rua.boundary import CAMERAS, JOINTS, filtered_observation
from galbot_rua.runtime.hosts.xpolicylab_bridge import STATUS_KEY, WAIT

POLICY_DIR = Path(__file__).resolve().parents[1]


def _load_deploy_module():
    """Load policy/Galbot_RUA/deploy.py, providing a fallback validator outside XPolicyLab."""
    injected: list[str] = []
    if "XPolicyLab.utils.action_chunks" not in sys.modules:
        try:
            __import__("XPolicyLab.utils.action_chunks")
        except ImportError:
            xpl_mod = sys.modules.setdefault("XPolicyLab", types.ModuleType("XPolicyLab"))
            utils_mod = sys.modules.setdefault("XPolicyLab.utils", types.ModuleType("XPolicyLab.utils"))
            ac_mod = types.ModuleType("XPolicyLab.utils.action_chunks")

            def _fallback_validate(actions: Any, env: Any = None) -> None:
                del env
                if not isinstance(actions, list) or not actions:
                    raise ValueError("action chunk must be a non-empty list")
                for act in actions:
                    if not isinstance(act, dict) or not act:
                        raise ValueError("each action must be a non-empty dict")

            ac_mod.validate_action_chunk = _fallback_validate  # type: ignore[attr-defined]
            xpl_mod.utils = utils_mod  # type: ignore[attr-defined]
            utils_mod.action_chunks = ac_mod  # type: ignore[attr-defined]
            sys.modules["XPolicyLab.utils.action_chunks"] = ac_mod
            injected = ["XPolicyLab.utils.action_chunks", "XPolicyLab.utils", "XPolicyLab"]

    spec = importlib.util.spec_from_file_location("galbot_rua_deploy_under_test", POLICY_DIR / "deploy.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
        return mod
    finally:
        for name in injected:
            sys.modules.pop(name, None)


def _sample_obs(*, encoded: bool = False) -> dict[str, Any]:
    state: dict[str, Any] = {
        "left_arm_joint_state": np.zeros(6, dtype=np.float32),
        "left_ee_joint_state": np.zeros(1, dtype=np.float32),
        "right_arm_joint_state": np.zeros(6, dtype=np.float32),
        "right_ee_joint_state": np.zeros(1, dtype=np.float32),
    }
    vision: dict[str, Any] = {}
    for cam in CAMERAS:
        color: Any = b"\xff\xd8\xff\xd9" if encoded else np.zeros((4, 4, 3), dtype=np.uint8)
        vision[cam] = {"color": color}
    return {
        "extra_info": {"detailed_instruction": "Stack the bowls neatly."},
        "state": state,
        "vision": vision,
    }


class _FakeEnv:
    def __init__(self, *, max_steps: int = 2, num_envs: int = 1, batch_size: int = 1) -> None:
        self.max_steps = max_steps
        self.num_envs = num_envs
        self.batch_size = batch_size
        self.action_type = "joint"
        self.steps: list[dict[str, Any]] = []

    def is_episode_end(self) -> bool:
        return len(self.steps) >= self.max_steps

    def get_obs(self) -> dict[str, Any]:
        return _sample_obs()

    def take_action(self, action: dict[str, Any]) -> None:
        self.steps.append(action)


class _FakeClient:
    def __init__(self, *replies: Any) -> None:
        self._replies = iter(replies)
        self.calls: list[str] = []
        self.observations: list[Any] = []

    def call(self, func_name: str, obs: Any = None) -> Any:
        self.calls.append(func_name)
        self.observations.append(obs)
        if func_name == "get_action":
            return next(self._replies)
        return None


def test_deploy_wait_and_clean_empty_end_calls_trial_end() -> None:
    deploy = _load_deploy_module()
    env = _FakeEnv(max_steps=3)
    action = {k: np.zeros(6 if "arm" in k else 1, dtype=np.float32) for k in JOINTS}
    client = _FakeClient(WAIT, [action], WAIT, [])

    deploy.eval_one_episode(env, client)

    assert len(env.steps) == 1
    assert client.calls == [
        "reset",
        "update_obs",
        "get_action",
        "get_action",
        "update_obs",
        "get_action",
        "get_action",
        "trial_end",
    ]
    first_obs = client.observations[1]
    assert STATUS_KEY in first_obs["additional_info"]
    assert "pictures_behind" in first_obs["additional_info"][STATUS_KEY]


def test_deploy_batch_rejects_multi_env() -> None:
    deploy = _load_deploy_module()
    with pytest.raises(RuntimeError, match="eval_batch: false"):
        deploy.eval_one_episode_batch(_FakeEnv(num_envs=2), _FakeClient())
    with pytest.raises(RuntimeError, match="eval_batch: false"):
        deploy.eval_one_episode_batch(_FakeEnv(num_envs=1, batch_size=2), _FakeClient())


def test_filtered_observation_preserves_encoded_bytes_and_requires_instruction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EVAL_ENV_TYPE", raising=False)
    enc = _sample_obs(encoded=True)
    out = filtered_observation(enc)
    assert out["instruction"] == "Stack the bowls neatly."
    for cam in CAMERAS:
        assert out["vision"][cam]["color"] == b"\xff\xd8\xff\xd9"

    bad = _sample_obs()
    bad["extra_info"] = {}
    with pytest.raises(ValueError, match="extra_info.detailed_instruction"):
        filtered_observation(bad)
