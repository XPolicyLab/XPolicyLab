"""XPolicyLab Model adapter for Bagel-Robotics-1.5-Preview.

Observations arrive already decoded as RGB uint8 arrays from the shared XPolicyLab
policy server. The adapter preserves the RGB channel order.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any

# Parent workspace root (above XPolicyLab) so `XPolicyLab.*` resolves cleanly.
_WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
_POLICY_DIR = Path(__file__).resolve().parent
_RUNTIME_DIR = _POLICY_DIR / "runtime"

if str(_WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE_ROOT))
if str(_RUNTIME_DIR) in sys.path:
    sys.path.remove(str(_RUNTIME_DIR))
sys.path.insert(0, str(_RUNTIME_DIR))

for _mod_name in list(sys.modules):
    if _mod_name == "bagel_robotics" or _mod_name.startswith("bagel_robotics."):
        _mod = sys.modules[_mod_name]
        _mod_file = getattr(_mod, "__file__", "") or ""
        if _mod_file and not str(Path(_mod_file).resolve()).startswith(str(_RUNTIME_DIR)):
            del sys.modules[_mod_name]

from XPolicyLab.model_template import ModelTemplate  # noqa: E402
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root  # noqa: E402
from XPolicyLab.utils.process_data import get_robot_action_dim_info  # noqa: E402
from bagel_robotics.inference.server import (  # noqa: E402
    BUNDLE_ENV_ALIASES,
    Model as _BagelServerModel,
)


class Model(ModelTemplate):
    """XPolicyLab policy server adapter for Bagel-Robotics-1.5-Preview."""

    def __init__(self, model_cfg: dict[str, Any]):
        cfg = dict(model_cfg)
        self.env_cfg_type = cfg["env_cfg_type"]
        self.action_type = cfg["action_type"]
        self.robot_action_dim_info = get_robot_action_dim_info(self.env_cfg_type)
        if len(self.robot_action_dim_info["arm_dim"]) != 2 or list(self.robot_action_dim_info["ee_dim"]) != [1, 1]:
            raise ValueError("Bagel-Robotics-1.5-Preview requires a dual-arm robot with 1-D grippers (arx_x5)")
        if self.action_type != "ee":
            raise ValueError(f"Bagel-Robotics-1.5-Preview supports action_type='ee', got {self.action_type!r}")
        self.action_dim = sum(7 + int(d) for d in self.robot_action_dim_info["ee_dim"])

        explicit = next((os.environ[name] for name in BUNDLE_ENV_ALIASES if os.environ.get(name)), None) or cfg.get(
            "bundle_path"
        )
        lookup = dict(cfg)
        if explicit:
            lookup["model_path"] = explicit
        resolved_bundle = resolve_checkpoint_root(
            lookup,
            _POLICY_DIR / "checkpoints",
            policy_dir=_POLICY_DIR,
        )
        cfg["bundle_path"] = str(resolved_bundle)

        self._delegate = _BagelServerModel(cfg, policy_dir=_POLICY_DIR)
        self.model_cfg = self._delegate.model_cfg

    def set_request_context(self, context: dict[str, Any] | None) -> None:
        self._delegate.set_request_context(context)

    def update_obs(self, obs: dict[str, Any]) -> None:
        self._delegate.update_obs(obs)

    def update_obs_batch(self, obs_list: list[dict[str, Any]]) -> None:
        self._delegate.update_obs_batch(obs_list)

    def get_action(self, obs: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        return self._delegate.get_action(obs)

    def reset_client(self, obs: dict[str, Any] | None = None) -> None:
        self._delegate.reset_client(obs)

    def get_action_batch(self, env_idx_list: list[int] | None = None) -> list[list[dict[str, Any]]]:
        return self._delegate.get_action_batch(env_idx_list=env_idx_list)

    def reset(self) -> None:
        self._delegate.reset()
