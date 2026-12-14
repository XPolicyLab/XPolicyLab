"""XPolicyLab policy server model wrapper for riemann_rua."""
from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any

# Expose the self-contained vendored runtime under ``policy/Riemann-RUA/runtime/`` so
# ``policy/Riemann-RUA/`` works identically when copied directly into ``XPolicyLab/policy/Riemann-RUA/``.
_RUNTIME_ROOT = Path(__file__).resolve().parent / "runtime"
_RUNTIME_SRC = _RUNTIME_ROOT / "src"
if (_RUNTIME_SRC / "riemann_rua").is_dir():
    os.environ.setdefault("RIEMANN_RUA_RESOURCE_ROOT", str(_RUNTIME_ROOT))
    if str(_RUNTIME_SRC) not in sys.path:
        sys.path.insert(0, str(_RUNTIME_SRC))

from XPolicyLab.model_template import ModelTemplate

from riemann_rua.adapters.robodojo.xpl.adapter import PolicyHost


class Model(ModelTemplate):
    """XPolicyLab ModelTemplate implementation delegating to :class:`PolicyHost`."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        self.cfg = cfg
        self._host = PolicyHost(cfg)
        self.model = self._host

    def reset(self) -> None:
        self._host.reset()

    def update_obs(self, obs: dict[str, Any]) -> None:
        self._host.update_obs(obs)

    def update_obs_batch(self, obs_batch: list[dict[str, Any]]) -> None:
        self._host.update_obs_batch(obs_batch)

    def get_action(self) -> list[dict[str, Any]]:
        return self._host.get_action()

    def get_action_batch(self, env_idx_list: Any = None) -> list[list[dict[str, Any]]]:
        del env_idx_list
        return self._host.get_action_batch()

    def on_trial_end(self, result: dict[str, Any] | None = None) -> bool:
        return self._host.on_trial_end(result)
