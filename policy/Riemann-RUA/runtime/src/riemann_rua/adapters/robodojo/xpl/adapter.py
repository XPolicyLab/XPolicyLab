# SPDX-License-Identifier: Apache-2.0
# Compliance lineage and changes: docs/submission_compliance.md.
"""Policy-server side of the XPolicyLab adapter for riemann_rua.

XPolicyLab invokes ``reset``, then repeated ``update_obs`` / ``get_action`` cycles, and
finally ``on_trial_end``. The first observation starts an episode thread
(:func:`riemann_rua.harness.entrypoints.play`) which communicates with ``get_action`` via
:class:`Bridge`. In ``EVAL_ENV_TYPE=debug`` mode, ``PolicyHost`` responds immediately
with valid schema-matching hold-still joint actions without calling any LLM API.
"""

from __future__ import annotations

import os
from pathlib import Path
import threading
import traceback
from typing import Any

import numpy as np

from riemann_rua.adapters.robodojo.xpl.bridge import Bridge
from riemann_rua.resources import RESOURCE_ROOT

#: ARX X5 dual-arm joint action dimensions: 2x6 arm joints + 2x1 gripper joints.
ARM_DIM, EE_DIM = [6, 6], [1, 1]


def hold_still(obs: dict[str, Any]) -> dict[str, np.ndarray]:
    """Return a valid finite joint-space hold-still action matching the observation state."""
    state = obs.get("state") or {}
    action: dict[str, np.ndarray] = {}
    defaults = {
        "left_arm_joint_state": np.zeros(6, dtype=np.float32),
        "left_ee_joint_state": np.ones(1, dtype=np.float32),
        "right_arm_joint_state": np.zeros(6, dtype=np.float32),
        "right_ee_joint_state": np.ones(1, dtype=np.float32),
    }
    for key, fallback in defaults.items():
        if key in state and state[key] is not None:
            arr = np.asarray(state[key], dtype=np.float32).reshape(-1)
            if arr.size == fallback.size and np.all(np.isfinite(arr)):
                action[key] = arr.copy()
                continue
        action[key] = fallback.copy()
    return action


class PolicyHost:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = dict(cfg or {})
        self.poll_s = float(self.cfg.get("poll_s") or 20.0)
        self.wrap_up_s = float(self.cfg.get("wrap_up_s") or 30.0)
        root = Path(os.environ.get("RIEMANN_RUA_RESULT_DIR") or self.cfg.get("result_dir") or "results").expanduser()
        self.result_dir = root if root.is_absolute() else RESOURCE_ROOT / root
        self.debug = str(os.environ.get("EVAL_ENV_TYPE") or "").lower() == "debug"
        self.bridge = Bridge(self.poll_s)
        self.thread: threading.Thread | None = None
        self.last_obs: dict[str, Any] = {}
        self.episodes = 0
        if str(self.cfg.get("script") or "").strip() or str(os.environ.get("RIEMANN_RUA_SCRIPT") or "").strip():
            raise ValueError(
                "Scripted execution mode (script / RIEMANN_RUA_SCRIPT) is disabled for official RoboDojo XPolicyLab evaluation."
            )
        self._check_robot()

    def _check_robot(self) -> None:
        action_type = self.cfg.get("action_type")
        if action_type not in (None, "", "joint"):
            raise ValueError(f"Riemann-RUA outputs joint targets: action_type must be 'joint', not {action_type!r}")
        env_cfg_type = self.cfg.get("env_cfg_type")
        if not env_cfg_type:
            return
        try:
            from XPolicyLab.utils.process_data import get_robot_action_dim_info
        except ImportError:
            return
        dims = get_robot_action_dim_info(env_cfg_type)
        if list(dims["arm_dim"]) != ARM_DIM or list(dims["ee_dim"]) != EE_DIM:
            raise ValueError(
                f"Riemann-RUA targets dual-arm ARX X5 (arm_dim {ARM_DIM}, ee_dim {EE_DIM}); "
                f"{env_cfg_type} has arm_dim {dims['arm_dim']}, ee_dim {dims['ee_dim']}"
            )

    # -- XPolicyLab interface --------------------------------------------------------------------
    def reset(self) -> None:
        self.last_obs = {}
        if self.debug:
            return
        self.bridge.abandon()
        self.bridge = Bridge(self.poll_s)
        self.thread = None

    def update_obs(self, obs: dict[str, Any]) -> None:
        self.last_obs = obs
        if self.debug:
            return
        self.bridge.offer_obs(obs)
        if self.thread is None:
            self.episodes += 1
            self.thread = threading.Thread(
                target=self._episode,
                args=(self.bridge, {}),
                name=f"riemann-rua-episode-{self.episodes}",
                daemon=True,
            )
            self.thread.start()

    def update_obs_batch(self, obs_batch: list[dict[str, Any]]) -> None:
        if len(obs_batch) != 1:
            raise ValueError(
                f"Riemann-RUA runs one agent session per environment (set eval_batch: false); got batch size {len(obs_batch)}"
            )
        self.update_obs(obs_batch[0])

    def get_action(self) -> list:
        if self.debug:
            return [hold_still(self.last_obs)]
        return self.bridge.next_actions()

    def get_action_batch(self) -> list:
        return [self.get_action()]

    def on_trial_end(self, result: dict[str, Any] | None = None) -> bool:
        del result
        if self.debug:
            return True
        self.bridge.conclude({})
        thread = self.thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(self.wrap_up_s)
        return True

    def _episode(self, bridge: Bridge, info: dict[str, Any]) -> None:
        try:
            from riemann_rua.harness.entrypoints import play

            play(bridge, info, self.cfg, self.result_dir)
        except Exception:  # noqa: BLE001
            print("[Riemann-RUA] episode failed:\n" + traceback.format_exc(), flush=True)
        finally:
            bridge.finish()
