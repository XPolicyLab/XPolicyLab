"""Single-use policy service for the bound RoboDojo client."""
from __future__ import annotations

import os
from pathlib import Path

from XPolicyLab.model_template import ModelTemplate
from betaharness.hosts.staged_adapter import StagedAdapter

ARM_DIM, EE_DIM = [6, 6], [1, 1]


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        super().__init__()
        self.cfg = dict(model_cfg or {})
        self._check_embodiment()
        directory = Path(os.environ.get("BETAHARNESS_RESULT_DIR") or self.cfg.get("result_dir") or "results")
        self.staged = StagedAdapter(self.cfg, directory.resolve(), float(self.cfg.get("poll_s") or 20.0))

    def _check_embodiment(self) -> None:
        """Joint targets for the ARX-X5 pair are all this policy sends."""

        action_type = self.cfg.get("action_type")
        if action_type not in (None, "joint"):
            raise ValueError(
                f"BetaHarness sends joint targets: action_type must be 'joint', got {action_type!r}"
            )
        env_cfg_type = self.cfg.get("env_cfg_type")
        if not env_cfg_type:
            return
        from XPolicyLab.utils.process_data import get_robot_action_dim_info

        dims = get_robot_action_dim_info(env_cfg_type)
        if list(dims["arm_dim"]) != ARM_DIM or list(dims["ee_dim"]) != EE_DIM:
            raise ValueError(
                f"BetaHarness drives two six-joint arms with one gripper joint each (arx_x5); "
                f"{env_cfg_type} has arm_dim {dims['arm_dim']} and ee_dim {dims['ee_dim']}"
            )

    def reset(self):
        # EvalEnv.reset calls this before policy deploy. Only bound begin may start work.
        with self.staged.lock:
            if self.staged.started:
                raise RuntimeError("active or retired binding cannot reset")

    def staged_begin(self, packet):
        return self.staged.begin(packet)

    def staged_poll(self, packet):
        return self.staged.poll(packet)

    def staged_retirement(self, packet):
        return self.staged.retirement(packet)

    def staged_end(self, packet):
        return self.staged.end(packet)

    def update_obs(self, obs):
        return self.staged.observe(obs)

    def get_action(self):
        raise RuntimeError("staged sessions require bound poll")

    def on_trial_end(self, result=None):
        raise RuntimeError("staged sessions require bound end")
