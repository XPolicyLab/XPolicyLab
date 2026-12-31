"""Official WebSocket adapter for one sequential RoboDojo evaluation client."""

import hashlib
from pathlib import Path

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root

POLICY_DIR = Path(__file__).resolve().parent


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        super().__init__()
        cfg = dict(model_cfg)
        if cfg.get("action_type") != "ee" or cfg.get("env_cfg_type") != "arx_x5":
            raise ValueError("Simple-X1.0-Preview expects arx_x5 and ee actions")
        for key, default in (
            ("execute_horizon", 16),
            ("flow_steps", 10),
            ("medoid_candidates", 8),
            ("inference_microbatch_size", 4),
        ):
            value = cfg.setdefault(key, default)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if cfg["execute_horizon"] != 16:
            raise ValueError("This release executes 16 actions per decision")
        policy_seed = cfg.get("policy_seed", 20261116)
        if type(policy_seed) is not int or not 0 <= policy_seed < 2**63:
            raise ValueError("policy_seed must be an integer in [0, 2**63)")
        if type(cfg.get("warmup", True)) is not bool:
            raise ValueError("warmup must be a boolean")
        checkpoint = resolve_checkpoint_root(cfg, POLICY_DIR / "checkpoints", policy_dir=POLICY_DIR)
        # Check the full bundle even for a manually supplied checkpoint.
        for row in (POLICY_DIR / "checkpoint.sha256").read_text().splitlines():
            expected, name = row.split("  ", 1)
            with (checkpoint / name).open("rb") as handle:
                actual = hashlib.file_digest(handle, "sha256").hexdigest()
            if actual != expected:
                raise ValueError(f"checkpoint file checksum mismatch: {name}")
        cfg.update(checkpoint_path=str(checkpoint), evaluation_id="default")
        import torch
        from .runtime.policy import Model as Service
        from .runtime.sampling import BatchedFlow, MedoidFlow

        self.service = Service(cfg)
        size = cfg["inference_microbatch_size"]
        if cfg["medoid_candidates"] == 1:
            self.service.model = BatchedFlow(self.service.model, size)
        else:
            self.service.model = MedoidFlow(
                self.service.model, size, cfg["medoid_candidates"], cfg["execute_horizon"]
            )
        self._bound = False
        if cfg.get("warmup", True):
            self._warmup(size)
        self.reset()
        torch.manual_seed(policy_seed)

    def _warmup(self, size):
        import numpy as np

        # Fixed measured joints and the same valid world pose at every tick.
        rgb = np.zeros((192, 256, 3), np.uint8)
        state = {}
        for side in ("left", "right"):
            state[side + "_arm_joint_state"] = [0.0] * 6
            state[side + "_ee_pose"] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
            state[side + "_ee_joint_state"] = [0.0]
        base = dict(
            state=state,
            instruction="Move the object.",
            vision={"cam_" + k: {"color": rgb} for k in ("head", "left_wrist", "right_wrist")},
        )
        for step in range(751):
            self.update_obs_batch([dict(base, control_step=step, env_idx=i) for i in range(size)])
            if step in (0, 750):
                self.get_action_batch()

    def update_obs_batch(self, obs_list):
        current = self.service.model_cfg["evaluation_id"]
        ids = {o["evaluation_id"] for o in obs_list if "evaluation_id" in o}
        if len(ids) > 1 or any(not isinstance(x, str) or not x.strip() for x in ids):
            raise ValueError("invalid or inconsistent evaluation_id in batch")
        scope = next(iter(ids), current)
        if self._bound and scope != current:
            raise ValueError("reset before changing evaluation_id")
        self.service.model_cfg["evaluation_id"] = scope
        self._bound = True
        self.service.update_obs_batch(obs_list)

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def get_action(self):
        return self.service.get_action()

    def get_action_batch(self, env_idx_list=None):
        return self.service.get_action_batch(env_idx_list)

    def reset(self):
        self.service.reset()
        self.service._trials.clear()
        self.service.model_cfg["evaluation_id"] = "default"
        self._bound = False

    def on_trial_end(self, result=None):
        self.reset()
