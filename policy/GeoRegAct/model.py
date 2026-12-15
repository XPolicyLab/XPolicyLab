"""GeoRegAct adapter for dual-arm end-effector control."""

from pathlib import Path

import numpy as np

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root
from XPolicyLab.utils.process_data import (
    get_robot_action_dim_info,
    get_robot_state_schema,
    pack_robot_state,
    unpack_robot_state,
)

CAMERAS = {
    "cam_high": "cam_head",
    "cam_left_wrist": "cam_left_wrist",
    "cam_right_wrist": "cam_right_wrist",
}
CONFIG = "train_robodojo_real_slavae"


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        super().__init__()
        if model_cfg["action_type"] != "ee":
            raise ValueError("GeoRegAct requires action_type=ee")
        self.dims = get_robot_action_dim_info(model_cfg["env_cfg_type"])
        if list(self.dims["ee_dim"]) != [1, 1]:
            raise ValueError("GeoRegAct needs two arms with one gripper value per arm")
        self.width = sum(get_robot_state_schema("ee", self.dims).values())
        root = Path(__file__).resolve().parent
        ckpt = resolve_checkpoint_root(model_cfg, root / "checkpoints")
        if not (ckpt / "params" / "_METADATA").is_file():
            raise FileNotFoundError(f"Expected Orbax parameters under {ckpt}/params")

        # Keep the environment client independent of the policy's JAX runtime.
        from openpi.policies import policy_config
        from openpi.training import config

        cfg = config.get_config(CONFIG)
        if not cfg.use_slavae:
            raise ValueError(f"Expected the GeoRegAct runtime configuration {CONFIG}")
        stats = ckpt / "assets" / cfg.data.assets.asset_id / "norm_stats.json"
        if not stats.is_file():
            raise FileNotFoundError(stats)
        self.horizon = cfg.model.action_horizon
        self.model = policy_config.create_trained_policy(cfg, str(ckpt))
        self.reset()
        print(f"GeoRegAct loaded checkpoint {ckpt.name}", flush=True)

    def reset(self):
        self.obs = None
        self.batch = None

    def _prepare(self, obs):
        images = {k: np.asarray(obs["vision"][cam]["color"]) for k, cam in CAMERAS.items()}
        if any(img.ndim != 3 or img.shape[-1] != 3 for img in images.values()):
            raise ValueError("Expected HWC RGB images from all three cameras")
        prompt = obs.get("instruction") or obs.get("instructions", "")
        if isinstance(prompt, list):
            prompt = prompt[0] if prompt else ""
        state = np.asarray(pack_robot_state(obs, "ee", self.dims), dtype=np.float32)
        if state.shape != (self.width,) or not np.isfinite(state).all():
            raise ValueError("Invalid dual-arm end-effector state")
        return dict(images=images, state=state, prompt=str(prompt))

    def update_obs(self, obs):
        self.obs = self._prepare(obs)

    def update_obs_batch(self, obs_list):
        self.batch = [self._prepare(obs) for obs in obs_list]

    def _predict(self, inputs):
        actions = np.asarray(self.model.infer(inputs)["actions"], dtype=np.float32)
        if actions.shape != (self.horizon, self.width) or not np.isfinite(actions).all():
            raise ValueError(f"Invalid GeoRegAct action chunk, shape={actions.shape}")
        return unpack_robot_state(actions, "ee", self.dims)

    def get_action(self):
        if self.obs is None:
            raise RuntimeError("Call update_obs before get_action")
        return self._predict(self.obs)

    def get_action_batch(self, env_idx_list=None):
        # XPolicyLab sends observations already compacted in active-environment order.
        if self.batch is None:
            raise RuntimeError("Call update_obs_batch before get_action_batch")
        if env_idx_list is not None and len(env_idx_list) != len(self.batch):
            raise ValueError("Active environment count differs from the observation batch")
        return [self._predict(obs) for obs in self.batch]
