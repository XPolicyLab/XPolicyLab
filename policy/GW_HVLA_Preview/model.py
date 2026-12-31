"""Single-stream Aloha-AgileX joint adapter. XPolicyLab supplies decoded RGB."""

import os
from pathlib import Path

import numpy as np
from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root
from XPolicyLab.utils.process_data import get_robot_action_dim_info, unpack_robot_state
from gw_hvla_preview.policy import Policy

HERE = Path(__file__).resolve().parent


def debug_observation(obs):
    # TestEnv has no depth. A synthetic plane at world z=0.75 m under its
    # z translation of +1.5 m supplies a valid point cloud for this fixture.
    # RGB comes from the real WebSocket decode path in both debug modes.
    vision = {}
    for name, camera in obs["vision"].items():
        k = np.array(camera["intrinsic_matrix"], dtype=np.float32)
        k[:2] *= 0.5
        rgb = camera["color"][::2, ::2]
        vision[name] = dict(
            camera,
            color=rgb,
            depth=np.full(rgb.shape[:2], 2250, dtype=np.uint16),
            intrinsic_matrix=k,
        )
    return dict(obs, vision=vision)


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        if (model_cfg["bench_name"], model_cfg["env_cfg_type"], model_cfg["action_type"]) != (
            "RoboTwin",
            "aloha_agilex",
            "joint",
        ):
            raise ValueError("This release supports RoboTwin aloha_agilex joint")
        self.info = get_robot_action_dim_info(model_cfg["env_cfg_type"])
        root = resolve_checkpoint_root(model_cfg, HERE / "checkpoints", policy_dir=HERE)
        self.policy = Policy(model_cfg["task_name"], root)
        self.debug = os.getenv("EVAL_ENV_TYPE") == "debug"
        if self.debug:
            print("[GW-HVLA-Preview] TestEnv synthetic plane at 2250 mm, real policy weights")

    def reset(self):
        self.obs = None
        self.policy.reset()

    def update_obs(self, obs):
        self.obs = obs

    def get_action(self):
        obs, self.obs = self.obs, None
        chunk = self.policy.predict(debug_observation(obs) if self.debug else obs)
        return unpack_robot_state(chunk, "joint", self.info)

    def update_obs_batch(self, obs_list):
        (obs,) = obs_list
        self.update_obs(obs)

    def get_action_batch(self, env_idx_list=None):
        if env_idx_list is not None and len(env_idx_list) != 1:
            raise ValueError("GW-HVLA-Preview supports one environment per server")
        return [self.get_action()]
