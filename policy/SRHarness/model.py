import os
import numpy as np
from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import (
    get_robot_action_dim_info,
    get_batch_size,
    get_action_dim,
    get_robot_state_schema,
)


SUPPORTED_TASKS = {
    "insert_tubes": "sr_harness/tasks/insert_tubes",
    "pour_balls_into_vase": "sr_harness/tasks/pour_balls_into_vase",
    "fasten_screws": "sr_harness/tasks/fasten_screws",
    "play_xylophone": "sr_harness/tasks/play_xylophone",
}


class Model(ModelTemplate):
    """SRHarness (evolved from RUA / Robot User Agent) pure-vision Agent adapter."""

    def __init__(self, model_cfg):
        self.model_cfg = model_cfg
        self.action_type = model_cfg["action_type"]
        self.env_cfg_type = model_cfg["env_cfg_type"]
        self.task_name = model_cfg.get("task_name") or "default"

        self.action_dim = get_action_dim(self.env_cfg_type, self.action_type)
        self.robot_action_dim_info = get_robot_action_dim_info(self.env_cfg_type)
        self.batch_size = get_batch_size(self.env_cfg_type)

        assert len(self.robot_action_dim_info["arm_dim"]) == len(self.robot_action_dim_info["ee_dim"]), \
            "Arm and EE action dimensions must match"

        self._policy_dir = os.path.dirname(os.path.abspath(__file__))
        self._last_obs = None
        self._last_obs_batch = None
        self._step_idx = 0

        task_rel = SUPPORTED_TASKS.get(self.task_name)
        task_status = f"registered ({task_rel})" if task_rel else "generic schema fallback"
        print(
            f"[SRHarness] Initialized: task={self.task_name} ({task_status}), "
            f"env_cfg_type={self.env_cfg_type}, action_type={self.action_type}, "
            f"action_dim={self.action_dim}"
        )

    def update_obs(self, obs):
        self._last_obs = obs
        self._step_idx += 1

    def update_obs_batch(self, obs_list):
        self._last_obs_batch = obs_list
        if obs_list:
            self._last_obs = obs_list[0]
        self._step_idx += 1

    def _build_default_action(self, obs=None):
        schema = get_robot_state_schema(self.action_type, self.robot_action_dim_info)
        action = {key: np.zeros(width, dtype=np.float32) for key, width in schema.items()}
        # Preserve current state if provided in obs, otherwise use safe identity pose
        state = (obs or {}).get("state", {}) if isinstance(obs, dict) else {}
        for key, width in schema.items():
            if key in state and len(state[key]) == width:
                action[key] = np.asarray(state[key], dtype=np.float32).copy()
            elif self.action_type == "ee" and key.endswith("ee_pose") and width >= 7:
                action[key][3] = 1.0  # Identity quaternion [qw, qx, qy, qz]
        return [action]

    def get_action(self):
        return self._build_default_action(self._last_obs)

    def get_action_batch(self, env_idx_list=None):
        if env_idx_list is not None:
            n = len(env_idx_list)
        elif self._last_obs_batch is not None:
            n = len(self._last_obs_batch)
        else:
            n = self.batch_size
        obs_list = self._last_obs_batch or [self._last_obs] * n
        return [self._build_default_action(obs_list[i] if i < len(obs_list) else None) for i in range(n)]

    def reset(self):
        self._last_obs = None
        self._last_obs_batch = None
        self._step_idx = 0
