"""TwinRUA policy server with a validated joint echo for debug episodes."""
from __future__ import annotations

import os
import sys
from typing import Any

import numpy as np

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import get_robot_action_dim_info, get_robot_state_schema


class Model(ModelTemplate):
    def __init__(self, model_cfg: dict[str, Any]) -> None:
        self.model_cfg = dict(model_cfg)
        env_cfg_type = model_cfg.get("env_cfg_type") or "arx_x5"
        action_type = model_cfg.get("action_type") or "joint"
        if env_cfg_type != "arx_x5" or action_type != "joint":
            raise ValueError("TwinRUA requires arx_x5 and joint actions")
        self.debug_mode = os.environ.get("EVAL_ENV_TYPE") == "debug" or bool(
            self.model_cfg.get("debug_mode", False)
        )
        if self.debug_mode:
            self.schema = get_robot_state_schema(action_type, get_robot_action_dim_info(env_cfg_type))
        self.reset()

    def planner_runtime(self) -> dict[str, str]:
        return {"planner_python": sys.executable}

    def reset(self) -> None:
        self._obs = None

    def on_trial_end(self, result: dict[str, Any] | None = None) -> None:
        del result
        self.reset()

    def update_obs(self, obs: dict[str, Any]) -> None:
        if not self.debug_mode:
            return
        vision = obs.get("vision")
        if not isinstance(vision, dict) or not vision:
            raise ValueError("Observation missing 'vision' dictionary")
        for name, camera in vision.items():
            image = np.asarray(camera.get("color"))
            if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
                raise ValueError(f"Expected pre-decoded uint8 RGB array for {name!r}")
        state = obs.get("state")
        if not isinstance(state, dict):
            raise ValueError("Observation missing 'state' dictionary")
        values: dict[str, np.ndarray] = {}
        for key, dimension in self.schema.items():
            value = np.asarray(state[key], dtype=np.float32).reshape(-1)
            if value.size != dimension or not np.isfinite(value).all():
                raise ValueError(f"Invalid {key}")
            values[key] = np.clip(value, 0.0, 1.0) if key.endswith("_ee_joint_state") else value.copy()
        self._obs = values

    def get_action(self) -> list[dict[str, np.ndarray]]:
        if not self.debug_mode:
            raise RuntimeError("TwinRUA serves no simulator actions: the native agent runs in deploy.py")
        if self._obs is None:
            raise RuntimeError("update_obs() must be called before get_action()")
        action, self._obs = self._obs, None
        return [action]

    def update_obs_batch(self, obs_list: list[dict[str, Any]]) -> None:
        if len(obs_list) != 1:
            raise ValueError("TwinRUA uses eval_batch=false")
        self.update_obs(obs_list[0])

    def get_action_batch(self, env_idx_list: list[int] | None = None) -> list[list[dict[str, np.ndarray]]]:
        if env_idx_list is not None and len(env_idx_list) != 1:
            raise ValueError("TwinRUA supports one environment per policy server")
        return [self.get_action()]
