"""TwinRUA WebSocket policy server and CPU-only debug joint echo."""
from __future__ import annotations

import os
from threading import Thread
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
        self.debug_mode = os.environ.get("EVAL_ENV_TYPE") == "debug" or bool(model_cfg.get("debug_mode"))
        dims = get_robot_action_dim_info(env_cfg_type)
        self.schema = get_robot_state_schema(action_type, dims)
        self._episode = self._thread = None
        if not self.debug_mode:
            from . import submission

            self.schema.update(get_robot_state_schema("ee", dims))
            self.robot, self.solver = submission.load_runtime(model_cfg)
        self.reset()

    def reset(self) -> None:
        self.on_trial_end()
        if not self.debug_mode:
            from .submission import EpisodeBridge

            self._episode = EpisodeBridge()

    def on_trial_end(self, result: dict[str, Any] | None = None) -> None:
        del result
        self._obs = None
        if self._episode is not None:
            self._episode.end()
            if self._thread is not None:
                self._thread.join(timeout=15.0)
            self._episode = self._thread = None

    def update_obs(self, obs: dict[str, Any]) -> None:
        vision = obs.get("vision")
        if not isinstance(vision, dict) or not vision:
            raise ValueError("Observation missing 'vision' dictionary")
        cameras = vision if self.debug_mode else ("cam_head", "cam_left_wrist", "cam_right_wrist")
        images = {}
        for name in cameras:
            image = np.asarray(vision[name]["color"])
            if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
                raise ValueError(f"Expected pre-decoded uint8 RGB array for {name!r}")
            if not self.debug_mode:
                images[name] = {"color": image.copy()}
        state = obs.get("state")
        if not isinstance(state, dict):
            raise ValueError("Observation missing 'state' dictionary")
        values = {}
        for key, dimension in self.schema.items():
            value = np.asarray(state[key], dtype=np.float32 if self.debug_mode else np.float64)
            if value.shape != (dimension,) or not np.isfinite(value).all():
                raise ValueError(f"Invalid {key}")
            values[key] = np.clip(value, 0.0, 1.0) if key.endswith("_ee_joint_state") else value.copy()
        if self.debug_mode:
            self._obs = values
            return
        self._episode.update({
            "state": values, "vision": images, "instruction": str(obs.get("instruction") or ""),
            "detailed_instruction": str((obs.get("extra_info") or {}).get("detailed_instruction") or ""),
        })
        if self._thread is None:
            from .submission import supervise

            self._thread = Thread(target=supervise, args=(self._episode, self.model_cfg, self.robot, self.solver),
                                  name="twin-rua-episode", daemon=True)
            self._thread.start()

    def get_action(self) -> list[dict[str, Any]]:
        if not self.debug_mode:
            return self._episode.get_action()
        if self._obs is None:
            raise RuntimeError("update_obs() must be called before get_action()")
        action, self._obs = self._obs, None
        return [action]

    def update_obs_batch(self, obs_list: list[dict[str, Any]]) -> None:
        if len(obs_list) != 1:
            raise ValueError("TwinRUA uses eval_batch=false")
        self.update_obs(obs_list[0])

    def get_action_batch(self, env_idx_list: list[int] | None = None) -> list[list[dict[str, Any]]]:
        if env_idx_list is not None and len(env_idx_list) != 1:
            raise ValueError("TwinRUA supports one environment per policy server")
        return [self.get_action()]
