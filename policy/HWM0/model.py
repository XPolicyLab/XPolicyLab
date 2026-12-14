"""XPolicyLab model endpoint. Robot-specific control stays on the client."""

from pathlib import Path
import numpy as np
from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root
from .hwm.runtime.robodojo.observation import model_input, validate_config
from .hwm.runtime.robodojo.control import control_chunk, ENV_FROM_HEAD_CAMERA, validate_replan_steps
from .hwm.model.hwm0 import HWM0


class Model(ModelTemplate):
    def __init__(self, model_cfg, *, network_factory=None):
        if model_cfg.get("bench_name") not in (None, "RoboDojo", "RoboTwin"):
            raise ValueError(f"Unsupported HWM0 benchmark: {model_cfg['bench_name']}")
        self.benchmark = model_cfg.get("bench_name") or "RoboDojo"
        if self.benchmark == "RoboTwin":
            from .hwm.runtime.robotwin.observation import validate_config as validate_robotwin
            validate_robotwin(model_cfg)
        else:
            validate_config(model_cfg)
        policy = Path(__file__).parent
        root = resolve_checkpoint_root(model_cfg, policy / "checkpoints", policy_dir=policy)
        self.inference_batch_size = model_cfg.get("inference_batch_size", 8)
        if type(self.inference_batch_size) is not int or self.inference_batch_size < 1:
            raise ValueError("inference_batch_size must be a positive integer")
        if self.benchmark == "RoboTwin":
            from .hwm.runtime.robotwin.control import validate_replan_steps as validate_robotwin_steps
            self.replan_steps = validate_robotwin_steps(model_cfg.get("robotwin_replan_steps", 24))
        else:
            self.replan_steps = validate_replan_steps(model_cfg.get("replan_steps", 32))
        sampler = {
            key: model_cfg[key]
            for key in ("num_inference_steps", "video_flow_shift", "action_flow_shift")
            if key in model_cfg
        }
        if self.benchmark == "RoboTwin":
            sampler["num_inference_steps"] = model_cfg.get("robotwin_num_inference_steps", 20)
        self.network = (network_factory or HWM0)(root, **sampler)
        if self.benchmark == "RoboTwin":
            from .hwm.runtime.robotwin.control import AlohaKinematics
            if self.network.joint_normalizer is None:
                raise ValueError("RoboTwin joint control requires a Joint12 inference bundle")
            self.kinematics = AlohaKinematics(root, self.network.robotwin_config)
        self.reset()

    def reset(self):
        self.rows = {}
        self.histories = {}
        return {"replan_steps": self.replan_steps}

    def update_obs(self, obs):
        key = int(obs["env_idx"])
        if self.benchmark == "RoboTwin":
            from .hwm.runtime.robotwin.observation import ObservationBuffer
            if key not in self.histories:
                self.histories[key] = ObservationBuffer(self.kinematics, self.network.memory_config)
            self.rows[key] = self.histories[key].prepare(obs)
        else:
            self.rows[key] = model_input(obs)

    def update_obs_batch(self, obs_list):
        for obs in obs_list:
            self.update_obs(obs)

    def get_action(self):
        if self.benchmark != "RoboTwin":
            return self.get_action_batch([0])[0]
        if len(self.rows) != 1:
            raise ValueError("get_action requires one active environment; use get_action_batch otherwise")
        return self.get_action_batch(list(self.rows))[0]

    def get_action_batch(self, env_idx_list=None):
        keys = list(self.rows) if env_idx_list is None else env_idx_list
        if self.benchmark == "RoboTwin":
            from .hwm.runtime.robotwin.control import control_chunk as robotwin_chunk
            return [robotwin_chunk(action, self.replan_steps) for action in self._predict_rows([self.rows[i] for i in keys])]
        return [
            control_chunk(action, ENV_FROM_HEAD_CAMERA, self.replan_steps)
            for i, action in zip(keys, self.predict_eef20(keys), strict=True)
        ]

    def predict_eef20(self, keys):
        """Raw physical EEF20 chunks for the native HWM0 client, before time/pose conversion."""
        return self._predict_rows([self.rows[i] for i in keys])

    def infer_context(self, observations):
        """One atomic request: all observation history in, ordered physical EEF20 chunks out."""
        if self.benchmark == "RoboTwin":
            raise ValueError("RoboTwin uses update_obs/get_action to retain every control-frame observation")
        return self._predict_rows([model_input(obs) for obs in observations])

    def _predict_rows(self, rows):
        chunks = []
        for start in range(0, len(rows), self.inference_batch_size):
            batch = rows[start : start + self.inference_batch_size]
            texts, actions = self.network.predict(batch)
            for text in texts or ():
                print(f"[HWM0] subtask: {text}", flush=True)
            chunks.extend(actions)
        return np.stack(chunks)
