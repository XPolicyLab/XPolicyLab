"""XPolicyLab protocol adapter backed only by GigaBrain-0.8-WAM.

EE control (default): one native EE action per environment per control step.
Joint control (``action_type: joint`` or ``robodojo.policy_ik.enabled`` in the deployment YAML): the same EE
action is converted to joint targets by policy-side IK (see robodojo_ik.py).
The deployment's ``inference.contact_latch`` is applied to every emitted action, using the measured gripper
widths of the same control step.
"""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
from PIL import Image

from .giga_world_policy import GigaWorldPolicy
from .robodojo_geometry import state_to_eef20, eef20_to_native


class RoboDojoModel:
    def __init__(self, model_cfg):
        action_type = model_cfg.get("action_type", "ee")
        if action_type not in ("ee", "joint") or model_cfg.get("env_cfg_type", "arx_x5") != "arx_x5":
            raise ValueError("Giga World Policy RoboDojo supports arx_x5 EE or joint (policy-side IK) control")
        config = model_cfg.get("deploy_config") or Path(__file__).resolve().parents[3] / "configs/robodojo_eval.yaml"
        self.policy = GigaWorldPolicy(model_cfg["ckpt_dir"], checkpoint_name=model_cfg.get("ckpt_file"),
                                      device=model_cfg.get("device") or "cuda:0", deploy_config=config,
                                      checkpoint_dataset=model_cfg.get("checkpoint_dataset"))
        if not self.policy.history_enabled:
            raise ValueError("This simulator adapter requires a history-conditioned checkpoint")
        if self.policy._state_dim != 20 or len(self.policy.codec.action_slots) != 20:
            raise ValueError("The ARX5 simulator adapter requires the EEF20 contract")
        ik = dict((self.policy.deploy_config.get("robodojo") or {}).get("policy_ik") or {})
        if action_type == "joint":
            ik["enabled"] = True  # Joint actions always solve IK in the policy.
        self.ik = None
        if ik.get("enabled", False):
            from .robodojo_ik import PolicyIK
            self.ik = PolicyIK(ik)
        self._warm_up()
        self.episode = 0
        self.reset()

    def _warm_up(self):
        """Generate one dummy chunk at server start, so the first real request does not pay the one-time
        initialization (CUDA kernels, first use of the CPU text encoder). The policy is reset afterwards."""
        import time
        from .gwp_io import CAMERAS
        state = np.zeros(20, np.float32)
        state[[3, 7, 13, 17]] = 1.  # identity rotation (6D) for both arms
        started = time.time()
        self.policy.predict_chunk({"images": {name: np.zeros((480, 640, 3), np.uint8) for name in CAMERAS},
                                   "state": state, "prompt": "warm up", "control_step": 0,
                                   "episode_id": "warm-up", "env_idx": 0})
        print(f"[GigaBrain_08_WAM] warm-up {time.time() - started:.1f}s", flush=True)

    def reset(self):
        self.policy.reset()
        if getattr(self, "ik", None) is not None:
            self.ik.reset()
        self.episode += 1
        self.observations, self.order, self.steps, self.joints = {}, [], {}, {}

    @staticmethod
    def image(value):
        if isinstance(value, Image.Image):
            return value.convert("RGB")
        image = np.asarray(value)
        if image.ndim != 3 or image.shape[2] < 3 or 0 in image.shape:
            raise ValueError("The transport must decode camera images to HWC RGB arrays")
        image = image[:, :, :3]
        if np.issubdtype(image.dtype, np.floating):
            scale = 255. if float(np.nanmax(image)) <= 1.5 else 1.
            image = np.clip(image * scale, 0, 255).astype(np.uint8)
        elif image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        return Image.fromarray(np.ascontiguousarray(image), mode="RGB")

    def encode_obs(self, obs):
        cameras = zip(("cam_head", "cam_left_wrist", "cam_right_wrist"),
                      ("head_camera", "left_wrist_camera", "right_wrist_camera"))
        images = {target: self.image(obs["vision"][source]["color"]) for source, target in cameras}
        instruction = obs.get("instruction", obs.get("task_instruction"))
        if isinstance(instruction, (list, tuple)):
            instruction = instruction[0] if instruction else None
        if isinstance(instruction, np.ndarray):
            instruction = instruction.item() if instruction.shape == () else (instruction.reshape(-1)[0] if instruction.size else None)
        if isinstance(instruction, (bytes, np.bytes_)):
            instruction = bytes(instruction).decode("utf-8")
        prompt = str(instruction).strip() if instruction is not None else ""
        return dict(images=images, state=state_to_eef20(obs["state"]), prompt=prompt or "follow the instruction")

    def measured_joints(self, state):
        try:
            return {side: np.asarray(state[f"{side}_arm_joint_state"], dtype=np.float64).reshape(-1)[:6]
                    for side in ("left", "right")}
        except KeyError as missing:
            raise KeyError(f"Policy-side IK needs {missing} in obs['state']") from None

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def update_obs_batch(self, observations):
        if isinstance(observations, Mapping):
            observations = [observations]
        if not observations:
            raise ValueError("Empty observation batch")
        batch, order, joints = {}, [], {}
        for index, obs in enumerate(observations):
            env = int(obs.get("env_idx", index))
            if env in batch:
                raise ValueError("Duplicate environment in observation batch")
            batch[env] = self.encode_obs(obs)
            if getattr(self, "ik", None) is not None:
                joints[env] = self.measured_joints(obs["state"])
            order.append(env)
        self.observations, self.order = batch, order
        self.joints = joints

    def get_action(self):
        return self.get_action_batch(self.order[:1])[0]

    def _latch(self, env, action, state):
        execution = getattr(self.policy, "_execution_states", {}).get(env)
        if execution is None or getattr(execution, "latch", None) is None:
            return action
        remaining = len(self.policy._buffers.get(env, ()))
        return execution.latch_action(action, state, remaining)

    def get_action_batch(self, envs=None):
        if envs is None:
            envs = self.order
        envs = np.asarray(envs).reshape(-1).tolist()
        if not envs or any(int(env) not in self.observations for env in envs):
            raise ValueError("Missing observations for requested environments")
        results = []
        for env in map(int, envs):
            step = self.steps.get(env, 0)
            observation = self.observations[env]
            action = self.policy.predict_action(dict(observation, env_idx=env, control_step=step,
                                                     episode_id=self.episode))
            action = self._latch(env, action, observation["state"])
            self.steps[env] = step + 1
            native = eef20_to_native(action)
            if getattr(self, "ik", None) is not None:
                native = self.ik.convert(env, [native], self.joints[env])[0]
            results.append([native])
        return results
