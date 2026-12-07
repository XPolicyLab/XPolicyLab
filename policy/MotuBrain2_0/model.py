"""XPolicyLab entry point for native SFT and legacy inference bundles."""

from collections import deque
from pathlib import Path
import secrets

import numpy as np

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root
from XPolicyLab.utils.process_data import get_robot_action_dim_info, pack_robot_state, unpack_robot_state


class _NativeAdapter:
    """Keep the episode anchor and just the recent native observations needed by RawPolicy."""

    def __init__(self, policy, action_type, dims, seed):
        self.raw = policy
        self.action_type = action_type
        self.dims = dims
        self.seed = seed
        self.history = policy.processor.sparse_history
        self.horizon = policy.processor.action_steps
        width = sum(dims["ee_dim"]) + (sum(dims["arm_dim"]) if action_type == "joint" else 7 * len(dims["arm_dim"]))
        if policy.processor.actions.wire_dim != width:
            raise ValueError(f"Native profile does not match the {action_type} controller's {width} channels")
        self.views = [view.get("source", view["name"]) for view in policy.processor.views]
        size = (self.history.rgb_frames - 1) * self.history.frame_stride + 1 if self.history else 1
        self.recent = deque(maxlen=size)
        self.reset()

    def reset(self):
        self.raw.reset()
        if self.seed is None:
            self.raw.generator.manual_seed(secrets.randbits(63))
        self.recent.clear()
        self.step = -1
        self.last_query = None

    def update_obs(self, obs):
        from motubrain_sft.geometry import head_to_base, tool_wire
        from motubrain_sft.profiles import render_prompt

        import torch

        step = obs["observation_step"]
        if type(step) is not int or step < 0 or step not in (self.step, self.step + 1):
            raise ValueError("Native inference needs every observation, starting at step zero")
        vision = obs["vision"]
        head = "cam_head" if "cam_head" in vision else "cam_high"
        source = {"cam_high": head, "head_camera": head,
                  "left_camera": "cam_left_wrist", "right_camera": "cam_right_wrist"}
        images = {}
        for view in self.views:
            image = np.asarray(vision[source.get(view, view)]["color"])
            if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
                raise ValueError(f"{view} must be decoded HWC uint8 RGB")
            images[view] = torch.from_numpy(image.copy())
        state = pack_robot_state(obs, self.action_type, self.dims)
        if not np.isfinite(state).all():
            raise ValueError("The observed controller state is not finite")
        instruction = obs.get("instruction", obs.get("instructions"))
        if not isinstance(instruction, str):
            raise ValueError("Native policy requires a single instruction string")
        metadata = self.raw.processor.profile.get("rwi", {})
        self.observation = {
            "instruction": render_prompt(metadata.get("prompt_template", "{instruction}"), instruction),
            "state": state,
            "cameras": {name: image[None] for name, image in images.items()},
        }
        if self.action_type == "ee":
            self.observation["state"] = tool_wire(state, to_model=True)
            self.observation["camera_extrinsic"] = head_to_base(
                vision[head]["extrinsics_matrix"], "opencv_world_to_camera"
            )
        if step == 0:
            self.anchor = images
        if step == self.step:
            self.recent[-1] = images
        else:
            self.recent.append(images)
        self.step = step

    def get_action(self):
        from motubrain_sft.geometry import tool_wire

        import torch

        if self.step < 0 or (self.last_query is not None and self.step - self.last_query != self.horizon):
            raise RuntimeError("Submit observations for a complete action chunk before querying again")
        if self.history:
            first = self.step - len(self.recent) + 1
            frames = [self.anchor if i == 0 else self.recent[i - first]
                      for i in self.history.indices(self.step)]
            self.observation["history_cameras"] = {
                name: torch.stack([frame[name] for frame in frames]) for name in self.views
            }
        result = self.raw.predict(self.observation)
        actions = result["decoded_action"].float().numpy()
        if not result["decoded_valid"].all() or not np.isfinite(actions).all():
            raise ValueError("Native policy did not return a finite and valid controller action")
        if self.action_type == "ee":
            actions = tool_wire(actions, to_model=False)
        self.last_query = self.step
        return unpack_robot_state(actions, self.action_type, self.dims)

    def close(self):
        self.recent.clear()
        self.raw = None


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        super().__init__()
        setting = (model_cfg.get("bench_name"), model_cfg.get("env_cfg_type"), model_cfg.get("action_type"))
        if setting not in {("RoboDojo", "arx_x5", "joint"), ("RoboTwin", "aloha_agilex", "ee")}:
            raise ValueError(f"Unsupported benchmark, robot and action type: {setting}")
        if model_cfg.get("eval_batch"):
            raise ValueError("This direct inference release supports one environment per process")
        dims = get_robot_action_dim_info(model_cfg["env_cfg_type"])
        if tuple(dims["arm_dim"]) != (6, 6) or tuple(dims["ee_dim"]) != (1, 1):
            raise ValueError("Expected two 6-DOF arms with scalar grippers")
        policy_dir = Path(__file__).resolve().parent
        root = resolve_checkpoint_root(model_cfg, policy_dir / "checkpoints", policy_dir=policy_dir)
        self.batch_size = 1
        if (root / "config.json").is_file() and (root / "model.safetensors").is_file():
            from motubrain_sft.native_eval import load_native_policy

            seed = model_cfg.get("query_seed_base")
            native = load_native_policy(root, device="cuda", embodiment=setting[1],
                                        encoder_settings=model_cfg.get("native_encoders"), seed=seed)
            self.policy = _NativeAdapter(native, setting[2], dims, seed)
            return

        from motubrain_robodojo import load_policy

        options = {name: model_cfg[name] for name in (
            "checkpoint_file", "model_config_file", "action_stats_file", "query_seed_base",
        ) if name in model_cfg}
        if model_cfg.get("policy_config"):
            options["policy_config"] = str((policy_dir / Path(model_cfg["policy_config"]).expanduser()).resolve())
        self.policy = load_policy(root, device="cuda", action_type=setting[2], **options)

    def update_obs(self, obs):
        self.policy.update_obs(obs)

    def get_action(self):
        return self.policy.get_action()

    def reset(self):
        self.policy.reset()

    def update_obs_batch(self, obs_list):
        raise NotImplementedError("Use eval_batch=false; batch inference is not part of this release")

    def get_action_batch(self, env_idx_list=None):
        raise NotImplementedError("Use eval_batch=false; batch inference is not part of this release")

    def close(self):
        self.policy.close()
