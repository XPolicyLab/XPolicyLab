from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from torch import nn
from .adapters import RoboDojoInputs
from .eef import X5Kinematics
from .eef_contract import EEFNormalizer
from .simple_x1_contract import ActionTrajectoryContract
from .history import OPENING_IMAGE_RECENT
from .simple_x1_tokens import install_eef_motion_special_token
from .simple_x1_action_heads import FlowMatchingActionHeadAdapter
from .modeling_simple_x1 import (
    ContinuousMotionProjector,
    SimpleX1DefaultConfig,
    SimpleX1FlowHead,
    SimpleX1Model,
)


@dataclass(frozen=True)
class HeadVideoFrame:
    frame_index: int


OPENING_IMAGE_LABEL = "Episode opening head camera at 0.00 seconds"


def _checkpoint_interface(directory):
    """Build the audited Qwen wrapper from checkpoint-local assets, without base weights."""
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor
    from .qwen3_5 import _install_qwen35_padding_fix
    from .qwen3_vl_cuda_prod import install_qwen3_vl_cuda_prod_patch

    config_path = directory / "backbone_config" / "config.json"
    hf_config = AutoConfig.from_pretrained(
        config_path.parent, local_files_only=True, trust_remote_code=False
    )
    if hf_config.model_type != "qwen3_5":
        raise ValueError("expected Qwen3.5")
    interface = nn.Module()
    interface.model = AutoModelForImageTextToText.from_config(
        hf_config,
        dtype=torch.float32,
        attn_implementation="sdpa",
        trust_remote_code=False,
    )
    _install_qwen35_padding_fix(type(interface.model))
    install_qwen3_vl_cuda_prod_patch(model_class=type(interface.model.model))
    interface.processor = AutoProcessor.from_pretrained(
        directory / "processor", local_files_only=True, trust_remote_code=False
    )
    interface.processor.tokenizer.padding_side = "left"
    interface.model.config.hidden_size = interface.model.config.text_config.hidden_size
    interface.attention_backend = "sdpa"
    interface.config = None
    return interface


class RoboDojoPolicy(SimpleX1Model):
    """Current RGB views, head-camera context and absolute end-effector state."""

    motion_dimension = 20
    motion_steps = 1
    motion_offsets = (0,)
    state_token = "<|robodojo_absolute_eef_state|>"
    state_description = "Current right then left arm-base EEF pose9d and gripper openness: "
    action_description = "absolute arm-base EEF targets (right pose9d and gripper, then left; each pose is in its own arm base_link frame; grippers are absolute normalized openings)"

    def _head_contract(self):
        return ActionTrajectoryContract(
            contract_id="simple-x1:" + self.contract.sha256,
            horizon=self.contract.horizon,
            stride_frames=self.contract.stride_frames,
            pose_representation="absolute_each_arm_base_link_target_se3",
            gripper_representation=self.contract.gripper,
            normalization=self.contract.normalization,
            normalizer_sha256=self.normalizer.sha256,
            layout=self.contract.layout,
        )

    def __init__(self, directory, interface, flow_steps):
        nn.Module.__init__(self)
        self.run_config = OmegaConf.create({"data": {
            "history_slots": 30, "history_stride": None, "head_history_sampling": OPENING_IMAGE_RECENT,
            "history_mode": "native_video", "image_size": 224, "history_image_size": 256,
            "current_image_hw": [384, 512], "history_image_hw": [192, 256],
        }})
        self.absolute_eef_fk = X5Kinematics(directory / "current_eef_robot.urdf")
        self.normalizer = EEFNormalizer(directory, self.absolute_eef_fk.sha256)
        self.contract = self.normalizer.contract
        framework = asdict(SimpleX1DefaultConfig())
        framework["action_model"]["num_inference_timesteps"] = flow_steps
        self.config = OmegaConf.create({"framework": framework})
        self.qwen_vl_interface = interface
        self.qwen_vl_interface.processor.tokenizer.padding_side = "left"
        self.motion_special_token = self.state_token
        self.motion_special_token_id = install_eef_motion_special_token(
            self.qwen_vl_interface.processor.tokenizer,
            self.qwen_vl_interface.model,
            token=self.motion_special_token,
        )
        if self.motion_special_token_id != 248077:
            raise ValueError("unexpected EEF token ID")
        text = self.qwen_vl_interface.model.config.text_config
        family = self.qwen_vl_interface.model.config.model_type
        if family == "qwen3_vl":
            self.backbone_layer_indices = tuple(range(text.num_hidden_layers))
        elif family in {"qwen3_5", "qwen3_5_moe"}:
            self.backbone_layer_indices = tuple(
                (i for i, kind in enumerate(text.layer_types) if kind == "full_attention")
            )
            self.config.framework.action_model.native_kv_transformer_cfg.update(
                num_attention_heads=4, num_key_value_heads=4, attention_head_dim=256
            )
        else:
            raise ValueError(f"unsupported RoboDojo backbone: {family}")
        if not self.backbone_layer_indices:
            raise ValueError("RoboDojoPolicy requires native Qwen full-attention K/V")
        self.expected_action_contract = self._head_contract()
        head_type = getattr(self, "flow_head_type", SimpleX1FlowHead)
        self.action_model = head_type(
            self.config.framework.action_model,
            hidden_dim=1024,
            num_layers=len(self.backbone_layer_indices),
            native_num_key_value_heads=int(text.num_key_value_heads),
            native_head_dim=int(text.head_dim),
            vlm_hidden_dim=int(text.hidden_size),
        )
        self._action_head = FlowMatchingActionHeadAdapter(
            self.action_model, action_contract=self.expected_action_contract
        )
        self.action_head_kind, self.discrete_action = ("continuous_flow", False)
        self.action_horizon = self.contract.horizon
        self.motion_history_steps = self.motion_steps
        self.register_buffer(
            "motion_end_offsets_frames",
            torch.tensor(self.motion_offsets, dtype=torch.float32),
            persistent=True,
        )
        self.motion_projector = ContinuousMotionProjector(
            motion_dim=self.motion_dimension,
            intermediate_dim=1024,
            hidden_size=int(text.hidden_size),
            fps=25,
        )
        self.float()

    def _prepare_examples(self, examples):
        images, roles, prompts, states = ([], [], [], [])
        size = int(self.run_config.data.image_size)
        tokenizer = self.qwen_vl_interface.processor.tokenizer
        for item in examples:
            x = item["inputs"]
            if not isinstance(x, RoboDojoInputs):
                raise TypeError("RoboDojo model requires typed RoboDojoInputs")
            if (
                x.contract_sha256 != self.contract.sha256
                or x.stats_sha256 != self.normalizer.sha256
            ):
                raise ValueError("sample and model action/statistics contract mismatch")
            if not x.instruction or any(
                (s in x.instruction for s in (self.motion_special_token, tokenizer.pad_token))
            ):
                raise ValueError("instruction is empty or includes a reserved state slot token")
            row_images, row_roles = ([], [])
            h = x.head_history
            if len(h["valid"]) != int(self.run_config.data.history_slots):
                raise ValueError("history length differs from model configuration")
            valid = np.asarray(h["valid"], dtype=bool)
            selected = np.asarray(h["frame_indices"])[valid]
            if np.any(selected < 0) or np.any(selected >= x.step) or np.any(np.diff(selected) <= 0):
                raise ValueError("history must contain ordered, strictly past observations")
            if self.run_config.data.get("head_history_sampling") == OPENING_IMAGE_RECENT:
                if "opening_image" not in h:
                    raise ValueError("independent opening image missing from observation adapter")
                if h["opening_image"] is not None:
                    row_images.append(h["opening_image"])
                    row_roles.append(OPENING_IMAGE_LABEL)
                elif valid.any():
                    raise ValueError("independent opening image missing with history enabled")
            for i in np.flatnonzero(valid):
                row_images.append(h["images"][i])
                if self.run_config.data.get("history_mode", "images") == "native_video":
                    if not np.isclose(
                        float(h["timestamps"][i]),
                        float(h["frame_indices"][i]) / getattr(self, "history_clock_fps", 25.0),
                    ):
                        raise ValueError("history timestamp differs from native frame index")
                    row_roles.append(HeadVideoFrame(int(h["frame_indices"][i])))
                else:
                    row_roles.append(f"historical head at {float(h['timestamps'][i]):.2f} seconds")
            for role in ("head", "left_wrist", "right_wrist"):
                row_images.append(x.current_images[role])
                time_label = getattr(self, "observation_time_label", "at {seconds:.2f} seconds")
                row_roles.append(
                    f"current {role} {time_label.format(step=x.step, seconds=x.step / getattr(self, 'history_clock_fps', 25.0))}".rstrip()
                )
            converted = []
            for image, role in zip(row_images, row_roles, strict=True):
                array = np.asarray(image)
                if array.dtype != np.uint8 or array.ndim != 3 or array.shape[-1] != 3:
                    raise ValueError("model images must be decoded uint8 RGB")
                is_history = isinstance(role, HeadVideoFrame) or role == OPENING_IMAGE_LABEL
                target = (
                    int(self.run_config.data.get("history_image_size", 256)) if is_history else size
                )
                if target < 32 or target % 32:
                    raise ValueError("history_image_size must be a positive multiple of 32")
                target_hw = self.run_config.data.get(
                    "history_image_hw" if is_history else "current_image_hw"
                )
                if target_hw is None:
                    converted.append(
                        Image.fromarray(array).resize((target, target), Image.Resampling.BILINEAR)
                    )
                else:
                    from PIL import ImageOps

                    height, width = map(int, target_hw)
                    if min(height, width) < 32 or height % 32 or width % 32:
                        raise ValueError("image_hw dimensions must be positive multiples of 32")
                    mode_key = (
                        "history_image_resize_mode" if is_history else "current_image_resize_mode"
                    )
                    mode = self.run_config.data.get(mode_key, "fit")
                    if mode == "native_pad":
                        raise ValueError("native_pad is unsupported by this checkpoint")
                    else:
                        if mode not in {"fit", "native_pad"}:
                            raise ValueError(f"unsupported {mode_key}")
                        converted.append(
                            ImageOps.pad(
                                Image.fromarray(array),
                                (width, height),
                                method=Image.Resampling.BILINEAR,
                                color=(0, 0, 0),
                            )
                        )
            state = self.contract.validate_vector(x.normalized_absolute_eef)
            if state.shape != (self.motion_dimension,):
                raise ValueError("current EEF state must have shape [20]")
            images.append(converted)
            roles.append(tuple(row_roles))
            prompts.append(x.instruction)
            states.append(state[None])
        return (
            images,
            roles,
            prompts,
            torch.from_numpy(np.stack(states)),
            torch.ones(len(states), 1, dtype=torch.bool),
        )

    def _build_motion_qwen_inputs(self, images, roles, prompts, motion_mask):
        return self._build_motion_qwen_inputs_impl(
            images, roles, prompts, motion_mask, device=self.qwen_vl_interface.model.device
        )

    def _build_motion_qwen_inputs_impl(self, images, roles, prompts, motion_mask, *, device):
        processor = self.qwen_vl_interface.processor
        tokenizer = processor.tokenizer
        messages = []
        videos, video_metadata, still_images = ([], [], [])
        native_video = self.run_config.data.get("history_mode", "images") == "native_video"
        for frames, names, prompt in zip(images, roles, prompts, strict=True):
            content = [
                {"type": "text", "text": f"Task: {prompt}\nObservations in temporal order:\n"}
            ]
            if names and names[0] == OPENING_IMAGE_LABEL:
                content.extend(
                    [
                        {"type": "text", "text": OPENING_IMAGE_LABEL + "."},
                        {"type": "image", "image": frames[0]},
                    ]
                )
                still_images.append(frames[0])
                frames, names = (frames[1:], names[1:])
            history_pairs = [
                (frame, name)
                for frame, name in zip(frames, names, strict=True)
                if isinstance(name, HeadVideoFrame)
            ]
            if history_pairs:
                video = np.stack([np.asarray(frame) for frame, _ in history_pairs])
                indices = [name.frame_index for _, name in history_pairs]
                content.extend(
                    [
                        {
                            "type": "text",
                            "text": getattr(
                                self,
                                "history_time_description",
                                "Past head-camera video; timestamps are seconds since episode start.",
                            ),
                        },
                        {"type": "video", "video": video},
                    ]
                )
                videos.append(video)
                video_metadata.append(
                    {
                        "fps": getattr(self, "history_clock_fps", 25.0),
                        "frames_indices": indices,
                        "total_num_frames": indices[-1] + 1,
                    }
                )
            for frame, name in zip(frames, names, strict=True):
                if isinstance(name, HeadVideoFrame):
                    continue
                if native_video:
                    still_images.append(frame)
                content.extend(
                    [{"type": "text", "text": name + "."}, {"type": "image", "image": frame}]
                )
            content.append(
                {
                    "type": "text",
                    "text": getattr(
                        self,
                        "state_description",
                        "Current left then right arm joint positions and gripper openness: ",
                    )
                    + self.motion_special_token
                    + tokenizer.pad_token
                    + f"\nPredict {self.action_horizon} {getattr(self, 'action_description', 'absolute joint targets')} "
                    + getattr(self, "action_timing_description", "at 25 Hz")
                    + ".",
                }
            )
            messages.append([{"role": "user", "content": content}])
        if native_video:
            texts = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            video_kwargs = {}
            if videos:
                video_kwargs = {
                    "videos": videos,
                    "videos_kwargs": {
                        "video_metadata": video_metadata,
                        "do_sample_frames": False,
                        "do_resize": False,
                    },
                }
            image_kwargs = (
                {"images_kwargs": {"do_resize": False}}
                if self.run_config.data.get("current_image_hw") is not None
                else {}
            )
            values = processor(
                text=texts,
                images=still_images,
                padding=True,
                return_tensors="pt",
                **image_kwargs,
                **video_kwargs,
            )
        else:
            values = processor.apply_chat_template(
                messages,
                tokenize=True,
                processor_kwargs={"padding": True},
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=True,
                return_tensors="pt",
            )
        if device is not None:
            values = values.to(device)
        positions = []
        for ids, mask in zip(values["input_ids"], values["attention_mask"], strict=True):
            marker = torch.nonzero(ids.eq(self.motion_special_token_id) & mask.bool()).flatten()
            slot = torch.nonzero(ids.eq(tokenizer.pad_token_id) & mask.bool()).flatten()
            if len(marker) != 1 or len(slot) != 1 or slot.item() != marker.item() + 1:
                raise ValueError(
                    "processor must preserve one joint marker and one adjacent state slot"
                )
            positions.append(slot)
        if not bool(motion_mask.all()):
            raise ValueError("current joint state cannot be missing")
        return (dict(values), torch.stack(positions))

    def _action_autocast(self):
        if self.qwen_vl_interface.model.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    @torch.inference_mode()
    def predict_action(
        self, examples, *, initial_noise=None, num_inference_timesteps=None, inference_head=None
    ):
        result = self.predict_action_rows(
            examples, initial_noise=initial_noise, num_inference_timesteps=num_inference_timesteps,
            inference_head=inference_head,
        )
        if not np.isfinite(result["normalized_actions"]).all():
            raise RuntimeError("model produced nonfinite actions")
        return result

    @torch.inference_mode()
    def predict_action_rows(
        self, examples, *, initial_noise=None, num_inference_timesteps=None, inference_head=None
    ):
        """BatchedFlow checks each row before returning a batch to the service."""
        context, _ = self._encode_motion_native_context(examples)
        if initial_noise is not None:
            initial_noise = torch.as_tensor(
                initial_noise, device=context.device, dtype=context.dtype
            )
        with self._action_autocast():
            head_kwargs = {} if inference_head is None else {"inference_head": inference_head}
            output = self._action_head.prediction_output(
                context,
                initial_noise=initial_noise,
                num_inference_timesteps=num_inference_timesteps,
                **head_kwargs,
            )
        actions = output.require_normalized_actions(expected_contract=self.expected_action_contract)
        return {
            "normalized_actions": actions.float().cpu().numpy(),
            "contract_sha256": self.contract.sha256,
            "stats_sha256": self.normalizer.sha256,
        }

    @classmethod
    def from_checkpoint(cls, checkpoint_path, *, device, flow_steps):
        directory = Path(checkpoint_path)
        tensors = torch.load(directory / "model.pt", map_location="cpu", weights_only=True, mmap=True)
        if not isinstance(tensors, dict) or not all(
            type(x) is torch.Tensor and x.dtype == torch.float32 for x in tensors.values()
        ):
            raise ValueError("expected a tensor-only state dictionary")
        interface = _checkpoint_interface(directory)
        model = cls(directory, interface, flow_steps)
        interface.config = model.config
        model.load_state_dict(tensors, strict=True, assign=True)
        interface.model.tie_weights()
        return model.to(device).eval()
