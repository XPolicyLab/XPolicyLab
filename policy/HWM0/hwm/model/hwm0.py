"""HWM0 language-conditioned video/action inference."""

import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file
from omegaconf import OmegaConf

from .dit.network import HWM0LayerAttention, build_action_dit, build_video_dit
from .dit.attention import DecoupledCrossAttention
from ..processing.images import compose_mosaic, current_images_to_pil
from ..processing.history import VisualMemoryConfig
from ..processing.normalizer import EEF20Normalizer, Joint12Normalizer
from ..processing.prompts import text_encoder_roles
from .vlm.qwen35 import Qwen35
from .denoising import WanContinuousFlowMatchScheduler, sample_actions
from .vlm.planner import Planner
from .vae.wan import DiffusersWanVAE, encode_history


def uses_history_vlm(config):
    mode = config.get("conditioning_mode")
    if mode not in ("planner", "task_only"):
        raise ValueError(f"Unknown conditioning_mode: {mode!r}")
    if (mode == "planner") != (config.get("planner") is not None):
        raise ValueError(f"Bundle planner section is inconsistent with conditioning_mode={mode!r}")
    return mode == "planner"


def encode_condition(encoder, text_config, rows, frames, device, planner, planner_cross_attn):
    texts = None
    subtask_condition = None
    if planner is not None:
        tokens, texts = planner(text_config, rows, frames)
        subtask_condition = (planner_cross_attn, tokens)
    roles = text_encoder_roles(rows, text_config, texts)
    inputs, selected = encoder.prompt.prepare_condition_inputs(
        roles, frames, observation_prompt=text_config.observation_prompt, max_pixels=text_config.max_pixels
    )
    context, mask = encoder.encode_prompt_inputs(inputs, selected, device=device)
    return context, mask, subtask_condition, texts


class HWM0(nn.Module):
    def __init__(
        self, bundle, device="cuda", *, num_inference_steps=10, video_flow_shift=2.8, action_flow_shift=5.0
    ):
        super().__init__()
        if type(num_inference_steps) is not int or num_inference_steps < 1:
            raise ValueError("num_inference_steps must be a positive integer")
        self.num_inference_steps = num_inference_steps
        self.video_schedule = WanContinuousFlowMatchScheduler(1000, video_flow_shift)
        self.action_schedule = WanContinuousFlowMatchScheduler(1000, action_flow_shift)
        root = Path(bundle)
        cfg = OmegaConf.create(json.loads((root / "config.json").read_text()))
        self.robotwin_config = cfg.get("robotwin")
        if self.robotwin_config and self.robotwin_config.get("fit_views", False):
            raise ValueError("Unsupported camera preprocessing in the RoboTwin checkpoint")
        with_subtask = uses_history_vlm(cfg)
        self.text = cfg.text
        self.defaults = dict(cfg.sample_defaults)
        self.normalizer = EEF20Normalizer(**cfg.eef20)
        self.joint_normalizer = None
        if self.robotwin_config and any(float(value) != 1.0 for value in cfg.get("guidance", {}).values()):
            raise ValueError("RoboTwin requires video/action guidance=1")
        if int(cfg.action.get("specified_action_dim", 0)):
            if self.robotwin_config is None or int(cfg.action.specified_action_dim) != 12:
                raise ValueError("Joint12 weights require RoboTwin bundle metadata")
            self.joint_normalizer = Joint12Normalizer(
                self.robotwin_config.joint_statistics, self.robotwin_config.joint_modes
            )
        self.memory_config = VisualMemoryConfig.from_mapping(cfg.memory)
        dtype = torch.bfloat16
        self.backbone = nn.Module()
        video = build_video_dit(
            video_dit_config=cfg.world, torch_dtype=dtype, init_from_config_only=True
        )
        video.action_clock_hz = 30.0
        self.backbone.video_dit = video
        self.action_model = build_action_dit(
            video_dit=video,
            action_config=cfg.action,
            action_dim=20,
            state_dim=20,
            torch_dtype=dtype,
            init_from_config_only=True,
        )
        self.backbone.vae = DiffusersWanVAE(str(root / "vae"), torch_dtype=dtype)

        self.backbone.text_encoder = Qwen35(root / "text_encoder", cfg.text, dtype)
        self.planner = None
        self.planner_cross_attn = None
        if with_subtask:
            self.planner = Planner(
                Qwen35(root / "planner", cfg.text, dtype, from_config=True),
                cfg.planner,
                self.memory_config,
                video.dim,
            )
            self.planner.load_state_dict(
                load_file(root / "planner" / "model.safetensors", device="cpu"), strict=True, assign=True
            )
            with torch.device("meta"):
                self.planner_cross_attn = nn.ModuleList(
                    DecoupledCrossAttention(
                        video.dim, video.dim, b.cross_attn.attn_head_dim, b.cross_attn.num_heads, video.eps
                    )
                    for b in video.blocks
                )
        state = load_file(root / "model.safetensors", device="cpu")
        # Every EMA tensor must be consumed. The only other modules are the two
        # frozen components loaded from their own typed checkpoints above.
        for prefix, module in (
            ("backbone.video_dit", video),
            ("action_model", self.action_model),
            ("planner_cross_attn", self.planner_cross_attn),
        ):
            if module is None:
                continue
            keys = [k for k in state if k.startswith(prefix + ".")]
            module.load_state_dict(
                {k[len(prefix) + 1 :]: state.pop(k) for k in keys}, strict=True, assign=True
            )
        if state:
            raise ValueError(f"Unconsumed EMA tensors: {list(state)[:5]}")
        self.attend = HWM0LayerAttention(cfg.world.attn_method)
        self.to(dtype).to(device).eval()

    @torch.inference_mode()
    def predict(self, examples, seed=None):
        """Predict actions. The legacy seed argument is accepted for warmup callers and ignored."""
        device = next(self.parameters()).device
        dtype = torch.bfloat16
        rows = [{**self.defaults, **ex} for ex in examples]
        composites = [compose_mosaic(ex["image"]) for ex in rows]
        frames = [[rgb] for rgb, _ in composites]
        mosaics = [video for _, video in composites]
        context, mask, subtask_condition, texts = encode_condition(
            self.backbone.text_encoder,
            self.text,
            rows,
            frames,
            device,
            self.planner,
            self.planner_cross_attn,
        )
        first = self.backbone.vae.encode(torch.from_numpy(np.stack(mosaics)).to(device, dtype), device)
        history = encode_history(
            self.backbone.vae,
            [{**ex, "image": frame} for ex, frame in zip(rows, frames, strict=True)],
            self.memory_config,
            current_images_to_pil,
            device,
            dtype,
        )
        state = np.stack([r["state"] for r in rows])
        state = self.normalizer.normalize(state, np.ones_like(state, bool))
        if self.joint_normalizer is not None:
            joints = np.stack([r["joint_state"] for r in rows])
            state = np.concatenate((state, self.joint_normalizer.normalize(joints)), axis=-1)
        state = torch.from_numpy(state).to(device, dtype)
        actions = sample_actions(
            first,
            context.to(dtype),
            mask,
            subtask_condition,
            history,
            state,
            vnet=self.backbone.video_dit,
            anet=self.action_model,
            attend=self.attend,
            num_inference_steps=self.num_inference_steps,
            video_schedule=self.video_schedule,
            action_schedule=self.action_schedule,
        )
        eef = actions[..., :20]
        physical = self.normalizer.denormalize(eef, np.ones_like(eef, bool))
        if self.joint_normalizer is not None:
            physical = np.concatenate((physical, self.joint_normalizer.denormalize(actions[..., 20:])), axis=-1)
        if not np.isfinite(physical).all():
            raise ValueError("Nonfinite action target")
        return texts, physical
