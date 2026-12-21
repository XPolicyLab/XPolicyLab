# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, 1.0 (the "License");
"""Shared video and action backbone for WAX."""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn

from wax.observation.mosaic import compose_video
from wax.model.framework.base_framework import baseframework
from wax.model.framework.share_tools import merge_framework_config
from wax.model.modules.mot_model.mot import (
    MoT,
    MoTBranchBinding,
    compile_attention_mask,
)
from wax.model.modules.mot_model.sampling_noise import sample_noise
from wax.model.modules.scheduler.wan_scheduler import WanContinuousFlowMatchScheduler
from wax.model.modules.world_model.WanMoT import load_wan22_components
from logging import getLogger

logger = getLogger(__name__)


# ---------------------------------------------------------------------------
def _to_numpy(value) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


# ---------------------------------------------------------------------------
# Default config
# ---------------------------------------------------------------------------


@dataclass
class WAXBaseDefaultConfig:
    """Default WAXBase framework config."""

    name: str = "WAX"
    variant: str = "base"
    encoder_type: str = "vae"
    training_mode: str = "video_action"

    # === World Model backbone (Wan2.2-TI2V-5B) ===
    world_model: dict = field(
        default_factory=lambda: {
            "type": "wan22",
            "pretrained_path": None,
            "diffusers_pretrained_path": None,
            "vae_pretrained_path": None,
            "trainable": True,
            "force_eval_when_frozen": True,
            "load_text_encoder": False,
            "skip_dit_load_from_pretrain": False,
            "model_id": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            "vae_dim": 160,
            "vae_name": "diffusers_wan_vae",
            "text_encoder_name": "transformers_umt5",
            "expected": {"num_heads": 24, "head_dim": 128, "num_layers": 30},
            # WanVideoDiT kwargs
            "patch_size": [1, 2, 2],
            "in_dim": 48,
            "hidden_dim": 3072,
            "ffn_dim": 14336,
            "freq_dim": 256,
            "text_dim": 4096,
            "out_dim": 48,
            "num_heads": 24,
            "attn_head_dim": 128,
            "num_layers": 30,
            "eps": 1.0e-06,
            "video_attention_mask_mode": "first_frame_causal",
        }
    )

    codec: dict = field(
        default_factory=lambda: {
            "checkpoint_path": None,
            "config_path": None,
        }
    )

    # === Action expert ===
    action_model: dict = field(
        default_factory=lambda: {
            "hidden_size": 1024,
            "ffn_size": 4096,
            "trainable": True,
            "init_payload": None,
            "require_init_payload": False,
        }
    )

    text: dict = field(
        default_factory=lambda: {
            "tokenizer_max_len": 128,
            "prompt_template": "{lang}",
        }
    )

    # === MoT coupling ===
    mot: dict = field(
        default_factory=lambda: {
            "gradient_checkpointing": False,
            "interaction": {
                "preset": "wax_base_v1",
            },
        }
    )

    # === Schedulers ===
    scheduler: dict = field(
        default_factory=lambda: {
            "video_train_shift": 5.0,
            "video_infer_shift": 5.0,
            "video_num_train_timesteps": 1000,
            "video_num_inference_steps": 20,
            "action_train_shift": 5.0,
            "action_infer_shift": 5.0,
            "action_num_train_timesteps": 1000,
            "action_num_inference_steps": 20,
        }
    )

    noise_sample: dict = field(
        default_factory=lambda: {
            "space": "default",
            "strategy": "asynchronous",
            "reliability": {"human_datasets": ["egosuite_alpha"], "alpha_d": 0.2},
        }
    )

    loss: dict = field(default_factory=lambda: {"video_weight": 1.0, "action_weight": 1.0})

    profiling: dict = field(default_factory=lambda: {"timing_enabled": False})

    proprio: dict = field(default_factory=lambda: {"enabled": False, "input_dim": None})

    action: dict = field(
        default_factory=lambda: {"dim": 7, "horizon": 32, "encoding": None}
    )

    video: dict = field(
        default_factory=lambda: {
            "num_frames": 9,
            "stride": 4,
            "history_delta_indices": [],
            "camera_layout": "horizontal",
            "vis_every": 0,
            "vis_num_inference_steps": None,
            "vis_seed": 42,
        }
    )


class WAXBaseFramework(baseframework):
    """WAX with proprioceptive state visible only to the action expert."""

    default_config_class = WAXBaseDefaultConfig
    world_model_type = "wan22"
    state_as_action_token = False

    def __init__(self, config: Optional[dict] = None, **kwargs) -> None:
        super().__init__()
        self.config = merge_framework_config(self.default_config_class, config)
        fw = self.config.framework

        self.variant = str(fw.variant)
        self.training_mode = str(fw.get("training_mode", "video_action"))
        if self.training_mode not in ("video_action", "video_only"):
            raise ValueError(
                "framework.training_mode must be 'video_action' or 'video_only', " f"got {self.training_mode!r}"
            )
        if str(fw.world_model.type) != self.world_model_type:
            raise ValueError(f"world_model.type must be {self.world_model_type!r}, got {fw.world_model.type!r}")
        self.encoder_type = str(fw.get("encoder_type", "vae")).lower()
        if self.encoder_type != "vae":
            raise ValueError("WAX requires the Wan VAE.")
        # --- resolve interaction policy --------------------------------
        self.mot_rules = self._interaction_rules(fw.mot.get("interaction"))
        if not self._uses_base_inference():
            logger.info("WAX Joint: condition cache is forbidden at runtime.")

        # --- build backbone + action expert ----------------------------
        wm = fw.world_model
        parameter_dtype = str(wm.get("parameter_dtype", "float32"))
        if parameter_dtype not in {"float32", "bfloat16"}:
            raise ValueError("world_model.parameter_dtype must be float32 or bfloat16")
        parameter_dtype = getattr(torch, parameter_dtype)
        codec = None
        video_dit_config = {
            "hidden_dim": int(wm.hidden_dim),
            "in_dim": int(wm.in_dim),
            "ffn_dim": int(wm.ffn_dim),
            "out_dim": int(wm.out_dim),
            "text_dim": int(wm.text_dim),
            "freq_dim": int(wm.freq_dim),
            "eps": float(wm.eps),
            "patch_size": tuple(int(x) for x in wm.patch_size),
            "num_heads": int(wm.num_heads),
            "attn_head_dim": int(wm.attn_head_dim),
            "num_layers": int(wm.num_layers),
            "video_attention_mask_mode": str(wm.get("video_attention_mask_mode", "first_frame_causal")),
            "use_gradient_checkpointing": bool(wm.get("use_gradient_checkpointing", False)),
        }
        self.backbone = self._load_wan_components(
            video_dit_config=video_dit_config,
            pretrained_path=wm.get("pretrained_path"),
            diffusers_pretrained_path=wm.get("diffusers_pretrained_path"),
            vae_pretrained_path=wm.get("vae_pretrained_path"),
            model_id=wm.get("model_id", "Wan-AI/Wan2.2-TI2V-5B-Diffusers"),
            device="cpu",
            torch_dtype=parameter_dtype,
            skip_dit_load_from_pretrain=bool(wm.get("skip_dit_load_from_pretrain", False)),
            load_text_encoder=bool(wm.get("load_text_encoder", False)),
            tokenizer_max_len=int(fw.text.get("tokenizer_max_len", 128)),
            vae_dim=int(wm.get("vae_dim", 160)),
            vae_name=str(wm.get("vae_name", "diffusers_wan_vae")),
            text_encoder_name=str(wm.get("text_encoder_name", "transformers_umt5")),
            init_from_config_only=bool(wm.get("init_from_config_only", False)),
            vae_override=codec,
            reinitialize_dit_io=self.encoder_type == "codec",
        )
        video_dit = self.backbone.video_dit

        # derive + validate action expert structural params from the video expert
        action_cfg = dict(fw.action_model)
        action_dit_config = {
            "hidden_dim": int(action_cfg["hidden_size"]),
            "action_dim": int(fw.action.dim),
            "ffn_dim": int(action_cfg["ffn_size"]),
            "text_dim": int(video_dit.text_dim),
            "freq_dim": int(video_dit.freq_dim),
            "eps": float(video_dit.eps),
            "num_heads": int(video_dit.num_heads),
            "attn_head_dim": int(video_dit.attn_head_dim),
            "num_layers": int(video_dit.num_layers),
        }
        # expected-vs-checkpoint structural check
        expected = wm.get("expected", {}) or {}
        for key, exp in expected.items():
            attr = {"num_heads": "num_heads", "head_dim": "attn_head_dim", "num_layers": "num_layers"}[key]
            got = int(getattr(video_dit, attr))
            if got != int(exp):
                raise ValueError(f"world_model.expected.{key}={exp} != checkpoint {got}")

        init_payload = action_cfg.get("init_payload")
        init_from_config_only = bool(wm.get("init_from_config_only", False))
        if bool(action_cfg.get("require_init_payload", False)) and not init_payload:
            raise ValueError("Set framework.action_model.init_payload when require_init_payload is enabled.")
        self.action_model = self._build_action_expert(
            action_dit_config=action_dit_config,
            init_payload_path=init_payload,
            device="cpu",
            torch_dtype=parameter_dtype,
            init_from_config_only=init_from_config_only,
        )
        # MoT capability validation at construction.
        self.mot = MoT(
            gradient_checkpoint=bool(fw.mot.gradient_checkpointing),
            cross_rotary_pair=self._cross_rotary_pair(),
            bidirectional_cross_rotary=self._bidirectional_cross_rotary(),
        )
        problems = self.mot.validate_expert(video_dit) + self.mot.validate_expert(self.action_model)
        if problems:
            raise ValueError(f"MoT expert validation failed: {problems}")

        # --- schedulers -------------------------------------------------
        s = fw.scheduler
        self.video_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=int(s.video_num_train_timesteps), shift=float(s.video_train_shift)
        )
        self.action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=int(s.action_num_train_timesteps), shift=float(s.action_train_shift)
        )
        self.video_num_infer_steps = int(s.get("video_num_inference_steps", 20))
        self.action_num_infer_steps = int(s.get("action_num_inference_steps", 20))
        # Joint requires equal video/action inference step counts.
        if not self._uses_base_inference() and self.video_num_infer_steps != self.action_num_infer_steps:
            raise ValueError(
                "Joint variant requires video/action num_inference_steps to match; "
                f"got {self.video_num_infer_steps} vs {self.action_num_infer_steps}."
            )

        # --- loss weights + freeze -------------------------------------
        self.loss_video_weight = float(fw.loss.video_weight)
        self.loss_action_weight = float(fw.loss.action_weight)
        self.profile_timing = bool(fw.profiling.get("timing_enabled", False))
        video_trainable = bool(wm.trainable)
        if not video_trainable and self.loss_video_weight > 0:
            raise ValueError(
                "world_model.trainable=False but loss.video_weight>0; refusing to emit "
                "video loss for a frozen expert."
            )
        self.video_trainable = video_trainable
        self.force_eval_when_frozen = bool(wm.force_eval_when_frozen)

        # --- proprio encoder -------------------------------------------
        proprio = fw.proprio
        self.proprio_enabled = bool(proprio.enabled) and not self.state_as_action_token
        self.proprio_dim = int(proprio.input_dim) if self.proprio_enabled or self.state_as_action_token else None
        if self.proprio_enabled:
            if init_from_config_only:
                with torch.device("meta"):
                    self.proprio_encoder = nn.Linear(
                        self.proprio_dim,
                        int(video_dit.text_dim),
                    )
            else:
                self.proprio_encoder = nn.Linear(
                    self.proprio_dim,
                    int(video_dit.text_dim),
                )
        else:
            self.proprio_encoder = None
        if self.proprio_encoder is not None:
            self.proprio_encoder.to(dtype=parameter_dtype)

        # --- video / action dimensions ----------------------------------
        self.num_video_frames = int(fw.video.num_frames)
        self.video_stride = int(fw.video.stride)
        dataset_cfg = getattr(getattr(config, "datasets", None), "vla_data", None)
        configured_history = (
            dataset_cfg.get("history_delta_indices", [])
            if dataset_cfg is not None
            else fw.video.get("history_delta_indices", [])
        )
        self.history_delta_indices = tuple(int(delta) for delta in configured_history or [])
        if any(delta >= 0 for delta in self.history_delta_indices):
            raise ValueError("history_delta_indices must contain only strictly negative offsets")
        self.num_history_frames = len(self.history_delta_indices)
        self.temporal_downsample_factor = int(self.backbone.vae_scale_factor_temporal)
        self.camera_layout = str(fw.video.get("camera_layout", "horizontal"))
        if self.camera_layout not in (
            "horizontal",
            "vertical",
            "robotwin_mosaic",
            "piper_mosaic",
        ):
            raise ValueError(
                "framework.video.camera_layout must be horizontal, vertical, "
                "robotwin_mosaic, or piper_mosaic, "
                f"got {self.camera_layout!r}"
            )
        self.prompt_template = str(fw.text.get("prompt_template", "{lang}"))
        if "{lang}" not in self.prompt_template:
            raise ValueError("framework.text.prompt_template must contain the `{lang}` placeholder")
        self.action_horizon = int(fw.action.horizon)
        self.action_dim = int(fw.action.dim)
        configured_action_encoding = fw.action.get("encoding")
        if configured_action_encoding is None and dataset_cfg is not None:
            configured_action_encoding = dataset_cfg.get("wax_joint_action_encoding")
        self.action_encoding = None if configured_action_encoding is None else str(configured_action_encoding)
        if self.action_encoding == "eef_18" and (
            self.action_dim != 18 or (self.proprio_enabled and self.proprio_dim != 18)
        ):
            raise ValueError("eef_18 requires action.dim=18 and proprio.input_dim=18")
        if self.action_encoding == "joints_eef_32_abs" and self.action_dim != 32:
            raise ValueError("joints_eef_32_abs requires framework.action.dim=32, " f"got {self.action_dim}.")
        if self.action_encoding == "unified_80_abs" and (self.action_dim != 80 or self.proprio_dim != 80):
            raise ValueError("unified_80_abs requires action.dim=80 and proprio.input_dim=80")
        if self.action_encoding == "unified_84_abs" and (self.action_dim != 84 or self.proprio_dim != 84):
            raise ValueError("unified_84_abs requires action.dim=84 and proprio.input_dim=84")
        self.vis_every = int(fw.video.get("vis_every", 0))
        vis_steps_cfg = fw.video.get("vis_num_inference_steps")
        self.vis_num_inference_steps = int(vis_steps_cfg) if vis_steps_cfg else self.video_num_infer_steps
        vis_seed_cfg = fw.video.get("vis_seed", 42)
        self.vis_seed = None if vis_seed_cfg is None else int(vis_seed_cfg)
        self._step_count = 0
        self._inference_context_cache = None
        self._validate_horizon()

        # --- freeze states ---------------------------------------------
        self._apply_freeze()

    # ------------------------------------------------------------------
    # freeze / train mode
    # ------------------------------------------------------------------
    def _apply_freeze(self) -> None:
        # VAE + text encoder: frozen + eval.
        for p in self.backbone.vae.parameters():
            p.requires_grad_(False)
        self.backbone.vae.eval()
        if self.backbone.text_encoder is not None:
            for p in self.backbone.text_encoder.parameters():
                p.requires_grad_(False)
            self.backbone.text_encoder.eval()
        # video expert
        if not self.video_trainable:
            for p in self.backbone.video_dit.parameters():
                p.requires_grad_(False)
        # action expert + proprio
        action_trainable = bool(self.config.framework.action_model.trainable)
        for p in self.action_model.parameters():
            p.requires_grad_(action_trainable)
        if self.proprio_encoder is not None:
            for p in self.proprio_encoder.parameters():
                p.requires_grad_(True)

    def _validate_horizon(self) -> None:
        if self.action_horizon % self.video_stride != 0:
            raise ValueError(
                f"action_horizon ({self.action_horizon}) must be divisible by video_stride ({self.video_stride})."
            )
        expected_frames = self.num_history_frames + self.action_horizon // self.video_stride + 1
        if self.num_video_frames != expected_frames:
            raise ValueError(
                f"num_video_frames ({self.num_video_frames}) must equal "
                f"history_frames + action_horizon/video_stride + 1 ({expected_frames}); "
                f"history_delta_indices={list(self.history_delta_indices)}."
            )
        if self.encoder_type == "vae":
            if self.num_history_frames:
                raise ValueError("WAX uses a separate visual context input. Set history_delta_indices=[].")
            if self.num_video_frames % 4 != 1:
                raise ValueError(
                    f"num_video_frames ({self.num_video_frames}) must satisfy "
                    f"T % 4 == 1 (Wan VAE temporal)."
                )
        else:
            remainder = self.num_video_frames % self.temporal_downsample_factor
            if remainder not in (0, 1):
                raise ValueError(
                    f"Codec WAX requires num_video_frames ({self.num_video_frames}) "
                    f"to satisfy T % {self.temporal_downsample_factor} in {{0, 1}}, "
                    f"got remainder {remainder}."
                )
            if remainder == 1 and self.num_history_frames != 0:
                raise ValueError(
                    "Codec WAX supports T=4i+1 only when num_history_frames == 0; "
                    f"got num_video_frames={self.num_video_frames}, "
                    f"num_history_frames={self.num_history_frames}, and "
                    f"history_delta_indices={list(self.history_delta_indices)}. "
                    "Use a 4i frame layout when historical frames are enabled."
                )


    def _latent_time_from_video_frames(self) -> int:
        if self.encoder_type == "codec":
            return (
                self.num_video_frames + self.temporal_downsample_factor - 1
            ) // self.temporal_downsample_factor
        return (self.num_video_frames - 1) // self.temporal_downsample_factor + 1

    def _build_video_token_layout(
        self,
        latents: torch.Tensor,
        latent_frame_pad: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build token validity and frame IDs for ``[B,C,T,H,W]`` latents."""
        if latents.ndim != 5:
            raise ValueError(f"Video latents must be [B,C,T,H,W], got {tuple(latents.shape)}.")
        batch_size, _channels, latent_frames, latent_height, latent_width = latents.shape
        patch_t, patch_h, patch_w = (int(value) for value in self.backbone.video_dit.patch_size)
        if patch_t != 1:
            raise ValueError(f"WAX token layout requires temporal patch size 1, got {patch_t}.")
        if latent_height % patch_h != 0 or latent_width % patch_w != 0:
            raise ValueError(
                "Latent spatial dimensions must be divisible by the video patch size, "
                f"got {(latent_height, latent_width)} and {(patch_h, patch_w)}."
            )

        tokens_per_frame = (latent_height // patch_h) * (latent_width // patch_w)
        if latent_frame_pad is None:
            frame_valid = torch.ones(
                batch_size,
                latent_frames,
                dtype=torch.bool,
                device=latents.device,
            )
        else:
            expected_shape = (batch_size, latent_frames)
            if tuple(latent_frame_pad.shape) != expected_shape:
                raise ValueError(
                    f"Latent frame pad mask must have shape {expected_shape}, got {tuple(latent_frame_pad.shape)}."
                )
            frame_valid = ~latent_frame_pad.to(device=latents.device, dtype=torch.bool)

        valid_mask = frame_valid.unsqueeze(-1).expand(-1, -1, tokens_per_frame).reshape(batch_size, -1)
        frame_ids = (
            torch.arange(latent_frames, device=latents.device)
            .view(1, latent_frames, 1)
            .expand(batch_size, -1, tokens_per_frame)
            .reshape(batch_size, -1)
        )
        return valid_mask, frame_ids

    # ------------------------------------------------------------------
    # inference
    # ------------------------------------------------------------------
    def _resolve_inactive_action_mask(
        self,
        examples: List[dict],
        *,
        device: torch.device,
    ) -> torch.Tensor | None:
        """Use the action mask to identify inactive dimensions during denoising."""

        if self.action_encoding not in {"joints_eef_32_abs", "unified_80_abs", "unified_84_abs", "eef_18"}:
            return None

        active_masks = []
        expected_shape = (self.action_horizon, self.action_dim)
        for example in examples:
            value = example.get("action_dim_mask")
            if value is None:
                if self.action_encoding in {"unified_80_abs", "unified_84_abs", "eef_18"}:
                    raise ValueError(f"{self.action_encoding} inference requires an explicit action_dim_mask")
                active = np.ones(expected_shape, dtype=bool)
            else:
                active = np.asarray(_to_numpy(value), dtype=bool)
                if active.shape != expected_shape:
                    raise ValueError(
                        "action_dim_mask must have shape "
                        f"{expected_shape}, got {active.shape}."
                    )
            active_masks.append(active)

        inactive = ~torch.as_tensor(
            np.stack(active_masks), dtype=torch.bool, device=device
        )
        return inactive if bool(inactive.any()) else None

    def _pin_inactive_action_latents(
        self,
        action_latents: torch.Tensor,
        initial_action_noise: torch.Tensor,
        inactive_action_mask: torch.Tensor | None,
        timestep: torch.Tensor,
        delta: torch.Tensor,
    ) -> torch.Tensor:
        """Keep inactive dimensions on ``epsilon * sigma_next`` exactly."""

        if inactive_action_mask is None:
            return action_latents
        sigma_next = timestep.to(device=action_latents.device, dtype=action_latents.dtype) / float(
            self.action_scheduler.num_train_timesteps
        )
        sigma_next = sigma_next + delta.to(device=action_latents.device, dtype=action_latents.dtype)
        if sigma_next.ndim != 0:
            sigma_next = sigma_next.view(
                -1, *([1] * (action_latents.ndim - 1))
            )
        analytic_latents = initial_action_noise * sigma_next
        return torch.where(
            inactive_action_mask.to(device=action_latents.device),
            analytic_latents,
            action_latents,
        )


    def _predict_action_joint(
        self,
        first_frame_latents: torch.Tensor,
        video_context: torch.Tensor,
        video_context_mask: torch.Tensor,
        action_context: torch.Tensor,
        action_context_mask: torch.Tensor,
        inactive_action_mask: torch.Tensor | None = None,
        num_inference_steps: Optional[int] = None,
        generator: torch.Generator | None = None,
        history_context=None,
        action_conditioning=None,
    ) -> torch.Tensor:
        device = first_frame_latents.device
        dtype = first_frame_latents.dtype
        B = first_frame_latents.shape[0]

        latent_t = self._latent_time_from_video_frames()
        z_dim = self.backbone.vae_z_dim
        latent_h = first_frame_latents.shape[3]
        latent_w = first_frame_latents.shape[4]
        latents_video = sample_noise(
            B,
            z_dim,
            latent_t,
            latent_h,
            latent_w,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        latents_video[:, :, 0:1] = first_frame_latents
        latents_action = sample_noise(
            B,
            self.action_horizon,
            self.action_model.action_dim,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        initial_action_noise = latents_action.detach().clone()

        steps = num_inference_steps or self.video_num_infer_steps
        v_ts, v_ds = self.video_scheduler.build_inference_schedule(steps, device, dtype)
        a_ts, a_ds = self.action_scheduler.build_inference_schedule(steps, device, dtype)
        if len(v_ts) != len(a_ts):
            raise ValueError("Joint inference requires equal video/action step counts (enforced at build).")

        # Pre-compute attention mask and video token layout (invariant across steps).
        valid, frame_ids = self._build_video_token_layout(latents_video)
        t_v = v_ts[0].reshape(1).to(device=device, dtype=dtype).expand(B)
        t_a = a_ts[0].reshape(1).to(device=device, dtype=dtype).expand(B)
        v_state = self._prepare_video_state(
            latents_video,
            t_v,
            video_context,
            video_context_mask,
            valid,
            frame_ids,
            history_context=history_context,
        )
        a_state = self._prepare_action_state(
            latents_action,
            t_a,
            action_context,
            action_context_mask,
            action_conditioning=action_conditioning,
        )
        vb = MoTBranchBinding("video", self.backbone.video_dit, v_state)
        ab = MoTBranchBinding("action", self.action_model, a_state)
        mask = compile_attention_mask(query_bindings=[vb, ab], key_bindings=[vb, ab], rules=self.mot_rules)

        for vt, vd, at, ad in zip(v_ts, v_ds, a_ts, a_ds, strict=True):
            t_v = vt.reshape(1).to(device=device, dtype=dtype).expand(B)
            t_a = at.reshape(1).to(device=device, dtype=dtype).expand(B)
            v_state = self._prepare_video_state(
                latents_video,
                t_v,
                video_context,
                video_context_mask,
                valid,
                frame_ids,
                history_context=history_context,
            )
            a_state = self._prepare_action_state(
                latents_action,
                t_a,
                action_context,
                action_context_mask,
                action_conditioning=action_conditioning,
            )
            vb = MoTBranchBinding("video", self.backbone.video_dit, v_state)
            ab = MoTBranchBinding("action", self.action_model, a_state)
            out = self.mot.forward([vb, ab], mask)
            pred_v = self.backbone.video_dit.mot_finalize(out["video"])
            pred_a = self.action_model.mot_finalize(out["action"])
            latents_video = self.video_scheduler.step(pred_v, vd, latents_video)
            latents_action = self.action_scheduler.step(pred_a, ad, latents_action)
            latents_action = self._pin_inactive_action_latents(
                latents_action,
                initial_action_noise,
                inactive_action_mask,
                at,
                ad,
            )
            latents_video[:, :, 0:1] = first_frame_latents
        return latents_action


    # ------------------------------------------------------------------
    # WAX public interface
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def predict_action(self, examples: List[dict], **kwargs) -> dict:
        use_ddim = kwargs.pop("use_ddim", None)
        if use_ddim is not None:
            logger.info("WAX uses flow matching and ignores use_ddim=%s.", use_ddim)
        num_inference_steps = kwargs.pop("num_inference_steps", None)
        legacy_num_ddim_steps = kwargs.pop("num_ddim_steps", None)
        if num_inference_steps is not None and legacy_num_ddim_steps is not None:
            raise ValueError("Specify only one of num_inference_steps and num_ddim_steps.")
        if num_inference_steps is None:
            num_inference_steps = legacy_num_ddim_steps
        if num_inference_steps is not None and (
            isinstance(num_inference_steps, bool)
            or not isinstance(num_inference_steps, Integral)
            or num_inference_steps <= 0
        ):
            raise ValueError("num_inference_steps must be a positive integer or None")
        sampler_seed = kwargs.pop("sampler_seed", None)
        sampler_seeds = kwargs.pop("sampler_seeds", None)
        if sampler_seed is not None and sampler_seeds is not None:
            raise ValueError("Use sampler_seed or per-example sampler_seeds, not both")
        if sampler_seeds is not None and (
            not isinstance(sampler_seeds, (list, tuple))
            or any(isinstance(seed, bool) or not isinstance(seed, Integral) for seed in sampler_seeds)
        ):
            raise ValueError("sampler_seeds must contain integer seeds")
        if sampler_seed is not None and (isinstance(sampler_seed, bool) or not isinstance(sampler_seed, Integral)):
            raise ValueError("sampler_seed must be an integer or None")
        do_sample = kwargs.pop("do_sample", None)
        if do_sample is not None:
            logger.info("WAX ignores do_sample=%s (flow-matching, not auto-regressive).", do_sample)
        if kwargs:
            raise ValueError(f"Unknown predict_action kwargs: {sorted(kwargs.keys())}")

        if not isinstance(examples, list):
            examples = [examples]
        if len(examples) == 0:
            raise ValueError("predict_action(examples) expects a non-empty List[dict].")
        if sampler_seeds is not None and len(sampler_seeds) != len(examples):
            raise ValueError("sampler_seeds must match the number of examples")
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        history_context = self._encode_history_context(examples, device, dtype)
        generator = None
        if sampler_seed is not None:
            generator = torch.Generator(device=device)
            generator.manual_seed(int(sampler_seed))
        elif sampler_seeds is not None:
            generator = [torch.Generator(device=device).manual_seed(int(seed)) for seed in sampler_seeds]

        video_context, video_context_mask = self._encode_context(
            [ex["lang"] for ex in examples],
            device,
            dtype,
        )

        video_list = []
        for ex in examples:
            video = self._prepare_current_video(ex, device=device, dtype=dtype)
            video_list.append(video)

        condition_frames = 1 if self.encoder_type == "vae" else self.temporal_downsample_factor
        current_video = torch.cat(video_list, dim=0)
        first_frames = current_video[:, :, :condition_frames]
        if first_frames.shape[2] != condition_frames:
            raise ValueError(
                f"WAX {self.encoder_type} conditioning requires {condition_frames} "
                f"frame(s), got {first_frames.shape[2]}"
            )
        if self.encoder_type == "codec":
            first_frames = ((first_frames.float() + 1.0) / 2.0).clamp(0.0, 1.0)
        first_frame_latents = self.backbone.encode_video_latents(first_frames, device=device)
        action_context, action_context_mask = self._merge_proprio(
            examples,
            video_context,
            video_context_mask,
            device,
            dtype,
        )
        inactive_action_mask = self._resolve_inactive_action_mask(
            examples,
            device=device,
        )

        action_conditioning = self._action_conditioning(examples, device, dtype)
        actions = self._predict_action_joint(
            first_frame_latents,
            video_context,
            video_context_mask,
            action_context,
            action_context_mask,
            inactive_action_mask,
            num_inference_steps,
            generator=generator,
            history_context=history_context,
            action_conditioning=action_conditioning,
        )
        resolved_steps = num_inference_steps or self.video_num_infer_steps
        return {
            "normalized_actions": actions.detach().cpu().float().numpy(),
            "sampler": {
                "algorithm": "euler_flow_matching",
                "version": "wax_euler_v1",
                "seed": None if sampler_seed is None else int(sampler_seed),
                "num_inference_timesteps": int(resolved_steps),
            },
        }

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _uses_base_inference(self):
        return self.variant == "base"

    def _load_wan_components(self, **kwargs):
        return load_wan22_components(**kwargs)

    def _cross_rotary_pair(self):
        return None

    def _bidirectional_cross_rotary(self):
        return False


    def _encode_history_context(self, examples, device, dtype):
        return None

    def _prepare_video_state(self, *args, history_context=None, **kwargs):
        if history_context is not None:
            raise ValueError("Video history requires WAXMemory")
        return self.backbone.video_dit.prepare(*args, **kwargs)


    def _action_conditioning(self, examples, device, dtype):
        return None

    def _prepare_action_state(self, *args, action_conditioning=None, **kwargs):
        return self.action_model.prepare(*args, **kwargs)

    def _encode_context(self, prompts: List[str], device, dtype):
        if self.backbone.text_encoder is None and getattr(self.backbone, "prompt_cache", None) is None:
            raise ValueError(
                "WAX forward/predict_action needs a text encoder. "
                "Set world_model.load_text_encoder=True or supply precomputed context/context_mask."
            )
        formatted_prompts = [self.prompt_template.format(lang=prompt) for prompt in prompts]
        cache_key = (tuple(formatted_prompts), torch.device(device), dtype)
        if not self.training and self._inference_context_cache is not None:
            cached_key, cached_context, cached_mask = self._inference_context_cache
            if cached_key == cache_key:
                return cached_context, cached_mask

        context, context_mask = self.backbone.encode_prompt(
            formatted_prompts,
            device=device,
            dtype=dtype,
        )
        if not self.training:
            self._inference_context_cache = (cache_key, context, context_mask)
        return context, context_mask


    def _prepare_current_video(self, example: dict, device, dtype) -> torch.Tensor:
        """Prepare only the standard current observation for action inference."""

        if "video_tensor" in example:
            video = torch.from_numpy(np.asarray(example["video_tensor"], dtype=np.float32))
            return video.to(device=device, dtype=dtype).unsqueeze(0)

        video, _ = compose_video(example["image"], self.camera_layout)
        return torch.from_numpy(video).to(device=device, dtype=dtype).unsqueeze(0)

    def _merge_proprio(self, examples, context, context_mask, device, dtype):
        if not self.proprio_enabled:
            return context, context_mask
        B = context.shape[0]
        proprio_list = []
        for ex in examples:
            p = self._prepare_proprio(ex.get("state"), device, dtype)
            if p is None:
                # Pad with zeros so the batch dimension stays B.
                p = torch.zeros(1, self.proprio_dim, device=device, dtype=dtype)
            proprio_list.append(p)
        if not proprio_list:
            return context, context_mask
        proprio = torch.cat(proprio_list, dim=0)
        if proprio.shape[0] != B:
            raise RuntimeError(
                f"proprio batch size mismatch: expected {B}, got {proprio.shape[0]}"
            )
        proprio_token = self.proprio_encoder(proprio.unsqueeze(1)).to(dtype)
        proprio_mask = torch.ones((B, 1), dtype=torch.bool, device=device)
        context = torch.cat([context, proprio_token], dim=1)
        context_mask = torch.cat([context_mask, proprio_mask], dim=1)
        return context, context_mask

    def _prepare_proprio(self, state: Optional[np.ndarray], device, dtype) -> Optional[torch.Tensor]:
        if self.proprio_encoder is None or state is None:
            return None
        state = np.asarray(state)
        if state.ndim == 2:
            state = state[-1:]  # take current state (last entry of hist_state)
        elif state.ndim == 1:
            state = state[None, :]
        else:
            raise ValueError(
                f"proprio state must be 1D or 2D, got ndim={state.ndim} shape={state.shape}"
            )
        if state.shape[1] != self.proprio_dim:
            raise ValueError(f"proprio last dim {state.shape[1]} != proprio_dim {self.proprio_dim}")
        return torch.from_numpy(state).float().to(device=device, dtype=dtype)
