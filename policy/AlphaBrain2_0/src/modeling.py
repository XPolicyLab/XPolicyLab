"""Unified slow-fast Vision-Language-Action model for AlphaBrain2_0 (shared by training and inference)."""
from __future__ import annotations

import copy
import os
from pathlib import Path
import shutil
from typing import Any

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch
from torch import nn

from .config import DEFAULT_CONFIG
from .geometry import active_action_dim_mask
from .modules.action_head import FastTokens, LayerwiseFlowMatchingHead, TaskContext
from .modules.projector import DEFAULT_FRAME_FLAG, FrameFlagEmbedding, LayerwiseProjector, StateEncoder, build_layer_map
from .modules.vlm import QwenVLInterface


class AlphaBrain2Model(nn.Module):
    """Unified slow-fast Vision-Language-Action model for AlphaBrain2_0."""

    def __init__(
        self,
        cfg: dict[str, Any],
        *,
        processor_dir: str | Path,
    ) -> None:
        super().__init__()
        self.cfg = copy.deepcopy(cfg)
        self.prompt_template = str(cfg.get("prompt_template", "{instruction}"))

        vlm_cfg = cfg["vlm"]
        ctx_cfg = cfg["context"]
        act_cfg = cfg["action_model"]
        state_cfg = cfg["state"]

        self.qwen_vl_interface = QwenVLInterface(vlm_cfg, processor_dir=processor_dir)
        dit_hidden_dim = int(ctx_cfg["dit_hidden_dim"])
        dit_cfg = act_cfg["diffusion_model_cfg"]
        layer_map = build_layer_map(
            num_vlm_layers=self.qwen_vl_interface.num_layers,
            num_dit_layers=int(dit_cfg["num_layers"]),
            interleave_self_attention=bool(dit_cfg["interleave_self_attention"]),
            layer_map=ctx_cfg.get("layer_map"),
        )
        self.mask_padding = bool(ctx_cfg.get("mask_padding", True))
        self.project_layers = LayerwiseProjector(layer_map, self.qwen_vl_interface.hidden_size, dit_hidden_dim)

        frame_flag_cfg = act_cfg.get("frame_flag") or {}
        self.frame_flag = FrameFlagEmbedding(dit_hidden_dim) if frame_flag_cfg.get("enabled", True) else None

        self.state_encoder = StateEncoder(
            state_dim=int(state_cfg["state_dim"]),
            dit_hidden_dim=dit_hidden_dim,
            token_type=0,
            hidden_dim=1024,
            state_dropout=float(state_cfg.get("state_dropout", 0.0)),
        )
        self.action_model = LayerwiseFlowMatchingHead(act_cfg, dit_hidden_dim, fast_token_types=("state",))
        self.repeated_diffusion_steps = int(act_cfg.get("repeated_diffusion_steps", 4))
        self.action_horizon = int(act_cfg["action_horizon"])
        self.execution_horizon = int(act_cfg.get("execution_horizon", 16))

    @property
    def device(self) -> torch.device:
        return next(self.action_model.parameters()).device

    @property
    def action_dtype(self) -> torch.dtype:
        return next(self.action_model.parameters()).dtype

    def freeze_vlm(self) -> None:
        self.qwen_vl_interface.eval()
        for param in self.qwen_vl_interface.parameters():
            param.requires_grad_(False)

    def _user_turns(self, images_list: list[list[Any]], instructions: list[str]) -> list[list[dict[str, Any]]]:
        turns = []
        for views, instruction in zip(images_list, instructions, strict=True):
            text = self.prompt_template.replace("{instruction}", instruction)
            turns.append([{"type": "image", "image": v} for v in views] + [{"type": "text", "text": text}])
        return turns

    def encode_context(
        self,
        images_list: list[list[Any]] | None = None,
        instructions: list[str] | None = None,
        *,
        vlm_inputs: dict[str, torch.Tensor] | None = None,
        frame_flags: list[int] | None = None,
        vlm_no_grad: bool = True,
    ) -> TaskContext:
        if vlm_inputs is not None:
            inputs = vlm_inputs
        else:
            assert images_list is not None and instructions is not None
            inputs = self.qwen_vl_interface.build_inputs(self._user_turns(images_list, instructions), to_device=True)
        if vlm_no_grad:
            with torch.no_grad():
                hidden_states = self.qwen_vl_interface(inputs)
            hidden_states = tuple(h.detach() for h in hidden_states)
        else:
            hidden_states = self.qwen_vl_interface(inputs)

        if self.device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                layer_features = self.project_layers(hidden_states)
        else:
            layer_features = self.project_layers(hidden_states)

        action_dtype = self.action_dtype
        layer_features = [None if f is None else f.to(dtype=action_dtype) for f in layer_features]

        attention_mask = inputs["attention_mask"].bool()
        if not self.mask_padding:
            attention_mask = torch.ones_like(attention_mask)

        batch_size = attention_mask.shape[0]
        time_condition = None
        if self.frame_flag is not None:
            flags = [DEFAULT_FRAME_FLAG] * batch_size if frame_flags is None else list(frame_flags)
            flag_tensor = torch.tensor(flags, dtype=torch.long, device=attention_mask.device)
            time_condition = self.frame_flag(flag_tensor).to(dtype=action_dtype)

        return TaskContext(
            layer_features=layer_features,
            attention_mask=attention_mask,
            time_condition=time_condition,
        )

    def encode_state(
        self,
        state: torch.Tensor,
        relative_time: torch.Tensor,
        valid: torch.Tensor,
    ) -> FastTokens:
        return self.state_encoder(state, relative_time, valid)

    def forward(
        self,
        *,
        images: list[list[Any]] | None = None,
        instructions: list[str] | None = None,
        vlm_inputs: dict[str, torch.Tensor] | None = None,
        state: torch.Tensor,
        state_relative_time: torch.Tensor,
        state_valid: torch.Tensor,
        actions: torch.Tensor,
        action_mask: torch.Tensor,
        frame_flags: list[int] | None = None,
        vlm_no_grad: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Compute repeated flow-matching training loss."""
        context = self.encode_context(
            images,
            instructions,
            vlm_inputs=vlm_inputs,
            frame_flags=frame_flags,
            vlm_no_grad=vlm_no_grad,
        )
        fast_tokens = self.encode_state(state, state_relative_time, state_valid)
        k = self.repeated_diffusion_steps
        if self.device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.float32):
                action_loss = self.action_model.loss(
                    context.repeat_batch(k),
                    actions[:, -self.action_horizon :].float().repeat(k, 1, 1),
                    fast_tokens.repeat_batch(k),
                    action_mask[:, -self.action_horizon :].bool().repeat(k, 1, 1),
                )
        else:
            action_loss = self.action_model.loss(
                context.repeat_batch(k),
                actions[:, -self.action_horizon :].float().repeat(k, 1, 1),
                fast_tokens.repeat_batch(k),
                action_mask[:, -self.action_horizon :].bool().repeat(k, 1, 1),
            )
        return {"total_loss": action_loss, "action_loss": action_loss}

    @torch.inference_mode()
    def predict_action(
        self,
        *,
        images: list[list[Any]],
        instructions: list[str],
        state: np.ndarray | torch.Tensor,
        state_relative_time: np.ndarray | torch.Tensor,
        state_valid: np.ndarray | torch.Tensor,
        action_dim_mask: np.ndarray | torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
        num_steps: int | None = None,
        frame_flags: list[int] | None = None,
    ) -> np.ndarray:
        """Predict [B, H, 80] normalized action chunks."""
        device = self.device
        action_dtype = self.action_dtype
        context = self.encode_context(images, instructions, frame_flags=frame_flags, vlm_no_grad=True)
        state_t = torch.as_tensor(state, dtype=action_dtype, device=device)
        rel_t = torch.as_tensor(state_relative_time, dtype=action_dtype, device=device)
        valid_t = torch.as_tensor(state_valid, dtype=torch.bool, device=device)
        fast_tokens = self.encode_state(state_t, rel_t, valid_t)

        if action_dim_mask is None:
            single = active_action_dim_mask()
            dim_mask_t = torch.as_tensor(np.broadcast_to(single, (len(images), 80)).copy(), dtype=torch.bool, device=device)
        else:
            dim_mask_t = torch.as_tensor(action_dim_mask, dtype=torch.bool, device=device)

        if device.type == "cuda":
            with torch.autocast("cuda", enabled=False):
                chunks = self.action_model.sample(
                    context,
                    fast_tokens,
                    action_dim_mask=dim_mask_t,
                    noise=noise,
                    num_steps=num_steps,
                )
        else:
            chunks = self.action_model.sample(
                context,
                fast_tokens,
                action_dim_mask=dim_mask_t,
                noise=noise,
                num_steps=num_steps,
            )
        return chunks.float().cpu().numpy()

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_dir: str | Path,
        *,
        device: str | torch.device = "cuda",
        attn_implementation: str | None = None,
        num_inference_timesteps: int | None = None,
        state_dropout: float | None = None,
        for_training: bool = False,
    ) -> "AlphaBrain2Model":
        ckpt = Path(checkpoint_dir)
        cfg = copy.deepcopy(DEFAULT_CONFIG)
        if attn_implementation is not None:
            cfg["vlm"]["attn_implementation"] = attn_implementation
        if num_inference_timesteps is not None:
            cfg["action_model"]["num_inference_timesteps"] = int(num_inference_timesteps)
        if state_dropout is not None:
            cfg["state"]["state_dropout"] = float(state_dropout)

        proc_dir = ckpt / "processor"
        if not proc_dir.is_dir():
            raise FileNotFoundError(f"Missing local processor directory: {proc_dir}")

        weights_path = ckpt / "model.safetensors"
        if not weights_path.is_file():
            raise FileNotFoundError(f"Missing safetensors weights: {weights_path}")

        target_device = torch.device(device)
        if target_device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("AlphaBrain2_0 CUDA execution requested, but CUDA is unavailable")
            with torch.cuda.device(target_device):
                if not torch.cuda.is_bf16_supported(including_emulation=False):
                    raise RuntimeError("AlphaBrain2_0 requires a GPU with native BF16 support")
            with torch.device(target_device):
                model = cls(cfg, processor_dir=proc_dir)
            if for_training:
                model.float()
            else:
                model.project_layers.to(dtype=torch.float32)
                model.state_encoder.to(dtype=torch.float32)
                model.action_model.to(dtype=torch.float32)
                if model.frame_flag is not None:
                    model.frame_flag.to(dtype=torch.float32)
        else:
            model = cls(cfg, processor_dir=proc_dir)
            model.float()

        target_state = model.state_dict(keep_vars=True)
        # Qwen shares the language output weight with the input embedding.
        head = target_state.pop("qwen_vl_interface.model.lm_head.weight")
        embedding = model.qwen_vl_interface.model.get_input_embeddings().weight
        if head is not embedding:
            raise ValueError("Expected tied Qwen input and output embeddings")

        with safe_open(str(weights_path), framework="pt", device="cpu") as weights, torch.no_grad():
            keys = set(weights.keys())
            missing = sorted(target_state.keys() - keys)
            unexpected = sorted(keys - target_state.keys())
            if missing or unexpected:
                raise ValueError(f"Checkpoint tensor mismatch: missing={missing}, unexpected={unexpected}")
            for name, dst in target_state.items():
                src = weights.get_tensor(name)
                if src.shape != dst.shape:
                    raise ValueError(f"Invalid shape for {name}: expected {dst.shape}, got {src.shape}")
                dst.copy_(src)

        return model if for_training else model.eval()

    def save_pretrained(
        self,
        output_dir: str | Path,
        *,
        state_dict: dict[str, torch.Tensor] | None = None,
        norm_stats_path: str | Path | None = None,
        source_processor_dir: str | Path | None = None,
        frozen_vlm_weights_path: str | Path | None = None,
    ) -> None:
        """Save an FP32 checkpoint (model.safetensors, normalization.json, processor/)."""
        dst = Path(output_dir)
        dst.mkdir(parents=True, exist_ok=True)
        if norm_stats_path is not None and Path(norm_stats_path).is_file():
            shutil.copyfile(norm_stats_path, dst / "normalization.json")
        vlm_dst = dst / "processor"
        if source_processor_dir is not None and Path(source_processor_dir).is_dir():
            if not vlm_dst.exists() or vlm_dst.resolve() != Path(source_processor_dir).resolve():
                shutil.copytree(source_processor_dir, vlm_dst, dirs_exist_ok=True)
        else:
            vlm_dst.mkdir(parents=True, exist_ok=True)
            self.qwen_vl_interface.processor.save_pretrained(str(vlm_dst))
            self.qwen_vl_interface.model.config.save_pretrained(str(vlm_dst))

        raw = dict(self.state_dict() if state_dict is None else state_dict)
        raw.pop("qwen_vl_interface.model.lm_head.weight", None)

        frozen_vlm_src = None
        if frozen_vlm_weights_path is not None and Path(frozen_vlm_weights_path).is_file():
            frozen_vlm_src = safe_open(str(frozen_vlm_weights_path), framework="pt", device="cpu")
        try:
            src_keys = set(frozen_vlm_src.keys()) if frozen_vlm_src is not None else set()
            clean: dict[str, torch.Tensor] = {}
            seen_ptrs: set[int] = set()
            for k, v in sorted(raw.items()):
                if frozen_vlm_src is not None and k.startswith("qwen_vl_interface.") and k in src_keys:
                    t = frozen_vlm_src.get_tensor(k).float().contiguous()
                else:
                    t = v.detach().cpu().float().contiguous()
                if t.data_ptr() in seen_ptrs:
                    t = t.clone()
                seen_ptrs.add(t.data_ptr())
                clean[k] = t
        finally:
            if frozen_vlm_src is not None:
                del frozen_vlm_src

        tmp = dst / f"model.safetensors.tmp-{os.getpid()}"
        save_file(clean, str(tmp))
        tmp.replace(dst / "model.safetensors")
