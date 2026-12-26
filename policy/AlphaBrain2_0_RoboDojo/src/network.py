"""Full AlphaBrain 2.0 network supporting strict safetensors loading and batched inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from torch import nn

from .action_head import (
    LayerwiseFlowMatchingHead,
    LayerwiseProjector,
    StateEncoder,
    TaskContext,
    build_layer_map,
)
from .config import AlphaBrain2Config
from .vlm import QwenVLBackbone


def _project_hidden_states(
    project_layers: LayerwiseProjector,
    hidden_states: tuple[torch.Tensor, ...],
) -> list[torch.Tensor | None]:
    """Apply per-block projectors while matching each projection module's parameter dtype."""
    outputs: list[torch.Tensor | None] = []
    for proj, layer in zip(project_layers, project_layers.layer_map, strict=True):
        if layer is None:
            outputs.append(None)
            continue
        h = hidden_states[layer]
        first_param = next(proj.parameters(), None)
        if first_param is not None and h.dtype != first_param.dtype:
            h = h.to(dtype=first_param.dtype)
        outputs.append(proj(h))
    return outputs


class AlphaBrain2Network(nn.Module):
    """Qwen3-VL backbone + layer-wise projector + state encoder + flow-matching DiT action expert."""

    def __init__(
        self,
        cfg: AlphaBrain2Config,
        vlm_config_dir: str | Path,
        attn_implementation: str | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        attn_mode = cfg.vlm.attn_implementation if attn_implementation is None else attn_implementation

        self.qwen_vl_interface = QwenVLBackbone(
            vlm_config_dir=vlm_config_dir,
            vocab_size=cfg.vlm.vocab_size,
            attn_implementation=attn_mode,
            use_fast_image_processor=cfg.vlm.use_fast_image_processor,
        )
        block_to_layer = build_layer_map(
            num_dit_layers=cfg.action_expert.num_layers,
            interleave_self_attention=cfg.action_expert.interleave_self_attention,
            layer_map=cfg.projector.layer_map,
        )
        self.project_layers = LayerwiseProjector(
            block_to_layer=block_to_layer,
            vlm_hidden_dim=self.qwen_vl_interface.hidden_size,
            dit_hidden_dim=cfg.projector.dit_hidden_dim,
        )
        self.state_encoder = StateEncoder(
            state_dim=cfg.state_dim,
            dit_hidden_dim=cfg.projector.dit_hidden_dim,
            hidden_dim=cfg.action_expert.state_hidden_dim,
            token_type=0,
        )
        self.action_model = LayerwiseFlowMatchingHead(
            expert_cfg=cfg.action_expert,
            action_dim=cfg.action_dim,
            action_horizon=cfg.action_horizon,
            dit_hidden_dim=cfg.projector.dit_hidden_dim,
            num_inference_timesteps=cfg.num_inference_steps,
            num_timestep_buckets=cfg.num_timestep_buckets,
            strict_dim_mask=cfg.strict_dim_mask,
        )

    def load_safetensors(self, weights_path: str | Path) -> dict[str, int]:
        """Strictly load all parameters from a bf16 safetensors file."""
        raw = load_file(str(weights_path), device="cpu")
        if raw and all(k.startswith("model.") for k in raw):
            state_dict = {k[len("model.") :]: v for k, v in raw.items()}
        else:
            state_dict = raw

        own = self.state_dict()
        matching = set(state_dict) & set(own)
        if not matching:
            raise ValueError(f"No keys in {weights_path} match AlphaBrain2Network parameters")

        # Keep VLM weights in bfloat16 and action-side weights in float32, matching reference eval precision.
        vlm_prefix = "qwen_vl_interface."
        vlm_sd = {k: v.to(dtype=torch.bfloat16) for k, v in state_dict.items() if k.startswith(vlm_prefix)}
        head_sd = {k: v.to(dtype=torch.float32) for k, v in state_dict.items() if not k.startswith(vlm_prefix)}

        vlm_res = self.qwen_vl_interface.load_state_dict(
            {k[len(vlm_prefix) :]: v for k, v in vlm_sd.items()},
            strict=False,
            assign=True,
        )
        if getattr(self.qwen_vl_interface.model.config, "tie_word_embeddings", False):
            self.qwen_vl_interface.model.tie_weights()

        head_res = self.load_state_dict(head_sd, strict=False)

        vlm_own = self.qwen_vl_interface.state_dict()
        vlm_loaded_ptrs = {
            vlm_own[k[len(vlm_prefix) :]].data_ptr()
            for k in vlm_sd
            if k[len(vlm_prefix) :] in vlm_own and vlm_own[k[len(vlm_prefix) :]].numel()
        }
        tied_missing = [
            f"{vlm_prefix}{k}"
            for k in vlm_res.missing_keys
            if k in vlm_own and vlm_own[k].numel() and vlm_own[k].data_ptr() in vlm_loaded_ptrs
        ]
        vlm_missing = [f"{vlm_prefix}{k}" for k in vlm_res.missing_keys if f"{vlm_prefix}{k}" not in tied_missing]
        head_missing = [k for k in head_res.missing_keys if not k.startswith(vlm_prefix)]
        unexpected = [f"{vlm_prefix}{k}" for k in vlm_res.unexpected_keys] + list(head_res.unexpected_keys)

        if vlm_missing or head_missing or unexpected:
            raise ValueError(
                f"Checkpoint parameter mismatch: missing={(vlm_missing + head_missing)[:10]}, unexpected={unexpected[:10]}"
            )
        meta_tensors = [
            name
            for name, tensor in list(self.named_parameters()) + list(self.named_buffers())
            if tensor.device.type == "meta"
        ]
        if meta_tensors:
            raise RuntimeError(f"Unmaterialized meta tensors remain after checkpoint load: {meta_tensors[:10]}")
        return {"loaded_keys": len(matching), "tied_keys": len(tied_missing)}

    @torch.inference_mode()
    def predict_normalized_actions(
        self,
        contents: list[list[dict[str, Any]]],
        state_80: torch.Tensor,
        state_valid: torch.Tensor,
        action_dim_mask: torch.Tensor,
        noise: torch.Tensor | None = None,
        num_steps: int | None = None,
    ) -> torch.Tensor:
        """Encode multi-view video history + instruction, then sample normalized [B, H, 80] actions."""
        device = state_80.device
        inputs = self.qwen_vl_interface.build_inputs(contents, device=device)
        hidden_states = self.qwen_vl_interface(inputs)

        if device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                layer_features = _project_hidden_states(self.project_layers, hidden_states)
        else:
            projected = _project_hidden_states(self.project_layers, hidden_states)
            layer_features = [None if feat is None else feat.float() for feat in projected]

        attention_mask = inputs["attention_mask"].bool()
        if not self.cfg.projector.mask_padding:
            attention_mask = torch.ones_like(attention_mask)
        context = TaskContext(layer_features=layer_features, attention_mask=attention_mask)

        relative_time = torch.zeros((state_80.shape[0], 1), dtype=torch.float32, device=device)
        fast_tokens = self.state_encoder(state_80[:, None, :], relative_time, state_valid[:, None])

        if device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.float32):
                actions = self.action_model.sample(
                    context=context,
                    fast_tokens=fast_tokens,
                    noise=noise,
                    action_dim_mask=action_dim_mask,
                    num_steps=num_steps,
                )
        else:
            actions = self.action_model.sample(
                context=context,
                fast_tokens=fast_tokens,
                noise=noise,
                action_dim_mask=action_dim_mask,
                num_steps=num_steps,
            )
        return actions
