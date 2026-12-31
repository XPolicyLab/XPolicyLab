from __future__ import annotations

import contextlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
import torch
from torch import nn
from .modeling_base import (
    ConditionMemory,
    QwenNativeContext,
    SimpleX1Base,
    SimpleX1FlowMatchingHead,
)


def physical_time_embedding(
    frame_offsets: torch.Tensor, hidden_size: int, *, fps: float
) -> torch.Tensor:
    """Sinusoidal signed physical-time features in seconds."""
    if hidden_size <= 0 or hidden_size % 2:
        raise ValueError("physical-time embedding needs a positive even hidden size")
    if not math.isfinite(float(fps)) or float(fps) <= 0:
        raise ValueError("motion fps must be positive and finite")
    seconds = frame_offsets.to(torch.float32) / float(fps)
    frequencies = torch.exp(
        torch.arange(0, hidden_size, 2, device=frame_offsets.device, dtype=torch.float32)
        * (-math.log(10000.0) / hidden_size)
    )
    angles = seconds[..., None] * frequencies
    result = torch.empty(
        frame_offsets.shape + (hidden_size,), device=frame_offsets.device, dtype=torch.float32
    )
    result[..., 0::2] = angles.sin()
    result[..., 1::2] = angles.cos()
    return result


class ContinuousMotionProjector(nn.Module):
    """Project the current normalized 20-D end-effector state into Qwen token space."""

    def __init__(
        self, *, motion_dim: int, intermediate_dim: int, hidden_size: int, fps: float
    ) -> None:
        super().__init__()
        if min(int(motion_dim), int(intermediate_dim), int(hidden_size)) <= 0:
            raise ValueError("motion projector dimensions must be positive")
        self.motion_dim = int(motion_dim)
        self.fps = float(fps)
        self.projector = nn.Sequential(
            nn.Linear(self.motion_dim, int(intermediate_dim)),
            nn.SiLU(),
            nn.Linear(int(intermediate_dim), int(hidden_size)),
        )
        self.modality_embedding = nn.Parameter(torch.empty(int(hidden_size)))

    def forward(self, motion: torch.Tensor, end_offsets_frames: torch.Tensor) -> torch.Tensor:
        if motion.ndim != 3 or int(motion.shape[-1]) != self.motion_dim:
            raise ValueError(
                f"motion must have shape [B,M,{self.motion_dim}], got {tuple(motion.shape)}"
            )
        if tuple(end_offsets_frames.shape) != tuple(motion.shape[:2]):
            raise ValueError("motion end offsets must have shape [B,M]")
        projected = self.projector(motion)
        time = physical_time_embedding(
            end_offsets_frames, int(projected.shape[-1]), fps=self.fps
        ).to(dtype=projected.dtype)
        return projected + time + self.modality_embedding.to(projected.dtype)


class SimpleX1FlowHead(SimpleX1FlowMatchingHead):
    """Native-KV action suffix with no state/prefix/candidate side channels."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        for block in self.model.blocks:
            del block.state_attention_norm
            del block.state_feed_forward_norm

    @property
    def num_state_tokens(self) -> int:
        return 0

    def _encode_state_tokens(self, state: torch.Tensor | None) -> torch.Tensor:
        if state is None or state.ndim < 1:
            raise ValueError("internal empty-condition marker is missing")
        return state.new_empty((int(state.shape[0]), 0, self.hidden_dim))

    @staticmethod
    def _reject_state(state: torch.Tensor | None) -> None:
        if state is not None:
            raise ValueError(
                "SimpleX1Model encodes state in Qwen. Do not pass state directly to the action head."
            )

    def _predict_velocity(
        self,
        noisy_actions: torch.Tensor,
        timesteps: torch.Tensor,
        context: QwenNativeContext,
        *,
        state: torch.Tensor | None = None,
        state_hidden_states: torch.Tensor | None = None,
        condition_cache: list[ConditionMemory] | None = None,
        return_attention_stats: bool = False,
    ):
        del state
        if state_hidden_states is not None and int(state_hidden_states.shape[1]) != 0:
            raise ValueError("SimpleX1FlowHead received non-empty state tokens")
        action_hidden_states = self._encode_action_tokens(noisy_actions)
        if condition_cache is None:
            condition_cache = [
                ConditionMemory(
                    key=key,
                    value=value,
                    valid_mask=context.valid_mask,
                    qwen_token_count=int(key.shape[2]),
                    state_token_count=0,
                )
                for key, value in zip(context.keys, context.values, strict=True)
            ]
        output = self.model(
            action_hidden_states,
            timesteps,
            context,
            condition_cache,
            return_attention_stats=return_attention_stats,
        )
        if return_attention_stats:
            hidden_states, stats = output
            return (self.action_decoder(hidden_states), condition_cache, stats)
        return (self.action_decoder(output), condition_cache, None)

    @torch.no_grad()
    def predict_action(
        self,
        context: QwenNativeContext,
        state: torch.Tensor | None = None,
        initial_noise: torch.Tensor | None = None,
        num_inference_timesteps: int | None = None,
    ) -> torch.Tensor:
        self._reject_state(state)
        marker = context.keys[0].new_empty((context.batch_size, 0, 1))
        return super().predict_action(
            context,
            marker,
            initial_noise=initial_noise,
            num_inference_timesteps=num_inference_timesteps,
        )


@dataclass
class SimpleX1DefaultConfig:
    qwenvl: dict = field(
        default_factory=lambda: {
            "base_vlm": "Qwen/Qwen3.5-4B",
            "attn_implementation": "sdpa",
            "vl_hidden_dim": 2560,
        }
    )
    action_model: dict = field(
        default_factory=lambda: {
            "action_model_type": "SimpleX1NativeKVFlowMatching",
            "action_dim": 20,
            "state_dim": 20,
            "action_horizon": 32,
            "num_inference_timesteps": 10,
            "num_timestep_buckets": 1000,
            "action_autocast_dtype": "bf16",
            "native_kv_transformer_cfg": {
                "num_attention_heads": 8,
                "num_key_value_heads": 8,
                "attention_head_dim": 128,
                "ffn_hidden_dim": 2816,
                "time_conditioning_rank": 128,
                "time_conditioning_mode": "shared",
                "token_mlp_hidden_dim": 1024,
                "decoder_hidden_dim": 1024,
                "projection_bias": False,
                "norm_eps": 1e-06,
                "adaptive_scale_limit": 4.0,
                "adaptive_shift_limit": 4.0,
                "residual_gate_limit": 1.0,
                "residual_gate_base": 1.0,
                "residual_gate_delta_limit": 0.5,
            },
        }
    )


class SimpleX1Model(SimpleX1Base):
    """Qwen multimodal backbone + continuous motion prefix + native-KV action suffix."""

    def _prepare_native_inputs(self, examples):
        """Extension point for extra native modalities without copying the K/V path."""
        images, roles, prompts, motion, motion_mask = self._prepare_examples(
            examples
        )
        qwen_inputs, slot_positions = self._build_motion_qwen_inputs(
            images, roles, prompts, motion_mask
        )
        return (images, motion, motion_mask, qwen_inputs, slot_positions)

    def _encode_motion_native_context(
        self, examples: Sequence[Mapping[str, Any]]
    ) -> tuple[QwenNativeContext, dict[str, torch.Tensor]]:
        images, motion, motion_mask, qwen_inputs, slot_positions = self._prepare_native_inputs(
            examples
        )
        return self._encode_motion_tensor_context(
            qwen_inputs, slot_positions, motion, motion_mask, tuple((len(row) for row in images))
        )

    def _encode_motion_tensor_context(
        self,
        qwen_inputs,
        slot_positions,
        motion,
        motion_mask,
        views_per_sample,
        *,
        compact_diagnostics=False,
    ) -> tuple[QwenNativeContext, dict[str, torch.Tensor]]:
        backbone = self._multimodal_backbone()
        input_ids = qwen_inputs["input_ids"]
        attention_mask = qwen_inputs["attention_mask"].bool()
        position_ids = self._position_ids_for_inputs(backbone, qwen_inputs, attention_mask)
        embeddings = backbone.get_input_embeddings()(input_ids)
        motion = motion.to(
            device=embeddings.device, dtype=embeddings.dtype, non_blocking=compact_diagnostics
        )
        offsets = self.motion_end_offsets_frames.to(embeddings.device)
        offsets = offsets.unsqueeze(0).expand(int(motion.shape[0]), -1)
        motion_autocast = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if embeddings.device.type == "cuda"
            else contextlib.nullcontext()
        )
        with motion_autocast:
            motion_embeddings = self.motion_projector(motion, offsets)
        motion_embeddings = motion_embeddings.to(dtype=embeddings.dtype)
        from .motion_slots import scatter_motion_features

        embeddings = embeddings.clone()
        scatter_motion_features(
            embeddings,
            slot_positions,
            motion_embeddings,
            motion_mask,
            non_blocking=compact_diagnostics,
        )
        model_inputs = dict(qwen_inputs)
        model_inputs.pop("input_ids")
        model_inputs["inputs_embeds"] = embeddings
        model_inputs["position_ids"] = position_ids
        autocast_context = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if torch.cuda.is_available()
            else contextlib.nullcontext()
        )
        with autocast_context:
            outputs = backbone(
                **model_inputs,
                use_cache=True,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
            )
        cache = getattr(outputs, "past_key_values", None)
        if cache is None:
            raise RuntimeError("Qwen did not return native K/V for the action suffix")
        layer_indices = getattr(self, "backbone_layer_indices", None)
        if layer_indices is not None and hasattr(cache, "layers"):
            keys = tuple((cache.layers[index].keys for index in layer_indices))
            values = tuple((cache.layers[index].values for index in layer_indices))
        else:
            keys, values = self._cache_layers(cache)
        if len(keys) != self._action_head.num_context_layers:
            raise RuntimeError(
                f"Qwen returned {len(keys)} K/V layers, expected {self._action_head.num_context_layers}"
            )
        valid_positions = position_ids.masked_fill(~attention_mask.unsqueeze(0), -1)
        continuation_start = valid_positions.amax(dim=(0, 2)).clamp_min(0) + 1
        positions = (
            continuation_start[:, None]
            + torch.arange(
                self._action_head.continuation_token_count,
                device=continuation_start.device,
                dtype=continuation_start.dtype,
            )[None, :]
        )
        positions = positions.unsqueeze(0).expand(3, -1, -1)
        cos, sin = backbone.language_model.rotary_emb(outputs.last_hidden_state, positions)
        context = QwenNativeContext(
            keys=keys,
            values=values,
            valid_mask=attention_mask,
            continuation_cos=cos,
            continuation_sin=sin,
            final_summary=outputs.last_hidden_state[:, -1]
            if self.action_head_kind == "vlm_shared_g05_bar"
            or getattr(self, "requires_final_context_summary", False)
            else None,
            continuation_start=continuation_start,
            linear_states=tuple(
                (
                    (i, layer.conv_states.clone(), layer.recurrent_states.clone())
                    for i, layer in enumerate(cache.layers)
                    if getattr(layer, "is_recurrent_states_initialized", False)
                )
            )
            if getattr(self, "discrete_action", False)
            else (),
        )
        return (context, {})
