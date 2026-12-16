from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
import torch
import torch.nn.functional as F
from torch import nn
from .simple_x1_primitives import (
    RMSNorm,
    SwiGLUFeedForward,
    TimestepEncoder,
    TokenMLP,
    _cfg_bool,
    _cfg_get,
    _round_up,
)


@dataclass(frozen=True)
class QwenNativeContext:
    """Layer-wise native Qwen K/V plus aligned continuation RoPE."""

    keys: tuple[torch.Tensor, ...]
    values: tuple[torch.Tensor, ...]
    valid_mask: torch.Tensor
    continuation_cos: torch.Tensor
    continuation_sin: torch.Tensor
    final_summary: torch.Tensor | None = None
    continuation_start: torch.Tensor | None = None
    linear_states: tuple[tuple[int, torch.Tensor, torch.Tensor], ...] = ()

    def __post_init__(self) -> None:
        if not self.keys or len(self.keys) != len(self.values):
            raise ValueError("Native Qwen context needs an equal, non-zero number of K/V layers")
        batch_size, _, prefix_length, head_dim = self.keys[0].shape
        if tuple(self.valid_mask.shape) != (batch_size, prefix_length):
            raise ValueError(
                f"Native context mask does not match K/V: {tuple(self.valid_mask.shape)} vs {(batch_size, prefix_length)}"
            )
        if (
            self.continuation_cos.ndim != 3
            or self.continuation_sin.shape != self.continuation_cos.shape
        ):
            raise ValueError("Continuation RoPE cos/sin must both have shape (B, L, D)")
        if (
            self.continuation_cos.shape[0] != batch_size
            or not 0 < self.continuation_cos.shape[-1] <= head_dim
            or self.continuation_cos.shape[-1] % 2
        ):
            raise ValueError("Continuation RoPE does not match native Qwen K/V head geometry")
        if self.final_summary is not None and self.final_summary.shape[0] != batch_size:
            raise ValueError("Native context final summary must match the K/V batch size")

    @property
    def batch_size(self) -> int:
        return int(self.keys[0].shape[0])

    @property
    def device(self) -> torch.device:
        return self.keys[0].device

    @property
    def dtype(self) -> torch.dtype:
        return self.keys[0].dtype

    @property
    def num_layers(self) -> int:
        return len(self.keys)


@dataclass
class ConditionMemory:
    """One layer's ``[Qwen, evolving state]`` memory.

    The optional full buffers are inference-only scratch space.  They keep the
    long Qwen/state prefix resident and overwrite only the short action tail
    between Euler steps, avoiding a full-prefix ``torch.cat`` every step.
    """

    key: torch.Tensor
    value: torch.Tensor
    valid_mask: torch.Tensor
    qwen_token_count: int
    state_token_count: int
    inference_key_buffer: torch.Tensor | None = None
    inference_value_buffer: torch.Tensor | None = None
    inference_valid_mask: torch.Tensor | None = None

    def assemble_action_memory(
        self, action_key: torch.Tensor, action_value: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        action_valid = torch.ones(
            action_key.shape[0], action_key.shape[2], dtype=torch.bool, device=action_key.device
        )
        total_length = int(self.key.shape[2] + action_key.shape[2])
        expected_shape = (
            int(self.key.shape[0]),
            int(self.key.shape[1]),
            total_length,
            int(self.key.shape[3]),
        )
        if (
            self.inference_key_buffer is None
            or tuple(self.inference_key_buffer.shape) != expected_shape
            or self.inference_key_buffer.device != action_key.device
            or (self.inference_key_buffer.dtype != action_key.dtype)
        ):
            self.inference_key_buffer = torch.empty(
                expected_shape, device=action_key.device, dtype=action_key.dtype
            )
            self.inference_value_buffer = torch.empty_like(self.inference_key_buffer)
            self.inference_valid_mask = torch.cat((self.valid_mask, action_valid), dim=1)
            prefix_length = int(self.key.shape[2])
            self.inference_key_buffer[:, :, :prefix_length].copy_(self.key)
            self.inference_value_buffer[:, :, :prefix_length].copy_(self.value)
        prefix_length = int(self.key.shape[2])
        self.inference_key_buffer[:, :, prefix_length:].copy_(action_key)
        self.inference_value_buffer[:, :, prefix_length:].copy_(action_value)
        return (self.inference_key_buffer, self.inference_value_buffer, self.inference_valid_mask)


class HeadRMSNorm(nn.Module):
    """Qwen-style q/k normalization over an individual attention head."""

    def __init__(self, head_dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(head_dim))
        self.eps = float(eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        variance = hidden_states.float().square().mean(dim=-1, keepdim=True)
        normalized = hidden_states * torch.rsqrt(variance + self.eps).to(hidden_states.dtype)
        return normalized * self.weight


class BoundedAdaRMSZeroPair(nn.Module):
    """Two bounded AdaRMS scale/shift/gate triplets.

    In shared-timestep mode ``internal_modulation`` is false and
    :meth:`parameters_for` consumes an already projected ``(B, 6, D)`` tensor.
    This keeps the bounded AdaRMS logic in the block while moving the expensive
    timestep MLP out of every layer.
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        rank: int,
        eps: float,
        scale_limit: float,
        shift_limit: float,
        gate_limit: float,
        gate_base: float = 1.0,
        gate_delta_limit: float | None = None,
        internal_modulation: bool = True,
    ) -> None:
        super().__init__()
        if min(rank, scale_limit, shift_limit, gate_limit) <= 0:
            raise ValueError("AdaRMS-Zero rank and bounds must be positive")
        self.scale_limit = float(scale_limit)
        self.shift_limit = float(shift_limit)
        self.gate_base = float(gate_base)
        self.gate_delta_limit = float(gate_limit if gate_delta_limit is None else gate_delta_limit)
        if self.gate_delta_limit <= 0:
            raise ValueError("gate_delta_limit must be positive")
        self.attention_norm = RMSNorm(hidden_dim, eps)
        self.feed_forward_norm = RMSNorm(hidden_dim, eps)
        self.modulation: nn.Sequential | None
        if internal_modulation:
            self.modulation = nn.Sequential(
                nn.Linear(hidden_dim, rank, bias=False),
                nn.SiLU(),
                nn.Linear(rank, 6 * hidden_dim, bias=True),
            )
        else:
            self.modulation = None

    @staticmethod
    def _bounded(value: torch.Tensor, limit: float) -> torch.Tensor:
        return float(limit) * torch.tanh(value / float(limit))

    def parameters_for(self, timestep_conditioning: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if self.modulation is None:
            if timestep_conditioning.ndim != 3 or timestep_conditioning.shape[1] != 6:
                raise ValueError(
                    f"Shared timestep conditioning must have shape (B, 6, D), got {tuple(timestep_conditioning.shape)}"
                )
            raw = timestep_conditioning.unbind(dim=1)
        else:
            raw = self.modulation(timestep_conditioning).chunk(6, dim=-1)
        attention_shift = self._bounded(raw[0], self.shift_limit)
        attention_scale = self._bounded(raw[1], self.scale_limit)
        attention_gate = self.gate_base + self.gate_delta_limit * torch.tanh(raw[2])
        feed_forward_shift = self._bounded(raw[3], self.shift_limit)
        feed_forward_scale = self._bounded(raw[4], self.scale_limit)
        feed_forward_gate = self.gate_base + self.gate_delta_limit * torch.tanh(raw[5])
        return (
            attention_shift,
            attention_scale,
            attention_gate,
            feed_forward_shift,
            feed_forward_scale,
            feed_forward_gate,
        )

    @staticmethod
    def _modulate(
        norm: nn.Module, hidden_states: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        return norm(hidden_states) * (1 + scale[:, None, :]) + shift[:, None, :]

    def attention(
        self, hidden_states: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        return self._modulate(self.attention_norm, hidden_states, shift, scale)

    def feed_forward(
        self, hidden_states: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        return self._modulate(self.feed_forward_norm, hidden_states, shift, scale)


class BoundedAdaRMSZero(nn.Module):
    """Final bounded AdaRMS scale and shift."""

    def __init__(
        self, hidden_dim: int, *, rank: int, eps: float, scale_limit: float, shift_limit: float
    ) -> None:
        super().__init__()
        self.scale_limit = float(scale_limit)
        self.shift_limit = float(shift_limit)
        self.norm = RMSNorm(hidden_dim, eps)
        self.modulation = nn.Sequential(
            nn.Linear(hidden_dim, rank, bias=False),
            nn.SiLU(),
            nn.Linear(rank, 2 * hidden_dim, bias=True),
        )

    def forward(
        self, hidden_states: torch.Tensor, timestep_embedding: torch.Tensor
    ) -> torch.Tensor:
        shift, scale = self.modulation(timestep_embedding).chunk(2, dim=-1)
        shift = self.shift_limit * torch.tanh(shift / self.shift_limit)
        scale = self.scale_limit * torch.tanh(scale / self.scale_limit)
        return self.norm(hidden_states) * (1 + scale[:, None, :]) + shift[:, None, :]


class SharedTimestepModulation(nn.Module):
    """Project one timestep embedding for all action layers.

    Each action layer adds its own modulation table.
    """

    def __init__(self, hidden_dim: int, rank: int) -> None:
        super().__init__()
        if hidden_dim <= 0 or rank <= 0:
            raise ValueError("hidden_dim and rank must be positive")
        self.hidden_dim = int(hidden_dim)
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim, rank, bias=False),
            nn.SiLU(),
            nn.Linear(rank, 6 * hidden_dim, bias=True),
        )

    def forward(self, timestep_embedding: torch.Tensor) -> torch.Tensor:
        return self.projection(timestep_embedding).reshape(
            timestep_embedding.shape[0], 6, self.hidden_dim
        )


def _rotate_half(hidden_states: torch.Tensor) -> torch.Tensor:
    first, second = hidden_states.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def _apply_rope(hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    cos = cos[:, None, :, :].to(device=hidden_states.device, dtype=hidden_states.dtype)
    sin = sin[:, None, :, :].to(device=hidden_states.device, dtype=hidden_states.dtype)
    rotary_dim = cos.shape[-1]
    rotated, passthrough = (hidden_states[..., :rotary_dim], hidden_states[..., rotary_dim:])
    rotated = rotated * cos + _rotate_half(rotated) * sin
    return torch.cat((rotated, passthrough), dim=-1) if passthrough.shape[-1] else rotated


class NativeKVExpertAttention(nn.Module):
    """Action-expert projections compatible with Qwen's native GQA K/V."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        num_query_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        projection_bias: bool,
        norm_eps: float,
    ) -> None:
        super().__init__()
        if int(num_query_heads) * int(head_dim) != int(hidden_dim):
            raise ValueError(
                f"SimpleX1 query width must equal action hidden_dim: num_query_heads({num_query_heads}) * head_dim({head_dim}) != hidden_dim({hidden_dim})"
            )
        if num_query_heads % num_key_value_heads != 0:
            raise ValueError("num_query_heads must be divisible by num_key_value_heads")
        self.hidden_dim = int(hidden_dim)
        self.num_query_heads = int(num_query_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.head_dim = int(head_dim)
        self.num_key_value_groups = self.num_query_heads // self.num_key_value_heads
        self.q_proj = nn.Linear(
            hidden_dim, self.num_query_heads * self.head_dim, bias=projection_bias
        )
        self.k_proj = nn.Linear(
            hidden_dim, self.num_key_value_heads * self.head_dim, bias=projection_bias
        )
        self.v_proj = nn.Linear(
            hidden_dim, self.num_key_value_heads * self.head_dim, bias=projection_bias
        )
        self.o_proj = nn.Linear(
            self.num_query_heads * self.head_dim, hidden_dim, bias=projection_bias
        )
        self.q_norm = HeadRMSNorm(self.head_dim, norm_eps)
        self.k_norm = HeadRMSNorm(self.head_dim, norm_eps)

    def _query(
        self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        batch_size, sequence_length, _ = hidden_states.shape
        query = (
            self.q_proj(hidden_states)
            .reshape(batch_size, sequence_length, self.num_query_heads, self.head_dim)
            .transpose(1, 2)
        )
        return _apply_rope(self.q_norm(query), cos, sin)

    def _key_value(
        self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, sequence_length, _ = hidden_states.shape
        key = (
            self.k_proj(hidden_states)
            .reshape(batch_size, sequence_length, self.num_key_value_heads, self.head_dim)
            .transpose(1, 2)
        )
        value = (
            self.v_proj(hidden_states)
            .reshape(batch_size, sequence_length, self.num_key_value_heads, self.head_dim)
            .transpose(1, 2)
        )
        return (_apply_rope(self.k_norm(key), cos, sin), value)

    def _repeat_kv(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.num_key_value_groups == 1:
            return hidden_states
        return hidden_states.repeat_interleave(self.num_key_value_groups, dim=1)

    def attend(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        return_probabilities: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        key = self._repeat_kv(key)
        value = self._repeat_kv(value)
        if valid_mask.ndim == 2:
            attention_mask = valid_mask[:, None, None, :]
        elif valid_mask.ndim == 3:
            attention_mask = valid_mask[:, None, :, :]
        elif valid_mask.ndim == 4:
            attention_mask = valid_mask
        else:
            raise ValueError(
                f"Attention mask must have shape (B,K), (B,Q,K), or (B,H,Q,K), got {tuple(valid_mask.shape)}"
            )
        if return_probabilities:
            logits = torch.matmul(query.float(), key.float().transpose(-2, -1)) / math.sqrt(
                self.head_dim
            )
            logits = logits.masked_fill(~attention_mask, torch.finfo(logits.dtype).min)
            probabilities = torch.softmax(logits, dim=-1)
            attended = torch.matmul(probabilities.to(value.dtype), value)
        else:
            probabilities = None
            attended = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=attention_mask,
                is_causal=False,
            )
        batch_size, _, query_length, _ = attended.shape
        attended = (
            attended.transpose(1, 2)
            .contiguous()
            .reshape(batch_size, query_length, self.num_query_heads * self.head_dim)
        )
        return (self.o_proj(attended), probabilities)


class NativeKVActionBlock(nn.Module):
    """One Qwen-layer-paired state/action expert block."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        num_query_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        ffn_hidden_dim: int,
        time_conditioning_rank: int,
        projection_bias: bool,
        norm_eps: float,
        adaptive_scale_limit: float,
        adaptive_shift_limit: float,
        residual_gate_limit: float,
        residual_gate_base: float = 1.0,
        residual_gate_delta_limit: float = 0.5,
        internal_time_modulation: bool = True,
    ) -> None:
        super().__init__()
        self.state_attention_norm = RMSNorm(hidden_dim, norm_eps)
        self.state_feed_forward_norm = RMSNorm(hidden_dim, norm_eps)
        self.action_adaptive_norms = BoundedAdaRMSZeroPair(
            hidden_dim,
            rank=time_conditioning_rank,
            eps=norm_eps,
            scale_limit=adaptive_scale_limit,
            shift_limit=adaptive_shift_limit,
            gate_limit=residual_gate_limit,
            gate_base=residual_gate_base,
            gate_delta_limit=residual_gate_delta_limit,
            internal_modulation=internal_time_modulation,
        )
        self.attention = NativeKVExpertAttention(
            hidden_dim,
            num_query_heads=num_query_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            projection_bias=projection_bias,
            norm_eps=norm_eps,
        )
        self.feed_forward = SwiGLUFeedForward(hidden_dim, ffn_hidden_dim)

    @staticmethod
    def _action_row_mask(
        base_valid_mask: torch.Tensor, action_length: int
    ) -> torch.Tensor:
        batch_size = int(base_valid_mask.shape[0])
        action_valid = torch.ones(
            batch_size, action_length, dtype=torch.bool, device=base_valid_mask.device
        )
        full_valid = torch.cat((base_valid_mask, action_valid), dim=1)
        row_mask = full_valid[:, None, :].expand(-1, action_length, -1).clone()
        return row_mask

    def forward_action(
        self,
        action_hidden_states: torch.Tensor,
        timestep_embedding: torch.Tensor,
        memory: ConditionMemory,
        action_cos: torch.Tensor,
        action_sin: torch.Tensor,
        *,
        return_attention_stats: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        (
            attention_shift,
            attention_scale,
            attention_gate,
            feed_forward_shift,
            feed_forward_scale,
            feed_forward_gate,
        ) = self.action_adaptive_norms.parameters_for(timestep_embedding)
        action_attention_input = self.action_adaptive_norms.attention(
            action_hidden_states, attention_shift, attention_scale
        )
        action_query = self.attention._query(action_attention_input, action_cos, action_sin)
        action_key, action_value = self.attention._key_value(
            action_attention_input, action_cos, action_sin
        )
        key, value, _ = memory.assemble_action_memory(action_key, action_value)
        row_mask = self._action_row_mask(
            memory.valid_mask, int(action_hidden_states.shape[1])
        )
        attention_output, probabilities = self.attention.attend(
            action_query, key, value, row_mask, return_probabilities=return_attention_stats
        )
        action_hidden_states = action_hidden_states + attention_output * attention_gate[:, None, :]
        feed_forward_input = self.action_adaptive_norms.feed_forward(
            action_hidden_states, feed_forward_shift, feed_forward_scale
        )
        feed_forward_output = self.feed_forward(feed_forward_input)
        action_hidden_states = (
            action_hidden_states + feed_forward_output * feed_forward_gate[:, None, :]
        )
        if not return_attention_stats:
            return action_hidden_states
        qwen_end = memory.qwen_token_count
        state_end = qwen_end + memory.state_token_count
        stats = {
            "vlm": probabilities[..., :qwen_end].sum(dim=-1).mean(),
            "state": probabilities[..., qwen_end:state_end].sum(dim=-1).mean(),
            "action": probabilities[..., state_end:].sum(dim=-1).mean(),
        }
        stats["total"] = stats["vlm"] + stats["state"] + stats["action"]
        return (action_hidden_states, stats)


class NativeKVActionTransformer(nn.Module):
    """Each action block uses keys and values from one Qwen full-attention layer."""

    def __init__(
        self,
        hidden_dim: int,
        num_layers: int,
        *,
        num_query_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        ffn_hidden_dim: int,
        time_conditioning_rank: int,
        projection_bias: bool,
        norm_eps: float,
        adaptive_scale_limit: float,
        adaptive_shift_limit: float,
        residual_gate_limit: float,
        residual_gate_base: float = 1.0,
        residual_gate_delta_limit: float = 0.5,
        time_conditioning_mode: str = "shared",
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.time_conditioning_mode = str(time_conditioning_mode).strip().lower()
        if self.time_conditioning_mode not in {"shared", "per_layer"}:
            raise ValueError(
                f"time_conditioning_mode must be 'shared' or 'per_layer', got {time_conditioning_mode!r}"
            )
        self.timestep_encoder = TimestepEncoder(hidden_dim)
        self.blocks = nn.ModuleList(
            [
                NativeKVActionBlock(
                    hidden_dim,
                    num_query_heads=num_query_heads,
                    num_key_value_heads=num_key_value_heads,
                    head_dim=head_dim,
                    ffn_hidden_dim=ffn_hidden_dim,
                    time_conditioning_rank=time_conditioning_rank,
                    projection_bias=projection_bias,
                    norm_eps=norm_eps,
                    adaptive_scale_limit=adaptive_scale_limit,
                    adaptive_shift_limit=adaptive_shift_limit,
                    residual_gate_limit=residual_gate_limit,
                    residual_gate_base=residual_gate_base,
                    residual_gate_delta_limit=residual_gate_delta_limit,
                    internal_time_modulation=self.time_conditioning_mode == "per_layer",
                )
                for _ in range(num_layers)
            ]
        )
        if self.time_conditioning_mode == "shared":
            self.shared_timestep_modulation: SharedTimestepModulation | None = (
                SharedTimestepModulation(hidden_dim, time_conditioning_rank)
            )
            self.layer_modulation_table: nn.Parameter | None = nn.Parameter(
                torch.zeros(num_layers, 6, hidden_dim)
            )
        else:
            self.shared_timestep_modulation = None
            self.register_parameter("layer_modulation_table", None)
        self.final_norm = BoundedAdaRMSZero(
            hidden_dim,
            rank=time_conditioning_rank,
            eps=norm_eps,
            scale_limit=adaptive_scale_limit,
            shift_limit=adaptive_shift_limit,
        )

    def prepare_condition_cache(
        self, context: QwenNativeContext, state_hidden_states: torch.Tensor
    ) -> list[ConditionMemory]:
        if context.num_layers != self.num_layers:
            raise ValueError(
                f"Expected {self.num_layers} Qwen K/V layers, got {context.num_layers}"
            )
        state_length = int(state_hidden_states.shape[1])
        state_cos = context.continuation_cos[:, :state_length]
        state_sin = context.continuation_sin[:, :state_length]
        memories = []
        evolving_state = state_hidden_states
        for block, qwen_key, qwen_value in zip(
            self.blocks, context.keys, context.values, strict=True
        ):
            evolving_state, memory = block.prepare_condition(
                qwen_key, qwen_value, context.valid_mask, evolving_state, state_cos, state_sin
            )
            memories.append(memory)
        return memories

    def _timestep_conditioning(
        self, timesteps: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        timestep_embedding = self.timestep_encoder(timesteps)
        if self.shared_timestep_modulation is None:
            return (timestep_embedding, [timestep_embedding] * self.num_layers)
        if self.layer_modulation_table is None:
            raise RuntimeError("Shared timestep mode is missing its per-layer table")
        shared_modulation = self.shared_timestep_modulation(timestep_embedding)
        return (
            timestep_embedding,
            [
                shared_modulation + self.layer_modulation_table[index].unsqueeze(0)
                for index in range(self.num_layers)
            ],
        )

    def forward(
        self,
        action_hidden_states: torch.Tensor,
        timesteps: torch.Tensor,
        context: QwenNativeContext,
        condition_cache: list[ConditionMemory],
        *,
        return_attention_stats: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        if len(condition_cache) != self.num_layers:
            raise ValueError(
                f"Expected {self.num_layers} condition memories, got {len(condition_cache)}"
            )
        state_length = condition_cache[0].state_token_count
        action_length = int(action_hidden_states.shape[1])
        action_cos = context.continuation_cos[:, state_length : state_length + action_length]
        action_sin = context.continuation_sin[:, state_length : state_length + action_length]
        timestep_embedding, layer_conditioning = self._timestep_conditioning(timesteps)
        hidden_states = action_hidden_states
        layer_stats = []
        for layer_index, (block, memory) in enumerate(
            zip(self.blocks, condition_cache, strict=True)
        ):
            timestep_conditioning = layer_conditioning[layer_index]
            output = block.forward_action(
                hidden_states,
                timestep_conditioning,
                memory,
                action_cos,
                action_sin,
                return_attention_stats=return_attention_stats,
            )
            if return_attention_stats:
                hidden_states, stats = output
                layer_stats.append(stats)
            else:
                hidden_states = output
        hidden_states = self.final_norm(hidden_states, timestep_embedding)
        if return_attention_stats:
            return (hidden_states, layer_stats)
        return hidden_states


class SimpleX1FlowMatchingHead(nn.Module):
    """Flow-matching action head over native Qwen K/V and structured state."""

    def __init__(
        self,
        action_config: Any,
        *,
        hidden_dim: int,
        num_layers: int,
        native_num_key_value_heads: int,
        native_head_dim: int,
        vlm_hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.config = action_config
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.action_dim = int(action_config.action_dim)
        self.state_dim = int(action_config.state_dim)
        self.action_horizon = int(action_config.action_horizon)
        self.num_inference_timesteps = int(_cfg_get(action_config, "num_inference_timesteps", 4))
        self.num_timestep_buckets = int(_cfg_get(action_config, "num_timestep_buckets", 1000))
        if self.action_dim <= 0 or self.state_dim <= 0 or self.action_horizon <= 0:
            raise ValueError("action_dim, state_dim, and action_horizon must be positive")
        transformer_config = _cfg_get(action_config, "native_kv_transformer_cfg", {})
        num_query_heads = int(
            _cfg_get(
                transformer_config,
                "num_attention_heads",
                4,
            )
        )
        num_key_value_heads = int(
            _cfg_get(transformer_config, "num_key_value_heads", native_num_key_value_heads)
        )
        head_dim = int(_cfg_get(transformer_config, "attention_head_dim", native_head_dim))
        if num_key_value_heads != int(native_num_key_value_heads) or head_dim != int(
            native_head_dim
        ):
            raise ValueError(
                f"SimpleX1Base expert K/V geometry must match native Qwen K/V: configured ({num_key_value_heads}, {head_dim}) vs Qwen ({native_num_key_value_heads}, {native_head_dim})"
            )
        if num_query_heads * head_dim != hidden_dim:
            raise ValueError(
                f"SimpleX1 action attention must stay in hidden_dim: {num_query_heads} heads * {head_dim} head_dim != {hidden_dim}"
            )
        ffn_hidden_dim = int(
            _cfg_get(transformer_config, "ffn_hidden_dim", _round_up(8.0 / 3.0 * hidden_dim, 256))
        )
        time_conditioning_rank = int(_cfg_get(transformer_config, "time_conditioning_rank", 128))
        token_mlp_hidden_dim = int(_cfg_get(transformer_config, "token_mlp_hidden_dim", hidden_dim))
        time_conditioning_mode = "shared"
        residual_gate_base = float(_cfg_get(transformer_config, "residual_gate_base", 1.0))
        residual_gate_delta_limit = float(_cfg_get(transformer_config, "residual_gate_delta_limit", 0.5))
        self.action_encoder = TokenMLP(
            self.action_dim, hidden_dim, intermediate_dim=token_mlp_hidden_dim
        )
        self.action_type_embedding = nn.Parameter(torch.empty(hidden_dim))
        self.model = NativeKVActionTransformer(
            hidden_dim,
            num_layers,
            num_query_heads=num_query_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            ffn_hidden_dim=ffn_hidden_dim,
            time_conditioning_rank=time_conditioning_rank,
            projection_bias=_cfg_bool(transformer_config, "projection_bias", False),
            norm_eps=float(_cfg_get(transformer_config, "norm_eps", 1e-06)),
            adaptive_scale_limit=float(_cfg_get(transformer_config, "adaptive_scale_limit", 4.0)),
            adaptive_shift_limit=float(_cfg_get(transformer_config, "adaptive_shift_limit", 4.0)),
            residual_gate_limit=float(_cfg_get(transformer_config, "residual_gate_limit", 1.0)),
            residual_gate_base=residual_gate_base,
            residual_gate_delta_limit=residual_gate_delta_limit,
            time_conditioning_mode=time_conditioning_mode,
        )
        self.action_decoder = TokenMLP(
            hidden_dim,
            self.action_dim,
            intermediate_dim=int(_cfg_get(transformer_config, "decoder_hidden_dim", hidden_dim)),
        )

    def _encode_action_tokens(
        self, actions: torch.Tensor
    ) -> torch.Tensor:
        if actions.ndim != 3 or actions.shape[-1] != self.action_dim:
            raise ValueError(
                f"Expected actions (B, H, {self.action_dim}), got {tuple(actions.shape)}"
            )
        hidden_states = self.action_encoder(actions) + self.action_type_embedding
        return hidden_states

    @torch.no_grad()
    def predict_action(
        self,
        context: QwenNativeContext,
        state: torch.Tensor | None = None,
        initial_noise: torch.Tensor | None = None,
        num_inference_timesteps: int | None = None,
    ) -> torch.Tensor:
        expected_shape = (context.batch_size, self.action_horizon, self.action_dim)
        if initial_noise is None:
            actions = torch.randn(expected_shape, device=context.device, dtype=context.dtype)
        else:
            if tuple(initial_noise.shape) != expected_shape:
                raise ValueError(
                    f"Expected initial_noise {expected_shape}, got {tuple(initial_noise.shape)}"
                )
            actions = initial_noise.to(device=context.device, dtype=context.dtype).clone()
        num_steps = int(
            self.num_inference_timesteps
            if num_inference_timesteps is None
            else num_inference_timesteps
        )
        if num_steps <= 0:
            raise ValueError("num_inference_timesteps must be positive")
        state_hidden_states = self._encode_state_tokens(state)
        condition_cache: list[ConditionMemory] | None = None
        step_size = 1.0 / num_steps
        for step in range(num_steps):
            timesteps = torch.full(
                (context.batch_size,),
                step / float(num_steps) * self.num_timestep_buckets,
                device=context.device,
                dtype=torch.float32,
            )
            velocity, condition_cache, _ = self._predict_velocity(
                actions,
                timesteps,
                context,
                state_hidden_states=state_hidden_states,
                condition_cache=condition_cache,
            )
            actions = actions + step_size * velocity
        return actions


class SimpleX1Base(nn.Module):
    """Qwen multimodal backbone with an action head that uses native K/V."""

    def _multimodal_backbone(self) -> nn.Module:
        model = self.qwen_vl_interface.model
        backbone = getattr(model, "model", None)
        if backbone is None or not hasattr(backbone, "language_model"):
            raise TypeError(
                "SimpleX1Base requires a Qwen backbone with model.language_model"
            )
        return backbone

    @staticmethod
    def _fallback_position_ids(attention_mask: torch.Tensor) -> torch.Tensor:
        position_ids = attention_mask.long().cumsum(dim=-1) - 1
        position_ids = position_ids.masked_fill(~attention_mask.bool(), 0)
        return position_ids.unsqueeze(0).expand(3, -1, -1)

    def _position_ids_for_inputs(
        self,
        backbone: nn.Module,
        qwen_inputs: dict[str, torch.Tensor],
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        existing = qwen_inputs.get("position_ids")
        if existing is not None:
            return existing
        compute_position_ids = getattr(backbone, "compute_3d_position_ids", None)
        if compute_position_ids is not None:
            position_ids = compute_position_ids(
                input_ids=qwen_inputs.get("input_ids"),
                inputs_embeds=qwen_inputs.get("inputs_embeds"),
                image_grid_thw=qwen_inputs.get("image_grid_thw"),
                video_grid_thw=qwen_inputs.get("video_grid_thw"),
                attention_mask=attention_mask,
                past_key_values=None,
                mm_token_type_ids=qwen_inputs.get("mm_token_type_ids"),
            )
        else:
            get_rope_index = getattr(backbone, "get_rope_index", None)
            if get_rope_index is None:
                return self._fallback_position_ids(attention_mask)
            rope_kwargs = {
                "input_ids": qwen_inputs.get("input_ids"),
                "image_grid_thw": qwen_inputs.get("image_grid_thw"),
                "video_grid_thw": qwen_inputs.get("video_grid_thw"),
                "attention_mask": attention_mask,
            }
            mm_token_type_ids = qwen_inputs.get("mm_token_type_ids")
            if mm_token_type_ids is not None:
                rope_kwargs["mm_token_type_ids"] = mm_token_type_ids
            position_ids, rope_deltas = get_rope_index(**rope_kwargs)
            if hasattr(backbone, "rope_deltas"):
                backbone.rope_deltas = rope_deltas
        if position_ids is None:
            return self._fallback_position_ids(attention_mask)
        return position_ids

    @staticmethod
    def _cache_layers(cache: Any) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        layers = getattr(cache, "layers", None)
        if layers is not None:
            keys = tuple((layer.keys for layer in layers))
            values = tuple((layer.values for layer in layers))
            return (keys, values)
        key_cache = getattr(cache, "key_cache", None)
        value_cache = getattr(cache, "value_cache", None)
        if key_cache is not None and value_cache is not None:
            return (tuple(key_cache), tuple(value_cache))
        try:
            entries = list(cache)
        except TypeError as exc:
            raise TypeError("Unsupported Transformers cache object for native Qwen K/V") from exc
        return (tuple((entry[0] for entry in entries)), tuple((entry[1] for entry in entries)))
