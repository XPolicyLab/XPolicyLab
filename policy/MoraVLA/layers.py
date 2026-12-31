from __future__ import annotations

import math

import torch
import torch.nn as nn


def qwen35_layer_block_type(layer: nn.Module) -> str:
    block_type = getattr(layer, "block_type", None) or getattr(layer, "layer_type", None)
    if block_type in {"linear_attention", "full_attention"}:
        return str(block_type)
    if isinstance(getattr(layer, "linear_attn", None), nn.Module):
        return "linear_attention"
    if isinstance(getattr(layer, "self_attn", None), nn.Module):
        return "full_attention"
    raise ValueError(f"{type(layer).__name__} has neither linear_attn nor self_attn")


def create_sinusoidal_pos_embedding(
    time_tensor: torch.Tensor,
    dimension: int,
    min_period: float = 4e-3,
    max_period: float = 4.0,
) -> torch.Tensor:
    if time_tensor.ndim == 0:
        raise ValueError("time_tensor must have at least one dimension")
    if dimension % 2:
        raise ValueError("sinusoidal embedding dimension must be even")
    device = time_tensor.device
    work_dtype = torch.float32 if device.type == "cpu" else torch.float64
    fraction = torch.linspace(0.0, 1.0, dimension // 2, device=device, dtype=work_dtype)
    period = min_period * (max_period / min_period) ** fraction
    frequencies = 2.0 * math.pi / period
    original_shape = time_tensor.shape
    time_flat = time_tensor.reshape(-1)
    values = frequencies[None] * time_flat.to(work_dtype)[:, None]
    embedding = torch.cat((values.sin(), values.cos()), dim=-1)
    return embedding.reshape(*original_shape, dimension)


class AdaRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float, cond_dim: int):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.eps = float(eps)
        self.cond_dim = int(cond_dim)
        self.condition_proj = nn.Linear(self.cond_dim, self.hidden_size * 3)
        nn.init.zeros_(self.condition_proj.weight)
        self.use_fused: bool = False

    def _project_condition(
        self,
        condition: torch.Tensor,
        batch_size: int,
        token_count: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        if condition.ndim not in (2, 3) or condition.shape[-1] != self.cond_dim:
            raise ValueError(
                f"expected condition [B, {self.cond_dim}] or [B, L, {self.cond_dim}], got {tuple(condition.shape)}"
            )
        if condition.shape[0] != batch_size:
            raise ValueError("condition batch dimension must match hidden_states")
        grouped = condition.ndim == 3 and condition.shape[1] != token_count
        if grouped and token_count % condition.shape[1]:
            raise ValueError(
                "tokenwise condition length must match hidden_states, or divide it "
                f"evenly to broadcast one condition row per group of tokens, got "
                f"condition length {condition.shape[1]} and {token_count} tokens"
            )
        projected = self.condition_proj(condition.to(dtype=self.condition_proj.weight.dtype))
        if condition.ndim == 2:
            projected = projected.unsqueeze(1)
        scale, shift, gate = projected.chunk(3, dim=-1)
        return scale, shift, gate, grouped

    @staticmethod
    def _format_gate(
        gate: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        grouped: bool,
        compact_gate: bool,
        input_dtype: torch.dtype,
    ) -> torch.Tensor:
        if not grouped:
            return gate.to(input_dtype)
        compact = gate[:, :, None].to(input_dtype)
        if compact_gate:
            return compact
        tokens_per_group = hidden_states.shape[1] // gate.shape[1]
        return compact.expand(-1, -1, tokens_per_group, -1).reshape_as(hidden_states)

    def forward(
        self,
        hidden_states: torch.Tensor,
        condition: torch.Tensor | None = None,
        *,
        compact_gate: bool = False,
    ):
        input_dtype = hidden_states.dtype
        if condition is None:
            values = hidden_states.float()
            values = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + self.eps)
            return values.to(input_dtype), None
        scale, shift, gate, grouped = self._project_condition(condition, hidden_states.shape[0], hidden_states.shape[1])
        values = hidden_states.float()
        values = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + self.eps)
        if grouped:
            groups = scale.shape[1]
            tokens_per_group = hidden_states.shape[1] // groups
            values = values.reshape(values.shape[0], groups, tokens_per_group, values.shape[-1])
            values = values * (1 + scale[:, :, None]) + shift[:, :, None]
            values = values.reshape_as(hidden_states)
        else:
            values = values * (1 + scale) + shift
        normalized = values.to(input_dtype)
        return normalized, self._format_gate(
            gate, hidden_states, grouped=grouped, compact_gate=compact_gate, input_dtype=input_dtype
        )

    def forward_with_residual_gate(
        self,
        residual: torch.Tensor,
        update: torch.Tensor,
        prev_gate: torch.Tensor | None,
        condition: torch.Tensor | None,
        *,
        compact_gate: bool = False,
    ):
        new_res = residual + (apply_adarms_gate(update, prev_gate) if prev_gate is not None else update)
        normalized, next_gate = AdaRMSNorm.forward(self, new_res, condition, compact_gate=compact_gate)
        return new_res, normalized, next_gate


def apply_adarms_gate(hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    if gate.ndim == 4:
        groups, tokens_per_group = gate.shape[1], hidden_states.shape[1] // gate.shape[1]
        if hidden_states.shape[1] % groups:
            raise ValueError("hidden_states token length must be divisible by gate groups")
        grouped_hidden = hidden_states.reshape(
            hidden_states.shape[0], groups, tokens_per_group, hidden_states.shape[-1]
        )
        return (grouped_hidden * gate).reshape_as(hidden_states)
    return hidden_states * gate


def residual_add_adarms_gate(
    residual: torch.Tensor,
    update: torch.Tensor,
    gate: torch.Tensor | None,
) -> torch.Tensor:
    if gate is None:
        return residual + update
    return residual + apply_adarms_gate(update, gate)


class AdaRMSDecoderLayer(nn.Module):
    def __init__(self, source_layer: nn.Module, config):
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.block_type = qwen35_layer_block_type(source_layer)
        self.self_attn = getattr(source_layer, "self_attn", None)
        self.linear_attn = getattr(source_layer, "linear_attn", None)
        if self.block_type == "full_attention" and self.self_attn is None:
            raise ValueError("full_attention action layer is missing self_attn")
        if self.block_type == "linear_attention" and self.linear_attn is None:
            raise ValueError("linear_attention action layer is missing linear_attn")
        self.mlp = source_layer.mlp
        self.input_layernorm = AdaRMSNorm(self.hidden_size, config.eps, config.cond_dim)
        self.post_attention_layernorm = AdaRMSNorm(self.hidden_size, config.eps, config.cond_dim)
        self._condition = None

    def set_condition(self, condition):
        self._condition = condition


class AdaRMSFinalNorm(AdaRMSNorm):
    def __init__(self, config):
        super().__init__(config.hidden_size, config.eps, config.cond_dim)
        self._condition = None

    def set_condition(self, condition):
        self._condition = condition

    def forward(self, hidden_states, condition=None):
        if condition is None:
            condition = self._condition
        return super().forward(hidden_states, condition, compact_gate=True)[0]

    def forward_with_residual_gate(self, residual, update, prev_gate, condition=None):
        if condition is None:
            condition = self._condition
        return super().forward_with_residual_gate(residual, update, prev_gate, condition, compact_gate=True)[1]


class StateActionEmbedding(nn.Module):
    def __init__(
        self,
        chunk_size: int,
        hidden_size: int,
        num_action_slots: int = 1,
        action_slot_dim: int | None = None,
        min_period: float = 4e-3,
        max_period: float = 4.0,
    ):
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.hidden_size = int(hidden_size)
        self.num_action_slots = int(num_action_slots)
        self.action_slot_dim = int(action_slot_dim) if action_slot_dim is not None else None
        self.min_period = float(min_period)
        self.max_period = float(max_period)

        if self.num_action_slots < 1:
            raise ValueError("num_action_slots must be positive")
        if self.num_action_slots > 1 and (self.action_slot_dim is None or self.action_slot_dim < 1):
            raise ValueError("action_slot_dim must be positive when num_action_slots > 1")

        if self.num_action_slots > 1:
            self.slot_embedding = nn.Parameter(torch.zeros(self.num_action_slots, self.hidden_size))
            nn.init.normal_(self.slot_embedding, mean=0.0, std=self.hidden_size**-0.5)
        else:
            self.slot_embedding = None

    def forward(self, state, noisy_actions, timestep, *, state_proj, action_in_proj, time_mlp):
        state_emb = state_proj(state.to(dtype=state_proj.weight.dtype)).unsqueeze(1)

        if self.num_action_slots > 1:
            expected_dim = self.num_action_slots * self.action_slot_dim
            if noisy_actions.shape[-1] != expected_dim:
                raise ValueError(
                    f"noisy_actions last dimension must equal num_action_slots * action_slot_dim, "
                    f"got {noisy_actions.shape[-1]} != {expected_dim}"
                )

            batch_size, T, _ = noisy_actions.shape
            noisy_actions = noisy_actions.reshape(batch_size, T, self.num_action_slots, self.action_slot_dim)

            action_emb = action_in_proj(noisy_actions.to(dtype=action_in_proj.weight.dtype))

            if self.slot_embedding is not None:
                action_emb = action_emb + self.slot_embedding.to(dtype=action_emb.dtype)[None, None, :, :]

            action_emb = action_emb.reshape(batch_size, T * self.num_action_slots, self.hidden_size)
        else:
            action_emb = action_in_proj(noisy_actions.to(dtype=action_in_proj.weight.dtype))

        time_emb = create_sinusoidal_pos_embedding(timestep, action_emb.shape[-1], self.min_period, self.max_period).to(
            dtype=timestep.dtype
        )
        condition = time_mlp(time_emb)

        embeddings = torch.cat((state_emb, action_emb), dim=1)

        batch = state.shape[0]
        pad = torch.ones(batch, embeddings.shape[1], dtype=torch.bool, device=state.device)
        att = torch.tensor(
            [1, 1] + [0] * (embeddings.shape[1] - 2),
            device=state.device,
            dtype=embeddings.dtype,
        ).expand(batch, -1)

        return embeddings, pad, att, condition
