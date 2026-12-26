"""Layer-wise flow-matching action head for AlphaBrain2_0."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch
from torch import nn
from torch.distributions import Beta

from .dit import DiT


@dataclass
class FastTokens:
    tokens: torch.Tensor       # [B, K, D]
    token_valid: torch.Tensor  # [B, K] bool
    time_range: torch.Tensor   # [B, K, 2] float
    token_type: torch.Tensor   # [B, K] long

    def repeat_batch(self, k: int) -> "FastTokens":
        return FastTokens(
            tokens=self.tokens.repeat(k, 1, 1),
            token_valid=self.token_valid.repeat(k, 1),
            time_range=self.time_range.repeat(k, 1, 1),
            token_type=self.token_type.repeat(k, 1),
        )


@dataclass
class TaskContext:
    layer_features: list[torch.Tensor | None]
    attention_mask: torch.Tensor
    time_condition: torch.Tensor | None = None

    def repeat_batch(self, k: int) -> "TaskContext":
        return TaskContext(
            layer_features=[None if f is None else f.repeat(k, 1, 1) for f in self.layer_features],
            attention_mask=self.attention_mask.repeat(k, 1),
            time_condition=None if self.time_condition is None else self.time_condition.repeat(k, 1),
        )


def sinusoidal_features(values: torch.Tensor, width: int) -> torch.Tensor:
    half = width // 2
    log_step = torch.log(torch.tensor(10000.0)) / half
    inv_freq = (-torch.arange(half, dtype=torch.float32, device=values.device) * log_step).exp()
    angles = values.float()[..., None] * inv_freq
    return torch.cat((angles.sin(), angles.cos()), dim=-1)


class ActionEncoder(nn.Module):
    def __init__(self, action_dim: int, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.layer1 = nn.Linear(action_dim, hidden_size)
        self.layer2 = nn.Linear(2 * hidden_size, hidden_size)
        self.layer3 = nn.Linear(hidden_size, hidden_size)

    def forward(self, actions: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        row_emb = self.layer1(actions)
        row_time = timesteps.unsqueeze(1).expand(-1, actions.shape[1])
        time_emb = sinusoidal_features(row_time, self.hidden_size).to(row_emb.dtype)
        mixed = self.layer2(torch.cat((row_emb, time_emb), dim=-1))
        return self.layer3(mixed * torch.sigmoid(mixed))


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer2(torch.relu(self.layer1(x)))


class FastTimeEmbedding(nn.Module):
    def __init__(self, dit_hidden_dim: int) -> None:
        super().__init__()
        self.projection = MLP(input_dim=128, hidden_dim=dit_hidden_dim, output_dim=dit_hidden_dim)

    def forward(self, time_range: torch.Tensor) -> torch.Tensor:
        phase = time_range.float() * (2.0 * torch.pi * 1000.0)
        features = sinusoidal_features(phase, 64).flatten(start_dim=-2)
        return self.projection(features.to(self.projection.layer1.weight.dtype))


class LayerwiseFlowMatchingHead(nn.Module):
    """Flow-matching action expert reading per-block projected VLM features and fast state tokens."""

    def __init__(
        self,
        action_cfg: dict[str, Any],
        dit_hidden_dim: int,
        fast_token_types: Sequence[str] = ("state",),
    ) -> None:
        super().__init__()
        dit_cfg = action_cfg["diffusion_model_cfg"]
        self.action_dim = int(action_cfg["action_dim"])
        self.action_horizon = int(action_cfg["action_horizon"])
        self.num_inference_timesteps = int(action_cfg["num_inference_timesteps"])
        self.num_timestep_buckets = int(action_cfg.get("num_timestep_buckets", 1000))
        self.noise_s = float(action_cfg.get("noise_s", 0.999))
        self.strict_dim_mask = bool(action_cfg.get("strict_dim_mask", True))
        self.gripper_slots = tuple(int(i) for i in action_cfg.get("gripper_slots", (16, 45)))
        self.gripper_weight = float(action_cfg.get("gripper_weight", 2.0))

        self.model = DiT(
            num_attention_heads=dit_hidden_dim // int(dit_cfg["attention_head_dim"]),
            attention_head_dim=int(dit_cfg["attention_head_dim"]),
            num_layers=int(dit_cfg["num_layers"]),
            dropout=float(dit_cfg.get("dropout", 0.2)),
            final_dropout=bool(dit_cfg.get("final_dropout", True)),
            norm_type=str(dit_cfg["norm_type"]),
            positional_embeddings=dit_cfg.get("positional_embeddings"),
            interleave_self_attention=bool(dit_cfg["interleave_self_attention"]),
            cross_attention_dim=dit_hidden_dim,
            output_dim=dit_hidden_dim,
        )
        self.action_encoder = ActionEncoder(action_dim=self.action_dim, hidden_size=dit_hidden_dim)
        self.action_decoder = MLP(input_dim=dit_hidden_dim, hidden_dim=1024, output_dim=self.action_dim)
        self.future_tokens = nn.Embedding(int(action_cfg.get("num_future_tokens", 32)), dit_hidden_dim)
        nn.init.normal_(self.future_tokens.weight, mean=0.0, std=0.02)
        self.position_embedding = None
        if action_cfg.get("add_pos_embed", True):
            self.position_embedding = nn.Embedding(self.action_horizon, dit_hidden_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)
        self.beta_dist = Beta(
            float(action_cfg.get("noise_beta_alpha", 1.5)),
            float(action_cfg.get("noise_beta_beta", 1.0)),
        )
        self.fast_token_types = tuple(fast_token_types)
        if self.fast_token_types:
            self.fast_type_embedding = nn.Embedding(len(self.fast_token_types), dit_hidden_dim)
            nn.init.normal_(self.fast_type_embedding.weight, mean=0.0, std=0.02)
            self.fast_time_embedding = FastTimeEmbedding(dit_hidden_dim)

    def _sample_tau(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        u = self.beta_dist.sample([batch_size]).to(device=device, dtype=dtype)
        return (self.noise_s - u) / self.noise_s

    def _fast_part(self, fast_tokens: FastTokens) -> torch.Tensor:
        return (
            fast_tokens.tokens
            + self.fast_type_embedding(fast_tokens.token_type)
            + self.fast_time_embedding(fast_tokens.time_range)
        )

    def _predict_velocity(
        self,
        context: TaskContext,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor,
        fast_tokens: FastTokens | None,
    ) -> torch.Tensor:
        batch_size, horizon = noisy_actions.shape[:2]
        action_tokens = self.action_encoder(noisy_actions, timestep)
        if self.position_embedding is not None:
            action_tokens = action_tokens + self.position_embedding.weight[:horizon]

        parts = [self.future_tokens.weight.expand(batch_size, -1, -1)]
        if fast_tokens is not None:
            parts.insert(0, self._fast_part(fast_tokens))
        prefix = sum(part.shape[1] for part in parts)
        parts.append(action_tokens)
        sequence = torch.cat(parts, dim=1)

        self_attention_mask = None
        if fast_tokens is not None:
            num_fast = fast_tokens.token_valid.shape[1]
            action_valid = torch.ones(batch_size, sequence.shape[1] - num_fast, dtype=torch.bool, device=sequence.device)
            self_attention_mask = torch.cat((fast_tokens.token_valid, action_valid), dim=1)

        hidden = self.model(
            hidden_states=sequence,
            encoder_hidden_states=context.layer_features,
            timestep=timestep,
            encoder_attention_mask=context.attention_mask,
            self_attention_mask=self_attention_mask,
            time_condition=context.time_condition,
        )
        return self.action_decoder(hidden[:, prefix : prefix + horizon])

    def loss(
        self,
        context: TaskContext,
        actions: torch.Tensor,
        fast_tokens: FastTokens | None = None,
        action_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        noise = torch.randn_like(actions)
        tau = self._sample_tau(actions.shape[0], actions.device, actions.dtype)
        noisy_actions = (1.0 - tau[:, None, None]) * noise + tau[:, None, None] * actions
        velocity = actions - noise
        dims = None
        if self.strict_dim_mask and action_mask is not None:
            dims = action_mask.any(dim=1, keepdim=True)
            noisy_actions = noisy_actions.masked_fill(~dims, 0.0)

        timestep = (tau * self.num_timestep_buckets).long()
        pred_velocity = self._predict_velocity(context, noisy_actions, timestep, fast_tokens)
        if dims is not None:
            pred_velocity = pred_velocity.masked_fill(~dims, 0.0)

        error = (pred_velocity - velocity) ** 2
        if action_mask is None:
            return error.mean()
        valid = error * action_mask
        extra = (self.gripper_weight - 1.0) * valid[..., list(self.gripper_slots)].sum()
        return (valid.sum() + extra) / action_mask.sum().clamp_min(1)

    @torch.no_grad()
    def sample(
        self,
        context: TaskContext,
        fast_tokens: FastTokens | None = None,
        action_dim_mask: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
        num_steps: int | None = None,
    ) -> torch.Tensor:
        steps = self.num_inference_timesteps if num_steps is None else int(num_steps)
        if steps <= 0:
            raise ValueError(f"num_steps must be positive, got {steps}")
        first_feature = next(f for f in context.layer_features if f is not None)
        batch_size = first_feature.shape[0]
        param = next(self.parameters())
        device, dtype = param.device, param.dtype
        aligned_context = TaskContext(
            layer_features=[None if f is None else f.to(device=device, dtype=dtype) for f in context.layer_features],
            attention_mask=context.attention_mask.to(device=device),
            time_condition=(
                None if context.time_condition is None else context.time_condition.to(device=device, dtype=dtype)
            ),
        )
        actions = (
            torch.randn(batch_size, self.action_horizon, self.action_dim, device=device, dtype=dtype)
            if noise is None
            else noise.to(device=device, dtype=dtype)
        )
        dims = None
        if self.strict_dim_mask:
            if action_dim_mask is None:
                raise ValueError("strict_dim_mask requires action_dim_mask [B, A] during sampling")
            dims = torch.as_tensor(action_dim_mask, device=device, dtype=torch.bool)[:, None, :]
            actions = actions.masked_fill(~dims, 0.0)

        dt = 1.0 / steps
        for step in range(steps):
            bucket = int(step / steps * self.num_timestep_buckets)
            timestep = torch.full((batch_size,), bucket, device=device, dtype=torch.long)
            actions = actions + dt * self._predict_velocity(aligned_context, actions, timestep, fast_tokens)
            if dims is not None:
                actions = actions.masked_fill(~dims, 0.0)
        return actions
