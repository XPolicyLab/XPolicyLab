"""Layer-wise context projector, state encoder, and flow-matching action head."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Beta

from .config import ActionExpertConfig
from .dit import DiT


@dataclass
class FastTokens:
    tokens: torch.Tensor
    token_valid: torch.Tensor
    time_range: torch.Tensor
    token_type: torch.Tensor

    def repeat_interleave(self, repeats: int) -> "FastTokens":
        if repeats == 1:
            return self
        return FastTokens(
            tokens=self.tokens.repeat_interleave(repeats, dim=0),
            token_valid=self.token_valid.repeat_interleave(repeats, dim=0),
            time_range=self.time_range.repeat_interleave(repeats, dim=0),
            token_type=self.token_type.repeat_interleave(repeats, dim=0),
        )


@dataclass
class TaskContext:
    layer_features: list[torch.Tensor | None]
    attention_mask: torch.Tensor

    def repeat_interleave(self, repeats: int) -> "TaskContext":
        if repeats == 1:
            return self
        return TaskContext(
            layer_features=[
                None if feat is None else feat.repeat_interleave(repeats, dim=0) for feat in self.layer_features
            ],
            attention_mask=self.attention_mask.repeat_interleave(repeats, dim=0),
        )


def sinusoidal_features(values: torch.Tensor, width: int) -> torch.Tensor:
    """Compute fp32 sinusoidal features [..., width] with sines followed by cosines."""
    half = width // 2
    log_step = torch.log(torch.tensor(10000.0)) / half
    inv_freq = (-torch.arange(half, dtype=torch.float, device=values.device) * log_step).exp()
    angles = values.float()[..., None] * inv_freq
    return torch.cat((angles.sin(), angles.cos()), dim=-1)


class MLP(nn.Module):
    """Two-layer MLP with ReLU activation."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer2(torch.relu(self.layer1(x)))


class ActionEncoder(nn.Module):
    """Encode noisy action chunk [B, H, A] and denoising timestep [B] into [B, H, D]."""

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


class FastTimeEmbedding(nn.Module):
    """Encode relative timestamp intervals [B, K, 2] into [B, K, D]."""

    def __init__(self, dit_hidden_dim: int) -> None:
        super().__init__()
        self.projection = MLP(input_dim=128, hidden_dim=dit_hidden_dim, output_dim=dit_hidden_dim)

    def forward(self, time_range: torch.Tensor) -> torch.Tensor:
        phase = time_range.float() * (2.0 * torch.pi * 1000.0)
        features = sinusoidal_features(phase, 64).flatten(start_dim=-2)
        return self.projection(features.to(self.projection.layer1.weight.dtype))


class StateEncoder(nn.Module):
    """Encode proprioceptive state window [B, W, S] into fast tokens [B, W, D]."""

    def __init__(self, state_dim: int, dit_hidden_dim: int, hidden_dim: int = 1024, token_type: int = 0) -> None:
        super().__init__()
        self.token_type = token_type
        self.layer1 = nn.Linear(state_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, dit_hidden_dim)

    def forward(self, state: torch.Tensor, relative_time: torch.Tensor, valid: torch.Tensor) -> FastTokens:
        tokens = self.layer2(F.relu(self.layer1(state)))
        time_range = relative_time[..., None].expand(-1, -1, 2)
        token_type = torch.full(tokens.shape[:2], self.token_type, dtype=torch.long, device=tokens.device)
        return FastTokens(tokens=tokens, token_valid=valid, time_range=time_range, token_type=token_type)


def build_layer_map(
    num_dit_layers: int,
    interleave_self_attention: bool,
    layer_map: tuple[int, ...],
) -> list[int | None]:
    """Expand cross-attention layer indices across all DiT blocks (None for self-attention blocks)."""
    cross_blocks = [i for i in range(num_dit_layers) if not (interleave_self_attention and i % 2 == 1)]
    if len(layer_map) != len(cross_blocks):
        raise ValueError(f"layer_map length {len(layer_map)} does not match {len(cross_blocks)} cross-attention blocks")
    block_to_layer: list[int | None] = [None] * num_dit_layers
    for block_idx, vlm_layer in zip(cross_blocks, layer_map, strict=True):
        block_to_layer[block_idx] = int(vlm_layer)
    return block_to_layer


class LayerwiseProjector(nn.ModuleList):
    """Per-block LayerNorm + Linear projection from VLM hidden width to DiT hidden width."""

    def __init__(self, block_to_layer: list[int | None], vlm_hidden_dim: int, dit_hidden_dim: int) -> None:
        super().__init__(
            (
                nn.Identity()
                if layer is None or vlm_hidden_dim == dit_hidden_dim
                else nn.Sequential(nn.LayerNorm(vlm_hidden_dim), nn.Linear(vlm_hidden_dim, dit_hidden_dim))
            )
            for layer in block_to_layer
        )
        self.layer_map = block_to_layer

    def forward(self, hidden_states: tuple[torch.Tensor, ...]) -> list[torch.Tensor | None]:
        return [
            None if layer is None else proj(hidden_states[layer])
            for proj, layer in zip(self, self.layer_map, strict=True)
        ]


class LayerwiseFlowMatchingHead(nn.Module):
    """Flow-matching action expert supporting velocity MSE training and Euler denoising inference."""

    def __init__(
        self,
        expert_cfg: ActionExpertConfig,
        action_dim: int,
        action_horizon: int,
        dit_hidden_dim: int,
        num_inference_timesteps: int,
        num_timestep_buckets: int,
        strict_dim_mask: bool,
    ) -> None:
        super().__init__()
        self.action_dim = int(action_dim)
        self.action_horizon = int(action_horizon)
        self.num_inference_timesteps = int(num_inference_timesteps)
        self.num_timestep_buckets = int(num_timestep_buckets)
        self.strict_dim_mask = bool(strict_dim_mask)
        self.noise_s = float(expert_cfg.noise_s)
        self.noise_tau = str(expert_cfg.noise_tau)
        self._beta_dist = Beta(float(expert_cfg.noise_beta_alpha), float(expert_cfg.noise_beta_beta))

        self.model = DiT(
            num_attention_heads=dit_hidden_dim // expert_cfg.attention_head_dim,
            attention_head_dim=expert_cfg.attention_head_dim,
            num_layers=expert_cfg.num_layers,
            dropout=expert_cfg.dropout,
            attention_bias=expert_cfg.attention_bias,
            activation_fn=expert_cfg.activation_fn,
            norm_type=expert_cfg.norm_type,
            norm_elementwise_affine=expert_cfg.norm_elementwise_affine,
            norm_eps=expert_cfg.norm_eps,
            final_dropout=expert_cfg.final_dropout,
            positional_embeddings=expert_cfg.positional_embeddings,
            interleave_self_attention=expert_cfg.interleave_self_attention,
            cross_attention_dim=dit_hidden_dim,
            output_dim=dit_hidden_dim,
        )
        self.action_encoder = ActionEncoder(action_dim=self.action_dim, hidden_size=dit_hidden_dim)
        self.action_decoder = MLP(
            input_dim=dit_hidden_dim,
            hidden_dim=expert_cfg.decoder_hidden_dim,
            output_dim=self.action_dim,
        )
        self.future_tokens = nn.Embedding(expert_cfg.num_target_vision_tokens, dit_hidden_dim)
        nn.init.normal_(self.future_tokens.weight, mean=0.0, std=0.02)
        self.position_embedding = (
            nn.Embedding(expert_cfg.max_seq_len, dit_hidden_dim) if expert_cfg.add_pos_embed else None
        )
        if self.position_embedding is not None:
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)
        self.fast_type_embedding = nn.Embedding(1, dit_hidden_dim)
        nn.init.normal_(self.fast_type_embedding.weight, mean=0.0, std=0.02)
        self.fast_time_embedding = FastTimeEmbedding(dit_hidden_dim)

    def _fast_part(self, fast_tokens: FastTokens) -> torch.Tensor:
        return (
            fast_tokens.tokens
            + self.fast_type_embedding(fast_tokens.token_type)
            + self.fast_time_embedding(fast_tokens.time_range)
        )

    def _sample_tau(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.noise_tau != "gr00t":
            raise ValueError(f"Unsupported noise_tau={self.noise_tau!r}; expected 'gr00t'")
        u = self._beta_dist.sample([batch_size]).to(device=device, dtype=dtype)
        return ((self.noise_s - u) / self.noise_s).clamp(0.0, 1.0 - 1e-6)

    def _strict_dims(self, action_mask: torch.Tensor | None) -> torch.Tensor | None:
        if not self.strict_dim_mask or action_mask is None:
            return None
        return action_mask.any(dim=1, keepdim=True)

    def _predict_velocity(
        self,
        context: TaskContext,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor,
        fast_tokens: FastTokens | None,
    ) -> torch.Tensor:
        batch_size = noisy_actions.shape[0]
        horizon = noisy_actions.shape[1]

        action_tokens = self.action_encoder(noisy_actions, timestep)
        if self.position_embedding is not None:
            action_tokens = action_tokens + self.position_embedding.weight[:horizon]

        future = self.future_tokens.weight.unsqueeze(0).expand(batch_size, -1, -1)
        parts: list[torch.Tensor] = []
        if fast_tokens is not None:
            parts.append(self._fast_part(fast_tokens))
        parts.append(future)
        parts.append(action_tokens)
        sequence = torch.cat(parts, dim=1)

        self_attention_mask = None
        if fast_tokens is not None:
            num_fast = fast_tokens.token_valid.shape[1]
            tail_valid = torch.ones(batch_size, sequence.shape[1] - num_fast, dtype=torch.bool, device=sequence.device)
            self_attention_mask = torch.cat((fast_tokens.token_valid, tail_valid), dim=1)

        hidden = self.model(
            hidden_states=sequence,
            encoder_hidden_states=context.layer_features,
            timestep=timestep,
            encoder_attention_mask=context.attention_mask,
            self_attention_mask=self_attention_mask,
            return_pre_output=True,
        )
        return self.action_decoder(hidden[:, -horizon:])

    def compute_loss(
        self,
        context: TaskContext,
        actions: torch.Tensor,
        fast_tokens: FastTokens | None = None,
        action_mask: torch.Tensor | None = None,
        draws: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Compute conditional flow-matching velocity MSE loss over valid masked entries."""
        if draws is None:
            noise = torch.randn_like(actions)
            tau = self._sample_tau(actions.shape[0], actions.device, actions.dtype)
        else:
            noise, tau = draws

        noisy_actions = (1.0 - tau[:, None, None]) * noise + tau[:, None, None] * actions
        velocity = actions - noise
        dims = self._strict_dims(action_mask)
        if dims is not None:
            noisy_actions = noisy_actions.masked_fill(~dims, 0.0)

        timestep = (tau * self.num_timestep_buckets).long()
        pred_velocity = self._predict_velocity(context, noisy_actions, timestep, fast_tokens)
        if dims is not None:
            pred_velocity = pred_velocity.masked_fill(~dims, 0.0)

        error = (pred_velocity - velocity) ** 2
        if action_mask is None:
            return error.mean()
        valid = action_mask.to(dtype=error.dtype)
        return (error * valid).sum() / valid.sum().clamp_min(1.0)

    @torch.no_grad()
    def sample(
        self,
        context: TaskContext,
        fast_tokens: FastTokens | None = None,
        noise: torch.Tensor | None = None,
        action_dim_mask: torch.Tensor | None = None,
        num_steps: int | None = None,
    ) -> torch.Tensor:
        """Euler-integrate from tau=0 (noise) to tau=1 (action chunk)."""
        first_feature = next(f for f in context.layer_features if f is not None)
        batch_size, device, dtype = first_feature.shape[0], first_feature.device, first_feature.dtype
        steps = self.num_inference_timesteps if num_steps is None else int(num_steps)

        actions = (
            torch.randn(batch_size, self.action_horizon, self.action_dim, device=device, dtype=dtype)
            if noise is None
            else noise.to(device=device, dtype=dtype)
        )

        dims = None
        if self.strict_dim_mask:
            if action_dim_mask is None:
                raise ValueError("strict_dim_mask requires action_dim_mask [B, A]")
            dims = torch.as_tensor(action_dim_mask, device=device, dtype=torch.bool)[:, None, :]
            actions = actions.masked_fill(~dims, 0.0)

        dt = 1.0 / steps
        for step in range(steps):
            bucket = int(step / steps * self.num_timestep_buckets)
            timestep = torch.full((batch_size,), bucket, device=device, dtype=torch.long)
            velocity = self._predict_velocity(context, actions, timestep, fast_tokens)
            actions = actions + dt * velocity
            if dims is not None:
                actions = actions.masked_fill(~dims, 0.0)
        return actions
