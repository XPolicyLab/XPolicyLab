"""Diffusion Transformer (DiT) backbone for the flow-matching action expert."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from diffusers.models.attention import Attention, FeedForward
from diffusers.models.embeddings import SinusoidalPositionalEmbedding, TimestepEmbedding, Timesteps
from torch import nn


class DenoiseTimeEmbedding(nn.Module):
    """Map discrete denoising timesteps [B] to embedding vectors [B, D]."""

    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=1)
        self.timestep_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)

    def forward(self, step: torch.Tensor) -> torch.Tensor:
        weight_dtype = self.timestep_embedder.linear_1.weight.dtype
        channels = self.time_proj(step).to(weight_dtype)
        return self.timestep_embedder(channels)


class TimeModulatedNorm(nn.Module):
    """LayerNorm with AdaLN scale/shift predicted from the denoising time embedding."""

    def __init__(self, embedding_dim: int, norm_elementwise_affine: bool = False, norm_eps: float = 1e-5) -> None:
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, embedding_dim * 2)
        self.norm = nn.LayerNorm(embedding_dim, norm_eps, norm_elementwise_affine)

    def forward(self, hidden: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        gain, bias = self.linear(self.silu(time_emb)).chunk(2, dim=1)
        return self.norm(hidden) * (1 + gain[:, None]) + bias[:, None]


class DiTBlock(nn.Module):
    """Single DiT block: AdaLN + cross/self-attention + LayerNorm + FeedForward."""

    def __init__(
        self,
        width: int,
        heads: int,
        head_dim: int,
        dropout: float = 0.0,
        context_dim: int | None = None,
        activation_fn: str = "gelu-approximate",
        attention_bias: bool = True,
        upcast_attention: bool = False,
        norm_elementwise_affine: bool = False,
        norm_type: str = "ada_norm",
        norm_eps: float = 1e-5,
        final_dropout: bool = True,
        positional_embeddings: str | None = None,
        max_positions: int | None = 512,
    ) -> None:
        super().__init__()
        self.time_modulated = norm_type == "ada_norm"
        self.pos_embed = (
            SinusoidalPositionalEmbedding(width, max_seq_length=max_positions)
            if positional_embeddings == "sinusoidal"
            else None
        )
        self.norm1 = (
            TimeModulatedNorm(width, norm_elementwise_affine=norm_elementwise_affine, norm_eps=norm_eps)
            if self.time_modulated
            else nn.LayerNorm(width, elementwise_affine=norm_elementwise_affine, eps=norm_eps)
        )
        self.attn1 = Attention(
            query_dim=width,
            cross_attention_dim=context_dim,
            heads=heads,
            dim_head=head_dim,
            dropout=dropout,
            bias=attention_bias,
            upcast_attention=upcast_attention,
        )
        self.norm3 = nn.LayerNorm(width, norm_eps, norm_elementwise_affine)
        self.ff = FeedForward(width, dropout=dropout, activation_fn=activation_fn, final_dropout=final_dropout)
        self.final_dropout = nn.Dropout(dropout) if final_dropout else None

    def forward(
        self,
        hidden_states: torch.Tensor,
        time_emb: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        normed = self.norm1(hidden_states, time_emb) if self.time_modulated else self.norm1(hidden_states)
        if self.pos_embed is not None:
            normed = self.pos_embed(normed)
        update = self.attn1(
            normed,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=encoder_attention_mask,
        )
        if self.final_dropout is not None:
            update = self.final_dropout(update)
        residual = update + hidden_states
        return self.ff(self.norm3(residual)) + residual


class DiT(nn.Module):
    """Stack of alternating cross-attention and self-attention DiT blocks."""

    def __init__(
        self,
        num_attention_heads: int = 16,
        attention_head_dim: int = 64,
        output_dim: int = 1024,
        num_layers: int = 16,
        dropout: float = 0.2,
        attention_bias: bool = True,
        activation_fn: str = "gelu-approximate",
        upcast_attention: bool = False,
        norm_type: str = "ada_norm",
        norm_elementwise_affine: bool = False,
        norm_eps: float = 1e-5,
        max_num_positional_embeddings: int = 512,
        final_dropout: bool = True,
        positional_embeddings: str | None = None,
        interleave_self_attention: bool = True,
        cross_attention_dim: int | None = 1024,
    ) -> None:
        super().__init__()
        self.interleave_self_attention = interleave_self_attention
        self.inner_dim = num_attention_heads * attention_head_dim
        self.timestep_encoder = DenoiseTimeEmbedding(embedding_dim=self.inner_dim)
        block_kwargs = dict(
            dropout=dropout,
            activation_fn=activation_fn,
            attention_bias=attention_bias,
            upcast_attention=upcast_attention,
            norm_type=norm_type,
            norm_elementwise_affine=norm_elementwise_affine,
            norm_eps=norm_eps,
            positional_embeddings=positional_embeddings,
            max_positions=max_num_positional_embeddings,
            final_dropout=final_dropout,
        )
        self.transformer_blocks = nn.ModuleList(
            DiTBlock(
                self.inner_dim,
                num_attention_heads,
                attention_head_dim,
                context_dim=None if self.is_self_attention_block(idx) else cross_attention_dim,
                **block_kwargs,
            )
            for idx in range(num_layers)
        )
        self.norm_out = nn.LayerNorm(self.inner_dim, elementwise_affine=False, eps=1e-6)
        self.proj_out_1 = nn.Linear(self.inner_dim, 2 * self.inner_dim)
        self.proj_out_2 = nn.Linear(self.inner_dim, output_dim)

    def is_self_attention_block(self, idx: int) -> bool:
        return self.interleave_self_attention and idx % 2 == 1

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: list[torch.Tensor | None],
        timestep: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None = None,
        self_attention_mask: torch.Tensor | None = None,
        return_pre_output: bool = True,
    ) -> torch.Tensor:
        time_emb = self.timestep_encoder(timestep)
        states = hidden_states.contiguous()
        for idx, block in enumerate(self.transformer_blocks):
            if self.is_self_attention_block(idx):
                states = block(states, time_emb, encoder_attention_mask=self_attention_mask)
            else:
                context = encoder_hidden_states[idx]
                assert context is not None
                states = block(
                    states,
                    time_emb,
                    encoder_hidden_states=context.contiguous(),
                    encoder_attention_mask=encoder_attention_mask,
                )
        if not return_pre_output:
            out_bias, out_gain = self.proj_out_1(F.silu(time_emb)).chunk(2, dim=1)
            states = self.proj_out_2(self.norm_out(states) * (1 + out_gain[:, None]) + out_bias[:, None])
        return states
