# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, 1.0 (the "License");
"""Action diffusion transformer for joint attention with the video branch."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from wax.model.modules.mot_model.dit import (
    DiTBlock,
    modulate,
    precompute_freqs_cis,
    rope_apply,
    sinusoidal_embedding_1d,
)
from wax.model.modules.mot_model.mot import MoTExpertState, MoTLayerIO, MoTTokenLayout
from logging import getLogger

logger = getLogger(__name__)

# Keys that are randomly initialised (NOT transferred from the Wan video expert)
# and therefore excluded from the offline Wan->ActionDiT init payload.
ACTION_BACKBONE_SKIP_PREFIXES = ("action_encoder.", "head.")
ACTION_BACKBONE_META_KEYS = (
    "hidden_dim",
    "ffn_dim",
    "num_layers",
    "num_heads",
    "attn_head_dim",
    "text_dim",
    "freq_dim",
    "eps",
)


class BaseActionDiT(nn.Module):
    """Action diffusion transformer expert implementing the MoT expert protocol."""

    def __init__(
        self,
        hidden_dim: int,
        action_dim: int,
        ffn_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        num_heads: int,
        attn_head_dim: int,
        num_layers: int,
        use_gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.action_dim = action_dim
        self.ffn_dim = ffn_dim
        self.text_dim = text_dim
        self.freq_dim = freq_dim
        self.num_heads = num_heads
        self.attn_head_dim = attn_head_dim
        self.num_layers = num_layers
        self.eps = eps
        self.use_gradient_checkpointing = bool(use_gradient_checkpointing)

        if num_heads <= 0:
            raise ValueError(f"`num_heads` must be > 0, got {num_heads}")
        if attn_head_dim <= 0:
            raise ValueError(f"`attn_head_dim` must be > 0, got {attn_head_dim}")
        if attn_head_dim % 2 != 0:
            raise ValueError(f"`attn_head_dim` must be even for RoPE, got {attn_head_dim}")

        self.attn_hidden_dim = self.num_heads * self.attn_head_dim

        self.action_encoder = nn.Linear(action_dim, hidden_dim)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, hidden_dim * 6))
        self.blocks = nn.ModuleList(
            [DiTBlock(hidden_dim, attn_head_dim, num_heads, ffn_dim, eps) for _ in range(num_layers)]
        )
        self.head = nn.Linear(hidden_dim, action_dim)
        self.freqs = precompute_freqs_cis(attn_head_dim, end=1024)

    # ------------------------------------------------------------------
    # MoTExpertProtocol: capability properties
    # ------------------------------------------------------------------
    @property
    def mot_num_layers(self) -> int:
        return self.num_layers

    @property
    def mot_num_heads(self) -> int:
        return self.num_heads

    @property
    def mot_head_dim(self) -> int:
        return self.attn_head_dim

    @classmethod
    def backbone_key_set(cls, keys) -> set[str]:
        """Keys that are transferred from the Wan video expert (excludes
        ``action_encoder.*`` / ``head.*``)."""
        return {key for key in keys if not any(key.startswith(prefix) for prefix in ACTION_BACKBONE_SKIP_PREFIXES)}

    # ------------------------------------------------------------------
    # MoTExpertProtocol: prepare
    # ------------------------------------------------------------------
    def prepare(
        self,
        action_tokens: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor],
        valid_mask: Optional[torch.Tensor] = None,
    ) -> MoTExpertState:
        """Tokenize raw action tokens into a MoT expert state.

        Args:
            action_tokens: ``[B, S, action_dim]`` (noised action latents).
            timestep: ``[B]`` per-sample timestep.
            context: cross-attention context ``[B, L, text_dim]`` (text/proprio).
            context_mask: ``[B, L]`` bool.
            valid_mask: ``[B, S]`` bool over action tokens (excludes padding).
        """
        if action_tokens.ndim != 3:
            raise ValueError(f"`action_tokens` must be 3D [B, S, action_dim], got {tuple(action_tokens.shape)}")
        if action_tokens.shape[2] != self.action_dim:
            raise ValueError(f"`action_tokens` last dim must be {self.action_dim}, got {action_tokens.shape[2]}")
        if timestep.ndim != 1:
            raise ValueError(f"`timestep` must be 1D [B], got {tuple(timestep.shape)}")
        if context.ndim != 3:
            raise ValueError(f"`context` must be 3D [B, L, D], got {tuple(context.shape)}")
        batch_size = action_tokens.shape[0]
        if context.shape[0] != batch_size:
            raise ValueError(f"Batch mismatch action vs context: {batch_size} vs {context.shape[0]}")
        if timestep.shape[0] not in (1, batch_size):
            raise ValueError(f"`timestep` length must be 1 or batch_size({batch_size}), got {timestep.shape[0]}")
        if timestep.shape[0] == 1 and batch_size > 1:
            if self.training:
                raise ValueError("During training, action timestep length must match batch_size.")
            timestep = timestep.expand(batch_size)

        if context_mask is None:
            context_mask = torch.ones((batch_size, context.shape[1]), dtype=torch.bool, device=context.device)
        else:
            if context_mask.ndim != 2 or context_mask.shape != (batch_size, context.shape[1]):
                got = tuple(context_mask.shape)
                raise ValueError(
                    f"`context_mask` must be [B, L] matching context, got {got} " f"vs {(batch_size, context.shape[1])}"
                )

        seq_len = action_tokens.shape[1]
        if seq_len > self.freqs.shape[0]:
            raise ValueError(f"Action token length {seq_len} exceeds RoPE cache {self.freqs.shape[0]}.")

        t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep))  # [B, D]
        t_mod = self.time_projection(t).unflatten(1, (6, self.hidden_dim))  # [B, 6, D]
        tokens = self.action_encoder(action_tokens)  # [B, S, D]
        context_emb = self.text_embedding(context)  # [B, L, D]
        context_attn_mask = context_mask.unsqueeze(1).expand(-1, seq_len, -1)  # [B, S, L]
        freqs = self.freqs[:seq_len].view(seq_len, 1, -1).to(tokens.device)  # [S, 1, rope_dim]

        if valid_mask is None:
            valid_mask = torch.ones((batch_size, seq_len), dtype=torch.bool, device=tokens.device)
        layout = MoTTokenLayout(
            groups={"action": valid_mask.to(tokens.device)},
            frame_ids=None,
            valid_mask=valid_mask.to(tokens.device),
        )
        payload = {
            "t_mod": t_mod,
            "context": context_emb,
            "context_mask": context_attn_mask,
            "freqs": freqs,
        }
        return MoTExpertState(tokens=tokens, layout=layout, payload=payload)

    # ------------------------------------------------------------------
    # MoTExpertProtocol: mot_layer_qkv
    # ------------------------------------------------------------------
    def mot_layer_qkv(self, layer_idx: int, state: MoTExpertState) -> MoTLayerIO:
        block = self.blocks[layer_idx]
        x = state.tokens
        t_mod = state.payload["t_mod"]
        freqs = state.payload["freqs"]

        # Modulation is shared across sequence positions.
        modulation = block.modulation.to(dtype=t_mod.dtype, device=t_mod.device)
        if t_mod.ndim == 4:
            # WAX's observed state token has diffusion timestep zero while
            # future action tokens retain their sampled diffusion timestep.
            parts = (modulation.unsqueeze(1) + t_mod).chunk(6, dim=2)
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (p.squeeze(2) for p in parts)
        else:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (modulation + t_mod).chunk(6, dim=1)
        attn_input = modulate(block.norm1(x), shift_msa, scale_msa)

        q = block.self_attn.norm_q(block.self_attn.q(attn_input))  # [B,S,H*Dh]
        k = block.self_attn.norm_k(block.self_attn.k(attn_input))
        v = block.self_attn.v(attn_input)
        q = rope_apply(q, freqs, self.num_heads)
        k = rope_apply(k, freqs, self.num_heads)
        B, S = q.shape[0], q.shape[1]
        q = q.view(B, S, self.num_heads, self.attn_head_dim).permute(0, 2, 1, 3).contiguous()
        k = k.view(B, S, self.num_heads, self.attn_head_dim).permute(0, 2, 1, 3).contiguous()
        v = v.view(B, S, self.num_heads, self.attn_head_dim).permute(0, 2, 1, 3).contiguous()

        layer_payload = {
            "gate_msa": gate_msa,
            "shift_mlp": shift_mlp,
            "scale_mlp": scale_mlp,
            "gate_mlp": gate_mlp,
            "context": state.payload["context"],
            "context_mask": state.payload["context_mask"],
        }
        return MoTLayerIO(q=q, k=k, v=v, residual=x, payload=layer_payload)

    # ------------------------------------------------------------------
    # MoTExpertProtocol: mot_layer_post_attention
    # ------------------------------------------------------------------
    def mot_layer_post_attention(
        self,
        layer_idx: int,
        attention_output: torch.Tensor,
        layer_io: MoTLayerIO,
        state: MoTExpertState,
    ) -> MoTExpertState:
        block = self.blocks[layer_idx]
        B, H, S, Dh = attention_output.shape
        mixed_flat = attention_output.permute(0, 2, 1, 3).reshape(B, S, H * Dh)

        p = layer_io.payload
        x = layer_io.residual + p["gate_msa"] * block.self_attn.o(mixed_flat)
        x = x + block.cross_attn(block.norm3(x), p["context"], ctx_mask=p["context_mask"])
        mlp_input = modulate(block.norm2(x), p["shift_mlp"], p["scale_mlp"])
        x = x + p["gate_mlp"] * block.ffn(mlp_input)
        return MoTExpertState(tokens=x, layout=state.layout, payload=state.payload)

    # ------------------------------------------------------------------
    # MoTExpertProtocol: mot_finalize
    # ------------------------------------------------------------------
    def mot_finalize(self, state: MoTExpertState) -> torch.Tensor:
        return self.head(state.tokens)  # [B, S, action_dim]

    # ------------------------------------------------------------------
    # Standalone action forward pass.
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Init payload loader (offline Wan->ActionDiT interpolation, strict load)
    # ------------------------------------------------------------------




# ============================================================================
# Convenience constructor
# ============================================================================
