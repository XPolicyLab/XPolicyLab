"""Bimanual EE-16 Action Diffusion Transformer conditioned via MoT cached video K/V."""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from bagel_robotics.model.video_dit import (
    DiTBlock,
    precompute_freqs_cis,
    sinusoidal_embedding_1d,
)


class ActionDiT(nn.Module):
    """Action Diffusion Transformer expert synchronized layer-for-layer with WanVideoDiT."""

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
        use_video_tokens: bool = False,
        **_: Any,
    ):
        super().__init__()
        if use_video_tokens:
            raise ValueError("`use_video_tokens=True` is unsupported in ActionDiT.")
        if num_heads <= 0:
            raise ValueError(f"`num_heads` must be > 0, got {num_heads}")
        if attn_head_dim <= 0 or attn_head_dim % 2 != 0:
            raise ValueError(f"`attn_head_dim` must be positive and even for RoPE, got {attn_head_dim}")

        self.hidden_dim = hidden_dim
        self.action_dim = action_dim
        self.ffn_dim = ffn_dim
        self.text_dim = text_dim
        self.freq_dim = freq_dim
        self.num_heads = num_heads
        self.attn_head_dim = attn_head_dim
        self.attn_hidden_dim = num_heads * attn_head_dim
        self.use_video_tokens = False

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
            [
                DiTBlock(
                    hidden_dim=hidden_dim,
                    attn_head_dim=attn_head_dim,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    eps=eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.head = nn.Linear(hidden_dim, action_dim)
        self.freqs = precompute_freqs_cis(attn_head_dim, end=1024)

    @classmethod
    def from_pretrained(
        cls,
        action_dit_config: dict[str, Any],
        action_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
    ) -> "ActionDiT":
        if action_dit_config is None:
            raise ValueError("`action_dit_config` is required for ActionDiT.from_pretrained().")
        if action_dit_pretrained_path and not skip_dit_load_from_pretrain:
            raise ValueError(
                "Standalone `action_dit_pretrained_path` loading is unsupported; "
                "load `action_expert` from the exported `action.pt` bundle."
            )
        return cls(**action_dit_config).to(device=device, dtype=torch_dtype)

    def pre_dit(
        self,
        action_tokens: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        *,
        unmasked_context: bool = False,
    ) -> Dict[str, Any]:
        if action_tokens.ndim != 3 or action_tokens.shape[2] != self.action_dim:
            raise ValueError(
                f"`action_tokens` must be 3D [B, T, {self.action_dim}], got shape {tuple(action_tokens.shape)}"
            )
        if timestep.ndim != 1:
            raise ValueError(f"`timestep` must be 1D [B] or [1], got shape {tuple(timestep.shape)}")
        if context.ndim != 3:
            raise ValueError(f"`context` must be 3D [B, L, D], got shape {tuple(context.shape)}")

        batch_size = action_tokens.shape[0]
        if context.shape[0] != batch_size:
            raise ValueError(
                f"Batch mismatch between action tokens and text context: {batch_size} vs {context.shape[0]}"
            )
        if timestep.shape[0] not in (1, batch_size):
            raise ValueError(
                f"`timestep` length must be 1 or batch_size({batch_size}), got {timestep.shape[0]}"
            )
        if timestep.shape[0] == 1 and batch_size > 1:
            timestep = timestep.expand(batch_size)

        if context_mask is None:
            context_mask = torch.ones(
                (batch_size, context.shape[1]), dtype=torch.bool, device=context.device
            )
        elif context_mask.ndim != 2 or context_mask.shape != (batch_size, context.shape[1]):
            raise ValueError(
                f"`context_mask` shape must match `context` [B, L], got {tuple(context_mask.shape)}"
            )

        seq_len = action_tokens.shape[1]
        if seq_len > self.freqs.shape[0]:
            raise ValueError(
                f"Action token length {seq_len} exceeds RoPE cache {self.freqs.shape[0]}."
            )

        time_weight = self.time_embedding[0].weight
        time_input = sinusoidal_embedding_1d(self.freq_dim, timestep).to(
            device=time_weight.device, dtype=time_weight.dtype
        )
        t = self.time_embedding(time_input)
        t_mod = self.time_projection(t).unflatten(1, (6, self.hidden_dim))

        tokens = self.action_encoder(action_tokens)
        context_emb = self.text_embedding(context)
        context_attn_mask = (
            None if unmasked_context else context_mask.unsqueeze(1).expand(-1, seq_len, -1)
        )
        freqs = self.freqs[:seq_len].view(seq_len, 1, -1).to(tokens.device)

        return {
            "tokens": tokens,
            "freqs": freqs,
            "t": t,
            "t_mod": t_mod,
            "context": context_emb,
            "context_mask": context_attn_mask,
            "meta": {
                "batch_size": batch_size,
                "seq_len": seq_len,
            },
        }

    def post_dit(self, tokens: torch.Tensor, pre_state: Dict[str, Any]) -> torch.Tensor:
        del pre_state
        return self.head(tokens)
