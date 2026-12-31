# Copyright 2025 The Qwen Team and The HuggingFace Inc. team.
# Modified by Ola Dimensions.
# Licensed under Apache-2.0.

"""Mona inference cache."""

import torch
from liger_kernel.transformers.rms_norm import LigerRMSNorm
from liger_kernel.transformers.rope import liger_rotary_pos_emb
from torch import nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


class CacheAttention(nn.Module):
    """Use the evaluated normalization and rotation kernels, scoped to this instance."""

    def __init__(self, source, terminal):
        super().__init__()
        self.config = source.config
        self.layer_idx = source.layer_idx
        self.head_dim = source.head_dim
        self.scaling = source.scaling
        self.is_causal = True
        self.k_proj = source.k_proj
        self.v_proj = source.v_proj
        self.k_norm = LigerRMSNorm(self.head_dim, eps=self.config.rms_norm_eps)
        if not terminal:
            self.q_proj = source.q_proj
            self.o_proj = source.o_proj
            self.q_norm = LigerRMSNorm(self.head_dim, eps=self.config.rms_norm_eps)

    def forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask=None,
        past_key_values=None,
        cache_position=None,
        **kwargs,
    ):
        b, n, _ = hidden_states.shape
        shape = (b, n, -1, self.head_dim)
        k = self.k_norm(self.k_proj(hidden_states).view(shape)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(shape).transpose(1, 2)
        # The paired rotation kernel needs a scratch query even for cache-only output.
        last = not hasattr(self, "q_proj")
        q = (
            torch.zeros_like(k)
            if last
            else self.q_norm(self.q_proj(hidden_states).view(shape)).transpose(1, 2)
        )
        cos, sin = position_embeddings
        q, k = liger_rotary_pos_emb(q, k, cos, sin)
        k, v = past_key_values.update(
            k,
            v,
            self.layer_idx,
            {"cos": cos, "sin": sin, "cache_position": cache_position},
        )
        if last:
            return
        output, _ = ALL_ATTENTION_FUNCTIONS["flash_attention_2"](
            self, q, k, v, attention_mask, dropout=0.0, scaling=self.scaling, **kwargs
        )
        return self.o_proj(output.reshape(b, n, -1).contiguous()), None


class CacheEnd(nn.Module):
    """Populate the KV cache for the final language layer without computing its attention output."""

    def __init__(self, layer):
        super().__init__()
        self.input_layernorm = layer.input_layernorm
        self.self_attn = layer.self_attn

    def forward(self, hidden_states, **kwargs):
        self.self_attn(self.input_layernorm(hidden_states), **kwargs)
        return hidden_states


def prepare_cache(text):
    for i, layer in enumerate(text.layers):
        attn = layer.self_attn
        cfg = attn.config
        layer.input_layernorm = LigerRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        layer.post_attention_layernorm = LigerRMSNorm(
            cfg.hidden_size, eps=cfg.rms_norm_eps
        )
        layer.self_attn = CacheAttention(attn, i == len(text.layers) - 1)
    text.layers[-1] = CacheEnd(text.layers[-1])
    text.norm = nn.Identity()
