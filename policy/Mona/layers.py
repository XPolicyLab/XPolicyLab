# Copyright (C) 2026 Xiaomi Corporation.
# Modified by Ola Dimensions.
# Licensed under Apache-2.0.

"""Mona action decoder layers."""

import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm, rotate_half

HIDDEN_SIZE = 1024
MODULATION_COUNT = 6


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


def apply_rotary_pos_emb(query, key, cos, sin):
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (query * cos) + (rotate_half(query) * sin), (key * cos) + (
        rotate_half(key) * sin
    )


class Projector(nn.Module):
    def __init__(self, input_dim, output_dim, *, hidden_dim=None, bias=False):
        super().__init__()
        if hidden_dim is None:
            self.layers = nn.Sequential(nn.Linear(input_dim, output_dim, bias=bias))
        else:
            self.layers = nn.Sequential(
                nn.Linear(input_dim, hidden_dim, bias=bias),
                nn.GELU(approximate="tanh"),
                nn.Linear(hidden_dim, output_dim, bias=bias),
            )

    def forward(self, x):
        return self.layers(x)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=False),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=False),
        )

    def forward(self, timestep):
        half = self.frequency_embedding_size // 2
        frequencies = torch.exp(
            -math.log(10000)
            * torch.arange(half, dtype=torch.float32, device=timestep.device)
            / half
        )
        args = timestep[:, None].float() * frequencies[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(
            torch.bfloat16
        )
        return self.mlp(embedding)[:, None]


class Attention(nn.Module):
    def __init__(self, hidden_size=HIDDEN_SIZE, head_dim=128):
        super().__init__()
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.num_heads = hidden_size // head_dim
        self.qkv_proj = nn.Linear(hidden_size, hidden_size * 3, bias=True)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.q_norm = Qwen2RMSNorm(head_dim)
        self.k_norm = Qwen2RMSNorm(head_dim)

    def forward(self, hidden_states, past_key_values, position_embeds, attn_mask):
        batch_size, seq_len, _ = hidden_states.shape
        qkv = self.qkv_proj(hidden_states).view(
            batch_size, seq_len, 3, self.num_heads, self.head_dim
        )
        query, key, value = qkv.unbind(2)
        query = self.q_norm(query).transpose(1, 2)
        key = self.k_norm(key).transpose(1, 2)
        value = value.transpose(1, 2)
        cos, sin = position_embeds
        if cos.ndim == 4:
            cos, sin = cos[0], sin[0]
        query, key = apply_rotary_pos_emb(query, key, cos, sin)

        cache_key, cache_value = past_key_values
        key = torch.cat([cache_key, key], dim=-2)
        value = torch.cat([cache_value, value], dim=-2)
        output = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attn_mask, dropout_p=0.0
        )
        output = (
            output.transpose(1, 2)
            .contiguous()
            .view(batch_size, seq_len, self.hidden_size)
        )
        return self.o_proj(output)


class MLP(nn.Module):
    def __init__(self, hidden_size=HIDDEN_SIZE):
        super().__init__()
        intermediate_size = hidden_size * 4
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = ACT2FN["silu"]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, hidden_size=HIDDEN_SIZE):
        super().__init__()
        self.attn = Attention(hidden_size=hidden_size)
        self.mlp = MLP(hidden_size=hidden_size)
        self.input_layernorm = Qwen2RMSNorm(hidden_size, eps=1e-6)
        self.post_layernorm = Qwen2RMSNorm(hidden_size, eps=1e-6)
        self.adaln_table = nn.Parameter(torch.zeros(MODULATION_COUNT, hidden_size))

    def forward(
        self, hidden_states, past_key_values, position_embeds, timestep, attn_mask
    ):
        shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp = (
            self.adaln_table[None] + timestep
        ).chunk(MODULATION_COUNT, dim=1)
        residual = hidden_states
        hidden_states = modulate(
            self.input_layernorm(hidden_states), shift_attn, scale_attn
        )
        hidden_states = residual + gate_attn * self.attn(
            hidden_states, past_key_values, position_embeds, attn_mask
        )
        residual = hidden_states
        hidden_states = modulate(
            self.post_layernorm(hidden_states), shift_mlp, scale_mlp
        )
        return residual + gate_mlp * self.mlp(hidden_states)


class DiT(nn.Module):
    def __init__(self, layer_num=36, hidden_size=HIDDEN_SIZE):
        super().__init__()
        self.layer_num = layer_num
        self.layers = nn.ModuleList(
            [DecoderLayer(hidden_size) for _ in range(layer_num)]
        )

    def forward(
        self, hidden_states, past_key_values, attn_mask, position_embeds, timestep
    ):
        start = len(past_key_values) - self.layer_num
        if start < 0:
            raise ValueError("VLM cache has fewer layers than DiT")
        for index, layer in enumerate(self.layers):
            hidden_states = layer(
                hidden_states,
                past_key_values[start + index],
                position_embeds,
                timestep,
                attn_mask,
            )
        return hidden_states
