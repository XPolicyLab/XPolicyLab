# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Derived from NVIDIA GR00T through starVLA; adapted for PhysBrain inference.
# Licensed under the Apache License, Version 2.0:
# https://www.apache.org/licenses/LICENSE-2.0

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from diffusers import ConfigMixin, ModelMixin
from diffusers.configuration_utils import register_to_config
from diffusers.models.attention import Attention, FeedForward
from diffusers.models.embeddings import (
    SinusoidalPositionalEmbedding,
    TimestepEmbedding,
    Timesteps,
)
from torch import nn


class TimestepEncoder(nn.Module):
    def __init__(self, embedding_dim, compute_dtype=torch.float32):
        super().__init__()
        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=1)
        self.timestep_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)

    def forward(self, timesteps):
        dtype = next(self.parameters()).dtype
        timesteps_proj = self.time_proj(timesteps).to(dtype)
        timesteps_emb = self.timestep_embedder(timesteps_proj)  # (N, D)
        return timesteps_emb


class AdaLayerNorm(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        norm_elementwise_affine: bool = False,
        norm_eps: float = 1e-5,
        chunk_dim: int = 0,
    ):
        super().__init__()
        self.chunk_dim = chunk_dim
        output_dim = embedding_dim * 2
        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, output_dim)
        self.norm = nn.LayerNorm(output_dim // 2, norm_eps, norm_elementwise_affine)

    def forward(
        self,
        x: torch.Tensor,
        temb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        temb = self.linear(self.silu(temb))
        scale, shift = temb.chunk(2, dim=1)
        x = self.norm(x) * (1 + scale[:, None]) + shift[:, None]
        return x


class BasicTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        dropout=0.0,
        cross_attention_dim: Optional[int] = None,
        activation_fn: str = "geglu",
        attention_bias: bool = False,
        upcast_attention: bool = False,
        norm_elementwise_affine: bool = True,
        norm_type: str = "layer_norm",  # 'layer_norm', 'ada_norm', 'ada_norm_zero', 'ada_norm_single', 'ada_norm_continuous', 'layer_norm_i2vgen'
        norm_eps: float = 1e-5,
        final_dropout: bool = False,
        attention_type: str = "default",
        positional_embeddings: Optional[str] = None,
        num_positional_embeddings: Optional[int] = None,
        ff_inner_dim: Optional[int] = None,
        ff_bias: bool = True,
        attention_out_bias: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.num_attention_heads = num_attention_heads
        self.attention_head_dim = attention_head_dim
        self.dropout = dropout
        self.cross_attention_dim = cross_attention_dim
        self.activation_fn = activation_fn
        self.attention_bias = attention_bias
        self.norm_elementwise_affine = norm_elementwise_affine
        self.positional_embeddings = positional_embeddings
        self.num_positional_embeddings = num_positional_embeddings
        self.norm_type = norm_type

        if positional_embeddings and (num_positional_embeddings is None):
            raise ValueError(
                "If `positional_embedding` type is defined, `num_positition_embeddings` must also be defined."
            )

        if positional_embeddings == "sinusoidal":
            self.pos_embed = SinusoidalPositionalEmbedding(dim, max_seq_length=num_positional_embeddings)
        else:
            self.pos_embed = None

        # Define 3 blocks. Each block has its own normalization layer.
        # 1. Self-Attn
        if norm_type == "ada_norm":
            self.norm1 = AdaLayerNorm(dim)
        else:
            self.norm1 = nn.LayerNorm(dim, elementwise_affine=norm_elementwise_affine, eps=norm_eps)

        self.attn1 = Attention(
            query_dim=dim,
            heads=num_attention_heads,
            dim_head=attention_head_dim,
            dropout=dropout,
            bias=attention_bias,
            cross_attention_dim=cross_attention_dim,
            upcast_attention=upcast_attention,
            out_bias=attention_out_bias,
        )

        # 3. Feed-forward
        self.norm3 = nn.LayerNorm(dim, norm_eps, norm_elementwise_affine)
        self.ff = FeedForward(
            dim,
            dropout=dropout,
            activation_fn=activation_fn,
            final_dropout=final_dropout,
            inner_dim=ff_inner_dim,
            bias=ff_bias,
        )
        if final_dropout:
            self.final_dropout = nn.Dropout(dropout)
        else:
            self.final_dropout = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.LongTensor] = None,
    ) -> torch.Tensor:

        # 0. Self-Attention
        if self.norm_type == "ada_norm":
            norm_hidden_states = self.norm1(hidden_states, temb)
        else:
            norm_hidden_states = self.norm1(hidden_states)

        if self.pos_embed is not None:
            norm_hidden_states = self.pos_embed(norm_hidden_states)

        attn_output = self.attn1(
            norm_hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=encoder_attention_mask,  # @JinhuiYE original attention_mask=attention_mask
        )
        if self.final_dropout:
            attn_output = self.final_dropout(attn_output)

        hidden_states = attn_output + hidden_states
        if hidden_states.ndim == 4:
            hidden_states = hidden_states.squeeze(1)

        # 4. Feed-forward
        norm_hidden_states = self.norm3(hidden_states)
        ff_output = self.ff(norm_hidden_states)

        hidden_states = ff_output + hidden_states
        if hidden_states.ndim == 4:
            hidden_states = hidden_states.squeeze(1)
        return hidden_states


class DiT(ModelMixin, ConfigMixin):
    _supports_gradient_checkpointing = False

    # register_to_config auto-registers constructor params into config, enabling access via self.config.xxx instead of self.xxx
    @register_to_config
    def __init__(
        self,
        num_attention_heads: int = 8,
        attention_head_dim: int = 64,
        output_dim: int = 26,
        num_layers: int = 12,
        dropout: float = 0.1,
        attention_bias: bool = True,
        activation_fn: str = "gelu-approximate",
        num_embeds_ada_norm: Optional[int] = 1000,
        upcast_attention: bool = False,
        norm_type: str = "ada_norm",
        norm_elementwise_affine: bool = False,
        norm_eps: float = 1e-5,
        max_num_positional_embeddings: int = 512,
        compute_dtype=torch.float32,
        final_dropout: bool = True,
        positional_embeddings: Optional[str] = "sinusoidal",
        # This is the single forward-mode switch:
        #   False -> legacy all-cross attention; True -> canonical interleaving.
        # Released checkpoints may come from an older repository snapshot;
        # use the checkpoint-time code/config when exact reproduction matters.
        interleave_self_attention=False,
        # Deprecated compatibility alias. The effective mode is represented by
        # interleave_self_attention after this value is applied.
        use_canonical_forward: Optional[bool] = None,
        cross_attention_dim: Optional[int] = None,
        **kwargs,
    ):
        super().__init__()
        if use_canonical_forward is not None:
            interleave_self_attention = bool(use_canonical_forward)
        self._interleave_self_attention = bool(interleave_self_attention)
        self.attention_head_dim = attention_head_dim
        self.inner_dim = int(kwargs.get("input_embedding_dim", self.config.num_attention_heads * self.config.attention_head_dim))
        self.gradient_checkpointing = False

        # Timestep encoder
        #  self.config.compute_dtype may not exist, handle it in advance
        compute_dtype = getattr(self.config, "compute_dtype", torch.float32)
        self.timestep_encoder = (
            TimestepEncoder(
                embedding_dim=self.inner_dim, compute_dtype=compute_dtype
            )
        )

        all_blocks = []
        for idx in range(self.config.num_layers):

            use_self_attn = idx % 2 == 1 and self._interleave_self_attention
            curr_cross_attention_dim = cross_attention_dim if not use_self_attn else None

            all_blocks += [
                BasicTransformerBlock(
                    self.inner_dim,
                    self.config.num_attention_heads,
                    self.config.attention_head_dim,
                    dropout=self.config.dropout,
                    activation_fn=self.config.activation_fn,
                    attention_bias=self.config.attention_bias,
                    upcast_attention=self.config.upcast_attention,
                    norm_type=norm_type,
                    norm_elementwise_affine=self.config.norm_elementwise_affine,
                    norm_eps=self.config.norm_eps,
                    positional_embeddings=positional_embeddings,
                    num_positional_embeddings=self.config.max_num_positional_embeddings,
                    final_dropout=final_dropout,
                    cross_attention_dim=curr_cross_attention_dim,
                    ff_inner_dim=kwargs.get("ff_inner_dim", None),
                )
            ]
        self.transformer_blocks = nn.ModuleList(all_blocks)

        # Output blocks
        self.norm_out = nn.LayerNorm(self.inner_dim, elementwise_affine=False, eps=1e-6)
        self.proj_out_1 = nn.Linear(self.inner_dim, 2 * self.inner_dim)
        self.proj_out_2 = nn.Linear(self.inner_dim, self.config.output_dim)
        print(
            "Total number of DiT parameters: ",
            sum(p.numel() for p in self.parameters() if p.requires_grad),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,  # Shape: (B, T, D)
        encoder_hidden_states: torch.Tensor,  # Shape: (B, S, D) or list of layer-wise tensors
        timestep: Optional[torch.LongTensor] = None,
        return_all_hidden_states: bool = False,
        encoder_attention_mask=None,
        return_pre_output: bool = False,
    ):
        # Encode timesteps
        temb = self.timestep_encoder(timestep)

        # Process through transformer blocks - single pass through the blocks
        hidden_states = hidden_states.contiguous()
        is_layerwise_encoder = isinstance(encoder_hidden_states, (list, tuple))
        encoder_hidden_states = (
            [state.contiguous() for state in encoder_hidden_states]
            if is_layerwise_encoder
            else encoder_hidden_states.contiguous()
        )

        all_hidden_states = [hidden_states]

        # Process through transformer blocks
        for idx, block in enumerate(self.transformer_blocks):
            if idx % 2 == 1 and self._interleave_self_attention:
                hidden_states = block(
                    hidden_states,
                    attention_mask=None,
                    encoder_hidden_states=None,
                    encoder_attention_mask=None,
                    temb=temb,
                )
            else:
                if is_layerwise_encoder:
                    block_encoder_hidden_states = encoder_hidden_states[idx]
                else:
                    block_encoder_hidden_states = encoder_hidden_states
                hidden_states = block(
                    hidden_states,
                    attention_mask=None,
                    encoder_hidden_states=block_encoder_hidden_states,
                    encoder_attention_mask=encoder_attention_mask,
                    temb=temb,
                )
            all_hidden_states.append(hidden_states)

        if return_pre_output:
            if return_all_hidden_states:
                return hidden_states, all_hidden_states
            return hidden_states

        # Output processing
        conditioning = temb
        shift, scale = self.proj_out_1(F.silu(conditioning)).chunk(2, dim=1)
        hidden_states = self.norm_out(hidden_states) * (1 + scale[:, None]) + shift[:, None]
        if return_all_hidden_states:
            return self.proj_out_2(hidden_states), all_hidden_states
        else:
            return self.proj_out_2(hidden_states)




@dataclass
class KVCondition:
    key: torch.Tensor       # [B, Hkv, L, Dh], after VLM K-norm and RoPE
    value: torch.Tensor     # [B, Hkv, L, Dh], unrotated
    history: torch.Tensor   # [B, 11, residual_width], history/current-state MLP and time PE


class VLMKVCrossAttention(nn.Module):
    def __init__(self, query_dim=1280, query_heads=32, kv_heads=8, head_dim=128,
                 dropout=0.2, bias=True, out_bias=True):
        super().__init__()
        self.heads = query_heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.inner_dim = query_heads * head_dim
        self.to_q = nn.Linear(query_dim, self.inner_dim, bias=bias)
        # Only history needs new K/V projections; VLM cache passes through unchanged.
        self.history_to_k = nn.Linear(query_dim, kv_heads * head_dim, bias=bias)
        self.history_to_v = nn.Linear(query_dim, kv_heads * head_dim, bias=bias)
        self.to_out = nn.ModuleList([
            nn.Linear(self.inner_dim, query_dim, bias=out_bias), nn.Dropout(dropout)
        ])

    def forward(self, hidden_states, encoder_hidden_states, attention_mask=None, **kwargs):
        condition = encoder_hidden_states
        b, qlen, _ = hidden_states.shape
        q = self.to_q(hidden_states).view(b, qlen, self.heads, self.head_dim).transpose(1, 2)
        history = condition.history.to(dtype=q.dtype)
        hlen = history.shape[1]
        hk = self.history_to_k(history).view(b, hlen, self.kv_heads, self.head_dim).transpose(1, 2)
        hv = self.history_to_v(history).view(b, hlen, self.kv_heads, self.head_dim).transpose(1, 2)
        k = torch.cat([condition.key.to(q.dtype), hk], dim=2)
        v = torch.cat([condition.value.to(q.dtype), hv], dim=2)
        # Existing masks are bool [B,1,L+11]; True means visible, not causal.
        mask = attention_mask
        if mask is not None:
            if mask.ndim == 2:
                mask = mask[:, None, None, :]
            elif mask.ndim == 3:
                mask = mask[:, None, :, :]
        # Map each key/value head to its query-head group.
        groups = self.heads // self.kv_heads
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                             dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).reshape(b, qlen, self.inner_dim)
        return self.to_out[1](self.to_out[0](out))


def install_cross_attention(dit, kv_heads=8, head_dim=128):
    """Replace even-index cross blocks only; leave norm, FFN and self blocks intact."""
    for index, block in enumerate(dit.transformer_blocks):
        if index % 2:
            continue
        old = block.attn1
        replacement = VLMKVCrossAttention(
            query_dim=old.to_q.in_features, query_heads=dit.config.num_attention_heads,
            kv_heads=kv_heads, head_dim=head_dim,
            dropout=old.to_out[1].p, bias=old.to_q.bias is not None,
            out_bias=old.to_out[0].bias is not None,
        ).to(device=old.to_q.weight.device, dtype=old.to_q.weight.dtype)
        block.attn1 = replacement


def dit_forward(self, hidden_states, encoder_hidden_states, timestep=None,
                return_all_hidden_states=False, encoder_attention_mask=None,
                return_pre_output=False):
    """Original alternating execution, accepting structured KV instead of VL tensors."""
    temb = self.timestep_encoder(timestep)
    hidden_states = hidden_states.contiguous()
    all_hidden_states = [hidden_states]
    for index, block in enumerate(self.transformer_blocks):
        cross = index % 2 == 0
        condition = encoder_hidden_states[index] if cross else None
        mask = encoder_attention_mask if cross else None
        def run_block(hidden, time, block=block, condition=condition, mask=mask):
            return block(hidden, attention_mask=None, encoder_hidden_states=condition,
                         encoder_attention_mask=mask, temb=time)
        if self.training and getattr(self, 'gradient_checkpointing', False):
            from torch.utils.checkpoint import checkpoint
            hidden_states = checkpoint(run_block, hidden_states, temb, use_reentrant=False)
        else:
            hidden_states = run_block(hidden_states, temb)
        all_hidden_states.append(hidden_states)
    if return_pre_output:
        return (hidden_states, all_hidden_states) if return_all_hidden_states else hidden_states
    shift, scale = self.proj_out_1(F.silu(temb)).chunk(2, dim=1)
    hidden_states = self.norm_out(hidden_states) * (1 + scale[:, None]) + shift[:, None]
    result = self.proj_out_2(hidden_states)
    return (result, all_hidden_states) if return_all_hidden_states else result
