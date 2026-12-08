"""Attention, normalization and positional embeddings shared by the HWM0 DiTs."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_heads: int,
    ctx_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Scaled dot-product attention on top of ``F.scaled_dot_product_attention``.

    Args:
        q, k, v: Either ``[B, S, H*Dh]`` (expert-internal, reference layout) or
            ``[B, H, S, Dh]`` (MoT coupling-layer layout).  When 4D the SDPA is
            called directly without any rearrange.
        num_heads: Number of attention heads ``H`` (only needed for the 3D path).
        ctx_mask: Optional bool attention mask where ``True`` = keep.  For the 3D
            path it is broadcast to ``[B, 1, S_q, S_k]``; for the 4D path it must
            already be broadcastable to ``[B, H, S_q, S_k]`` (typically
            ``[B, 1, S_q, S_k]``).

    Returns:
        Output in the *same* layout convention as the input ``q``.
    """
    if q.dim() == 4:
        # MoT coupling-layer path: already [B, H, S, Dh].
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=ctx_mask)
        return out
    # Standalone-expert path: [B, S, H*Dh] -> [B, H, S, Dh] -> back.
    q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
    k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
    v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
    # A 3D [B, Sq, Sk] cross-attention mask must be unsqueezed to [B, 1, Sq, Sk]
    # so it broadcasts over heads (matches reference DiTBlock.forward's
    # `context_mask.unsqueeze(1)` for the standalone path, and the reference
    # MoT `_apply_expert_post_block` for the MoT-coupled cross-attention path).
    if ctx_mask is not None and ctx_mask.dim() == 3:
        ctx_mask = ctx_mask.unsqueeze(1)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=ctx_mask)
    out = rearrange(out, "b n s d -> b s (n d)", n=num_heads)
    return out


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale) + shift


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    sinusoid = torch.outer(
        position.type(torch.float64),
        torch.pow(
            10000,
            -torch.arange(dim // 2, dtype=torch.float64, device=position.device).div(dim // 2),
        ),
    )
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(position.dtype)


def precompute_freqs_cis_3d(dim: int, end: int = 1024, theta: float = 10000.0):
    # 3d rope precompute
    f_freqs_cis = precompute_freqs_cis(dim - 2 * (dim // 3), end, theta)
    h_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    w_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    return f_freqs_cis, h_freqs_cis, w_freqs_cis


def precompute_freqs_cis(dim: int, end: int = 1024, theta: float = 10000.0) -> torch.Tensor:
    # 1d rope precompute
    # [perf] float32 instead of float64: complex64 multiply is 2.5x faster on GPU
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    freqs = torch.outer(torch.arange(end, dtype=torch.float32, device=freqs.device), freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis


def rope_apply(x: torch.Tensor, freqs: torch.Tensor, num_heads: int) -> torch.Tensor:
    x = rearrange(x, "b s (n d) -> b s n d", n=num_heads)
    # [perf] float32 intermediate instead of float64: complex64 multiply is 2.5x
    # faster on GPU with no measurable precision loss in bf16/fp16 training
    x_out = torch.view_as_complex(x.float().reshape(x.shape[0], x.shape[1], x.shape[2], -1, 2))
    x_out = torch.view_as_real(x_out * freqs).flatten(2)
    return x_out.to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and torch.is_grad_enabled() and x.is_cuda:
            return F.rms_norm(x, (x.shape[-1],), eps=self.eps)
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        return self.norm(x.float()).to(dtype) * self.weight


class SelfAttention(nn.Module):
    def __init__(self, hidden_dim: int, attn_head_dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.attn_head_dim = attn_head_dim
        self.attn_hidden_dim = self.num_heads * self.attn_head_dim

        self.q = nn.Linear(hidden_dim, self.attn_hidden_dim)
        self.k = nn.Linear(hidden_dim, self.attn_hidden_dim)
        self.v = nn.Linear(hidden_dim, self.attn_hidden_dim)
        self.o = nn.Linear(self.attn_hidden_dim, hidden_dim)
        self.norm_q = RMSNorm(self.attn_hidden_dim, eps=eps)
        self.norm_k = RMSNorm(self.attn_hidden_dim, eps=eps)

    def project_qkv(self, x: torch.Tensor, freqs: torch.Tensor):
        """Return normalized, rotary-encoded Q/K and V before attention mixing."""
        q = rope_apply(self.norm_q(self.q(x)), freqs, self.num_heads)
        k = rope_apply(self.norm_k(self.k(x)), freqs, self.num_heads)
        return q, k, self.v(x)

    def forward(
        self,
        x: torch.Tensor,
        freqs: torch.Tensor,
        self_attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q, k, v = self.project_qkv(x, freqs)
        x = scaled_dot_product_attention(q=q, k=k, v=v, num_heads=self.num_heads, ctx_mask=self_attn_mask)
        return self.o(x)


class CrossAttention(nn.Module):
    def __init__(self, hidden_dim: int, attn_head_dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.attn_head_dim = attn_head_dim
        self.attn_hidden_dim = self.num_heads * self.attn_head_dim

        self.q = nn.Linear(hidden_dim, self.attn_hidden_dim)
        self.k = nn.Linear(hidden_dim, self.attn_hidden_dim)
        self.v = nn.Linear(hidden_dim, self.attn_hidden_dim)
        self.o = nn.Linear(self.attn_hidden_dim, hidden_dim)
        self.norm_q = RMSNorm(self.attn_hidden_dim, eps=eps)
        self.norm_k = RMSNorm(self.attn_hidden_dim, eps=eps)

    def forward(
        self,
        x: torch.Tensor,
        ctx: torch.Tensor,
        ctx_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(ctx))
        v = self.v(ctx)
        x = scaled_dot_product_attention(q=q, k=k, v=v, num_heads=self.num_heads, ctx_mask=ctx_mask)
        return self.o(x)


class DecoupledCrossAttention(nn.Module):
    """Cross-attention with a separate context width and zero-output residual."""

    def __init__(
        self,
        hidden_dim: int,
        context_dim: int,
        attn_head_dim: int,
        num_heads: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.context_dim = int(context_dim)
        self.num_heads = int(num_heads)
        self.attn_head_dim = int(attn_head_dim)
        self.attn_hidden_dim = self.num_heads * self.attn_head_dim

        self.q = nn.Linear(self.hidden_dim, self.attn_hidden_dim)
        self.k = nn.Linear(self.context_dim, self.attn_hidden_dim)
        self.v = nn.Linear(self.context_dim, self.attn_hidden_dim)
        self.o = nn.Linear(self.attn_hidden_dim, self.hidden_dim)
        self.norm_q = RMSNorm(self.attn_hidden_dim, eps=eps)
        self.norm_k = RMSNorm(self.attn_hidden_dim, eps=eps)
        # A newly attached planner path must leave a pretrained Wan block's
        # function unchanged until its output projection learns to contribute.
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)

    def forward(
        self,
        x: torch.Tensor,
        ctx: torch.Tensor,
        ctx_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(ctx))
        v = self.v(ctx)
        attended = scaled_dot_product_attention(
            q=q,
            k=k,
            v=v,
            num_heads=self.num_heads,
            ctx_mask=ctx_mask,
        )
        return self.o(attended)


class Head(nn.Module):
    def __init__(self, dim: int, out_dim: int, patch_size: Tuple[int, int, int], eps: float):
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x: torch.Tensor, t_mod: torch.Tensor) -> torch.Tensor:
        if len(t_mod.shape) == 3:
            shift, scale = (
                self.modulation.unsqueeze(0).to(dtype=t_mod.dtype, device=t_mod.device) + t_mod.unsqueeze(2)
            ).chunk(2, dim=2)
            x = self.head(self.norm(x) * (1 + scale.squeeze(2)) + shift.squeeze(2))
        else:
            # Per-example [B,D] conditioning broadcasts across the shift/scale pair.
            if t_mod.ndim == 2:
                t_mod = t_mod.unsqueeze(1)
            shift, scale = (self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(
                2, dim=1
            )
            x = self.head(self.norm(x) * (1 + scale) + shift)
        return x


def gradient_checkpoint_forward(model, use_gradient_checkpointing, *args, **kwargs):
    """Thin checkpoint wrapper ported from the reference ``helpers/gradient.py``."""
    if use_gradient_checkpointing:
        model_output = torch.utils.checkpoint.checkpoint(
            model,
            *args,
            **kwargs,
            use_reentrant=False,
        )
    else:
        model_output = model(*args, **kwargs)
    return model_output
