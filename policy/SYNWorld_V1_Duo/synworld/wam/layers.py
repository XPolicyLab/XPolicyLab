# Adapted from Wan2.2 (Copyright 2024-2025 The Alibaba Wan Team Authors).
# Original implementation is licensed under Apache-2.0.
"""WAM transformer layers for joint video and state attention and cached action prediction."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import WAMConfig
from .kernels import Modulation, adaln, attention, gated_residual, rms_rope


def rotary_frequencies(head_dim: int, times: Tensor, spatial: Tensor | None = None) -> Tensor:
    """Build complex RoPE factors of shape [tokens, head_dim // 2].

    Times share a common clock across video and actions. Video tokens also carry
    row and column coordinates, while action tokens have zero spatial phases.
    """
    space_dim = 2 * (head_dim // 6)
    time_dim = head_dim - 2 * space_dim
    time_axis = torch.arange(0, time_dim, 2, device=times.device, dtype=torch.float64)
    frequency = 10000 ** (-time_axis / time_dim)
    phases = torch.outer(times.double(), frequency)
    if spatial is None:
        phases = F.pad(phases, (0, space_dim))
    else:
        space_axis = torch.arange(0, space_dim, 2, device=times.device, dtype=torch.float64)
        frequency = 1 / (10000 ** (space_axis / space_dim))
        phases = torch.cat((phases, (spatial.double().unsqueeze(-1) * frequency).flatten(1)), dim=1)
    return torch.polar(torch.ones_like(phases), phases)


class RMSNorm(nn.Module):
    """RMS normalization across all projected channels before splitting heads."""

    def __init__(self, config: WAMConfig) -> None:
        super().__init__()
        self.eps = config.eps
        self.weight = nn.Parameter(torch.ones(config.dim))

    def forward(self, x: Tensor) -> Tensor:
        """Round normalized features to the input dtype before applying the FP32 gain."""
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight


class Attention(nn.Module):
    """Project either expert's hidden states into the shared attention width."""

    def __init__(self, width: int, config: WAMConfig) -> None:
        super().__init__()
        self.heads = config.num_heads
        self.text_len = config.text_len
        self.q = nn.Linear(width, config.dim)
        self.k = nn.Linear(width, config.dim)
        self.v = nn.Linear(width, config.dim)
        self.o = nn.Linear(config.dim, width)
        self.norm_q = RMSNorm(config)
        self.norm_k = RMSNorm(config)

    def project(
        self, x: Tensor, rotations: Tensor | None = None, context: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return Q, K and V in [tokens, heads, head_dim] order.

        Self-attention uses rotary embeddings. For text cross-attention, the
        queries come from the expert and the keys and values from the text.
        """
        source = x if context is None else context
        value = self.v(source).reshape(len(source), self.heads, -1)

        def split_heads(projection: Tensor, norm: RMSNorm) -> Tensor:
            """Normalize the projection across its full width before splitting it into heads."""
            # Q and K use the same normalization and rotary layout on both backends.
            if projection.is_cuda:
                return rms_rope(projection, norm.weight, norm.eps, rotations).reshape(
                    len(projection), self.heads, -1
                )
            y = norm(projection)
            y = y.reshape(len(y), self.heads, -1)
            if rotations is not None:
                pairs = torch.view_as_complex(y.double().unflatten(-1, (-1, 2)))
                y = torch.view_as_real(pairs * rotations[:, None]).flatten(-2).float()
            return y.to(value.dtype)

        return split_heads(self.q(x), self.norm_q), split_heads(self.k(source), self.norm_k), value

    def forward(self, x: Tensor, context: Tensor) -> Tensor:
        """Attend to the full text sequence and project back to the expert width."""
        # All padding rows are equal after the biased text MLP. Project only
        # the retained prefix and restore the full softmax multiplicity.
        q, k, v = self.project(x, context=context)
        if len(context) < self.text_len:
            padding = self.text_len - len(context)
            k = torch.cat((k, k[-1:].expand(padding, -1, -1)))
            v = torch.cat((v, v[-1:].expand(padding, -1, -1)))
        return self.o(attention(q, k, v).float())


class Expert(nn.Module):
    """Per-modality residuals, text attention and FFN."""

    def __init__(self, width: int, ffn_dim: int, config: WAMConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(width, eps=config.eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(width, eps=config.eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(width, eps=config.eps)
        self.cross_attn = Attention(width, config)
        self.ffn = nn.Sequential(
            nn.Linear(width, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, width)
        )
        # Each sublayer uses three slots (shift, scale, gate), first attention, then FFN.
        self.modulation = nn.Parameter(torch.randn(1, 6, width) / width**0.5)

    def prepare(self, x: Tensor, modulation: Modulation) -> Tensor:
        """Apply timestep-conditioned normalization before self-attention."""
        return adaln(x, modulation, self.modulation, 0, self.norm1.eps)

    def finish(self, x: Tensor, attended: Tensor, factors: Modulation, context: Tensor) -> Tensor:
        """Merge self-attention, attend to text and apply the gated feed-forward residual."""
        x = gated_residual(x, attended, factors, self.modulation, 2)
        x = x + self.cross_attn(self.norm3(x), context)
        ffn_input = adaln(x, factors, self.modulation, 3, self.norm2.eps)
        return gated_residual(x, self.ffn(ffn_input), factors, self.modulation, 5)


class JointBlock(Expert):
    """Joint video and measured state attention, followed by a separate cached action pass."""

    def __init__(self, config: WAMConfig) -> None:
        super().__init__(config.dim, config.ffn_dim, config)
        action = config.action_config
        self.self_attn = Attention(config.dim, config)
        self.self_attn.action = Attention(action.dim, config)
        self.action_block = Expert(action.dim, action.ffn_dim, config)

    def forward(
        self,
        video: Tensor,
        state: Tensor,
        video_mod: Modulation,
        state_mod: Modulation,
        video_rope: Tensor,
        state_rope: Tensor,
        video_context: Tensor,
        action_context: Tensor,
    ) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor]]:
        """Update both streams and return their pre-attention keys and values.

        Video tokens precede the state tokens on the joint sequence axis.
        Action denoising reuses this exact order as its conditioning prefix.
        """
        video_input = self.prepare(video, video_mod)
        state_input = self.action_block.prepare(state, state_mod)
        video_qkv = self.self_attn.project(video_input, video_rope)
        state_qkv = self.self_attn.action.project(state_input, state_rope)
        query, key, value = (torch.cat(parts) for parts in zip(video_qkv, state_qkv, strict=True))
        out = attention(query, key, value)
        split = len(video)
        video = self.finish(video, self.self_attn.o(out[:split]), video_mod, video_context)
        state = self.action_block.finish(
            state, self.self_attn.action.o(out[split:]), state_mod, action_context
        )
        return video, state, (key, value)

    def predict_action(
        self,
        x: Tensor,
        modulation: Modulation,
        rotations: Tensor,
        context: Tensor,
        cache: tuple[Tensor, Tensor],
    ) -> Tensor:
        """Update action tokens against the fixed video/state prefix and the current actions."""
        action = self.self_attn.action
        normalized = self.action_block.prepare(x, modulation)
        query, key, value = action.project(normalized, rotations)
        out = attention(query, torch.cat((cache[0], key)), torch.cat((cache[1], value)))
        return self.action_block.finish(x, action.o(out), modulation, context)
