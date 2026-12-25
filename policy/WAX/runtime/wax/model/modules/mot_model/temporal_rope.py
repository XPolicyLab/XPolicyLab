# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License; see LICENSE.
"""Express video and action timestamps in action steps for cross-attention."""

from collections.abc import Sequence

import torch


def latent_endpoint_positions(future_offsets: Sequence[int], temporal_factor: int) -> tuple[int, ...]:
    """Causal VAE endpoints in data-row units: H32/stride4/t4 gives (0,16,32)."""
    offsets = tuple(future_offsets)
    if temporal_factor <= 0 or not offsets or len(offsets) % temporal_factor:
        raise ValueError("Temporal RoPE requires complete VAE temporal groups")
    if any(type(x) is not int for x in offsets) or any(b <= a for a, b in zip((0, *offsets[:-1]), offsets, strict=True)):
        raise ValueError("Temporal RoPE requires increasing positive integer future offsets")
    return (0, *offsets[temporal_factor - 1 :: temporal_factor])


def temporal_frequencies(positions: torch.Tensor, head_dim: int) -> torch.Tensor:
    """Full-head action frequency schedule; positions are source-row offsets."""
    if head_dim <= 0 or head_dim % 2:
        raise ValueError("Temporal RoPE requires a positive even head dimension")
    omega = 1 / (10000 ** (torch.arange(0, head_dim, 2, device=positions.device).float() / head_dim))
    phase = positions.float()[..., None] * omega
    return torch.polar(torch.ones_like(phase), phase)
