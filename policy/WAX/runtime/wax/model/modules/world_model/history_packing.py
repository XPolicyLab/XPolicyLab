# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License (the "License"); see LICENSE.
"""Pack encoded three-view context at multiple scales and pool the matching RoPE coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from wax.model.modules.mot_model.temporal_rope import temporal_frequencies


@dataclass
class HistoryLatents:
    """Per-sample frozen mosaic latents [C,T,H,W] and representative RoPE times [T].

    Both entries are None for a sample with no history. Times use video-latent
    units: source-frame offsets divided by (video stride * VAE temporal factor).
    History selection and causal VAE endpoint selection happen before packing.
    """

    latents: list[torch.Tensor | None]
    times: list[torch.Tensor | None]

    def __getitem__(self, selection: slice) -> HistoryLatents:
        return HistoryLatents(self.latents[selection], self.times[selection])

    def repeat_single(self, count: int) -> HistoryLatents:
        if len(self.latents) != 1 or len(self.times) != 1 or count <= 0:
            raise ValueError("Ensemble history expansion requires one source sample and a positive count")
        return HistoryLatents(self.latents * count, self.times * count)


def pad_for_kernel(value: torch.Tensor, kernel: tuple[int, int, int]) -> torch.Tensor:
    """Replicate the right temporal/spatial boundary to complete convolution cells."""
    t, h, w = value.shape[-3:]
    kt, kh, kw = kernel
    if t % kt == h % kh == w % kw == 0:
        return value
    return F.pad(value, (0, -w % kw, 0, -h % kh, 0, -t % kt), mode="replicate")


def history_frequencies(times: torch.Tensor, height: int, width: int, head_dim: int) -> torch.Tensor:
    """Wan 3D RoPE [T,H,W,D/2], allowing negative fractional history times."""
    sizes = (head_dim - 2 * (head_dim // 3), head_dim // 3, head_dim // 3)
    if head_dim <= 0 or any(size % 2 for size in sizes):
        raise ValueError("History packing requires positive head_dim and even Wan RoPE axis dimensions")
    axes = torch.meshgrid(
        times.float(),
        torch.arange(height, device=times.device).float(),
        torch.arange(width, device=times.device).float(),
        indexing="ij",
    )
    phases = []
    for position, size in zip(axes, sizes, strict=True):
        omega = 1 / (10000 ** (torch.arange(0, size, 2, device=times.device).float() / size))
        phases.append(position[..., None] * omega)
    phase = torch.cat(phases, -1)
    return torch.polar(torch.ones_like(phase), phase)


def pool_frequencies(freqs: torch.Tensor, kernel: tuple[int, int, int]) -> torch.Tensor:
    """Pool complex cos/sin values, without averaging angles or unit-normalizing.

    Accept [T,H,W,D/2] or [B,T,H,W,D/2]; return [S,D/2] or [B,S,D/2].
    """
    single = freqs.ndim == 4
    if single:
        freqs = freqs.unsqueeze(0)
    components = torch.view_as_real(freqs).flatten(-2).permute(0, 4, 1, 2, 3)
    components = F.avg_pool3d(pad_for_kernel(components, kernel), kernel, stride=kernel)
    components = components.permute(0, 2, 3, 4, 1).contiguous()
    result = torch.view_as_complex(components.reshape(*components.shape[:-1], -1, 2)).flatten(1, 3)
    return result[0] if single else result


@lru_cache(maxsize=8)
def _history_rope_constants(
    head_dim: int, device: torch.device, height: int = 12, width: int = 10
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bounded, non-checkpoint cache; keys never depend on GPU tensor values."""
    sizes = (head_dim - 2 * (head_dim // 3), head_dim // 3, head_dim // 3)
    if head_dim <= 0 or any(size % 2 for size in sizes):
        raise ValueError("History packing requires positive head_dim and even Wan RoPE axis dimensions")
    # Keep cached tensors usable outside inference mode.
    with torch.inference_mode(False), torch.no_grad():
        omega = [1 / (10000 ** (torch.arange(0, size, 2, device=device).float() / size)) for size in sizes]
        h = torch.arange(height, device=device).float()[:, None] * omega[1]
        w = torch.arange(width, device=device).float()[:, None] * omega[2]
        spatial = torch.cat((h[:, None].expand(height, width, -1), w[None].expand(height, width, -1)), -1)
        spatial = torch.polar(torch.ones_like(spatial), spatial)
    return omega[0], spatial


def _batched_history_frequencies(times: torch.Tensor, head_dim: int, height: int = 12, width: int = 10) -> torch.Tensor:
    """Return fine-grid complex RoPE [groups,T,H,W,D/2]."""
    omega, spatial = _history_rope_constants(head_dim, times.device, height, width)
    phase = times.float()[..., None] * omega
    temporal = torch.polar(torch.ones_like(phase), phase)
    return torch.cat(
        (
            temporal[:, :, None, None].expand(-1, -1, height, width, -1),
            spatial[None, None].expand(*times.shape, -1, -1, -1),
        ),
        -1,
    )


class HistoryPacking(nn.Module):
    """Project the oldest and newest latents at full patch resolution.

    Intermediate latents use progressively larger spatiotemporal patches.
    On a 24x20 latent grid, zero through six frames produce 0, 120, 240,
    270, 270, 279 and 279 valid tokens, respectively.
    """

    def __init__(self, in_dim: int, hidden_dim: int, head_dim: int, *, latent_shape: tuple[int, int] = (24, 20)) -> None:
        super().__init__()
        sizes = (head_dim - 2 * (head_dim // 3), head_dim // 3, head_dim // 3)
        if head_dim <= 0 or any(size % 2 for size in sizes):
            raise ValueError("History packing requires positive head_dim and even Wan RoPE axis dimensions")
        self.head_dim = head_dim
        self.latent_shape = tuple(latent_shape)
        if len(self.latent_shape) != 2 or any(size <= 0 or size % 2 for size in self.latent_shape):
            raise ValueError("History latent height/width must be positive multiples of the native patch size 2")
        self.grid_shape = tuple(size // 2 for size in self.latent_shape)
        self.proj = nn.Conv3d(in_dim, hidden_dim, (1, 2, 2), stride=(1, 2, 2))
        self.proj_2x = nn.Conv3d(in_dim, hidden_dim, (2, 4, 4), stride=(2, 4, 4))
        self.proj_4x = nn.Conv3d(in_dim, hidden_dim, (4, 8, 8), stride=(4, 8, 8))

    @torch.no_grad()
    def initialize_from_weights(self, weight: torch.Tensor, bias: torch.Tensor) -> None:
        """Expand native video patch weights by repetition and volume normalization."""
        if tuple(weight.shape) != tuple(self.proj.weight.shape) or tuple(bias.shape) != tuple(self.proj.bias.shape):
            raise ValueError("History initialization requires matching native (1,2,2) video patch weights and bias")
        for layer, scale in ((self.proj, 1), (self.proj_2x, 2), (self.proj_4x, 4)):
            layer.weight.copy_(weight.repeat(1, 1, scale, scale, scale) / scale**3)
            layer.bias.copy_(bias)

    def forward(
        self, history: HistoryLatents, reference: torch.Tensor, *, cross_time_scale: float | None = None
    ) -> tuple[torch.Tensor, ...]:
        """Return padded tokens [B,S,D], RoPE [B,S,1,Dh/2], and validity [B,S].

        reference is a video token tensor [B,S_video,D] supplying device/dtype.
        Empty-history rows are masked; an entirely empty-history batch has S=0.
        Frozen VAE execution is the caller's responsibility.
        cross_time_scale optionally adds full-head time-only RoPE in action-row
        units. Convert the times before pooling cos/sin, never after pooling.
        """
        if reference.ndim != 3 or reference.shape[0] == 0 or reference.shape[2] != self.proj.out_channels:
            raise ValueError("History reference must be nonempty video tokens [B,S,hidden_dim]")
        if len(history.latents) != reference.shape[0] or len(history.times) != reference.shape[0]:
            raise ValueError("History batch size must match video")
        batch = len(history.latents)
        token_rows, frequency_rows, cross_rows = ([[] for _ in range(batch)] for _ in range(3))
        buckets = {layer: [] for layer in (self.proj, self.proj_2x, self.proj_4x)}
        for row, (latent, times) in enumerate(zip(history.latents, history.times, strict=True)):
            if (latent is None) != (times is None):
                raise ValueError("History latent and times must both be None for empty history")
            if latent is not None:
                if (
                    latent.ndim != 4
                    or latent.shape[0] != self.proj.in_channels
                    or tuple(latent.shape[-2:]) != self.latent_shape
                ):
                    raise ValueError(f"History requires mosaic VAE latents [in_dim,T,{self.latent_shape}]")
                length = latent.shape[1]
                if not 1 <= length <= 6 or times.shape != (length,):
                    raise ValueError("History requires 1..6 latent frames with aligned times")
                latent = latent.to(reference)
                times = times.to(reference.device)
                groups = [(slice(0, 1), self.proj)]
                if length > 1:
                    groups.append((slice(length - 1, length), self.proj))
                near = max(1, length - 3)
                if length > 2:
                    groups.append((slice(near, length - 1), self.proj_2x))
                if near > 1:
                    groups.append((slice(1, near), self.proj_4x))
                for order, (selection, layer) in enumerate(groups):
                    value = latent[:, selection].unsqueeze(0)
                    position = times[selection]
                    # Each tier has at most one temporal output cell. Pad time
                    # per group, then pad space only once after stacking groups.
                    kt = layer.kernel_size[0]
                    value = pad_for_kernel(value, (kt, 1, 1))
                    if position.shape[0] < kt:
                        position = torch.cat((position, position[-1:].expand(kt - position.shape[0])))
                    buckets[layer].append((row, order, value, position))
        for layer, entries in buckets.items():
            if not entries:
                continue
            values = torch.cat([entry[2] for entry in entries])
            positions = torch.stack([entry[3] for entry in entries])
            tokens = layer(pad_for_kernel(values, layer.kernel_size)).flatten(2).transpose(1, 2)
            kt, kh, kw = layer.kernel_size
            kernel = (kt, kh // 2, kw // 2)
            freqs = pool_frequencies(_batched_history_frequencies(positions, self.head_dim, *self.grid_shape), kernel)
            split_cross = [None] * len(entries)
            if cross_time_scale is not None:
                temporal = temporal_frequencies(positions * cross_time_scale, self.head_dim)
                temporal = temporal[:, :, None, None, :].expand(-1, -1, *self.grid_shape, -1)
                split_cross = pool_frequencies(temporal, kernel).unbind()
            # One unbind backward stacks gradients once, instead of repeatedly
            # allocating a full group-gradient tensor for each selected row.
            for (row, order, _, _), token, freq, cross in zip(
                entries, tokens.unbind(), freqs.unbind(), split_cross, strict=True
            ):
                token_rows[row].append((order, token))
                frequency_rows[row].append((order, freq))
                if cross_time_scale is not None:
                    cross_rows[row].append((order, cross))
        rows, rotations, cross_rotations = [], [], []
        for tokens, freqs, cross in zip(token_rows, frequency_rows, cross_rows, strict=True):
            rows.append(
                torch.cat([value for _, value in sorted(tokens)])
                if tokens
                else reference.new_empty((0, self.proj.out_channels))
            )
            rotations.append(
                torch.cat([value for _, value in sorted(freqs)])
                if freqs
                else torch.empty((0, self.head_dim // 2), device=reference.device, dtype=torch.complex64)
            )
            if cross_time_scale is not None:
                cross_rotations.append(torch.cat([value for _, value in sorted(cross)]) if cross else rotations[-1])
        width = max(row.shape[0] for row in rows)
        packed = torch.stack([F.pad(row, (0, 0, 0, width - len(row))) for row in rows])
        # Keep all new parameters in the graph even when entire ranks lack a tier.
        packed = packed + sum(parameter.reshape(-1)[0] * 0 for parameter in self.parameters())
        freqs = torch.stack([F.pad(row, (0, 0, 0, width - len(row))) for row in rotations]).unsqueeze(2)
        valid = (
            torch.arange(width, device=reference.device)[None]
            < torch.tensor([len(row) for row in rows], device=reference.device)[:, None]
        )
        if cross_time_scale is not None:
            cross_freqs = torch.stack([F.pad(row, (0, 0, 0, width - len(row))) for row in cross_rotations]).unsqueeze(2)
            return packed, freqs, valid, cross_freqs
        return packed, freqs, valid
