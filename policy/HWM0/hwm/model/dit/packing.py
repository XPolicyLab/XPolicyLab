"""Pack historical video latents and their rotary position embeddings."""

from dataclasses import dataclass
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class HistoryLatents:
    """Request-local frozen latents [C,T,16,20] and representative RoPE times [T]."""

    latents: list
    times: list

    def __getitem__(self, selection):
        return HistoryLatents(self.latents[selection], self.times[selection])

    def repeat_single(self, count):
        if len(self.latents) != 1:
            raise ValueError("Ensemble history expansion requires one source sample")
        return HistoryLatents(self.latents * count, self.times * count)


def pad_for_kernel(value, kernel):
    t, h, w = value.shape[-3:]
    kt, kh, kw = kernel
    if t % kt == h % kh == w % kw == 0:
        return value
    return F.pad(value, (0, -w % kw, 0, -h % kh, 0, -t % kt), mode="replicate")


def pool_frequencies(freqs, kernel):
    # Average cos/sin, NOT angles or center positions. Do not unit-normalize.
    single = freqs.ndim == 4
    if single:
        freqs = freqs.unsqueeze(0)
    components = torch.view_as_real(freqs).flatten(-2).permute(0, 4, 1, 2, 3)
    components = F.avg_pool3d(pad_for_kernel(components, kernel), kernel, stride=kernel)
    components = components.permute(0, 2, 3, 4, 1).contiguous()
    result = torch.view_as_complex(components.reshape(*components.shape[:-1], -1, 2)).flatten(1, 3)
    return result[0] if single else result


@lru_cache(maxsize=8)
def _history_rope_constants(head_dim: int, device: torch.device, axis_dims=None):
    """Bounded, non-checkpoint cache; keys never depend on GPU tensor values."""
    sizes = axis_dims or (head_dim - 2 * (head_dim // 3), head_dim // 3, head_dim // 3)
    if any(size % 2 for size in sizes):
        raise ValueError("History packing requires even Wan RoPE axis dimensions")
    # A cache first populated during inference must also be safe in training.
    with torch.inference_mode(False), torch.no_grad():
        omega = [1 / (10000 ** (torch.arange(0, size, 2, device=device).float() / size)) for size in sizes]
        h = torch.arange(8, device=device).float()[:, None] * omega[1]
        w = torch.arange(10, device=device).float()[:, None] * omega[2]
        spatial = torch.cat((h[:, None].expand(8, 10, -1), w[None].expand(8, 10, -1)), -1)
        spatial = torch.polar(torch.ones_like(spatial), spatial)
    return omega[0], spatial


def _batched_history_frequencies(times: torch.Tensor, head_dim: int, axis_dims=None) -> torch.Tensor:
    """Return fine-grid complex RoPE [groups,T,8,10,D/2]."""
    omega, spatial = _history_rope_constants(head_dim, times.device, axis_dims)
    phase = times.float()[..., None] * omega
    temporal = torch.polar(torch.ones_like(phase), phase)
    return torch.cat(
        (
            temporal[:, :, None, None].expand(-1, -1, 8, 10, -1),
            spatial[None, None].expand(*times.shape, -1, -1, -1),
        ),
        -1,
    )


class HistoryPacking(nn.Module):
    def __init__(self, in_dim, hidden_dim, head_dim, *, rope_axis_dims=None):
        super().__init__()
        self.head_dim = head_dim
        self.rope_axis_dims = None if rope_axis_dims is None else tuple(rope_axis_dims)
        if self.rope_axis_dims is not None and (
            len(self.rope_axis_dims) != 3
            or sum(self.rope_axis_dims) != head_dim
            or any(size <= 0 or size % 2 for size in self.rope_axis_dims)
        ):
            raise ValueError("History RoPE requires three positive even axis dimensions summing to head_dim")
        self.proj = nn.Conv3d(in_dim, hidden_dim, (1, 2, 2), stride=(1, 2, 2))
        self.proj_2x = nn.Conv3d(in_dim, hidden_dim, (2, 4, 4), stride=(2, 4, 4))
        self.proj_4x = nn.Conv3d(in_dim, hidden_dim, (4, 8, 8), stride=(4, 8, 8))

    @torch.no_grad()
    def initialization_state_dict(self, weight: torch.Tensor, bias: torch.Tensor) -> dict[str, torch.Tensor]:
        """Derive all history projections from native patch weights in source precision."""
        if tuple(weight.shape) != tuple(self.proj.weight.shape) or tuple(weight.shape[2:]) != (1, 2, 2):
            raise ValueError("History initialization requires matching native (1,2,2) video patch weights")
        if tuple(bias.shape) != tuple(self.proj.bias.shape):
            raise ValueError("History initialization requires matching video patch bias")
        values = {}
        for name, scale in (("proj", 1), ("proj_2x", 2), ("proj_4x", 4)):
            values[name + ".weight"] = weight.repeat(1, 1, scale, scale, scale) / scale**3
            values[name + ".bias"] = bias.clone()
        return values

    @torch.no_grad()
    def initialize_from_weights(self, weight, bias):
        values = self.initialization_state_dict(weight, bias)
        for name, parameter in self.named_parameters():
            parameter.copy_(values[name])

    def forward(self, history: HistoryLatents, reference):
        """Return packed head tokens, native pooled RoPE, and validity masks."""
        if len(history.latents) != reference.shape[0] or len(history.times) != reference.shape[0]:
            raise ValueError("History batch size must match video")
        batch = len(history.latents)
        token_rows, frequency_rows = ([[] for _ in range(batch)] for _ in range(2))
        buckets = {layer: [] for layer in (self.proj, self.proj_2x, self.proj_4x)}
        for row, (latent, times) in enumerate(zip(history.latents, history.times, strict=True)):
            if latent is not None:
                if latent.ndim != 4 or tuple(latent.shape[-2:]) != (16, 20):
                    raise ValueError("History requires head VAE latents [C,T,16,20]")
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
            freqs = pool_frequencies(
                _batched_history_frequencies(positions, self.head_dim, self.rope_axis_dims), kernel
            )
            # One unbind backward stacks gradients once; repeated indexing would
            # allocate a full group-gradient tensor for every selected row.
            for (row, order, _, _), token, freq in zip(entries, tokens.unbind(), freqs.unbind(), strict=True):
                token_rows[row].append((order, token))
                frequency_rows[row].append((order, freq))
        rows, rotations = [], []
        for tokens, freqs in zip(token_rows, frequency_rows, strict=True):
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
        width = max(row.shape[0] for row in rows)
        packed = torch.stack([F.pad(row, (0, 0, 0, width - len(row))) for row in rows])
        # Keep absent tiers in the graph with the same weight-before-bias
        # backward order as Conv3d. Reversing each anchor pair makes autograd's
        # traversal match active tiers; otherwise ZeRO buckets can differ across
        # ranks and reduce unrelated gradient elements together.
        packed = packed + sum(
            parameter.reshape(-1)[0] * 0
            for layer in (self.proj, self.proj_2x, self.proj_4x)
            for parameter in (layer.bias, layer.weight)
        )
        freqs = torch.stack([F.pad(row, (0, 0, 0, width - len(row))) for row in rotations]).unsqueeze(2)
        valid = (
            torch.arange(width, device=reference.device)[None]
            < torch.tensor([len(row) for row in rows], device=reference.device)[:, None]
        )
        return packed, freqs, valid
