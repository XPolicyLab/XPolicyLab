from __future__ import annotations

from typing import NamedTuple

import torch


def validate_state_patch_settings(
    patch_size: int,
    max_tokens: int | None,
    *,
    num_states: int | None = None,
    parameter: str = "key_state_history",
) -> None:
    if isinstance(patch_size, bool) or not isinstance(patch_size, int) or patch_size < 1:
        raise ValueError(f"{parameter}.patch_size must be an integer >= 1")
    if max_tokens is not None and (isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1):
        raise ValueError(f"{parameter}.max_tokens must be an integer >= 1 or null")
    if num_states is not None:
        if isinstance(num_states, bool) or not isinstance(num_states, int) or num_states < 0:
            raise ValueError(f"{parameter}.num_states must be an integer >= 0")
        required = (num_states + patch_size - 1) // patch_size
        if max_tokens is not None and required > max_tokens:
            raise ValueError(
                f"{parameter}.num_states={num_states} requires {required} tokens at patch_size={patch_size}, "
                f"exceeding max_tokens={max_tokens}; increase max_tokens or reduce num_states"
            )


def state_patch_token_count(num_states: int, patch_size: int, *, max_tokens: int | None = None) -> int:
    validate_state_patch_settings(patch_size, max_tokens, num_states=num_states)
    return (num_states + patch_size - 1) // patch_size


class StatePatches(NamedTuple):
    states: torch.Tensor
    age_s: torch.Tensor
    frame_mask: torch.Tensor
    token_mask: torch.Tensor


def pack_state_patches(
    states: torch.Tensor,
    mask: torch.Tensor,
    age_s: torch.Tensor,
    *,
    patch_size: int,
    max_tokens: int | None = None,
    patch_indices: torch.Tensor | None = None,
) -> StatePatches:
    validate_state_patch_settings(patch_size, max_tokens)
    if (
        not isinstance(states, torch.Tensor)
        or states.ndim != 3
        or not states.is_floating_point()
        or states.shape[-1] < 1
    ):
        raise ValueError("states must be a floating tensor with shape [B,N,D>0]")
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.shape != states.shape[:2]:
        raise ValueError("mask must be a bool tensor [B,N] matching states")
    if not isinstance(age_s, torch.Tensor) or not age_s.is_floating_point() or age_s.shape != mask.shape:
        raise ValueError("age_s must be a floating tensor [B,N] matching states")
    if states.device != mask.device or states.device != age_s.device:
        raise ValueError("states, mask and age_s must be on the same device")
    if mask.shape[1] > 1 and bool((mask[:, 1:] & ~mask[:, :-1]).any()):
        raise ValueError("mask must be left-aligned, with states ordered oldest to newest")
    if not bool(torch.isfinite(states[mask]).all()):
        raise ValueError("states must contain finite values at valid history rows")
    if not bool(torch.isfinite(age_s[mask]).all()) or bool((age_s[mask] <= 0).any()):
        raise ValueError("age_s must contain finite positive seconds at strictly past valid rows")
    if mask.shape[1] > 1 and bool(((age_s[:, 1:] >= age_s[:, :-1]) & mask[:, 1:]).any()):
        raise ValueError("age_s must decrease in oldest-to-newest history order")

    batch_size, capacity, state_dim = states.shape
    if patch_indices is not None:
        if patch_indices.dtype != torch.long or patch_indices.shape != (batch_size, max_tokens, patch_size):
            raise ValueError("patch_indices must be long [B,max_tokens,patch_size]")
        indices = patch_indices.to(states.device)
        valid = indices >= 0
        ordered = valid.flatten(1).long().cumsum(1).reshape_as(indices) - 1
        if not torch.equal(torch.where(valid, ordered, -1), indices) or not torch.equal(valid.sum((1, 2)), mask.sum(1)):
            raise ValueError(
                "patch_indices must reference each valid state row exactly once in order, with -1 for gaps"
            )
        rows = indices.clamp_min(0).flatten(1)
        values = states.gather(1, rows.unsqueeze(-1).expand(-1, -1, state_dim)).reshape(*indices.shape, state_dim)
        ages = age_s.gather(1, rows).reshape_as(indices)
        return StatePatches(
            torch.where(valid.unsqueeze(-1), values, 0), torch.where(valid, ages, 0), valid, valid.any(-1)
        )

    counts = mask.sum(dim=1)
    token_counts = (counts + patch_size - 1) // patch_size
    if max_tokens is not None and bool((token_counts > max_tokens).any()):
        raise ValueError(
            "valid history exceeds max_tokens at this patch_size; increase the budget instead of discarding states"
        )
    patch_capacity = (capacity + patch_size - 1) // patch_size
    if max_tokens is not None:
        patch_capacity = min(patch_capacity, max_tokens)
    if capacity == 0:
        return StatePatches(
            states.new_zeros(batch_size, 0, patch_size, state_dim),
            age_s.new_zeros(batch_size, 0, patch_size),
            mask.new_zeros(batch_size, 0, patch_size),
            mask.new_zeros(batch_size, 0),
        )

    left_padding = (-counts).remainder(patch_size)
    destinations = torch.arange(patch_capacity * patch_size, device=states.device)
    source_rows = destinations.unsqueeze(0) - left_padding.unsqueeze(1)
    valid = (source_rows >= 0) & (source_rows < counts.unsqueeze(1))
    source_rows = source_rows.clamp(0, capacity - 1)
    grouped_states = states.gather(1, source_rows.unsqueeze(-1).expand(-1, -1, state_dim))
    grouped_ages = age_s.gather(1, source_rows)
    grouped_states = torch.where(valid.unsqueeze(-1), grouped_states, 0).reshape(
        batch_size, patch_capacity, patch_size, state_dim
    )
    grouped_ages = torch.where(valid, grouped_ages, 0).reshape(batch_size, patch_capacity, patch_size)
    frame_mask = valid.reshape(batch_size, patch_capacity, patch_size)
    return StatePatches(grouped_states, grouped_ages, frame_mask, frame_mask.any(dim=-1))
