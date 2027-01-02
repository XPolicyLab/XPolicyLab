from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn


class VLMStateTokenEncoder(nn.Module):
    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dim: int,
        vlm_hidden_size: int,
        num_tokens: int,
        dropout: float,
        init_scale: float,
        slot_spans: Sequence[tuple[int, int]] | None = None,
        slot_names: Sequence[str] | None = None,
    ) -> None:
        super().__init__()
        values = {
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "vlm_hidden_size": vlm_hidden_size,
            "num_tokens": num_tokens,
        }
        for name, value in values.items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if not isinstance(dropout, (int, float)) or isinstance(dropout, bool) or not 0.0 <= float(dropout) < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout!r}")
        if not isinstance(init_scale, (int, float)) or isinstance(init_scale, bool) or float(init_scale) < 0.0:
            raise ValueError(f"init_scale must be non-negative, got {init_scale!r}")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.vlm_hidden_size = vlm_hidden_size
        self.num_tokens = num_tokens
        self.slot_spans = tuple(slot_spans) if slot_spans is not None else None
        self.slot_names = tuple(slot_names or ())
        if self.slot_spans is not None:
            if len(self.slot_spans) != num_tokens:
                raise ValueError(
                    f"slot_spans must contain exactly num_tokens={num_tokens} entries, got {len(self.slot_spans)}"
                )
            if self.slot_names and len(self.slot_names) != num_tokens:
                raise ValueError("slot_names must match slot_spans")
            for start, stop in self.slot_spans:
                if (
                    not isinstance(start, int)
                    or not isinstance(stop, int)
                    or start < 0
                    or stop <= start
                    or stop > input_dim
                ):
                    raise ValueError(f"slot span {(start, stop)!r} must be a non-empty slice of [0, {input_dim}]")
            slot_width = max(stop - start for start, stop in self.slot_spans)
            self.slot_width = slot_width
            self.slot_embedding = nn.Parameter(torch.zeros(num_tokens, hidden_dim))
            nn.init.normal_(self.slot_embedding, mean=0.0, std=hidden_dim**-0.5)
            output_dim = hidden_dim
            mlp_input_dim = slot_width * 2
        else:
            self.slot_width = None
            self.slot_embedding = None
            output_dim = num_tokens * hidden_dim
            mlp_input_dim = input_dim * 2
        self.mlp = nn.Sequential(
            nn.Linear(mlp_input_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, output_dim),
        )
        self.projector = nn.Linear(hidden_dim, vlm_hidden_size)
        self._reset_projector(float(init_scale))

    def _reset_projector(self, init_scale: float) -> None:
        if init_scale == 0.0:
            nn.init.zeros_(self.projector.weight)
            nn.init.zeros_(self.projector.bias)
            return
        nn.init.normal_(self.projector.weight, mean=0.0, std=init_scale)
        nn.init.zeros_(self.projector.bias)

    def forward(self, state: torch.Tensor, state_valid_mask: torch.Tensor) -> torch.Tensor:
        if state.ndim != 2:
            raise ValueError(f"state must have shape [B, {self.input_dim}], got {tuple(state.shape)}")
        if state.shape[-1] != self.input_dim:
            raise ValueError(f"state last dimension must be {self.input_dim}, got {state.shape[-1]}")
        if state_valid_mask.shape != state.shape:
            raise ValueError(
                f"state_valid_mask must match state shape {tuple(state.shape)}, got {tuple(state_valid_mask.shape)}"
            )
        mask = state_valid_mask.to(device=state.device, dtype=torch.float32)
        if not bool(torch.isfinite(mask).all()) or bool(((mask != 0) & (mask != 1)).any()):
            raise ValueError("state_valid_mask must contain only finite binary values")
        masked_state = state.float() * mask
        mlp_dtype = self.mlp[0].weight.dtype
        if self.slot_spans is None:
            encoded = self.mlp(torch.cat((masked_state, mask), dim=-1).to(mlp_dtype)).reshape(
                state.shape[0],
                self.num_tokens,
                self.hidden_dim,
            )
        else:
            slot_state = torch.zeros(
                state.shape[0],
                self.num_tokens,
                self.slot_width,
                dtype=torch.float32,
                device=state.device,
            )
            slot_mask = torch.zeros_like(slot_state)
            for index, (start, stop) in enumerate(self.slot_spans):
                width = stop - start
                slot_state[:, index, :width] = masked_state[:, start:stop]
                slot_mask[:, index, :width] = mask[:, start:stop]
            encoded = self.mlp(torch.cat((slot_state, slot_mask), dim=-1).to(mlp_dtype))
            encoded = encoded + self.slot_embedding[None, :, :]
        return self.projector(encoded)


def insert_prefix_tokens(
    values: torch.Tensor,
    insert_indices: torch.Tensor,
    inserted: torch.Tensor,
) -> torch.Tensor:
    if values.ndim < 2:
        raise ValueError(f"values must have a batch and sequence dimension, got {tuple(values.shape)}")
    if insert_indices.ndim != 1:
        raise ValueError(f"insert_indices must have shape [B], got {tuple(insert_indices.shape)}")
    batch_size, sequence_length = values.shape[:2]
    if insert_indices.shape[0] != batch_size:
        raise ValueError(f"insert_indices batch dimension must be {batch_size}, got {insert_indices.shape[0]}")
    insert_indices = insert_indices.to(device=values.device, dtype=torch.long)
    if bool(insert_indices.lt(0).any()) or bool(insert_indices.gt(sequence_length).any()):
        raise ValueError(f"insert_indices must be in [0, {sequence_length}]")

    if inserted.ndim != values.ndim or inserted.shape[0] != batch_size or inserted.shape[1] < 1:
        raise ValueError(
            f"inserted must have shape [B, N, ...] matching values rank {values.ndim}, got {tuple(inserted.shape)}"
        )
    if inserted.shape[2:] != values.shape[2:]:
        raise ValueError(
            f"inserted trailing dimensions must match values, got {tuple(inserted.shape[2:])} "
            f"vs {tuple(values.shape[2:])}"
        )
    inserted = inserted.to(device=values.device, dtype=values.dtype)
    num_tokens = inserted.shape[1]
    output_length = sequence_length + num_tokens
    positions = torch.arange(output_length, device=values.device)
    is_state = positions[None, :] >= insert_indices[:, None]
    is_state = is_state & (positions[None, :] < insert_indices[:, None] + num_tokens)
    token_indices = (positions[None, :] - num_tokens * (positions[None, :] >= insert_indices[:, None])).clamp(
        min=0,
        max=sequence_length - 1,
    )
    state_indices = (positions[None, :] - insert_indices[:, None]).clamp(min=0, max=num_tokens - 1)

    trailing_ones = [1] * (values.ndim - 2)
    gather_shape = [batch_size, output_length, *values.shape[2:]]
    token_indices = token_indices.reshape([batch_size, output_length, *trailing_ones]).expand(gather_shape)
    state_indices = state_indices.reshape([batch_size, output_length, *trailing_ones]).expand(gather_shape)
    source_values = values.gather(1, token_indices)
    inserted_values = inserted.gather(1, state_indices)
    select_state = is_state.reshape(batch_size, output_length, *([1] * (values.ndim - 2)))
    return torch.where(select_state, inserted_values, source_values)


def insert_mrope_positions(
    positions: torch.Tensor,
    insert_indices: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    if positions.ndim != 3 or positions.shape[0] != 3:
        raise ValueError(f"positions must have shape [3, B, L], got {tuple(positions.shape)}")
    batch_size, sequence_length = positions.shape[1:]
    insert_indices = insert_indices.to(device=positions.device, dtype=torch.long)
    if insert_indices.shape != (batch_size,):
        raise ValueError(f"insert_indices must have shape [{batch_size}], got {tuple(insert_indices.shape)}")
    if not isinstance(num_tokens, int) or isinstance(num_tokens, bool) or num_tokens < 1:
        raise ValueError(f"num_tokens must be a positive integer, got {num_tokens!r}")

    batch_index = torch.arange(batch_size, device=positions.device)
    clamped = insert_indices.clamp(max=sequence_length - 1)
    next_positions = positions[:, batch_index, clamped]
    has_suffix = insert_indices.lt(sequence_length)
    end_positions = positions[:, batch_index, sequence_length - 1] + 1
    next_positions = torch.where(has_suffix[None, :], next_positions, end_positions)
    offsets = torch.arange(num_tokens, device=positions.device, dtype=positions.dtype)
    state_positions = next_positions[:, :, None] + offsets[None, None, :]

    shifted_source = (
        positions
        + (insert_indices[None, :, None] <= torch.arange(sequence_length, device=positions.device)) * num_tokens
    )
    source_for_insert = shifted_source.permute(1, 2, 0)
    state_for_insert = state_positions.permute(1, 2, 0)
    return insert_prefix_tokens(source_for_insert, insert_indices, state_for_insert).permute(2, 0, 1)


def remap_prefix_indices(
    indices: torch.Tensor,
    insert_indices: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    if indices.ndim != 1 or insert_indices.ndim != 1:
        raise ValueError("indices and insert_indices must both have shape [B]")
    if indices.shape != insert_indices.shape:
        raise ValueError(
            f"indices and insert_indices must have matching shapes, got {tuple(indices.shape)} "
            f"and {tuple(insert_indices.shape)}"
        )
    if not isinstance(num_tokens, int) or isinstance(num_tokens, bool) or num_tokens < 1:
        raise ValueError(f"num_tokens must be a positive integer, got {num_tokens!r}")
    indices = indices.to(device=insert_indices.device, dtype=torch.long)
    return indices + num_tokens * indices.ge(insert_indices.to(dtype=torch.long))
