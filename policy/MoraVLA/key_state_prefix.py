from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .state_patches import pack_state_patches, validate_state_patch_settings


class KeyStatePrefixProjector(nn.Module):
    def __init__(
        self,
        state_dim: int,
        hidden_size: int,
        *,
        use_age: bool = True,
        age_frequencies: int = 8,
        min_age_period_s: float = 1.0,
        max_age_period_s: float = 128.0,
        patch_size: int = 1,
        max_tokens: int | None = None,
    ) -> None:
        super().__init__()
        validate_state_patch_settings(patch_size, max_tokens, parameter="key_state_prefix")
        if not isinstance(use_age, bool):
            raise TypeError("key-state use_age must be a boolean")
        for name, value in (
            ("state_dim", state_dim),
            ("hidden_size", hidden_size),
            ("age_frequencies", age_frequencies),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if not (
            math.isfinite(min_age_period_s)
            and math.isfinite(max_age_period_s)
            and 0 < min_age_period_s <= max_age_period_s
        ):
            raise ValueError("key-state age periods must satisfy 0 < min_age_period_s <= max_age_period_s")
        self.state_dim = state_dim
        self.use_age = use_age
        self.age_frequencies = age_frequencies
        self.min_age_period_s = float(min_age_period_s)
        self.max_age_period_s = float(max_age_period_s)
        self.patch_size = patch_size
        self.max_tokens = max_tokens
        frame_width = state_dim + 2 * age_frequencies + int(patch_size > 1)
        self.input_proj = nn.Linear(patch_size * frame_width, hidden_size)
        self.output_proj = nn.Linear(hidden_size, hidden_size)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def encode_age(self, age_s: torch.Tensor) -> torch.Tensor:
        if age_s.ndim != 1 or not bool(torch.isfinite(age_s).all()) or bool((age_s < 0).any()):
            raise ValueError("key-state age_s must be a finite, non-negative 1D tensor in seconds")
        if not self.use_age:
            return torch.zeros(age_s.shape[0], 2 * self.age_frequencies, device=age_s.device, dtype=torch.float32)
        periods = torch.logspace(
            math.log10(self.min_age_period_s),
            math.log10(self.max_age_period_s),
            self.age_frequencies,
            device=age_s.device,
            dtype=torch.float32,
        )
        angles = 2 * math.pi * age_s.float().unsqueeze(-1) / periods
        return torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)

    def forward(
        self, states: torch.Tensor, age_s: torch.Tensor, frame_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.patch_size > 1:
            features = self._patch_features(states, age_s, frame_mask)
            return self.output_proj(F.silu(self.input_proj(features.to(self.input_proj.weight.dtype))))
        if states.ndim != 2 or states.shape[-1] != self.state_dim:
            raise ValueError(f"key states must have shape [K, {self.state_dim}], got {tuple(states.shape)}")
        if age_s.shape != states.shape[:1]:
            raise ValueError(f"key-state ages must have shape [{states.shape[0]}], got {tuple(age_s.shape)}")
        if not bool(torch.isfinite(states).all()):
            raise ValueError("key states must contain only finite normalized values")
        weight_dtype = self.input_proj.weight.dtype
        features = torch.cat((states.float(), self.encode_age(age_s)), dim=-1).to(weight_dtype)
        return self.output_proj(F.silu(self.input_proj(features)))

    def _patch_features(
        self, states: torch.Tensor, age_s: torch.Tensor, frame_mask: torch.Tensor | None
    ) -> torch.Tensor:
        if states.ndim != 3 or states.shape[1:] != (self.patch_size, self.state_dim):
            raise ValueError(f"key-state patches must have shape [K,{self.patch_size},{self.state_dim}]")
        if age_s.shape != states.shape[:2]:
            raise ValueError("key-state patch ages must have shape [K,P] matching states")
        if frame_mask is None or frame_mask.dtype != torch.bool or frame_mask.shape != age_s.shape:
            raise ValueError("key-state patch frame_mask must be bool [K,P] matching states")
        if frame_mask.device != states.device or age_s.device != states.device:
            raise ValueError("key-state patch states, ages and frame_mask must be on the same device")
        if not bool(frame_mask.any(dim=1).all()):
            raise ValueError("key-state patch tokens must contain at least one measured frame")
        if not bool(torch.isfinite(states[frame_mask]).all()):
            raise ValueError("key-state patches must contain finite normalized values at valid frames")
        clean_states = torch.where(frame_mask.unsqueeze(-1), states.float(), 0)
        clean_ages = torch.where(frame_mask, age_s, 0)
        age_features = self.encode_age(clean_ages.reshape(-1)).reshape(*age_s.shape, -1)
        age_features = torch.where(frame_mask.unsqueeze(-1), age_features, 0)
        return torch.cat((clean_states, age_features, frame_mask.float().unsqueeze(-1)), dim=-1).flatten(start_dim=1)


def add_key_state_embeddings(
    embeddings: torch.Tensor,
    lang_tokens: torch.Tensor,
    token_id: int,
    key_states: torch.Tensor,
    key_states_mask: torch.Tensor,
    key_states_age_s: torch.Tensor,
    projector: KeyStatePrefixProjector,
    key_state_patch_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    batch_size, seq_len, hidden_size = embeddings.shape
    if lang_tokens.shape != (batch_size, seq_len):
        raise ValueError(f"lang_tokens must have shape {(batch_size, seq_len)}, got {tuple(lang_tokens.shape)}")
    if key_states.ndim != 3 or key_states.shape[0] != batch_size:
        raise ValueError(f"key_states must have shape [B={batch_size}, N, D], got {tuple(key_states.shape)}")
    if key_states_mask.shape != key_states.shape[:2] or key_states_age_s.shape != key_states.shape[:2]:
        raise ValueError("key_states_mask and key_states_age_s must have shape [B, N] matching key_states")
    placeholders = lang_tokens.eq(token_id)
    mask = key_states_mask.to(device=lang_tokens.device, dtype=torch.bool)
    tokens_per_row = placeholders.sum(dim=1)
    patches = None
    if projector.patch_size > 1:
        patches = pack_state_patches(
            key_states.to(embeddings.device),
            mask,
            key_states_age_s.to(embeddings.device),
            patch_size=projector.patch_size,
            max_tokens=projector.max_tokens,
            patch_indices=key_state_patch_indices,
        )
        expected_per_row = patches.token_mask.sum(dim=1)
    else:
        expected_per_row = mask.sum(dim=1)
        if projector.max_tokens is not None and bool((expected_per_row > projector.max_tokens).any()):
            raise ValueError("key-state history exceeds projector.max_tokens; increase the token budget")
    if not torch.equal(tokens_per_row, expected_per_row):
        raise ValueError(
            f"key-state placeholder count {tokens_per_row.tolist()} does not match valid key-state patches "
            f"{expected_per_row.tolist()}; align processor/model key_state_token and patch_size"
        )
    if not bool(placeholders.any()):
        return embeddings
    if patches is None:
        deltas = projector(
            key_states[mask].to(embeddings.device),
            key_states_age_s[mask].to(embeddings.device),
        )
    else:
        valid = patches.token_mask
        deltas = projector(patches.states[valid], patches.age_s[valid], patches.frame_mask[valid])
    flat = embeddings.reshape(batch_size * seq_len, hidden_size)
    positions = placeholders.reshape(-1).nonzero(as_tuple=True)[0]
    return flat.index_add(0, positions, deltas.to(flat.dtype)).view(batch_size, seq_len, hidden_size)
