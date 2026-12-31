"""Layer-wise VLM-to-DiT projector, proprioceptive state encoder, and action frame flag embedding."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .action_head import FastTokens

NUM_FRAME_FLAGS = 3
DEFAULT_FRAME_FLAG = 2


def build_layer_map(
    num_vlm_layers: int,
    num_dit_layers: int,
    interleave_self_attention: bool,
    layer_map: list[int] | None = None,
) -> list[int | None]:
    cross_blocks = [i for i in range(num_dit_layers) if not (interleave_self_attention and i % 2 == 1)]
    if layer_map is None:
        layer_map = [(k + 1) * num_vlm_layers // len(cross_blocks) for k in range(len(cross_blocks))]
    if len(layer_map) != len(cross_blocks):
        raise ValueError(f"layer_map has {len(layer_map)} entries for {len(cross_blocks)} cross-attention blocks")
    block_to_layer: list[int | None] = [None] * num_dit_layers
    for block, layer in zip(cross_blocks, layer_map, strict=True):
        block_to_layer[block] = int(layer)
    return block_to_layer


class LayerwiseProjector(nn.ModuleList):
    def __init__(self, layer_map: list[int | None], vlm_hidden_dim: int, dit_hidden_dim: int) -> None:
        super().__init__(
            (
                nn.Identity()
                if layer is None or vlm_hidden_dim == dit_hidden_dim
                else nn.Sequential(nn.LayerNorm(vlm_hidden_dim), nn.Linear(vlm_hidden_dim, dit_hidden_dim))
            )
            for layer in layer_map
        )
        self.layer_map = layer_map

    def forward(self, hidden_states: tuple[torch.Tensor, ...]) -> list[torch.Tensor | None]:
        return [
            None if layer is None else projection(hidden_states[layer])
            for projection, layer in zip(self, self.layer_map, strict=True)
        ]


class StateEncoder(nn.Module):
    def __init__(
        self,
        state_dim: int,
        dit_hidden_dim: int,
        token_type: int = 0,
        hidden_dim: int = 1024,
        state_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.token_type = token_type
        self.state_dropout = float(state_dropout)
        self.layer1 = nn.Linear(state_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, dit_hidden_dim)

    def forward(self, state: torch.Tensor, relative_time: torch.Tensor, valid: torch.Tensor) -> FastTokens:
        tokens = self.layer2(F.relu(self.layer1(state)))
        if self.training and self.state_dropout > 0.0:
            keep = torch.rand((state.shape[0], 1), device=state.device) >= self.state_dropout
            valid = valid & keep
        time_range = relative_time[..., None].expand(-1, -1, 2)
        token_type = torch.full(tokens.shape[:2], self.token_type, dtype=torch.long, device=tokens.device)
        return FastTokens(tokens=tokens, token_valid=valid, time_range=time_range, token_type=token_type)


class FrameFlagEmbedding(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(NUM_FRAME_FLAGS, width))

    def forward(self, flags: torch.Tensor) -> torch.Tensor:
        return self.weight[flags]
