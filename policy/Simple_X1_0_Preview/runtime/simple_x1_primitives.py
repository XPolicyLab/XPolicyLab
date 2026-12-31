from __future__ import annotations

import math
from typing import Any
import torch
import torch.nn.functional as F
from torch import nn


def _cfg_get(container: Any, key: str, default: Any = None) -> Any:
    if container is None:
        return default
    try:
        return container.get(key, default)
    except AttributeError:
        return getattr(container, key, default)


def _cfg_bool(container: Any, key: str, default: bool = False) -> bool:
    value = _cfg_get(container, key, default)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _round_up(value: float, multiple: int) -> int:
    return int(math.ceil(float(value) / multiple) * multiple)


class RMSNorm(nn.Module):
    """RMSNorm with fp32 variance accumulation."""

    def __init__(self, hidden_dim: int, eps: float = 1e-06) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_dim))
        self.eps = float(eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        variance = hidden_states.float().square().mean(dim=-1, keepdim=True)
        normalized = hidden_states * torch.rsqrt(variance + self.eps).to(dtype=hidden_states.dtype)
        return normalized * self.weight


class TimestepEncoder(nn.Module):
    """Sinusoidal diffusion-time features followed by a small MLP."""

    def __init__(
        self, hidden_dim: int, *, frequency_dim: int = 256, max_period: float = 10000.0
    ) -> None:
        super().__init__()
        frequency_dim = min(int(frequency_dim), int(hidden_dim))
        frequency_dim -= frequency_dim % 2
        if frequency_dim < 2:
            raise ValueError(f"frequency_dim must resolve to at least 2, got {frequency_dim}")
        half_dim = frequency_dim // 2
        exponent = torch.arange(half_dim, dtype=torch.float32) / max(half_dim - 1, 1)
        self.register_buffer(
            "frequencies", torch.exp(-math.log(float(max_period)) * exponent), persistent=False
        )
        self.mlp = nn.Sequential(
            nn.Linear(frequency_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        arguments = timesteps.float().reshape(-1, 1) * self.frequencies.reshape(1, -1)
        embedding = torch.cat((torch.cos(arguments), torch.sin(arguments)), dim=-1)
        parameter = next(self.mlp.parameters())
        return self.mlp(embedding.to(device=parameter.device, dtype=parameter.dtype))


class TokenMLP(nn.Module):
    """Two-layer projection used for continuous action/state tokens."""

    def __init__(
        self, input_dim: int, hidden_dim: int, *, intermediate_dim: int | None = None
    ) -> None:
        super().__init__()
        intermediate_dim = int(intermediate_dim or hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(input_dim, intermediate_dim),
            nn.SiLU(),
            nn.Linear(intermediate_dim, hidden_dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)


class SwiGLUFeedForward(nn.Module):
    def __init__(self, hidden_dim: int, intermediate_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.up_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states)
        return self.down_proj(hidden_states)
