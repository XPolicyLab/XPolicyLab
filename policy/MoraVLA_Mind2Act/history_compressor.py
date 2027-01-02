from __future__ import annotations

from torch import nn
from torch.nn import functional as F


class ResidualConvBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        groups = next(value for value in (32, 16, 8, 4, 2, 1) if channels % value == 0)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, inputs):
        hidden = self.conv1(F.silu(self.norm1(inputs)))
        return inputs + self.conv2(F.silu(self.norm2(hidden)))


class HistoryCompressor(nn.Module):
    def __init__(self, in_dim, hidden_dim=512, output_init_std=1e-3):
        super().__init__()
        self.in_dim = in_dim
        self.input_norm = nn.LayerNorm(in_dim)
        self.input_projection = nn.Conv2d(in_dim, hidden_dim, 1)
        self.stages = nn.ModuleList(
            [
                nn.Sequential(
                    ResidualConvBlock(hidden_dim),
                    nn.Conv2d(hidden_dim, hidden_dim, 3, stride=2, padding=1),
                )
                for _ in range(2)
            ]
        )
        self.bottleneck = ResidualConvBlock(hidden_dim)
        self.output_projection = nn.Conv2d(hidden_dim, in_dim, 1)
        nn.init.normal_(self.output_projection.weight, std=output_init_std)
        nn.init.zeros_(self.output_projection.bias)

    def forward(self, frame_tokens):
        if frame_tokens.ndim != 4 or frame_tokens.shape[1] != self.in_dim:
            raise ValueError(f"history compressor expects [F,{self.in_dim},H,W]")
        return self._forward_frames(frame_tokens)

    def _forward_frames(self, frame_tokens):
        hidden = frame_tokens.to(dtype=self.input_projection.weight.dtype)
        if hidden.shape[-2:] != (16, 16):
            hidden = F.adaptive_avg_pool2d(hidden, (16, 16))
        hidden = self.input_norm(hidden.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        hidden = self.input_projection(hidden)
        for stage in self.stages:
            hidden = stage(hidden)
        return self.output_projection(self.bottleneck(hidden)).flatten(2).transpose(1, 2)
