# Adapted from Wan2.2 (Copyright 2024-2025 The Alibaba Wan Team Authors).
# Original implementation is licensed under Apache-2.0.
"""Joint video and action transformer for SYNWorld-V1 inference."""

from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor, nn

from ..checkpoint import read_json
from .config import WAMConfig
from .inputs import ModelInputs, TextContext, VideoKVCache
from .kernels import Modulation
from .layers import JointBlock, rotary_frequencies


class CurrentStateMLP(nn.Module):
    """Embed the absolute state at the control tick that anchors the prediction."""

    def __init__(self, width: int, dim: int) -> None:
        super().__init__()
        self.projection = nn.Linear(width, dim)
        self.residual = nn.Linear(dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the input projection and a residual correction."""
        x = self.projection(x)
        return x + self.residual(F.gelu(x, approximate="tanh"))


class VideoHead(nn.Module):
    """Map video tokens to velocities for the next denoising step."""

    def __init__(self, config: WAMConfig) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(config.dim, eps=config.eps, elementwise_affine=False)
        self.head = nn.Linear(config.dim, 4 * config.out_dim)
        self.modulation = nn.Parameter(torch.randn(1, 2, config.dim) / config.dim**0.5)

    def forward(self, x: Tensor, time: Tensor) -> Tensor:
        """Modulate normalized features before the patch projection."""
        shift, scale = (self.modulation + time.unsqueeze(1)).unbind(1)
        return self.head(self.norm(x) * (1 + scale) + shift)


def _embedding(width: int, dim: int, activation: nn.Module) -> nn.Sequential:
    return nn.Sequential(nn.Linear(width, dim), activation, nn.Linear(dim, dim))


class WAMDenoiser(nn.Module):
    """Denoise video patches, then predict actions conditioned on the last video input."""

    def __init__(self, config: WAMConfig) -> None:
        super().__init__()
        self.config = config
        self.head_dim = config.dim // config.num_heads
        self.patch_embedding = nn.Conv3d(
            config.in_dim, config.dim, config.patch_size, stride=config.patch_size
        )
        self.text_embedding = _embedding(config.text_dim, config.dim, nn.GELU(approximate="tanh"))
        self.time_embedding = _embedding(config.freq_dim, config.dim, nn.SiLU())
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(config.dim, config.dim * 6))
        self.blocks = nn.ModuleList(JointBlock(config) for _ in range(config.num_layers))
        self.head = VideoHead(config)
        action = config.action_config
        self.action_embedding = nn.Linear(action.action_dim, action.dim)
        self.action_state_mlp = CurrentStateMLP(action.action_dim, action.dim)
        self.action_text_embedding = _embedding(config.text_dim, action.dim, nn.GELU(approximate="tanh"))
        self.action_time_embedding = _embedding(config.freq_dim, action.dim, nn.SiLU())
        self.action_time_projection = nn.Sequential(nn.SiLU(), nn.Linear(action.dim, 6 * action.dim))
        self.action_head = nn.Linear(action.dim, action.action_dim)

    def _time_features(self, times: Tensor, *, action: bool) -> tuple[Tensor, Modulation]:
        """Project each distinct timestep once and broadcast it across its tokens."""
        # Pad to the same FP32 GEMM geometry for full and cached calls.
        with torch.autocast(times.device.type, enabled=False):
            rows, inverse = torch.unique_consecutive(times, return_inverse=True)
            rows = F.pad(rows, (0, -len(rows) % 32))
            half = self.config.freq_dim // 2
            frequencies = 10000 ** (-torch.arange(half, device=times.device, dtype=torch.float64) / half)
            phases = torch.outer(rows.double(), frequencies)
            features = torch.cat((phases.cos(), phases.sin()), dim=1).float()
            embed = self.action_time_embedding if action else self.time_embedding
            project = self.action_time_projection if action else self.time_projection
            time = embed(features)
            factors = project(time).unflatten(-1, (6, -1))
            if not action and times.is_cuda:
                return time.index_select(0, inverse), (factors, inverse)
            return time.index_select(0, inverse), (factors.index_select(0, inverse), None)

    def project_text(self, text: Tensor) -> TextContext:
        """Project the unpadded UMT5 tokens once for all denoising steps."""
        # Padding passes through both biased MLPs. Retain a prefix including padding
        # in short contexts so attention can restore its full softmax weight.
        context = F.pad(text.float(), (0, 0, 0, self.config.text_len - len(text)))
        rows = 64 if len(text) < 64 else len(context)
        action = self.action_text_embedding(context)[:rows]
        return TextContext(self.text_embedding(context)[:rows], action)

    def _video_features(
        self,
        inputs: ModelInputs,
        future: Tensor,
        timestep: float,
        context: TextContext,
        cache: list[tuple[Tensor, Tensor]] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Attend jointly over video and measured states, optionally retaining each layer's K/V."""
        patches = torch.cat((inputs.video_history, future))
        states = inputs.action_history
        times = patches.new_zeros(len(patches))
        times[len(inputs.video_history) :] = timestep
        positions = inputs.video_positions
        frame_times = inputs.video_time_positions.double().index_select(0, positions[:, 0].long())
        reference = self.config.action_config.rope_reference_fps
        video_rope = rotary_frequencies(
            self.head_dim, frame_times * (reference / inputs.video_fps), positions[:, 1:]
        )
        # A latent frame spans four action ticks at the reference frame rate.
        state_times = inputs.action_positions[: len(states)].double() * (reference / 4 / inputs.action_fps)
        state_rope = rotary_frequencies(self.head_dim, state_times)

        # Inputs are already patchified. Round the projection before adding the Conv3d bias.
        weight = self.patch_embedding.weight.permute(0, 2, 3, 4, 1).flatten(1)
        video = F.linear(patches.float(), weight)
        video = video + self.patch_embedding.bias.to(video.dtype)
        state = self.action_embedding(states.float())
        state[-1:] = self.action_state_mlp(states[-1:].float())
        time, video_mod = self._time_features(times, action=False)
        _, state_mod = self._time_features(states.new_zeros(len(states)), action=True)
        for block in self.blocks:
            video, state, kv = block(
                video, state, video_mod, state_mod, video_rope, state_rope, context.video, context.action
            )
            if cache is not None:
                cache.append(kv)
        return video, time

    def forward(self, inputs: ModelInputs, video: Tensor, timestep: float, context: TextContext) -> Tensor:
        """Predict the velocity of future video patches for one guided Euler step."""
        hidden, time = self._video_features(inputs, video, timestep, context)
        with torch.autocast(video.device.type, enabled=False):
            return self.head(hidden, time)[len(inputs.video_history) :]

    def build_action_cache(
        self, inputs: ModelInputs, video: Tensor, timestep: float, context: TextContext
    ) -> VideoKVCache:
        """Capture the positive video and state prefix without evaluating the video head."""
        layers = []
        self._video_features(inputs, video, timestep, context, layers)
        return tuple(layers)

    def predict_action(
        self, inputs: ModelInputs, action: Tensor, timestep: float, context: TextContext, cache: VideoKVCache
    ) -> Tensor:
        """Predict [steps, 71] action velocities against a fixed per-request K/V prefix."""
        scale = self.config.action_config.rope_reference_fps / 4 / inputs.action_fps
        rotations = rotary_frequencies(
            self.head_dim, inputs.action_positions[-len(action) :].double() * scale
        )
        hidden = self.action_embedding(action.float())
        times = action.new_full((len(action),), timestep)
        _, modulation = self._time_features(times, action=True)
        for block, kv in zip(self.blocks, cache, strict=True):
            hidden = block.predict_action(hidden, modulation, rotations, context.action, kv)
        with torch.autocast(hidden.device.type, enabled=False):
            return self.action_head(hidden.float())


def load_wam(directory: Path, device: torch.device) -> WAMDenoiser:
    """Stream BF16 shards into the FP32 parameter store, validating each tensor on load."""
    config = WAMConfig.model_validate(read_json(directory / "config.json"))
    with torch.device("meta"):
        model = WAMDenoiser(config)
    model.float().to_empty(device=device)
    params = model.state_dict()
    index = read_json(directory / "model.safetensors.index.json")["weight_map"]
    if index.keys() != params.keys():
        raise ValueError("WAM weight index does not match the model definition")

    for filename in sorted(set(index.values())):
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError(f"Invalid WAM shard name {filename!r}")
        with safe_open(directory / filename, framework="pt", device="cpu") as shard:
            keys = shard.offset_keys()
            if set(keys) != {k for k, v in index.items() if v == filename}:
                raise ValueError(f"Unexpected WAM tensors in {filename}")
            for key in keys:
                value = shard.get_tensor(key)
                if value.shape != params[key].shape or value.dtype != torch.bfloat16:
                    raise ValueError(f"Unexpected WAM tensor shape or dtype for {key}")
                params[key].copy_(value)
    return model.requires_grad_(False).eval()
