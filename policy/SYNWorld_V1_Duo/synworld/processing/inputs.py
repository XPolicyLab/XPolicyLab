"""Convert one observation into patch tokens, positions and independent diffusion noise."""

import hashlib
import json

import numpy as np
import torch
from torch import Tensor

from ..checkpoint import Checkpoint
from ..sampler import SamplingConfig
from ..wam.inputs import ModelInputs
from .actions import ACTION_DIM, ACTIVE_INDICES
from .history import Observation


def _seed(parts: list) -> int:
    """Use the first eight bytes of the compact JSON digest as an unsigned seed."""
    encoded = json.dumps(parts, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big")


def build_inputs(
    checkpoint: Checkpoint,
    sampling: SamplingConfig,
    obs: Observation,
    latents: Tensor,
    actions: Tensor,
    text: Tensor,
    negative_text: Tensor,
) -> ModelInputs:
    """Pack one episode and align the video time grid with the control clock."""
    config = checkpoint.config
    video = checkpoint.processor["video"]
    device = latents.device
    channels, past, height, width = latents.shape
    rows, cols = height // 2, width // 2
    # Match the flattened Conv3d weight order within each spatial patch (dy, dx, channel).
    patches = (
        latents.reshape(channels, past, rows, 2, cols, 2).permute(1, 2, 4, 3, 5, 0).reshape(-1, 4 * channels)
    )
    ticks = (obs.latent_ticks - obs.latent_ticks[-1]) / video["position_stride_ticks"]
    future = video["future_latent_positions"]
    times = np.concatenate((ticks, future))
    grid = torch.cartesian_prod(*(torch.arange(n, device=device) for n in (len(times), rows, cols)))
    steps = config["prediction_horizon"]
    clock = torch.arange(1 - len(actions), steps + 1, device=device)

    # A replan's noise depends only on its episode, tick and modality, even in a shrinking batch.
    request = str(_seed([sampling.request_noise_version, 0, obs.request_id]) % (2**63 - 1))

    def noise(name: str, shape: tuple[int, int]) -> Tensor:
        """Draw one modality without advancing the global random generator."""
        seed = _seed([sampling.seed, request, name, sampling.modality_noise_version])
        generator = torch.Generator(device=device).manual_seed(seed)
        return torch.randn(shape, generator=generator, device=device, dtype=torch.float32)

    mask = torch.zeros(ACTION_DIM, dtype=torch.bool, device=device)
    mask[list(ACTIVE_INDICES)] = True
    return ModelInputs(
        video_history=patches,
        action_history=actions,
        text=text,
        negative_text=negative_text,
        video_noise=noise("vision", (len(future) * rows * cols, 4 * channels)),
        action_noise=noise("action", (steps, ACTION_DIM)).masked_fill_(~mask, 0),
        action_mask=mask,
        video_positions=grid,
        video_time_positions=torch.as_tensor(times, device=device),
        action_positions=clock,
        video_fps=config["position_video_fps"],
        action_fps=config["position_action_fps"],
    )
