"""Shifted Euler integration for video-conditioned action prediction."""

from contextlib import contextmanager
from itertools import pairwise

import torch
from pydantic import BaseModel, NonNegativeInt, PositiveFloat, PositiveInt
from torch import Tensor

from .wam.inputs import ModelInputs
from .wam.model import WAMDenoiser


class SamplingConfig(BaseModel, frozen=True, strict=True, allow_inf_nan=False):
    """Denoising schedules, video guidance and the scale of model time embeddings."""

    video_steps: PositiveInt
    action_steps: PositiveInt
    video_shift: PositiveFloat
    action_shift: PositiveFloat
    video_cfg_scale: PositiveFloat
    model_timestep_scale: PositiveFloat
    seed: NonNegativeInt
    request_noise_version: str
    modality_noise_version: str


def sigma_schedule(steps: int, shift: float) -> list[float]:
    """Warp a descending unit grid toward the high-noise end of the trajectory."""
    times = (1 - i / steps for i in range(steps + 1))
    return [shift * t / (1 - t + shift * t) for t in times]


@contextmanager
def _inference_precision(device: torch.device):
    """Use BF16 projections with FP32 reductions, restoring the caller's CUDA settings."""
    matmul = torch.backends.cuda.matmul
    restore = device.type == "cuda" and matmul.allow_bf16_reduced_precision_reduction
    if restore:
        split_k = matmul.allow_bf16_reduced_precision_reduction_split_k
        matmul.allow_bf16_reduced_precision_reduction = (False, split_k)
    try:
        with torch.autocast(device.type, dtype=torch.bfloat16):
            yield
    finally:
        if restore:
            matmul.allow_bf16_reduced_precision_reduction = (True, split_k)


def sample_actions(model: WAMDenoiser, inputs: ModelInputs, settings: SamplingConfig) -> Tensor:
    """Return the normalized action trajectory conditioned on the final positive video input."""
    video = inputs.video_noise
    action = inputs.action_noise
    video_steps = sigma_schedule(settings.video_steps, settings.video_shift)
    action_steps = sigma_schedule(settings.action_steps, settings.action_shift)
    scale = settings.model_timestep_scale
    guidance = settings.video_cfg_scale

    with _inference_precision(video.device):
        positive = model.project_text(inputs.text)
        negative = model.project_text(inputs.negative_text) if guidance != 1 else None

        # The final video evaluation supplies only K/V. Its output would never
        # condition an action, so stop Euler integration one interval earlier.
        for sigma, next_sigma in pairwise(video_steps[:-1]):
            velocity = model(inputs, video, sigma * scale, positive)
            if negative is not None:
                uncond = model(inputs, video, sigma * scale, negative)
                velocity = uncond + guidance * (velocity - uncond)
            video = video + (next_sigma - sigma) * velocity.float()

        cache = model.build_action_cache(inputs, video, video_steps[-2] * scale, positive)
        for sigma, next_sigma in pairwise(action_steps):
            velocity = model.predict_action(inputs, action, sigma * scale, positive, cache)
            action = action + (next_sigma - sigma) * velocity.float()
            # Inactive dimensions must remain zero when the next step embeds the action.
            action.masked_fill_(~inputs.action_mask, 0)
    return action
