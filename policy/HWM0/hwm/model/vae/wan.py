"""Encode observations with the Wan VAE and normalize the latents."""

from __future__ import annotations


import torch
import torch.nn as nn

from ...processing.vae_inputs import collate_history_batch
from ..dit.packing import HistoryLatents

from logging import getLogger as initialize_overwatch

logger = initialize_overwatch(__name__)


class DiffusersWanVAE(nn.Module):
    """Wan VAE for encoding observations.

    Parameters
    ----------
    pretrained_path :
        Local directory containing diffusers-format VAE safetensors, or a
        HuggingFace model id (e.g. ``"Wan-AI/Wan2.2-TI2V-5B-Diffusers"``).
    torch_dtype :
        Data type for the VAE weights.
    """

    def __init__(self, pretrained_path, torch_dtype):
        super().__init__()
        from diffusers import AutoencoderKLWan

        self._vae = AutoencoderKLWan.from_pretrained(
            pretrained_path, torch_dtype=torch_dtype, local_files_only=True
        )
        for name, value in (
            ("_mean", self._vae.config.latents_mean),
            ("_inv_std", self._vae.config.latents_std),
        ):
            tensor = torch.tensor(value, dtype=torch.float32).view(1, -1, 1, 1, 1)
            self.register_buffer(name, tensor if name == "_mean" else 1.0 / tensor)

    def encode(self, videos, device):
        latent = self._vae.encode(videos.to(device)).latent_dist.mode()
        scaled = (latent.float() - self._mean.float()) * self._inv_std.float()
        return scaled.to(latent.dtype)


def encode_history(vae, examples, config, current_views, device, dtype):
    batch = collate_history_batch(examples, config, current_views)
    latents, times = [None] * len(examples), [None] * len(examples)
    for indices, pixels, source_times in batch.chunks:
        rgb = pixels.to(device=device, dtype=dtype).permute(0, 4, 1, 2, 3).div(127.5).sub(1)
        encoded = vae.encode(rgb, device=device)
        clock = source_times.to(device=device) / config.source_fps
        for row, index in enumerate(indices):
            latents[index], times[index] = encoded[row], clock[row]
    return HistoryLatents(latents, times)
