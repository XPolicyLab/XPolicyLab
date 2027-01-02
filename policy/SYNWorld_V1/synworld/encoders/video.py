"""Encode the anchor frame and two RGB history windows with a causal video VAE."""

from pathlib import Path

import torch

from ..checkpoint import read_json


class VideoEncoder:
    """Normalize VAE posterior modes with the checkpoint's per-channel latent statistics."""

    def __init__(self, directory: Path, config: dict, device: torch.device) -> None:
        vae_config = read_json(directory / "config.json")
        weights = directory / "diffusion_pytorch_model.safetensors"
        self.lengths = config["vae_segment_lengths"]
        stats = torch.tensor([vae_config["latents_mean"], vae_config["latents_std"]], dtype=torch.float32)
        if stats.shape != (2, 48) or not stats.isfinite().all() or (stats[1] <= 0).any():
            raise ValueError("Expected 48 finite VAE means and positive scales")
        self.mean, self.std = stats.to(device).view(2, 48, 1, 1, 1)
        if device.type == "cuda":
            from .vae.encoder import CausalVideoEncoder

            self.model = CausalVideoEncoder(weights, device, self.lengths)
        else:
            from diffusers import AutoencoderKLWan
            from safetensors.torch import load_file

            with torch.device("meta"):
                vae = AutoencoderKLWan.from_config(vae_config)
            vae.load_state_dict(load_file(weights), assign=True)
            vae.decoder = vae.post_quant_conv = None
            self.model = vae.eval()

    @torch.no_grad()
    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """Map uint8 RGB [19, 512, 448, 3] to FP32 latents [48, 7, 32, 28]."""
        # Each window starts a fresh causal history. The 1, 9, 9 frames produce 1, 3, 3 latent steps.
        if self.mean.is_cuda:
            with torch.cuda.device(self.mean.device):
                latents = torch.cat([self.model.encode(x) for x in pixels.split(self.lengths)], dim=1)
        else:
            rgb = pixels.permute(3, 0, 1, 2).unsqueeze(0).float().mul_(1 / 127.5).sub_(1)
            windows = rgb.split(self.lengths, dim=2)
            latents = torch.cat([self.model.encode(x).latent_dist.mode() for x in windows], dim=2)[0]
        return (latents.float() - self.mean) / self.std
