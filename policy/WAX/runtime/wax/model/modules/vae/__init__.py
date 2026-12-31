"""Build the Wan2.2 video autoencoder for WAX."""

from __future__ import annotations

import os
from typing import Any

import torch


def build_vae(key: str, **kwargs: Any) -> torch.nn.Module:
    """Build a video VAE by *key*."""
    if key == "diffusers_wan_vae":
        from wax.model.modules.vae.diffusers_wan_vae import DiffusersWanVAE

        return DiffusersWanVAE(**kwargs)
    raise ValueError(f"Unknown VAE: {key!r}")


__all__ = ["build_vae"]
