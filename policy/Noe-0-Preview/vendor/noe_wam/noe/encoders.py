"""Backbone-specific frozen VAE adapters; the training encoder owns batching.

Provenance:
    Internal source: archived NOE extraction (F066).
    Source SHA256: 85d183c04700cdfca38fe621de5ab4fd63428e047dadd1bc54dca461c06ded8f.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F066 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

from types import SimpleNamespace

import torch
from torch import nn

from noe_wam.model.modules.wam.helpers.state_dict_converters import (
    wan_video_vae_state_dict_converter,
)
from noe_wam.model.modules.wam.wan_video_vae import WanVideoVAE38


class NativeWan22VAE(nn.Module):
    """Expose the common encoding interface without double-normalizing latents.

    Provenance:
        Extracted from archived NOE source::NativeWan22VAE; see module provenance (F066).
    """

    def __init__(self, root, *, device, dtype):
        """Retain the source ``NativeWan22VAE.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::NativeWan22VAE.__init__; see module provenance
            (F066).
        """
        super().__init__()
        self.native = WanVideoVAE38()
        weights = torch.load(
            root / "Wan2.2_VAE.pth", map_location="cpu", weights_only=True, mmap=True
        )
        self.native.load_state_dict(
            wan_video_vae_state_dict_converter(weights), strict=True
        )
        self.native.to(device=device, dtype=dtype).eval().requires_grad_(False)
        self.config = SimpleNamespace(
            z_dim=48,
            scale_factor_spatial=16,
            scale_factor_temporal=4,
            latents_mean=[0.0] * 48,
            latents_std=[1.0] * 48,
        )
        self.use_slicing = False
        self.eval().requires_grad_(False)

    def disable_slicing(self):
        """Retain the source ``NativeWan22VAE.disable_slicing`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::NativeWan22VAE.disable_slicing; see module
            provenance (F066).
        """
        self.use_slicing = False

    def encode(self, values):
        """Retain the source ``NativeWan22VAE.encode`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::NativeWan22VAE.encode; see module provenance
            (F066).
        """
        latent = self.native.encode(values, device=values.device, batched=True)
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: latent))
