"""Model contracts for the full Wan2.1 I2V backbone and joint action expert.

Provenance:
    Internal source: archived NOE extraction (F071).
    Source SHA256: fc47baec8784ab9959cf792837919fed249573a88a2bfee0bcde9d30ccac5eae.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE extracts and narrows the frozen implementation; see the per-symbol mapping for retained and adapted code.
    Audit record: F071 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

from dataclasses import dataclass
from typing import Literal

import torch

AttentionMode = Literal["mutual", "idm"]


@dataclass(frozen=True)
class VideoBackbone:
    """Retain the source ``VideoBackbone`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::VideoBackbone; see module provenance (F071).
    """

    model_id: str = "Wan-AI/Wan2.1-I2V-14B-480P"
    latent_channels: int = 16
    condition_channels: int = 20
    hidden_dim: int = 5120
    ffn_dim: int = 13824
    num_heads: int = 40
    head_dim: int = 128
    num_layers: int = 40
    spatial_stride: int = 8

    @property
    def patch_input_channels(self) -> int:
        """Retain the source ``VideoBackbone.patch_input_channels`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::VideoBackbone.patch_input_channels; see module
            provenance (F071).
        """
        return self.latent_channels + self.condition_channels

    def validate_patch_weight(self, shape: tuple[int, ...]) -> None:
        """Retain the source ``VideoBackbone.validate_patch_weight`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::VideoBackbone.validate_patch_weight; see module
            provenance (F071).
        """
        expected = (self.hidden_dim, self.patch_input_channels, 1, 2, 2)
        if tuple(shape) != expected:
            raise ValueError(
                f"Expected uncropped {self.model_id} patch weight {expected}, got {shape}"
            )


WAN21_I2V_14B = VideoBackbone()
WAN22_TI2V_5B = VideoBackbone(
    model_id="Wan-AI/Wan2.2-TI2V-5B",
    latent_channels=48,
    condition_channels=0,
    hidden_dim=3072,
    ffn_dim=14336,
    num_heads=24,
    head_dim=128,
    num_layers=30,
    spatial_stride=16,
)


def backbone_spec(name: str) -> VideoBackbone:
    """Retain the source ``backbone_spec`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::backbone_spec; see module provenance (F071).
    """
    specs = {"wan21_i2v_14b": WAN21_I2V_14B, "wan22_ti2v_5b": WAN22_TI2V_5B}
    if not isinstance(name, str) or name not in specs:
        raise ValueError(f"Unknown video backbone: {name!r}")
    return specs[name]


def build_video_backbone(name: str):
    """Retain the source ``build_video_backbone`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::build_video_backbone; see module provenance (F071).
    """
    from .i2v import I2VVideoDiT
    from .ti2v import TI2VVideoDiT

    backbone_spec(name)
    return I2VVideoDiT() if name == "wan21_i2v_14b" else TI2VVideoDiT()


def wan21_i2v_inputs(
    noisy: torch.Tensor, first_latent: torch.Tensor, clip: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [noisy16, observation mask4, observation latent16] for pre-DiT.

    The first causal latent and CLIP features come from the clean input
    image. The conditioning planes have no future content or gradients.

    Provenance:
        Extracted from archived NOE source::wan21_i2v_inputs; see module provenance (F071).
    """
    channels = WAN21_I2V_14B.latent_channels
    if (
        noisy.ndim != 5
        or noisy.shape[1] != channels
        or min(noisy.shape) < 1
        or not noisy.is_floating_point()
    ):
        raise ValueError("Expected floating [B,16,T,H,W] noisy latents")
    batch, _, frames, height, width = noisy.shape
    if (
        first_latent.shape != (batch, channels, 1, height, width)
        or not first_latent.is_floating_point()
    ):
        raise ValueError("Expected clean [B,16,1,H,W] observation latents")
    if clip.shape != (batch, 257, 1280) or not clip.is_floating_point():
        raise ValueError("Expected actual Wan2.1 image encoder features [B,257,1280]")
    mask = noisy.new_zeros((batch, 4, frames, height, width))
    mask[:, :, :1] = 1
    condition = noisy.new_zeros(noisy.shape)
    condition[:, :, :1] = first_latent.detach()
    return torch.cat((noisy, mask, condition), dim=1), clip.detach()
