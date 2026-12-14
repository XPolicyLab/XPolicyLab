"""Wan2.2 adapter: native FastWAM video parameters and clean latent conditioning.

Provenance:
    Internal source: archived NOE extraction (F080).
    Source SHA256: 7ba951ddf56835fece5ee282682f9500c6493d8254af24f3604f0ad81d5c0196.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F080 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

import torch

from noe_wam.model.modules.wam.wan_video_dit import WanVideoDiT

from .model import WAN22_TI2V_5B
from .video import VideoTokenGeometry


class TI2VVideoDiT(VideoTokenGeometry, WanVideoDiT):
    """Reuse token/grid interfaces while owning exactly native 5B parameters.

    No image cross-attention or CLIP projections are added. The inherited
    geometry methods are parameter-free; constructor and pre-DiT are native.

    Provenance:
        Extracted from archived NOE source::TI2VVideoDiT; see module provenance (F080).
    """

    def __init__(self):
        """Retain the source ``TI2VVideoDiT.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::TI2VVideoDiT.__init__; see module provenance
            (F080).
        """
        spec = WAN22_TI2V_5B
        super().__init__(
            hidden_dim=spec.hidden_dim,
            in_dim=spec.latent_channels,
            out_dim=spec.latent_channels,
            ffn_dim=spec.ffn_dim,
            text_dim=4096,
            freq_dim=256,
            eps=1e-6,
            patch_size=(1, 2, 2),
            num_heads=spec.num_heads,
            attn_head_dim=spec.head_dim,
            num_layers=spec.num_layers,
            has_image_input=False,
            seperated_timestep=True,
            fuse_vae_embedding_in_latents=True,
            video_attention_mask_mode="first_frame_causal",
        )
        # Native construction under a meta context must retain real RoPE tables.
        from noe_wam.model.modules.wam.wan_video_dit import precompute_freqs_cis_3d

        with torch.device("cpu"):
            self.freqs = precompute_freqs_cis_3d(spec.head_dim)

    @staticmethod
    def condition_inputs(x, first_latent, clip):
        """Retain the source ``TI2VVideoDiT.condition_inputs`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::TI2VVideoDiT.condition_inputs; see module
            provenance (F080).
        """
        if (
            x.ndim != 5
            or x.shape[1] != 48
            or first_latent.shape != (*x.shape[:2], 1, *x.shape[-2:])
        ):
            raise ValueError(
                "Wan2.2 requires 48-channel latents and matching clean first frame"
            )
        if clip is not None:
            raise ValueError("Wan2.2 TI2V does not consume CLIP image features")
        return torch.cat((first_latent.detach(), x[:, :, 1:]), dim=2), None

    def pre_dit(self, *, x, timestep, context, context_mask, first_latent, clip):
        """Retain the source ``TI2VVideoDiT.pre_dit`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::TI2VVideoDiT.pre_dit; see module provenance (F080).
        """
        x, _ = self.condition_inputs(x, first_latent, clip)
        return WanVideoDiT.pre_dit(
            self,
            x=x,
            timestep=timestep.to(self.time_embedding[0].weight),
            context=context,
            context_mask=context_mask,
            fuse_vae_embedding_in_latents=True,
        )
