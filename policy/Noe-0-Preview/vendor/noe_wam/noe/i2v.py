"""Wan2.1 I2V patch, image-context and timestep adapter for the shared MoT.

Provenance:
    Internal source: archived NOE extraction (F068).
    Source SHA256: 3b4dfc2ceabd97c41d375c63b65bafbdd7014ea11e5b7044213f9220c931d175.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F068 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

import torch
from torch import nn
from torch.nn import functional as F

from noe_wam.model.modules.wam.wan_video_dit import (
    MLP,
    CrossAttention,
    RMSNorm,
    WanVideoDiT,
    flash_attention,
    precompute_freqs_cis,
)

from .model import WAN21_I2V_14B, wan21_i2v_inputs
from .video import VideoTokenGeometry

IMAGE_TOKENS = 257


class _WanLayerNorm(nn.LayerNorm):
    """Retain the source ``_WanLayerNorm`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_WanLayerNorm; see module provenance (F068).
    """

    def forward(self, x):
        """Retain the source ``_WanLayerNorm.forward`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_WanLayerNorm.forward; see module provenance
            (F068).
        """
        weight = None if self.weight is None else self.weight.float()
        bias = None if self.bias is None else self.bias.float()
        return F.layer_norm(
            x.float(), self.normalized_shape, weight, bias, self.eps
        ).to(x.dtype)


class _ImageCrossAttention(CrossAttention):
    """Retain the source ``_ImageCrossAttention`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_ImageCrossAttention; see module provenance (F068).
    """

    def __init__(self, width, head_dim, heads, eps):
        """Retain the source ``_ImageCrossAttention.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_ImageCrossAttention.__init__; see module
            provenance (F068).
        """
        super().__init__(width, head_dim, heads, eps)
        dim = self.attn_hidden_dim
        self.k_img = nn.Linear(width, dim)
        self.v_img = nn.Linear(width, dim)
        self.norm_k_img = RMSNorm(dim, eps=eps)

    def forward(self, x, ctx, ctx_mask=None):
        """Retain the source ``_ImageCrossAttention.forward`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_ImageCrossAttention.forward; see module provenance
            (F068).
        """
        image, text = ctx[:, :IMAGE_TOKENS], ctx[:, IMAGE_TOKENS:]
        q = self.norm_q(self.q(x))
        image_result = flash_attention(
            q, self.norm_k_img(self.k_img(image)), self.v_img(image), self.num_heads
        )
        text_result = flash_attention(
            q,
            self.norm_k(self.k(text)),
            self.v(text),
            self.num_heads,
            ctx_mask=None if ctx_mask is None else ctx_mask[..., IMAGE_TOKENS:],
        )
        return self.o(image_result + text_result)


class I2VVideoDiT(VideoTokenGeometry, WanVideoDiT):
    """Native 36-channel patch and separate image/text K/V; never crops weights.

    Provenance:
        Extracted from archived NOE source::I2VVideoDiT; see module provenance (F068).
    """

    def __init__(
        self,
        *,
        hidden_dim=5120,
        ffn_dim=13824,
        num_heads=40,
        head_dim=128,
        num_layers=40,
        text_dim=4096,
        freq_dim=256,
        eps=1e-6,
        checkpoint=False,
    ):
        """Retain the source ``I2VVideoDiT.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::I2VVideoDiT.__init__; see module provenance (F068).
        """
        if hidden_dim != num_heads * head_dim or head_dim < 6 or head_dim % 2:
            raise ValueError("I2V requires full-width heads with even rotary dimension")
        spec = WAN21_I2V_14B
        super().__init__(
            hidden_dim=hidden_dim,
            in_dim=spec.patch_input_channels,
            ffn_dim=ffn_dim,
            out_dim=spec.latent_channels,
            text_dim=text_dim,
            freq_dim=freq_dim,
            eps=eps,
            patch_size=(1, 2, 2),
            num_heads=num_heads,
            attn_head_dim=head_dim,
            num_layers=num_layers,
            has_image_input=False,
            video_attention_mask_mode="first_frame_causal",
            use_gradient_checkpointing=checkpoint,
        )
        # This model accepts explicit I2V conditioning, not native FastWAM's
        # clean-first-channel patch conversion.
        self.fuse_vae_embedding_in_latents = False
        self.img_emb = MLP(1280, hidden_dim)
        self.head.norm = _WanLayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
        for block in self.blocks:
            block.cross_attn = _ImageCrossAttention(
                hidden_dim, head_dim, num_heads, eps
            )
            block.norm1 = _WanLayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
            block.norm2 = _WanLayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
            block.norm3 = _WanLayerNorm(hidden_dim, eps=eps)
        spatial = 2 * (head_dim // 6)
        # Keep deterministic non-checkpoint tables real even for meta initialization.
        with torch.device("cpu"):
            self.freqs = tuple(
                precompute_freqs_cis(dim)
                for dim in (head_dim - 2 * spatial, spatial, spatial)
            )

    def pre_dit(self, *, x, timestep, context, context_mask, first_latent, clip):
        """Retain the source ``I2VVideoDiT.pre_dit`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::I2VVideoDiT.pre_dit; see module provenance (F068).
        """
        x, clip = self.condition_inputs(x, first_latent, clip)
        batch = x.shape[0]
        if timestep.shape != (batch,) or not timestep.is_floating_point():
            raise ValueError("I2V timestep must be floating [B]")
        if context.ndim != 3 or context.shape[0] != batch or context.shape[1] < 1:
            raise ValueError("I2V requires nonempty text context [B,L,D]")
        if context_mask.shape != context.shape[:2] or context_mask.dtype != torch.bool:
            raise ValueError("I2V context mask must be boolean [B,L]")
        tokens, (f, h, w) = self.patch_tokens(x)
        freqs = self.rotary_grid((f, h, w), device=x.device)
        t, t_mod = self.embed_timestep(timestep)
        text = self.text_embedding(context)
        image = self.img_emb(clip.to(text))
        keys = torch.cat(
            (context_mask.new_ones((batch, IMAGE_TOKENS)), context_mask), dim=-1
        )
        return {
            "tokens": tokens,
            "freqs": freqs,
            "t": t[:, None],
            "t_mod": t_mod,
            "context": torch.cat((image, text), dim=1),
            "context_mask": keys[:, None].expand(-1, f * h * w, -1),
            "meta": {"grid_size": (f, h, w), "tokens_per_frame": h * w},
        }

    @staticmethod
    def condition_inputs(x, first_latent, clip):
        """Retain the source ``I2VVideoDiT.condition_inputs`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::I2VVideoDiT.condition_inputs; see module provenance
            (F068).
        """
        return wan21_i2v_inputs(x, first_latent, clip)
