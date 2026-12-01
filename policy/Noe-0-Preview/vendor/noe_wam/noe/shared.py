"""One pretrained transformer for video and action, with modality-specific IO.

This is a Wan2.1 shared-backbone ablation inspired by Goal, not a recreation
of Goal's Cosmos/Qwen architecture or its visual-goal conditioning.

Provenance:
    Internal source: archived NOE extraction (F079).
    Source SHA256: 4c1da36ae4b6c35722893b2f0cfa89f7718d4172c93d85c06d22494fb8ebf21c.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F079 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

import torch
from torch import nn

from noe_wam.model.modules.wam.wan_video_dit import precompute_freqs_cis

from .attention import OpenMoT


class SharedActionIO(nn.Module):
    """Only action projections; no independent blocks or conditioning weights.

    Provenance:
        Extracted from archived NOE source::SharedActionIO; see module provenance (F079).
    """

    def __init__(self, action_dim, hidden_dim, head_dim):
        """Retain the source ``SharedActionIO.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::SharedActionIO.__init__; see module provenance
            (F079).
        """
        super().__init__()
        self.action_dim = action_dim
        self.action_encoder = nn.Linear(action_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, action_dim)
        self.modality = nn.Parameter(torch.zeros(hidden_dim))
        with torch.device("cpu"):
            self.freqs = precompute_freqs_cis(head_dim)

    def pre_dit(self, action, timestep, context, context_mask, *, video):
        """Retain the source ``SharedActionIO.pre_dit`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::SharedActionIO.pre_dit; see module provenance
            (F079).
        """
        batch, length, width = action.shape
        if width != self.action_dim or timestep.shape != (batch,):
            raise ValueError(
                "Shared action input and time must match the compact batch"
            )
        if length > len(self.freqs):
            raise ValueError("Shared action horizon exceeds the rotary table")
        t, modulation = video.embed_timestep(timestep)
        return dict(
            tokens=self.action_encoder(action) + self.modality,
            freqs=self.freqs[:length, None].to(action.device),
            t=t,
            t_mod=modulation,
            context=context,
            context_mask=context_mask[:, :1].expand(-1, length, -1),
        )

    def post_dit(self, tokens, state, *, video):
        # Use the pretrained final normalization/modulation, with action's time
        # and its own output projection instead of the video patch head.
        """Retain the source ``SharedActionIO.post_dit`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::SharedActionIO.post_dit; see module provenance
            (F079).
        """
        shift, scale = (
            video.head.modulation.to(state["t"]) + state["t"][:, None]
        ).chunk(2, dim=1)
        return self.head(video.head.norm(tokens) * (1 + scale) + shift)


class SharedTransformer(OpenMoT):
    """Concatenate modalities before every shared projection, not after Q/K/V.

    Provenance:
        Extracted from archived NOE source::SharedTransformer; see module provenance (F079).
    """

    def __init__(self, video, *, backend, fa3_kernel=None):
        """Retain the source ``SharedTransformer.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::SharedTransformer.__init__; see module provenance
            (F079).
        """
        super().__init__(
            {"video": video},
            backend=backend,
            fa3_kernel=fa3_kernel,
            single_expert=True,
        )

    def forward(self, *, embeds_all, attention_mask, freqs_all, context_all, t_mod_all):
        """Retain the source ``SharedTransformer.forward`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::SharedTransformer.forward; see module provenance
            (F079).
        """
        names = ("video", "action")
        length = embeds_all["video"].shape[1]
        modulation = []
        for name in names:
            value = t_mod_all[name]
            modulation.append(
                value
                if value.ndim == 4
                else value[:, None].expand(-1, embeds_all[name].shape[1], -1, -1)
            )
        # Both modalities already use the backbone's image/text context. The
        # query-specific key masks can differ in length and are concatenated.
        payload = dict(
            context=context_all["video"]["context"],
            mask=torch.cat([context_all[n]["mask"] for n in names], dim=1),
        )
        mixed = super().forward(
            embeds_all={"video": torch.cat([embeds_all[n] for n in names], dim=1)},
            attention_mask=attention_mask,
            freqs_all={"video": torch.cat([freqs_all[n] for n in names], dim=0)},
            context_all={"video": payload},
            t_mod_all={"video": torch.cat(modulation, dim=1)},
        )["video"]
        return {"video": mixed[:, :length], "action": mixed[:, length:]}

    def forward_action_with_video_cache(self, **kwargs):
        """Retain the source ``SharedTransformer.forward_action_with_video_cache`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::SharedTransformer.forward_action_with_video_cache;
            see module provenance (F079).
        """
        return super().forward_action_with_video_cache(**kwargs, expert_name="video")
