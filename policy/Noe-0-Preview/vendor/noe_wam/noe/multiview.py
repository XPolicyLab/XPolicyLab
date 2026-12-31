"""Camera-aware token preparation for head-only or packed three-view targets.

Provenance:
    Internal source: archived NOE extraction (F072).
    Source SHA256: ca1dc4ba7509d3eab92bd64245b227f8d4f18e6205aaf06a145138328bf3c7ba.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F072 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

import torch

from .attention import KeyMaskedBlocks


def token_modulation(state):
    """Retain the source ``token_modulation`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::token_modulation; see module provenance (F072).
    """
    value = state["t_mod"]
    return (
        value
        if value.ndim == 4
        else value[:, None].expand(-1, state["tokens"].shape[1], -1, -1)
    )


def prepare_video(video, x, timestep, obs, context, context_mask):
    """Retain the source ``prepare_video`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::prepare_video; see module provenance (F072).
    """
    head = video.pre_dit(
        x=x,
        timestep=timestep,
        context=context,
        context_mask=context_mask,
        first_latent=obs.first_latent,
        clip=obs.clip,
    )
    head["wrist_tokens"] = 0
    head["observation_tokens"] = head["meta"]["tokens_per_frame"]
    head["key_valid"] = torch.ones(
        head["tokens"].shape[:2], dtype=torch.bool, device=x.device
    )
    if obs.video_spatial_valid is not None:
        from torch.nn.functional import adaptive_avg_pool2d

        frames, height, width = head["meta"]["grid_size"]
        mask = (
            adaptive_avg_pool2d(
                obs.video_spatial_valid[:, 0, 0].float(), (height, width)
            )
            == 1
        )
        head["key_valid"] = (
            mask[:, None].expand(-1, frames, -1, -1).reshape(x.shape[0], -1)
        )
        return head
    if obs.wrist_latents is None and obs.wrist_valid is None:
        return head
    wrists, valid = obs.wrist_latents, obs.wrist_valid
    if (
        wrists is None
        or valid is None
        or wrists.ndim != 6
        or wrists.shape[:4] != (x.shape[0], 2, x.shape[1], 1)
        or valid.shape != (x.shape[0], 2)
        or valid.dtype != torch.bool
        or wrists.shape[-2:] != tuple(n // 2 for n in x.shape[-2:])
    ):
        raise ValueError(
            "W0 requires current left/right latents [B,2,C,1,H/2,W/2] and boolean availability"
        )
    wrists = wrists.masked_fill(~valid[:, :, None, None, None, None], 0)
    _, hh, hw = head["meta"]["grid_size"]
    _, current_mod = video.embed_timestep(torch.zeros_like(timestep))
    states = []
    for side in range(2):
        latent = wrists[:, side]
        inputs, _ = video.condition_inputs(latent, latent, obs.clip)
        tokens, (f, h, w) = video.patch_tokens(inputs)
        # Virtual global spatial layout: head above L/R wrists. Never allocate
        # black future wrist tiles or add view-specific trainable parameters.
        col = (hw - 2 * w) // 2 + side * w
        states.append(
            {
                "tokens": tokens,
                "freqs": video.rotary_grid((f, h, w), device=x.device, row=hh, col=col),
                "t_mod": current_mod,
                "context_mask": head["context_mask"][:, :1].expand(
                    -1, tokens.shape[1], -1
                ),
            }
        )
    counts = [state["tokens"].shape[1] for state in states]
    head["wrist_tokens"] = sum(counts)
    head["observation_tokens"] += sum(counts)
    keys = torch.cat(
        (
            head["key_valid"],
            valid[:, :1].expand(-1, counts[0]),
            valid[:, 1:].expand(-1, counts[1]),
        ),
        dim=1,
    )
    streams = [head, *states]
    return head | {
        "tokens": torch.cat([s["tokens"] for s in streams], dim=1),
        "freqs": torch.cat([s["freqs"] for s in streams], dim=0),
        "t_mod": torch.cat([token_modulation(s) for s in streams], dim=1),
        "context_mask": torch.cat([s["context_mask"] for s in streams], dim=1),
        "key_valid": keys,
    }


def mask_camera_keys(layout, states, actions):
    """Retain the source ``mask_camera_keys`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::mask_camera_keys; see module provenance (F072).
    """
    valid = torch.cat([s["key_valid"] for s in states], dim=1)
    if actions:
        valid = torch.cat((valid, valid.new_ones((valid.shape[0], actions))), dim=1)
    return KeyMaskedBlocks(layout, valid)


def project_video(video, tokens, state):
    """Retain the source ``project_video`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::project_video; see module provenance (F072).
    """
    length = state["meta"]["grid_size"][0] * state["meta"]["tokens_per_frame"]
    return video.post_dit(tokens[:, :length], state)
