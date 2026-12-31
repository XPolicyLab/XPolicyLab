"""Head-only or three-view prediction, independent of data reader and backbone.

Token fusion encodes cameras independently and packs their aligned latent
grids for the shared spatial patch/token projection. Pixel fusion composes RGB
first and encodes one joint canvas. No future target enters conditioning.

Provenance:
    Internal source: archived NOE extraction (F083).
    Source SHA256: 7064680e0d23e5e1c21a7abd3b492220c4057f92c5ddb67f5abb08ea648f3161.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F083 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

import torch

from .view_fusion import PixelFusion, validate_wrists


def pack_views(head, wrists):
    """Retain the source ``pack_views`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::pack_views; see module provenance (F083).
    """
    return torch.cat((head, torch.cat((wrists[:, 0], wrists[:, 1]), dim=-1)), dim=-2)


def spatial_validity(head, valid):
    """Retain the source ``spatial_validity`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::spatial_validity; see module provenance (F083).
    """
    h, w = head.shape[-2:]
    mask = torch.ones(
        (head.shape[0], 1, 1, h + h // 2, w), dtype=torch.bool, device=head.device
    )
    mask[..., h:, : w // 2] = valid[:, :1, None, None, None]
    mask[..., h:, w // 2 :] = valid[:, 1:, None, None, None]
    return mask


def encode_targets(encoder, rgb, wrists, valid):
    """Return full video and validity with the same head-over-wrists geometry.

    Provenance:
        Extracted from archived NOE source::encode_targets; see module provenance (F083).
    """
    validate_wrists(wrists, valid, rgb, frames=rgb.shape[2])
    if isinstance(encoder.view_fusion, PixelFusion):
        video = encoder.video(encoder.view_fusion.compose(rgb, wrists, valid))
        head = video[..., : 2 * video.shape[-2] // 3, :]
    else:
        head = encoder.video(rgb)
        output = head.new_zeros(
            (
                head.shape[0],
                2,
                head.shape[1],
                head.shape[2],
                head.shape[-2] // 2,
                head.shape[-1] // 2,
            )
        )
        if valid.any():
            output[valid.to(output.device)] = encoder.video(
                wrists[valid.to(wrists.device)]
            )
        video = pack_views(head, output)
    mask = spatial_validity(head, valid.to(head.device))
    return video.masked_fill(~mask, 0), mask


def expand_observation(observation):
    """Pack only current latents; preserve independent token camera encoding.

    Provenance:
        Extracted from archived NOE source::expand_observation; see module provenance (F083).
    """
    head, wrists, valid = (
        observation.first_latent,
        observation.wrist_latents,
        observation.wrist_valid,
    )
    mask = spatial_validity(head, valid.to(head.device))
    observation.first_latent = pack_views(head, wrists).masked_fill(~mask, 0)
    observation.video_spatial_valid = mask
    observation.wrist_latents = observation.wrist_valid = None
    return observation
