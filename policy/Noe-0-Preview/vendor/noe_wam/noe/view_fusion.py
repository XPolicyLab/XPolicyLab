"""Parallel RGB-pixel and per-camera token conditioning contracts.

Pixel fusion joins RGB views before the VAE; token fusion preserves each
camera's independent VAE boundary. Prediction selection is orthogonal and
owned by video_prediction, not by the fusion implementation.

Provenance:
    Internal source: archived NOE extraction (F084).
    Source SHA256: da3fca4b5ed15960e0b6e9540631ed4d18c8fb3d1a36f5cbb02698328da9d370.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F084 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

import torch
from torch.nn.functional import interpolate

PIXEL_CANVAS_SIZE = (384, 320)
PIXEL_HEAD_SIZE = (256, 320)


def validate_fusion(name):
    """Retain the source ``validate_fusion`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::validate_fusion; see module provenance (F084).
    """
    if name not in {"token", "pixel"}:
        raise ValueError("view_fusion must be token or pixel")


def validate_wrists(rgb, valid, head, *, frames=1):
    """Retain the source ``validate_wrists`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::validate_wrists; see module provenance (F084).
    """
    expected = (head.shape[0], 2, 3, frames, head.shape[-2] // 2, head.shape[-1] // 2)
    if (
        rgb is None
        or valid is None
        or rgb.shape != expected
        or rgb.dtype != torch.uint8
        or valid.shape != expected[:2]
        or valid.dtype != torch.bool
    ):
        raise ValueError(
            "W0 requires left/right uint8 current frames and boolean availability"
        )


def resize_rgb(rgb, size):
    """Direct antialiased resize, matching FastWAM's fixed camera rectangles.

    Provenance:
        Extracted from archived NOE source::resize_rgb; see module provenance (F084).
    """
    if rgb.ndim != 5 or rgb.dtype != torch.uint8 or rgb.shape[1] != 3:
        raise ValueError("Expected RGB uint8 [B,3,T,H,W]")
    if tuple(rgb.shape[-2:]) == tuple(size):
        return rgb
    b, c, t, h, w = rgb.shape
    frames = rgb.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    resized = interpolate(
        frames.float(),
        size=tuple(size),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    return (
        resized.round()
        .clamp(0, 255)
        .to(torch.uint8)
        .view(b, t, c, *size)
        .permute(0, 2, 1, 3, 4)
        .contiguous()
    )


class TokenFusion:
    """Retain the source ``TokenFusion`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::TokenFusion; see module provenance (F084).
    """

    reuses_head_latent = True

    def observation(self, encoder, head, wrists, valid, *, first_latent=None):
        """Retain the source ``TokenFusion.observation`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::TokenFusion.observation; see module provenance
            (F084).
        """
        return (
            encoder.video(head) if first_latent is None else first_latent,
            encoder.current_wrists(wrists, valid, head),
            valid,
            head,
        )

    def video(self, encoder, rgb):
        """Retain the source ``TokenFusion.video`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::TokenFusion.video; see module provenance (F084).
        """
        return encoder.video(rgb)


class PixelFusion:
    """Retain the source ``PixelFusion`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::PixelFusion; see module provenance (F084).
    """

    reuses_head_latent = False
    canvas_size = PIXEL_CANVAS_SIZE
    head_size = PIXEL_HEAD_SIZE
    wrist_size = (128, 160)

    def compose(self, head, wrists, valid):
        """Retain the source ``PixelFusion.compose`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::PixelFusion.compose; see module provenance (F084).
        """
        validate_wrists(wrists, valid, head, frames=head.shape[2])
        # Erase unavailable cameras before interpolation or joint VAE encoding.
        wrists = wrists.masked_fill(
            ~valid.to(wrists.device)[:, :, None, None, None, None], 0
        )
        top = resize_rgb(head, self.head_size)
        left, right = (
            resize_rgb(wrists[:, side], self.wrist_size) for side in range(2)
        )
        return torch.cat((top, torch.cat((left, right), dim=-1)), dim=-2)

    def observation(self, encoder, head, wrists, valid, *, first_latent=None):
        """Retain the source ``PixelFusion.observation`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::PixelFusion.observation; see module provenance
            (F084).
        """
        if first_latent is not None:
            raise ValueError("Pixel conditioning requires the joint canvas VAE latent")
        canvas = self.compose(head, wrists, valid)
        latent = encoder.video(canvas)
        stride = canvas.shape[-2] // latent.shape[-2]
        if stride not in {8, 16} or latent.shape[-1] * stride != canvas.shape[-1]:
            raise ValueError("Pixel VAE must preserve a uniform 8x or 16x spatial grid")
        head_h = self.head_size[0] // stride
        wrist_w = self.wrist_size[1] // stride
        first = latent[..., :head_h, :]
        bottom = latent[..., head_h:, :]
        wrist_latents = torch.stack(
            (bottom[..., :wrist_w], bottom[..., wrist_w:]), dim=1
        )
        wrist_latents = wrist_latents.masked_fill(
            ~valid.to(latent.device)[:, :, None, None, None, None], 0
        )
        # CLIP receives the same current three-view canvas, never future pixels.
        return first, wrist_latents, valid, canvas

    def video(self, encoder, rgb):
        # No future wrist frames or black future-wrist tiles enter the target VAE.
        """Retain the source ``PixelFusion.video`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::PixelFusion.video; see module provenance (F084).
        """
        return encoder.video(resize_rgb(rgb, self.head_size))


def build_view_fusion(name="token"):
    """Retain the source ``build_view_fusion`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::build_view_fusion; see module provenance (F084).
    """
    validate_fusion(name)
    return TokenFusion() if name == "token" else PixelFusion()
