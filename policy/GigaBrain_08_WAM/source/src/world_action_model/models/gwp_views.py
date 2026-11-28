"""Multi-view canvas layouts, per-view VAE coding and per-camera token packing.

``view_layout`` fixes where each camera sits on the composed canvas. ``lshape``
(default) scales with the canvas; the named layouts are fixed canvases whose
rectangles lie on the 32 px DiT token grid (16x VAE, patch 2).

``view_encode=per_view`` encodes (and decodes) every camera rectangle, and each
black padding rectangle, in its own VAE pass; equal-size rectangles share one
batched pass. ``view_packing=sequences`` gives each camera RoPE rows/columns
that restart inside its own rectangle plus a learned camera embedding, and
drops padding tokens from the DiT sequence.
"""

from functools import lru_cache

import torch

LSHAPE = "lshape"
STITCHED, PER_VIEW = "stitched", "per_view"
CANVAS, SEQUENCES = "canvas", "sequences"
TOKEN_PIXELS = 32

# Rectangles are (top, left, height, width) pixels, in camera_layout order.
VIEW_LAYOUTS = {
    "wrist192": {
        "canvas": (640, 320),
        "slots": ((0, 0, 256, 320), (256, 0, 192, 256), (448, 0, 192, 256)),
        "padding": ((256, 256, 384, 64),),
    },
    "wrist256": {
        "canvas": (768, 320),
        "slots": ((0, 0, 256, 320), (256, 0, 256, 320), (512, 0, 256, 320)),
        "padding": (),
    },
    "head384_wrist192": {
        "canvas": (576, 512),
        "slots": ((0, 0, 384, 512), (384, 0, 192, 256), (384, 256, 192, 256)),
        "padding": (),
    },
}


def _fixed(layout, height, width):
    if layout not in VIEW_LAYOUTS:
        raise ValueError(f"Unknown view_layout {layout!r}; choose from {(LSHAPE, *VIEW_LAYOUTS)}")
    spec = VIEW_LAYOUTS[layout]
    if (int(height), int(width)) != spec["canvas"]:
        raise ValueError(f"view_layout {layout!r} needs a {spec['canvas'][0]}x{spec['canvas'][1]} canvas, "
                         f"got {height}x{width}")
    return spec


def view_slots(height, width, layout=LSHAPE):
    """Camera rectangles (head, left wrist, right wrist) of a canvas."""
    layout = layout or LSHAPE
    if layout != LSHAPE:
        return _fixed(layout, height, width)["slots"]
    top = int(round(height * 2 / 3))
    half = width // 2
    return ((0, 0, top, width), (top, 0, height - top, half), (top, half, height - top, width - half))


def view_padding(height, width, layout=LSHAPE):
    """Canvas rectangles that no camera covers (always black)."""
    layout = layout or LSHAPE
    return () if layout == LSHAPE else _fixed(layout, height, width)["padding"]


def coding_slots(height, width, layout=LSHAPE):
    """Rectangles for per-view VAE coding: cameras, then padding; they tile the canvas."""
    slots = tuple(view_slots(height, width, layout)) + tuple(view_padding(height, width, layout))
    covered = torch.zeros(int(height), int(width), dtype=torch.bool)
    for top, left, h, w in slots:
        if min(top, left) < 0 or min(h, w) <= 0 or top + h > height or left + w > width:
            raise ValueError(f"View slot {(top, left, h, w)} does not fit the {height}x{width} canvas")
        if top % TOKEN_PIXELS or left % TOKEN_PIXELS or h % TOKEN_PIXELS or w % TOKEN_PIXELS:
            raise ValueError(f"Per-view coding needs slots on the {TOKEN_PIXELS} px token grid; got {(top, left, h, w)}")
        if covered[top:top + h, left:left + w].any():
            raise ValueError(f"View slots overlap at {(top, left, h, w)}")
        covered[top:top + h, left:left + w] = True
    if not covered.all():
        raise ValueError(f"View slots do not cover the {height}x{width} canvas")
    return slots


def _groups(slots):
    groups = {}
    for top, left, h, w in slots:
        groups.setdefault((h, w), []).append((top, left))
    return groups


def encode_views(encode, pixels, slots):
    """Encode [B,3,T,H,W] pixels one rectangle size at a time and paste the latents back.

    ``encode`` maps a [N,3,T,h,w] batch to latents. Equal-size rectangles are
    concatenated on the batch axis in slot order.
    """
    batch, (height, width) = pixels.shape[0], pixels.shape[-2:]
    latents = None
    for (h, w), corners in _groups(slots).items():
        crops = torch.cat([pixels[..., top:top + h, left:left + w] for top, left in corners], dim=0)
        encoded = encode(crops.contiguous())
        factor = h // encoded.shape[-2]
        if encoded.shape[-2] * factor != h or encoded.shape[-1] * factor != w:
            raise ValueError(f"View slot size {(h, w)} is not a multiple of the VAE spatial factor")
        if latents is None:
            latents = encoded.new_zeros(batch, *encoded.shape[1:3], height // factor, width // factor)
        for index, (top, left) in enumerate(corners):
            latents[..., top // factor:(top + h) // factor, left // factor:(left + w) // factor] = \
                encoded[index * batch:(index + 1) * batch]
    return latents


def decode_views(decode, latents, slots, factor):
    """Decode every rectangle separately; inverse layout of :func:`encode_views`."""
    height, width = latents.shape[-2] * factor, latents.shape[-1] * factor
    video = None
    for top, left, h, w in slots:
        crop = latents[..., top // factor:(top + h) // factor, left // factor:(left + w) // factor]
        pixels = decode(crop.contiguous())
        if tuple(pixels.shape[-2:]) != (h, w):
            raise ValueError(f"Decoded view is {tuple(pixels.shape[-2:])}, expected {(h, w)}")
        if video is None:
            video = pixels.new_zeros(*pixels.shape[:-2], height, width)
        video[..., top:top + h, left:left + w] = pixels
    return video


@lru_cache(maxsize=16)
def view_token_index(grid_height, grid_width, layout):
    """Per-token camera id, row and column maps (CPU long tensors) of a canvas token grid.

    Padding tokens get camera id -1 and row/column 0. ``kept`` lists the flat
    (h, w) indices of camera tokens in raster order, or ``None`` when every token
    belongs to a camera.
    """
    height, width = grid_height * TOKEN_PIXELS, grid_width * TOKEN_PIXELS
    view_id = torch.full((grid_height, grid_width), -1, dtype=torch.long)
    padded = torch.zeros((grid_height, grid_width), dtype=torch.bool)
    for top, left, h, w in view_padding(height, width, layout):
        padded[top // TOKEN_PIXELS:(top + h) // TOKEN_PIXELS, left // TOKEN_PIXELS:(left + w) // TOKEN_PIXELS] = True
    rows = torch.zeros((grid_height, grid_width), dtype=torch.long)
    cols = torch.zeros((grid_height, grid_width), dtype=torch.long)
    for index, (top, left, h, w) in enumerate(view_slots(height, width, layout)):
        if top % TOKEN_PIXELS or left % TOKEN_PIXELS or h % TOKEN_PIXELS or w % TOKEN_PIXELS:
            raise ValueError(f"view_packing=sequences needs camera slots on the token grid; got {(top, left, h, w)}")
        r0, c0, nr, nc = top // TOKEN_PIXELS, left // TOKEN_PIXELS, h // TOKEN_PIXELS, w // TOKEN_PIXELS
        view_id[r0:r0 + nr, c0:c0 + nc] = index
        rows[r0:r0 + nr, c0:c0 + nc] = torch.arange(nr).view(nr, 1)
        cols[r0:r0 + nr, c0:c0 + nc] = torch.arange(nc).view(1, nc)
    if bool((view_id[padded] >= 0).any()) or bool(((view_id < 0) & ~padded).any()):
        raise ValueError(f"view_layout={layout!r} padding and camera slots do not partition the canvas")
    flat = view_id.reshape(-1)
    kept = None if bool((flat >= 0).all()) else torch.nonzero(flat >= 0).squeeze(1)
    return view_id, rows, cols, kept


def num_views(layout, height, width):
    return len(view_slots(height, width, layout))
