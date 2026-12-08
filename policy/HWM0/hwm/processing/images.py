"""Compose HWM0 model input from synchronized RGB cameras."""

import cv2
import numpy as np
from PIL import Image


def resize_rgb(image):
    """Zero-pad RGB to 5:4 and resize to the trained camera geometry."""
    raw = np.asarray(image)
    if raw.ndim != 3 or raw.shape[-1] != 3 or raw.dtype != np.uint8 or not min(raw.shape):
        raise ValueError("Expected uint8 RGB [H,W,3]")
    h, w = raw.shape[:2]
    unit = max((w + 4) // 5, (h + 3) // 4)
    dw, dh = 5 * unit - w, 4 * unit - h
    padded = cv2.copyMakeBorder(
        raw, dh // 2, dh - dh // 2, dw // 2, dw - dw // 2, cv2.BORDER_CONSTANT, value=0
    )
    return cv2.resize(padded, (320, 256))


def compose_mosaic(images):
    """Build the exact 384x320 tri-view canvas seen by both VLMs and the VAE."""
    import torch
    from torch.nn import functional as F

    if len(images) != 3:
        raise ValueError("Expected head, left wrist and right wrist RGB")
    raw = np.stack([resize_rgb(np.asarray(im)) for im in images])
    if raw.dtype != np.uint8 or raw.shape[-1] != 3:
        raise ValueError("Expected uint8 RGB cameras")
    values = 2.0 * (raw.astype(np.float32) / 255.0) - 1.0
    frames = [torch.from_numpy(np.ascontiguousarray(v.transpose(2, 0, 1)))[None] for v in values]
    canvas = frames[0].new_full((1, 3, 384, 320), -1.0)
    for frame, (size, top, left) in zip(
        frames, [((256, 320), 0, 0), ((128, 160), 256, 0), ((128, 160), 256, 160)], strict=True
    ):
        canvas[:, :, top : top + size[0], left : left + size[1]] = F.interpolate(
            frame, size=size, mode="bilinear", align_corners=False, antialias=True
        )
    pixels = ((canvas[0].numpy().transpose(1, 2, 0) + 1.0) * 127.5).round().clip(0, 255).astype(np.uint8)
    video = np.ascontiguousarray((pixels.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[:, None])
    return pixels, video


def current_images_to_pil(example):
    return [Image.fromarray(np.asarray(image)) for image in example["image"]]
