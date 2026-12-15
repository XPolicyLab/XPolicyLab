"""Sparse history indexing, history collage composition, and bicubic resizing."""
from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2.functional import resize as tv_resize

CURRENT_WH = (320, 224)
COLLAGE_WH = (320, 352)
WRIST_WH = (160, 120)
WRIST_ORIGINS = ((0, 228), (160, 228))


def history_indices(step: int) -> tuple[int, ...]:
    """Return the 8 causal sparse control-step indices: (F0, t-24, t-20, t-16, t-12, t-8, t-4, t)."""
    if type(step) is not int or step < 0:
        raise ValueError(f"Expected nonnegative int control step, got {step!r}")
    return (0, *(max(0, step - offset) for offset in (24, 20, 16, 12, 8, 4)), step)


def resize_images_bicubic(
    source_images: Sequence[torch.Tensor],
    output_sizes: Sequence[tuple[int, int]],
) -> list[torch.Tensor]:
    """Batch-group uint8 CHW tensors by (shape, target_hw) and resize with bicubic antialiasing."""
    resized: list[torch.Tensor | None] = [None] * len(source_images)
    groups: dict[tuple[tuple[int, ...], tuple[int, int]], list[int]] = defaultdict(list)
    for idx, (img, target_hw) in enumerate(zip(source_images, output_sizes, strict=True)):
        h, w = img.shape[-2:]
        if target_hw == (h, w):
            resized[idx] = img
        else:
            groups[(tuple(img.shape), target_hw)].append(idx)
    for (_, target_hw), indices in groups.items():
        stacked = torch.stack([source_images[i] for i in indices])
        batch = tv_resize(stacked, list(target_hw), interpolation=InterpolationMode.BICUBIC, antialias=True)
        for idx, frame in zip(indices, batch.unbind(0), strict=True):
            resized[idx] = frame
    return [f for f in resized if f is not None]


def to_chw_uint8(frame: np.ndarray | Image.Image | torch.Tensor) -> torch.Tensor:
    if isinstance(frame, torch.Tensor):
        if frame.ndim == 3 and frame.shape[0] == 3 and frame.dtype == torch.uint8:
            return frame
        arr = frame.detach().cpu().numpy()
        if arr.ndim == 3 and arr.shape[0] == 3:
            return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.uint8))
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.uint8)).permute(2, 0, 1).contiguous()
    if isinstance(frame, Image.Image):
        arr = np.asarray(frame.convert("RGB"), dtype=np.uint8)
        return torch.from_numpy(np.array(arr, copy=True)).permute(2, 0, 1).contiguous()
    arr = np.asarray(frame, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"Expected HWC RGB uint8 frame, got shape={arr.shape}, dtype={arr.dtype}")
    return torch.from_numpy(np.array(arr, copy=True)).permute(2, 0, 1).contiguous()


def prepare_views(
    views_camera_major: Sequence[np.ndarray | Image.Image | torch.Tensor],
    *,
    step: int,
) -> list[Image.Image]:
    """Convert 24 camera-major views (8 head + 8 left_wrist + 8 right_wrist) into 7 collages + 3 current views."""
    if len(views_camera_major) != 24:
        raise ValueError(f"Expected 24 camera-major RGB views (8 x 3 cameras), got {len(views_camera_major)}")
    indices = history_indices(step)
    tensors = [to_chw_uint8(v) for v in views_camera_major]

    current_hw = (CURRENT_WH[1], CURRENT_WH[0])
    wrist_hw = (WRIST_WH[1], WRIST_WH[0])
    target_sizes = [current_hw] * 8 + ([wrist_hw] * 7 + [current_hw]) * 2
    resized = resize_images_bicubic(tensors, target_sizes)
    pil_frames = [Image.fromarray(frame.permute(1, 2, 0).contiguous().numpy()) for frame in resized]

    collages: list[Image.Image] = []
    for idx in range(7):
        canvas = Image.new("RGB", COLLAGE_WH)
        canvas.paste(pil_frames[idx], (0, 0))
        for offset, origin in zip((8, 16), WRIST_ORIGINS, strict=True):
            canvas.paste(pil_frames[offset + idx], origin)
        collages.append(canvas)

    result = collages + [pil_frames[7], pil_frames[15], pil_frames[23]]
    for frame, ctrl_step in zip(result[1:7], indices[1:7], strict=True):
        frame.info["control_step"] = ctrl_step
    return result
