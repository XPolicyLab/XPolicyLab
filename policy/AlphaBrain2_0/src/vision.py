"""Sparse history indexing, history collage composition, bicubic resizing, and RGB augmentation."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from typing import Any, Sequence

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2.functional import resize as tv_resize

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
CURRENT_WH = (320, 224)
COLLAGE_WH = (320, 352)
WRIST_WH = (160, 120)
WRIST_ORIGINS = ((0, 228), (160, 228))

DEFAULT_AUG_CONFIG: dict[str, Any] = {
    "enabled": True,
    "probability": 0.80,
    "seed": 42,
    "brightness": [0.65, 1.35],
    "contrast": [0.65, 1.35],
    "saturation": [0.70, 1.30],
    "hue_degrees": [0.0, 0.0],
    "gamma": [0.75, 1.30],
    "exposure_stops": [-0.4, 0.4],
    "red_blue_gain": [0.90, 1.10],
    "noise_sigma": 0.025,
}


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


def _rng(seed: int, sample_id: int, occurrence: int, stream: str) -> np.random.Generator:
    encoded = json.dumps([int(seed), int(sample_id), int(occurrence), stream], separators=(",", ":")).encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(encoded).digest()[:16], "little"))


def _sample_aug_params(cfg: dict[str, Any], sample_id: int, occurrence: int) -> dict[str, Any] | None:
    if not cfg.get("enabled", False):
        return None
    if _rng(cfg["seed"], sample_id, occurrence, "sample").random() >= float(cfg["probability"]):
        return None
    params = {}
    for cam in CAMERAS:
        rng = _rng(cfg["seed"], sample_id, occurrence, cam)
        row = {
            k: float(rng.uniform(*cfg[k]))
            for k in ("brightness", "contrast", "saturation", "hue_degrees", "gamma", "exposure_stops")
        }
        row["red_blue_gain"] = rng.uniform(*cfg["red_blue_gain"], size=2).tolist()
        row["noise_seed"] = int(rng.integers(0, 2**63))
        params[cam] = row
    return params


def _shift_hue(image: torch.Tensor, degrees: float) -> torch.Tensor:
    if degrees == 0.0:
        return image
    r, g, b = image.unbind(1)
    value = torch.maximum(torch.maximum(r, g), b)
    delta = value - torch.minimum(torch.minimum(r, g), b)
    safe = delta.clamp_min(1e-8)
    hue = torch.where(
        r == value,
        (g - b) / safe,
        torch.where(g == value, (b - r) / safe + 2.0, (r - g) / safe + 4.0),
    )
    hue = torch.where(delta > 0, (hue / 6.0 + degrees / 360.0) % 1.0, torch.zeros_like(hue))
    sat = torch.where(value > 0, delta / value.clamp_min(1e-8), torch.zeros_like(value))
    base = torch.floor(hue * 6.0)
    sector = base.long() % 6
    f = hue * 6.0 - base
    p = value * (1.0 - sat)
    q = value * (1.0 - sat * f)
    t = value * (1.0 - sat * (1.0 - f))
    channels = (
        torch.stack((value, t, p), dim=1),
        torch.stack((q, value, p), dim=1),
        torch.stack((p, value, t), dim=1),
        torch.stack((p, q, value), dim=1),
        torch.stack((t, p, value), dim=1),
        torch.stack((value, p, q), dim=1),
    )
    out = torch.zeros_like(image)
    for idx, candidate in enumerate(channels):
        out = torch.where((sector == idx).unsqueeze(1), candidate, out)
    return out


def _apply_photometric(batch: torch.Tensor, params: dict[str, Any], cfg: dict[str, Any]) -> torch.Tensor:
    x = batch * (2.0 ** float(params["exposure_stops"]))
    gains = torch.tensor([params["red_blue_gain"][0], 1.0, params["red_blue_gain"][1]], dtype=x.dtype, device=x.device)
    x = x * gains.view(1, 3, 1, 1)
    x = x.clamp(0.0, 1.0).pow(float(params["gamma"]))
    x = (x * float(params["brightness"])).clamp(0.0, 1.0)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = ((x - mean) * float(params["contrast"]) + mean).clamp(0.0, 1.0)
    luma = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
    x = ((x - luma) * float(params["saturation"]) + luma).clamp(0.0, 1.0)
    x = _shift_hue(x, float(params["hue_degrees"])).clamp(0.0, 1.0)
    noise_sigma = float(cfg.get("noise_sigma", 0.0))
    if noise_sigma > 0.0:
        gen = torch.Generator(device="cpu").manual_seed(int(params["noise_seed"]))
        noise = torch.randn(x.shape, generator=gen, dtype=x.dtype) * noise_sigma
        x = (x + noise.to(x.device)).clamp(0.0, 1.0)
    return x


def prepare_views(
    views_camera_major: Sequence[np.ndarray | Image.Image | torch.Tensor],
    *,
    step: int,
    augment: bool = False,
    aug_config: dict[str, Any] | None = None,
    sample_id: int = 0,
    occurrence: int = 0,
) -> list[Image.Image]:
    """Convert 24 camera-major views (8 head + 8 left_wrist + 8 right_wrist) into 7 collages + 3 current views."""
    if len(views_camera_major) != 24:
        raise ValueError(f"Expected 24 camera-major RGB views (8 x 3 cameras), got {len(views_camera_major)}")
    indices = history_indices(step)
    tensors = [to_chw_uint8(v) for v in views_camera_major]

    if augment:
        cfg = DEFAULT_AUG_CONFIG if aug_config is None else aug_config
        params = _sample_aug_params(cfg, sample_id, occurrence)
        if params is not None:
            augmented: list[torch.Tensor] = []
            for idx, cam in enumerate(CAMERAS):
                group = tensors[idx * 8 : (idx + 1) * 8]
                batch = torch.stack(group, dim=0).float().div_(255.0)
                batch = _apply_photometric(batch, params[cam], cfg)
                uint8_frames = batch.mul_(255.0).round_().clamp_(0.0, 255.0).to(torch.uint8)
                augmented.extend(uint8_frames.unbind(0))
            tensors = augmented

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
