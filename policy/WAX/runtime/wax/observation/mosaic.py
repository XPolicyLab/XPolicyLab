"""Compose the three RGB views for WAX."""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import torch


def _to_numpy(value: Any) -> np.ndarray | None:
    """Convert a torch.Tensor or array-like to a numpy array."""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def compose_video(
    image,
    camera_layout: str,
    future_imgs=None,
    num_video_frames: int | None = None,
    history_imgs=None,
    camera_view_mode: str = "full",
    wrist_drop_prob: float = 0.0,
    view_policy_seed: int = 42,
    sample_id=None,
    camera_type: str = "virtual_camera",
) -> tuple[np.ndarray, np.ndarray]:
    """Compose camera views into a VAE-ready video tensor ``[C, T, H, W]`` float32 [-1,1].

    Parameters
    ----------
    image :
        Standard WAX ``image``: list of PIL images or ``[num_cam, H, W, C]`` ndarray.
    camera_layout :
        RoboDojo places the head view above the left and right wrist views.
    history_imgs :
        ``[num_cam, T_history, H, W, C]`` ndarray.
    future_imgs :
        ``[num_cam, T_future, H, W, C]`` ndarray.  When *None*, only the current
        frame is used (T=1, inference path).
    num_video_frames :
        Expected total frame count.  Required when *future_imgs* is given.

    Returns
    -------
    video : ndarray ``[C, T, H, W]`` float32 in [-1, 1].
    video_is_pad : ndarray ``[T]`` bool.
    """
    # --- normalize current frames ---
    if isinstance(image, (list, tuple)):
        current = np.stack([np.asarray(img) for img in image])
    else:
        current = _to_numpy(image)
    if current.ndim == 3:
        current = current[None]
    if current.ndim != 4:
        raise ValueError(f"image must be [num_cam, H, W, C] or [num_cam, C, H, W], got {current.shape}")
    if current.shape[1] == 3 and current.shape[-1] != 3:
        current = current.transpose(0, 2, 3, 1)
    current = _normalize_images(current)

    if history_imgs is None and future_imgs is None:
        # inference: single frame
        frames = current[:, None]  # [num_cam, 1, H, W, C]
        frames = _apply_camera_view_policy(
            frames,
            camera_layout,
            camera_view_mode,
            wrist_drop_prob,
            view_policy_seed,
            sample_id,
        )
        video = _compose_views(frames, camera_layout, camera_type=camera_type)
        video = np.ascontiguousarray(video.transpose(3, 0, 1, 2))  # [C, 1, H, W]
        return video, np.zeros(1, dtype=bool)

    # --- normalize temporal frames ---
    if num_video_frames is None:
        raise ValueError("num_video_frames is required when temporal images are provided")
    temporal_parts = []
    for name, value in (("history_imgs", history_imgs), ("future_imgs", future_imgs)):
        if value is None:
            temporal_parts.append(None)
            continue
        temporal = _to_numpy(value)
        if temporal.ndim != 5:
            raise ValueError(f"{name} must be [num_cam, T, H, W, C], got {temporal.shape}")
        temporal = _normalize_images(temporal)
        if current.shape[0] != temporal.shape[0]:
            raise ValueError(f"image cameras ({current.shape[0]}) != {name} cameras " f"({temporal.shape[0]})")
        if current.shape[1:] != temporal.shape[2:]:
            raise ValueError(f"image frame shape {current.shape[1:]} != {name} frame shape " f"{temporal.shape[2:]}")
        temporal_parts.append(temporal)

    history, future = temporal_parts
    frame_parts = [part for part in (history, current[:, None], future) if part is not None]
    frames = np.concatenate(frame_parts, axis=1)
    frames = _apply_camera_view_policy(
        frames,
        camera_layout,
        camera_view_mode,
        wrist_drop_prob,
        view_policy_seed,
        sample_id,
    )
    video = _compose_views(frames, camera_layout, camera_type=camera_type)
    if video.shape[0] != num_video_frames:
        raise ValueError(f"current + future T ({video.shape[0]}) != num_video_frames ({num_video_frames})")
    video = np.ascontiguousarray(video.transpose(3, 0, 1, 2))  # [C, T, H, W]

    video_is_pad = np.zeros(num_video_frames, dtype=bool)
    return video, video_is_pad


def _normalize_images(images: np.ndarray) -> np.ndarray:
    """Normalize uint8/[0,255] or float/[0,1] → float32 [-1, 1]."""
    if images.shape[-1] != 3:
        raise ValueError(f"images must have 3 RGB channels, got shape {images.shape}")
    values = images.astype(np.float32, copy=False)
    if not np.all(np.isfinite(values)):
        raise ValueError("images contain non-finite (NaN/Inf) values")
    if np.issubdtype(images.dtype, np.integer) or float(values.max()) > 1.0:
        values = values / 255.0
    return 2.0 * values - 1.0


def _sample_wrist_drop(wrist_drop_prob: float, seed: int, sample_id) -> bool:
    probability = float(wrist_drop_prob)
    if not 0.0 <= probability <= 1.0:
        raise ValueError("wrist_drop_prob must be in [0, 1]")
    if probability == 0.0:
        return False
    if probability == 1.0:
        return True
    identity = repr(sample_id).encode("utf-8")
    digest = hashlib.sha256(int(seed).to_bytes(8, "little", signed=True) + identity).digest()
    random_value = int.from_bytes(digest[:8], "little") / float(2**64)
    return random_value < probability


def _apply_camera_view_policy(
    frames: np.ndarray,
    layout: str,
    mode: str,
    wrist_drop_prob: float,
    seed: int,
    sample_id,
) -> np.ndarray:
    """Apply a sample-level camera policy before composing the fixed layout.

    The policy operates on the normalized per-camera tensor, so black pixels
    are represented by -1.0 and the same decision is shared by all temporal
    frames in one sample.
    """
    mode = str(mode)
    if mode == "full":
        return frames
    if mode == "main_only":
        return frames
    if mode != "wrist_dropout":
        raise ValueError(f"Unknown camera_view_mode: {mode}")
    if layout not in ("piper_mosaic", "robotwin_mosaic"):
        return frames
    if not _sample_wrist_drop(wrist_drop_prob, seed, sample_id):
        return frames
    if frames.shape[0] != 3:
        raise ValueError(f"{layout} requires exactly 3 cameras, got {frames.shape[0]}")
    masked = frames.copy()
    if layout == "piper_mosaic":
        wrist_indices = (0, 1)
    else:
        wrist_indices = (1, 2)
    masked[list(wrist_indices), ...] = -1.0
    return masked


def _compose_views(
    frames: np.ndarray,
    layout: str,
    *,
    camera_type: str = "virtual_camera",
) -> np.ndarray:
    """Compose ``[num_cam, T, H, W, C]`` → ``[T, H', W', C]``."""
    import torch
    import torch.nn.functional as F

    from wax.observation.camera_geometry import camera_view_sizes

    if frames.shape[0] == 0:
        raise ValueError("At least one camera is required")
    main_wh, wrist_wh = camera_view_sizes(camera_type)
    main_hw = (main_wh[1], main_wh[0])
    wrist_hw = (wrist_wh[1], wrist_wh[0])
    if layout == "lumos_mosaic":
        if frames.shape[0] != 1:
            raise ValueError(f"lumos_mosaic requires exactly 1 camera, got {frames.shape[0]}")

        def _resize(f, size):
            t = torch.from_numpy(np.ascontiguousarray(f.transpose(0, 3, 1, 2)))
            r = F.interpolate(t, size=size, mode="bilinear", align_corners=False, antialias=True)
            return r.permute(0, 2, 3, 1).numpy()

        center = _resize(frames[0], main_hw)
        black = np.full(
            (frames.shape[1], wrist_wh[1], wrist_wh[0], 3),
            -1.0,
            dtype=np.float32,
        )
        return np.concatenate([center, np.concatenate([black, black], axis=2)], axis=1)
    if layout in ("robotwin_mosaic", "piper_mosaic"):
        if frames.shape[0] != 3:
            raise ValueError(f"{layout} requires exactly 3 cameras, got {frames.shape[0]}")

        def _resize(f, size):
            t = torch.from_numpy(np.ascontiguousarray(f.transpose(0, 3, 1, 2)))
            r = F.interpolate(t, size=size, mode="bilinear", align_corners=False, antialias=True)
            return r.permute(0, 2, 3, 1).numpy()

        center_index, left_index, right_index = (0, 1, 2) if layout == "robotwin_mosaic" else (2, 0, 1)
        center = _resize(frames[center_index], main_hw)
        left = _resize(frames[left_index], wrist_hw)
        right = _resize(frames[right_index], wrist_hw)
        return np.concatenate(
            [center, np.concatenate([left, right], axis=2)],
            axis=1,
        )
    if layout == "main_only":
        center_index = 0 if frames.shape[0] == 1 else 2
        if frames.shape[0] not in (1, 3):
            raise ValueError(f"main_only expects 1 or 3 cameras, got {frames.shape[0]}")
        t = torch.from_numpy(np.ascontiguousarray(frames[center_index].transpose(0, 3, 1, 2)))
        resized = F.interpolate(t, size=main_hw, mode="bilinear", align_corners=False, antialias=True)
        return resized.permute(0, 2, 3, 1).numpy()
    axis = 2 if layout == "horizontal" else 1
    return np.concatenate([frames[i] for i in range(frames.shape[0])], axis=axis)
