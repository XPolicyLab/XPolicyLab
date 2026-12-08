"""RGB memory contract shared by the dataset, policy, and RoboDojo client."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from .images import resize_rgb

if TYPE_CHECKING:
    from PIL import Image


@dataclass(frozen=True)
class VisualMemoryConfig:
    enabled: bool = False
    num_history_frames: int = 20
    history_fps: int = 1
    source_fps: int = 25
    camera_key: str = "video.cam_high"
    image_size: tuple[int, int] = (320, 256)
    pool_grid: tuple[int, int] = (4, 4)
    encode_chunk_size: int = 8
    image_preprocessing: str = "aspect_pad_resize_v1"
    allow_source_fps_mismatch: bool = False
    use_all_history_frames: bool = False

    @classmethod
    def from_mapping(cls, value: Mapping | None) -> VisualMemoryConfig:
        value = dict(value or {})
        # Older checkpoints serialize these removed features even when disabled.
        for key in ("keep_first_frame", "first_frame_for_video"):
            if key in value and value.pop(key) is not False:
                raise ValueError(f"visual_memory.{key} has been removed; legacy configs must set it to false")
        for key in ("image_size", "pool_grid"):
            if key in value:
                value[key] = tuple(int(x) for x in value[key])
        config = cls(**value)
        if not isinstance(config.use_all_history_frames, bool):
            raise ValueError("visual_memory.use_all_history_frames must be boolean")
        if not isinstance(config.allow_source_fps_mismatch, bool):
            raise ValueError("allow_source_fps_mismatch must be a boolean")
        if config.image_preprocessing != "aspect_pad_resize_v1":
            raise ValueError(f"Unknown visual memory image_preprocessing: {config.image_preprocessing!r}")
        if (
            min(config.num_history_frames, config.history_fps, config.source_fps, config.encode_chunk_size)
            <= 0
        ):
            raise ValueError("Visual memory counts and frame rates must be positive")
        if config.source_fps % config.history_fps:
            raise ValueError("Visual memory source_fps must be divisible by history_fps")
        if config.image_size != (320, 256):
            raise ValueError("Visual memory currently uses the RoboDojo head layout (320,256)")
        if not isinstance(config.camera_key, str) or not config.camera_key:
            raise ValueError("Visual memory needs a nonempty source camera key")
        if len(config.pool_grid) != 2 or min(config.pool_grid) <= 0:
            raise ValueError("Visual memory pool_grid must contain two positive dimensions")
        return config

    @property
    def offsets(self) -> tuple[int, ...]:
        stride = self.source_fps // self.history_fps
        return tuple(-slot * stride for slot in range(self.num_history_frames, 0, -1))

    @property
    def tokens_per_frame(self) -> int:
        return self.pool_grid[0] * self.pool_grid[1]

    def valid_offsets(self, frame_index: int) -> list[int]:
        if frame_index < 0:
            raise ValueError("Visual memory frame index must be nonnegative")
        return [offset for offset in self.offsets if frame_index + offset >= 0]


def validate_memory(example: Mapping, config: VisualMemoryConfig) -> tuple[list[np.ndarray], list[int]]:
    """Validate RGB uint8 images and negative source-frame offsets (oldest first)."""
    raw_images = example.get("memory_images")
    raw_offsets = example.get("memory_frame_offsets")
    images = [] if raw_images is None else list(raw_images)
    offsets = [] if raw_offsets is None else list(raw_offsets)
    if len(images) != len(offsets) or len(images) > config.num_history_frames:
        raise ValueError("memory_images and memory_frame_offsets must align within the configured window")
    if any(not isinstance(x, (int, np.integer)) for x in offsets):
        raise ValueError("memory_frame_offsets must be integer control-frame offsets")
    offsets = [int(x) for x in offsets]
    times = example.get("memory_time_offsets_seconds")
    if times is not None:
        times = np.asarray(times, dtype=np.float64)
        if (
            times.shape != (len(offsets),)
            or not np.isfinite(times).all()
            or np.any(times >= 0)
            or np.any(times < -config.num_history_frames / config.history_fps)
            or np.any(np.diff(times) <= 0)
        ):
            raise ValueError(
                "memory_time_offsets_seconds must be ordered past times within the memory window"
            )
    invalid_offset = (
        any(x >= 0 for x in offsets) if times is not None else any(x not in config.offsets for x in offsets)
    )
    if offsets != sorted(set(offsets)) or invalid_offset:
        raise ValueError(
            f"Invalid visual memory offsets {offsets}; expected an ordered subset of {config.offsets}"
        )
    result = []
    for image in images:
        array = np.asarray(image)
        if array.shape != (config.image_size[1], config.image_size[0], 3) or array.dtype != np.uint8:
            raise ValueError("memory_images must be RGB uint8 [256,320,3], using the checkpoint head resize")
        result.append(array)
    return result, offsets


class VisualMemoryBuffer:
    """Bounded RGB history keyed by actual control step, with exact lookup."""

    def __init__(self, config: VisualMemoryConfig):
        self.config = config
        self.frames: deque[tuple[int, np.ndarray]] = deque()

    def add(self, frame_index: int, image: np.ndarray | Image.Image) -> None:
        if frame_index < 0 or (self.frames and frame_index < self.frames[-1][0]):
            raise ValueError("History frame index moved backwards; reset the episode buffer.")
        if self.frames and frame_index == self.frames[-1][0]:
            return
        image = resize_rgb(image)
        self.frames.append((int(frame_index), image))
        while self.frames and self.frames[0][0] < frame_index + self.config.offsets[0]:
            self.frames.popleft()

    def sample(self, frame_index: int) -> dict:
        offsets = self.config.valid_offsets(frame_index)
        indices = [frame_index + offset for offset in offsets]
        by_frame = dict(self.frames)
        missing = [index for index in indices if index not in by_frame]
        if missing:
            raise ValueError(
                f"Missing control-frame history {missing}; chunk-boundary observations are insufficient."
            )
        return {
            "memory_images": [by_frame[index] for index in indices],
            "memory_frame_offsets": offsets,
        }

    def clear(self) -> None:
        self.frames.clear()
