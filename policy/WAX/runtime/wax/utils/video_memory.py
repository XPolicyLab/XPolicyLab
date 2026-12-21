# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License; see LICENSE.
"""Collect three-view visual context separately for each episode."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VideoMemoryConfig:
    """Stored-row clock: twelve observations, every 30 rows at virtual 30 Hz."""

    num_history_frames: int = 12
    stride: int = 30
    source_fps: int = 30

    def __post_init__(self) -> None:
        for value in (self.num_history_frames, self.stride, self.source_fps):
            if type(value) is not int or value <= 0:
                raise ValueError("Video memory counts, stride and source_fps must be positive integers")
        if self.num_history_frames > 20:
            raise ValueError("WAX supports at most 20 sampled RGB frames")

    @classmethod
    def from_mapping(cls, value=None) -> VideoMemoryConfig:
        return cls(**dict(value or {}))

    def valid_offsets(self, step: int) -> list[int]:
        if step < 0:
            raise ValueError("Episode step must be nonnegative")
        return [offset for offset in range(-self.num_history_frames * self.stride, 0, self.stride) if step + offset >= 0]


def validate_memory(example: dict, config: VideoMemoryConfig) -> tuple[list[np.ndarray], list[int]]:
    """Require explicit memory fields, including empty lists at episode start."""
    if "memory_images" not in example or "memory_frame_offsets" not in example:
        raise ValueError("WAXMemory requires memory_images and memory_frame_offsets; use empty lists at episode start")
    images = list(example["memory_images"])
    offsets = list(example["memory_frame_offsets"])
    allowed = set(config.valid_offsets(config.num_history_frames * config.stride))
    if len(images) != len(offsets) or len(images) > config.num_history_frames:
        raise ValueError("Memory images and offsets must align within the configured window")
    if any(not isinstance(x, (int, np.integer)) or x not in allowed for x in offsets):
        raise ValueError("Memory offsets must be negative multiples of the configured stride")
    offsets = [int(x) for x in offsets]
    if offsets != sorted(set(offsets)):
        raise ValueError("Memory offsets must be unique and ordered oldest first")
    step = example.get("memory_step_index", example.get("step_index"))
    if step is not None and offsets != config.valid_offsets(int(step)):
        raise ValueError("Memory offsets do not match the available episode history")
    images = [np.asarray(image) for image in images]
    if any(image.shape != (3, 256, 320, 3) or image.dtype != np.uint8 for image in images):
        raise ValueError("Memory images must be uint8 [3,256,320,3] in left-wrist, right-wrist, head order")
    return images, offsets


def select_history_frames(images, offsets, current):
    """Keep the oldest frame and the latest complete groups of four, including the current frame."""
    if not images:
        return [], []
    count = 4 * (len(images) // 4)
    candidates, positions = [*images, current], [*offsets, 0]
    if count:
        return [candidates[0], *candidates[-count:]], [positions[0], *positions[-count:]]
    return [candidates[0]], [positions[0]]


class VideoMemoryBuffer:
    """One buffer per episode; capture every current/history timestamp a request needs.

    Views must use the training geometry and left-wrist, right-wrist, head order.
    Callers may capture every control step or the exact union of request timestamps.
    Clear on reset. Missing capture steps raise rather than fabricate observations.
    """

    def __init__(self, config: VideoMemoryConfig | None = None) -> None:
        self.config = config or VideoMemoryConfig()
        self.frames: deque[tuple[int, np.ndarray]] = deque()

    def add(self, step: int, views: np.ndarray) -> None:
        if type(step) is not int or step < 0 or (self.frames and step <= self.frames[-1][0]):
            raise ValueError("Memory capture steps must increase within an episode; clear the buffer on reset")
        image = np.asarray(views)
        if image.shape != (3, 256, 320, 3) or image.dtype != np.uint8:
            raise ValueError("Capture requires uint8 [3,256,320,3] in left-wrist, right-wrist, head order")
        self.frames.append((step, image.copy()))
        oldest = step - self.config.num_history_frames * self.config.stride
        while self.frames and self.frames[0][0] < oldest:
            self.frames.popleft()

    def sample(self, step: int) -> dict:
        offsets = self.config.valid_offsets(step)
        by_step = dict(self.frames)
        missing = [step + offset for offset in offsets if step + offset not in by_step]
        if missing:
            raise ValueError(f"Missing captured memory steps: {missing}; chunk-boundary observations are insufficient")
        return {
            "memory_images": [by_step[step + offset] for offset in offsets],
            "memory_frame_offsets": offsets,
            "step_index": step,
        }

    def clear(self) -> None:
        self.frames.clear()
