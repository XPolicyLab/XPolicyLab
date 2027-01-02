"""Per-request inputs and attention state for the world action model."""

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True)
class ModelInputs:
    """One replan, with observed tokens, initial noise and positions shared by every step.

    Video positions are a (frame, row, column) grid over history and future.
    Action positions are control ticks relative to the most recent measurement.
    """

    video_history: Tensor
    action_history: Tensor
    text: Tensor
    negative_text: Tensor
    video_noise: Tensor
    action_noise: Tensor
    action_mask: Tensor
    video_positions: Tensor
    video_time_positions: Tensor
    action_positions: Tensor
    video_fps: float
    action_fps: float


@dataclass(frozen=True)
class TextContext:
    """Projected instruction tokens for the video and action streams."""

    video: Tensor
    action: Tensor


# Each layer contributes one (key, value) pair in video-then-state order.
type VideoKVCache = tuple[tuple[Tensor, Tensor], ...]
