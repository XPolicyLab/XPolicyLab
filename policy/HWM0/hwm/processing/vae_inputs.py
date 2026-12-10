"""Select and batch RGB history frames for the VAE."""

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from .history import VisualMemoryConfig, validate_memory


def select_history_frames(
    images,
    offsets,
    current,
    source_fps,
    time_offsets=None,
    *,
    allow_source_fps_mismatch=False,
    use_all_history_frames=False,
):
    """Return real RGB frames/offsets: oldest plus newest complete four-frame groups."""
    if (
        not allow_source_fps_mismatch
        and time_offsets is not None
        and not np.allclose(np.asarray(time_offsets), np.asarray(offsets) / source_fps, rtol=0, atol=1e-6)
    ):
        raise ValueError("History seconds must match source-frame offsets on the configured virtual clock")
    if not images:
        return [], []
    if use_all_history_frames:
        # VAE length must be 1 mod 4. Duplicate only the oldest input internally;
        # the public memory list/count still contains exclusively real frames.
        padding = (-len(images)) % 4
        return (
            [images[0]] * (padding + 1) + list(images[1:]) + [current],
            [offsets[0]] * (padding + 1) + list(offsets[1:]) + [0],
        )
    count = 4 * (len(images) // 4)
    candidates, positions = [*images, current], [*offsets, 0]
    return (
        ([candidates[0], *candidates[-count:]], [positions[0], *positions[-count:]])
        if count
        else ([candidates[0]], [positions[0]])
    )


@dataclass
class HistoryVideoBatch:
    """RGB [B,T,H,W,C] and FP32 source times; indices/diagnostic metadata stay on CPU.

    The enclosing VideoTrainingBatch owns copy-stream events. All chunks remain
    uint8 until consumed; only one chunk is converted to the VAE dtype at a time.
    """

    chunks: list[tuple[list[int], torch.Tensor, torch.Tensor]]
    positions: dict[int, list[int]]
    counts: list[int]
    config: VisualMemoryConfig

    def map_tensors(self, function: Callable[[torch.Tensor], torch.Tensor]) -> "HistoryVideoBatch":
        return HistoryVideoBatch(
            [(indices, function(rgb), function(times)) for indices, rgb, times in self.chunks],
            self.positions,
            self.counts,
            self.config,
        )

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        for _, rgb, times in self.chunks:
            rgb.record_stream(stream)
            times.record_stream(stream)


def collate_history_batch(
    examples: list[dict], config: VisualMemoryConfig, current_views: Callable
) -> HistoryVideoBatch:
    """Select once in the worker (or synchronously for raw inference inputs)."""
    buckets, positions, counts, clocks = {}, {}, [], {}
    for index, example in enumerate(examples):
        images, offsets = validate_memory(example, config)
        counts.append(len(images))
        head = None
        if images:
            views = current_views(example)
            if len(views) != 1 or views[0].size != (320, 384):
                raise ValueError("History packing requires current 320x384 tri-view image")
            head = np.asarray(views[0])[:256].copy()
        frames, selected = select_history_frames(
            images,
            offsets,
            head,
            config.source_fps,
            example.get("memory_time_offsets_seconds"),
            allow_source_fps_mismatch=config.allow_source_fps_mismatch,
            use_all_history_frames=config.use_all_history_frames,
        )
        if frames:
            buckets.setdefault(len(frames), []).append((index, frames))
            positions[index] = selected
            actual_times = example.get("memory_time_offsets_seconds")
            clocks[index] = (
                {**dict(zip(offsets, np.asarray(actual_times) * config.source_fps, strict=True)), 0: 0.0}
                if config.allow_source_fps_mismatch and actual_times is not None
                else {offset: offset for offset in selected}
            )
    chunks = []
    for entries in buckets.values():
        for start in range(0, len(entries), config.encode_chunk_size):
            chunk = entries[start : start + config.encode_chunk_size]
            rgb = torch.from_numpy(np.stack([frames for _, frames in chunk]))
            indices = [index for index, _ in chunk]
            times = torch.tensor(
                [
                    [clocks[index][offset] for offset in [positions[index][0], *positions[index][4::4]]]
                    for index in indices
                ],
                dtype=torch.float32,
            )
            chunks.append((indices, rgb, times))
    return HistoryVideoBatch(chunks, positions, counts, config)
