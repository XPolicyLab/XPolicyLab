"""Shared reader records and RGB video access for standard media containers."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np


@dataclass
class Episode:
    state: np.ndarray
    state_valid: np.ndarray
    action: np.ndarray
    action_valid: np.ndarray
    read_frames: Callable
    caption: Callable
    camera: Callable
    segments: tuple = ()
    task: str | None = None
    fps: float | None = None

    def __len__(self):
        return min(len(self.state), len(self.action))


def video_frames(path, indices, *, fps=None, offset=0.0):
    """Seek to a preceding keyframe and match the requested CFR presentation rows."""
    import av

    with av.open(str(path)) as source:
        stream = source.streams.video[0]
        rate = float(stream.average_rate) if fps is None else fps
        first_pts = stream.start_time or 0
        first = round(offset * rate)
        wanted = {first + int(i) for i in indices}
        seek_pts = first_pts + int(min(wanted) / rate / stream.time_base)
        if min(wanted) > 0:
            source.seek(seek_pts, stream=stream, backward=True)
        images = {}
        for frame in source.decode(stream):
            row = round(float((frame.pts - first_pts) * stream.time_base) * rate)
            if row in wanted:
                images[row] = frame.to_ndarray(format="rgb24")
                if images.keys() == wanted:
                    break
            if row > max(wanted):
                break
    if images.keys() != wanted:
        raise ValueError(f"{path}: missing synchronized frame rows {sorted(wanted - images.keys())}")
    return np.stack([images[first + int(i)] for i in indices])


def read_json(path):
    import json

    return json.loads(Path(path).read_text())


def instruction_at(annotations, row, levels):
    for level in levels:
        for segment in annotations.get(level, []):
            if segment["start_frame"] <= row <= segment["end_frame"]:
                return caption_text(segment["instruction"])
    raise ValueError(f"No timed instruction covers reference row {row}")


def caption_text(value):
    return value[0] if isinstance(value, list) else value


def timed_segments(annotations, levels, length, *, override=None):
    """Resolve caption precedence while preserving the selected segment boundaries."""
    candidates = [s for level in levels for s in annotations.get(level, [])]
    marks = sorted({min(length, max(0, edge)) for s in candidates
                    for edge in (s["start_frame"], s["end_frame"] + 1)})
    result = []
    previous = None
    for start, stop in zip(marks, marks[1:]):
        chosen = next((s for s in candidates if s["start_frame"] <= start <= s["end_frame"]), None)
        if chosen is None:
            previous = None
            continue
        if chosen is previous:
            result[-1]["end"] = stop - 1
        else:
            result.append(dict(start=start, end=stop - 1,
                               instruction=override or caption_text(chosen["instruction"])))
        previous = chosen
    return tuple(result)


def single_segment(instruction, length):
    return (dict(start=0, end=length - 1, instruction=instruction),)
