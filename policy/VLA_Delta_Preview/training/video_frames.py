"""Read exact RGB frame indices from the constant-rate v1.5 MP4 streams."""

from fractions import Fraction
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=4096)
def video_info(path):
    import av

    with av.open(path) as container:
        stream = container.streams.video[0]
        if not stream.frames or not stream.average_rate or stream.average_rate != 25:
            raise ValueError(f"Expected constant 25 fps and a frame count: {path}")
        return stream.frames, (stream.height, stream.width)


def read_rgb_frames(path, indices):
    import av

    requested = list(indices)
    if not requested:
        raise ValueError("No video frames requested")
    count, _ = video_info(path)
    if min(requested) < 0 or max(requested) >= count:
        raise ValueError(f"Requested frames outside [0, {count}) in {path}")
    remaining = set(requested)
    frames = {}
    with av.open(path) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        origin = stream.start_time or 0
        step = Fraction(1, 25) / stream.time_base
        first = min(remaining)
        container.seek(origin + int(first * step), stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError(f"Frame without a presentation timestamp in {path}")
            exact = (frame.pts - origin) / step
            if exact.denominator != 1:
                raise ValueError(f"Non-frame presentation timestamp {frame.pts} in {path}")
            number = int(exact)
            if number in remaining:
                frames[number] = frame.to_ndarray(format="rgb24")
                remaining.remove(number)
                if not remaining:
                    break
            if remaining and number > min(remaining):
                break
    if remaining:
        raise ValueError(f"Video seek missed frame {min(remaining)} in {path}")
    return np.stack([frames[index] for index in requested])
