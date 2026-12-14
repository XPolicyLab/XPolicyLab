"""Integer-speed frame queries shared by WAM training and normalization."""
from numbers import Integral

import numpy as np


def validate_speed_factor(value):
    """Reject fractional speeds instead of silently truncating them."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError("speed_factor must be a positive integer")
    return int(value)


def temporal_query_indices(starts, offsets, episode_length, speed_factor=1):
    """Return episode-local indices and padding masks, retaining each start's phase.

    Offsets are measured in model steps, not source frames. All original starts
    remain eligible. Outside a phase's bounds, repeat its first/last source frame.
    This matches separate offline phase episodes without creating those episodes.
    """
    speed = validate_speed_factor(speed_factor)
    if not isinstance(episode_length, Integral) or episode_length < 1:
        raise ValueError("episode_length must be a positive integer")
    starts = np.asarray(starts)
    offsets = np.asarray(offsets)
    if starts.dtype.kind not in "iu" or offsets.dtype.kind not in "iu":
        raise ValueError("starts and offsets must contain integers")
    starts = starts.astype(np.int64, copy=False)
    offsets = offsets.astype(np.int64, copy=False)
    if offsets.ndim != 1:
        raise ValueError("offsets must be one-dimensional")
    if np.any(starts < 0) or np.any(starts >= episode_length):
        raise ValueError("sample start is outside the episode")
    first = starts % speed
    last = first + ((episode_length - 1 - first) // speed) * speed
    # Guard multiplication/addition before NumPy could silently overflow.
    limit = np.iinfo(np.int64).max
    if offsets.size and max(abs(int(offsets.min())), abs(int(offsets.max()))) > (limit - episode_length) // speed:
        raise ValueError("speed_factor times offsets exceeds the index range")
    requested = starts[..., None] + offsets * speed
    padding = (requested < first[..., None]) | (requested > last[..., None])
    return np.clip(requested, first[..., None], last[..., None]), padding
