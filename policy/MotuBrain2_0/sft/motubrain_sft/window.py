"""Explicit native-row alignment for video, reference and action supervision."""

import numpy as np


def action_grid(recipe):
    steps = (recipe["num_frames"] - 1) * recipe["video_action_freq"]
    return np.arange(1, steps + 1) * recipe["video_downsample_rate"] / recipe["video_action_freq"]


def offsets(recipe):
    frames = recipe["num_frames"]
    stride = recipe["video_downsample_rate"]
    frequency = recipe["video_action_freq"]
    if frames < 5 or (frames - 1) % 4 or min(stride, frequency) < 1:
        raise ValueError("Expected 1 + 4*k RGB frames and positive native strides")
    video = np.arange(frames) * stride
    mode = recipe.get("action_index_mode", "interpolate")
    if mode == "dense":
        if stride != frequency:
            raise ValueError("Dense actions require video_downsample_rate == video_action_freq")
        actions = np.arange(1, (frames - 1) * frequency + 1)
    elif mode == "interpolate":
        actions = np.rint(action_grid(recipe)).astype(int)
        if actions[0] == 0:
            raise ValueError("The first target must follow the observed reference")
    else:
        raise ValueError(f"Unknown action_index_mode {mode}")
    return video, actions


def history_indices(history, anchor):
    if not history:
        return []
    from motubrain2.data.history import SparseHistory

    return SparseHistory(**history).indices(anchor)


def stepped_span(start, end, video):
    video_stride = int(video[1])
    return min(int(video[-1]), (end - start) // video_stride * video_stride)


def window_count(start, end, video, stride):
    span = stepped_span(start, end, video)
    return 1 + (end - start - span) // stride if span else 0


def critical_density(anchors, end, action_offsets, events, settings):
    """Mix uniform and core-frame scores with VPP2 prefix protection (see NOTICE)."""
    density = np.ones(len(anchors), dtype=np.float64)
    if len(anchors) < 2 or not events:
        return density
    rows = np.minimum(np.rint(anchors[:, None] + action_offsets).astype(int), end)
    hits = np.zeros(rows.shape, dtype=bool)
    for start, stop in events:
        hits |= (rows >= start) & (rows < stop)
    scores = hits.mean(axis=1)
    if not np.ptp(scores):
        return density
    delta = scores / scores.mean() - 1
    mixture = min(settings["mixture"], (settings["density_cap"] - 1) / delta.max())
    density += mixture * delta
    prefix = min(settings["protected_prefix"], rows.shape[1])
    early = hits[:, :prefix].sum(axis=1) / rows.shape[1]
    if prefix < rows.shape[1] and (density - 1) @ early / len(anchors) < -1e-12:
        return np.ones_like(density)
    return density
