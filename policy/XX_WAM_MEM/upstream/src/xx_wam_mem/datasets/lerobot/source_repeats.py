"""Logical source copies, applied after splitting and before task balancing."""
from collections.abc import Mapping

import numpy as np


def validate_repeat_factors(factors):
    if factors is None:
        return {}
    if not isinstance(factors, Mapping):
        raise ValueError("source_repeat_factors must map source names to positive integers")
    result = {}
    for name, count in factors.items():
        if not isinstance(name, str) or not name or isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count < 1:
            raise ValueError("source_repeat_factors must map source names to positive integers")
        result[name] = int(count)
    return result


def repeat_metadata(frame, factors, *, is_training):
    factors = validate_repeat_factors(factors)
    if not is_training or not factors:
        return frame
    if "source_dataset" not in frame or frame.source_dataset.isna().any():
        raise ValueError("source_repeat_factors requires a nonempty source_dataset column")
    unknown = set(factors) - set(frame.source_dataset)
    if unknown:
        raise ValueError(f"Unknown repeat sources: {sorted(unknown)}")
    copies = np.asarray([factors.get(source, 1) for source in frame.source_dataset], dtype=np.int64)
    expanded = frame.iloc[np.repeat(np.arange(len(frame)), copies)].copy().reset_index(drop=True)
    expanded["_xx_wam_mem_repeat_index"] = np.concatenate([np.arange(count) for count in copies])
    return expanded


def sampling_summary(frame, factors, *, balance_column=None, balance_weight_overrides=None):
    """Analytical source probabilities under the existing step/task sampler."""
    expanded = repeat_metadata(frame, factors, is_training=True)
    lengths = (expanded.trim_end - expanded.trim_start).astype(np.int64)
    if (lengths <= 0).any():
        raise ValueError("Training metadata contains non-positive trajectory lengths")
    source_frames = lengths.groupby(expanded.source_dataset).sum()
    probabilities = {source: 0.0 for source in source_frames.index}
    if balance_column:
        weights = dict(balance_weight_overrides or {})
        groups = sorted(expanded[balance_column].unique())
        if set(weights) - set(groups):
            raise ValueError("Task weights reference absent balance groups")
        total = sum(weights.get(group, 1.) for group in groups)
        for group in groups:
            selected = expanded[balance_column].eq(group)
            counts = lengths[selected].groupby(expanded.loc[selected, "source_dataset"]).sum()
            for source, count in counts.items():
                probabilities[source] += weights.get(group, 1.) / total * int(count) / int(counts.sum())
    else:
        probabilities = {source: int(count)/int(source_frames.sum()) for source, count in source_frames.items()}
    return dict(unique_trajectories=len(frame), logical_trajectories=len(expanded),
                logical_steps=int(lengths.sum()), source_repeat_factors=validate_repeat_factors(factors),
                unique_by_source={str(k): int(v) for k, v in frame.groupby("source_dataset").size().items()},
                logical_by_source={str(k): int(v) for k, v in expanded.groupby("source_dataset").size().items()},
                logical_steps_by_source={str(k): int(v) for k, v in source_frames.items()},
                expected_source_probabilities=probabilities)
