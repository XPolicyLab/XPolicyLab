"""Fit training-window q01/q99 and serialize the native affine descriptor."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .profiles import DIM, active_mask, field_slots, relative_slots
from .readers.common import read_json


def stats_arrays(stats):
    center = np.asarray(stats["center"], dtype=np.float32)
    scale = np.asarray(stats["scale"], dtype=np.float32)
    use = np.asarray(stats["mask"], dtype=bool) & (scale >= stats["epsilon"])
    return np.where(use, center, 0), np.where(use, scale, 1), use


def stepwise_slots(profile, settings):
    stepwise = np.zeros(DIM, dtype=bool)
    mode = settings.get("stepwise", "none")
    if mode == "relative":
        stepwise[relative_slots(profile["action"])] = True
    if mode in ("eef", "relative"):
        for item in profile["action"]["fields"]:
            if item["kind"] in ("eef_camera", "eef_relative") or (mode == "relative" and item["kind"] == "relative"):
                stepwise[field_slots(item)] = True
    return stepwise


def _bounds(entry):
    low = next((entry[key] for key in ("q01", "low", "action_min", "min") if key in entry), None)
    high = next((entry[key] for key in ("q99", "high", "action_max", "max") if key in entry), None)
    if low is None or high is None:
        raise ValueError("Frozen quantile stats need both lower and upper bounds")
    low, high = np.asarray(low, np.float32), np.asarray(high, np.float32)
    return (low + high) * 0.5, (high - low) * 0.5, entry.get("mask", entry.get("action_norm_mask", True))


def import_stats(path, recipe, profile):
    """Read native affines or exported embodiment-keyed global/stepwise quantiles."""
    data = read_json(path)
    settings = recipe["normalization"]
    if "center" in data:
        center, scale, mask = (data[key] for key in ("center", "scale", "mask"))
        clip = data.get("clip")
    else:
        key = settings.get("stats_key", recipe["embodiment"])
        entry = data.get(key, data)
        scopes = entry.get("action_norm", entry)
        if "global" not in scopes and recipe["embodiment"] == "aloha_agilex" and "cobot_magic" in data:
            scopes = data["cobot_magic"]["action_norm"]
        scopes = scopes if "global" in scopes else {"global": scopes}
        stepwise = stepwise_slots(profile, settings)
        shape = (profile["action_steps"], DIM) if stepwise.any() else (DIM,)
        existing = [np.empty(shape, dtype) for dtype in (np.float32, np.float32, bool)]
        clip = settings.get("clip")
        for scope, columns in (("global", ~stepwise), ("stepwise", stepwise)):
            if columns.any():
                section = scopes[scope]
                bounds = section["q99"] if isinstance(section.get("q99"), dict) else section
                lower_center, scale_value, scope_mask = _bounds(bounds)
                dims = (DIM,) if scope == "global" else shape
                if lower_center.shape != dims or scale_value.shape != dims:
                    raise ValueError(f"Frozen {scope} quantiles must have shape {dims}")
                values = lower_center, scale_value, scope_mask
                for target, value in zip(existing, values, strict=True):
                    target[..., columns] = np.broadcast_to(value, dims)[..., columns]
        center, scale, mask = existing
    center, scale, mask = (np.asarray(center, np.float32), np.asarray(scale, np.float32), np.asarray(mask, bool))
    if center.shape not in ((DIM,), (profile["action_steps"], DIM)) or scale.shape != center.shape:
        raise ValueError("Frozen stats must contain Canonical55 global or horizon-matched stepwise arrays")
    if not np.isfinite(center).all() or not np.isfinite(scale).all() or (scale < 0).any():
        raise ValueError("Frozen stats contain invalid centers or scales")
    mask = np.broadcast_to(mask, center.shape) & active_mask(profile["action"])
    result = dict(center=center.tolist(), scale=scale.tolist(), mask=mask.tolist(),
                  epsilon=data.get("epsilon", settings["epsilon"]))
    if clip is not None:
        result["clip"] = clip
    return result


def fit(windows, workdir, max_windows=None):
    settings = windows.recipe["normalization"]
    steps = windows.profile["action_steps"]
    count = len(windows) if max_windows is None else min(max_windows, len(windows))
    stepwise = stepwise_slots(windows.profile, settings)
    shape = (steps, DIM) if stepwise.any() else (DIM,)
    low, high, seen = np.zeros(shape, np.float32), np.zeros(shape, np.float32), np.zeros(shape, bool)
    with TemporaryDirectory(prefix=".quantiles-", dir=workdir) as stage:
        # Column-major disk layout makes every quantile read contiguous.
        values = np.memmap(Path(stage) / "values", mode="w+", dtype=np.float32, shape=(DIM, steps, count))
        previous_episode = -1
        for i, index in enumerate(np.linspace(0, len(windows)-1, count, dtype=np.int64)):
            number, anchor = windows.locate(index)
            x, valid = windows.labels(number, anchor)
            if not np.isfinite(x[valid]).all():
                raise ValueError(f"Nonfinite valid action at episode {number}, row {anchor}")
            if number != previous_episode:
                used = np.zeros((windows.records[number]["length"], DIM), dtype=bool)
                previous_episode = number
            # Keep every relative/stepwise label, but only the first valid
            # occurrence of each native episode row for each global coordinate.
            if (~stepwise).any():
                valid = valid.copy()
                for pos, row in enumerate(windows.action_rows(number, anchor)):
                    valid[pos] &= ~used[row]
                    used[row] |= valid[pos] & ~stepwise
            values[:, :, i] = np.where(valid, x, np.nan).T
        for dim in range(DIM):
            groups = [(step, dim) for step in range(steps)] if stepwise[dim] else [None]
            for group in groups:
                series = values[dim].ravel() if group is None else values[dim, group[0]]
                finite = series[np.isfinite(series)]
                if finite.size:
                    dest = group if group is not None else (..., dim)
                    low[dest], high[dest] = np.quantile(finite, [0.01, 0.99])
                    seen[dest] = True
        del values
    if not seen.any():
        raise ValueError("No labeled action coordinates intersect the selected profile")
    result = dict(center=((low + high) * 0.5).tolist(), scale=((high - low) * 0.5).tolist(),
                  mask=seen.tolist(), epsilon=settings["epsilon"])
    if "clip" in settings:
        result["clip"] = settings["clip"]
    return result
