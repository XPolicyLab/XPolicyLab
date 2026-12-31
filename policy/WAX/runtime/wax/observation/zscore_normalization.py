"""Normalize absolute state and action channels with the same checkpoint statistics."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from wax.observation.joints_eef_32_abs import (
    ACTION_DIM,
    ROT6D_DIMS,
    normalizable_dims,
)

STATS_VERSION = "joints_eef_32_abs_zscore_v1"
# Reset masked entries after normalization.
DEFAULT_MASK_KEYS = {
    "wax_action": "action_dim_mask",
    "wax_state": "state_dim_mask",
}
# Leave nearly constant channels unscaled.
MIN_STD = 1e-4


def load_zscore_stats(path: str | Path) -> dict[str, Any]:
    """Load and validate one dataset's statistics file."""

    stats_path = Path(path)
    try:
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid z-score statistics JSON: {stats_path}.") from error
    validate_zscore_stats(stats)
    return stats


def validate_zscore_stats(stats: Mapping[str, Any]) -> None:
    """Check the schema, the widths, and that no standard deviation is negative."""

    required = {"version", "dataset_name", "action_dim", "count", "mean", "std"}
    if not isinstance(stats, Mapping) or not required <= set(stats):
        raise ValueError(f"z-score statistics require at least {sorted(required)}.")
    if stats["version"] != STATS_VERSION:
        raise ValueError(f"Unsupported z-score statistics version: {stats['version']!r}.")
    if not isinstance(stats["dataset_name"], str) or not stats["dataset_name"]:
        raise ValueError("z-score dataset_name must be a non-empty string.")
    if stats["action_dim"] != ACTION_DIM:
        raise ValueError(
            f"z-score statistics must cover {ACTION_DIM} dims, got {stats['action_dim']}."
        )
    count = stats["count"]
    if isinstance(count, bool) or not isinstance(count, int) or count < 2:
        raise ValueError("z-score statistics require count >= 2.")
    for key in ("mean", "std"):
        values = np.asarray(stats[key], dtype=np.float64)
        if values.shape != (ACTION_DIM,):
            raise ValueError(f"z-score {key} must have shape ({ACTION_DIM},), got {values.shape}.")
        if not np.isfinite(values).all():
            raise ValueError(f"z-score {key} contains non-finite values.")
    if (np.asarray(stats["std"], dtype=np.float64) < 0).any():
        raise ValueError("z-score std must be non-negative.")


class JointsEEF32AbsNormalizer:
    """Normalize RoboDojo state and action vectors and restore physical units."""

    def __init__(
        self,
        stats: Mapping[str, Any] | str | Path,
        *,
        expected_dataset_name: str | None = None,
        horizon: int = 1,
    ) -> None:
        if isinstance(stats, (str, Path)):
            stats = load_zscore_stats(stats)
        else:
            validate_zscore_stats(stats)
            stats = dict(stats)
        if expected_dataset_name is not None and stats["dataset_name"] != expected_dataset_name:
            raise ValueError(
                "joints_eef_32_abs statistics dataset mismatch: "
                f"expected {expected_dataset_name!r}, got {stats['dataset_name']!r}"
            )
        self.stats = stats
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
            raise ValueError(f"horizon must be a positive integer, got {horizon!r}")
        self.horizon = horizon
        mean = np.asarray(stats["mean"], dtype=np.float32)
        std = np.asarray(stats["std"], dtype=np.float32)

        selected = np.zeros(ACTION_DIM, dtype=bool)
        selected[list(normalizable_dims())] = True
        # A degenerate dimension keeps mean 0 / std 1, i.e. passes through
        # untouched, rather than exploding by 1/std.
        selected &= std >= MIN_STD
        self.applied_dims = tuple(int(dim) for dim in np.flatnonzero(selected))
        self.skipped_dims = tuple(int(dim) for dim in np.flatnonzero(~selected))
        self.mean = np.where(selected, mean, 0.0).astype(np.float32)
        self.scale = np.where(selected, 1.0 / np.maximum(std, MIN_STD), 1.0).astype(np.float32)

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "version": STATS_VERSION,
            "horizon": self.horizon,
            "action_dim": ACTION_DIM,
            "normalizable_dims": list(normalizable_dims()),
            "rotation_passthrough_dims": list(ROT6D_DIMS),
            "min_std": MIN_STD,
        }

    @staticmethod
    def _array(values: Any, *, name: str) -> np.ndarray:
        array = np.asarray(values, dtype=np.float32)
        if array.ndim < 1 or array.shape[-1] != ACTION_DIM:
            raise ValueError(
                f"{name} must have trailing dimension {ACTION_DIM}, got {array.shape}"
            )
        if not np.isfinite(array).all():
            raise ValueError(f"{name} contains NaN or infinity")
        return array

    def normalize_state(self, raw_state: Any) -> np.ndarray:
        array = self._array(raw_state, name="raw_state")
        return np.ascontiguousarray((array - self.mean) * self.scale)

    def unnormalize_action(self, normalized_action: Any) -> np.ndarray:
        array = self._array(normalized_action, name="normalized_action")
        restored = unapply_zscore(array, self.stats)
        if not np.isfinite(restored).all():
            raise ValueError("unnormalized_action contains NaN or infinity")
        return np.ascontiguousarray(restored)


def unapply_zscore(values, stats: Mapping[str, Any], normalize_rot6d: bool = False):
    """Invert :class:`ApplyZScoreNormalization` for serving or diagnostics.

    Note that the zeroing of invalid entries is *not* invertible: a masked
    dimension comes back as ``mean``, not as the 0 it was stored as. Only
    dimensions the mask kept round-trip exactly.
    """

    validate_zscore_stats(stats)
    array = np.asarray(values, dtype=np.float32)
    if array.shape[-1] != ACTION_DIM:
        raise ValueError(f"Expected a trailing dim of {ACTION_DIM}, got {array.shape}")
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    selected = np.zeros(ACTION_DIM, dtype=bool)
    selected[list(normalizable_dims() if not normalize_rot6d else range(ACTION_DIM))] = True
    selected &= std >= MIN_STD
    return array * np.where(selected, std, 1.0) + np.where(selected, mean, 0.0)
