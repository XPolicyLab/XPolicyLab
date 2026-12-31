# Copyright 2026 starVLA community. Licensed under the MIT License.
"""Apply shared scaling to the six camera-frame end-effector coordinates."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from wax.constants import UNIFIED_ACTION_FIELDS

VERSION = "shared_camera_eef_xyz_zscore_v1"
DATASETS = ("egosuite_alpha", "abc130k", "robodojo_alpha", "handson", "robocasa_gr1")
XYZ_INDICES = tuple(i for side in ("left", "right") for i in UNIFIED_ACTION_FIELDS[f"{side}_eef_position"].indices)
XYZ_ORDER = ("left_x", "left_y", "left_z", "right_x", "right_y", "right_z")


class SharedEEFNormalizer:
    """A checkpoint-bound six-coordinate affine map; no clipping or rotations."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        payload = Path(path).read_bytes()
        record = json.loads(payload)
        if (
            record.get("version") != VERSION
            or record.get("complete") is not True
            or record.get("coordinate_frame") != "current_main_camera_optical"
            or record.get("position_axes") != "right_x_down_y_forward_z"
            or record.get("eef_axes") != "forward_x_right_y"
            or record.get("order") != list(XYZ_ORDER)
            or set(record.get("dataset_weights", {})) != set(DATASETS)
        ):
            raise ValueError("Shared EEF statistics require the aligned five-dataset camera XYZ contract")
        weights = np.asarray(list(record["dataset_weights"].values()), np.float64)
        if not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("Shared EEF reference weights must be finite and positive")
        self.mean = np.asarray(record["mean"], np.float32)
        self.std = np.asarray(record["std"], np.float32)
        if (
            self.mean.shape != (6,)
            or self.std.shape != (6,)
            or not np.isfinite([self.mean, self.std]).all()
            or (self.std < 1e-4).any()
        ):
            raise ValueError("Shared EEF requires six finite means and nondegenerate standard deviations")
        self.metadata = dict(
            version=VERSION,
            sha256=hashlib.sha256(payload).hexdigest(),
            coordinate_frame=record["coordinate_frame"],
            position_axes=record["position_axes"],
            eef_axes=record["eef_axes"],
            order=list(XYZ_ORDER),
            unified_indices=list(XYZ_INDICES),
            mean=self.mean.tolist(),
            std=self.std.tolist(),
            dataset_weights=record["dataset_weights"],
            rotation="first_two_columns_passthrough",
        )

    def rebase(self, values, mask, source_mean, source_std) -> np.ndarray:
        """Normalized [...,80] -> common XYZ; masks/other slots remain intact."""
        result = np.array(values, dtype=np.float32, copy=True)
        valid = np.asarray(mask, bool)
        if result.ndim < 1 or result.shape != valid.shape or result.shape[-1] != 80:
            raise ValueError("Shared EEF requires unified80 values and their independent dimension mask")
        selected = valid[..., XYZ_INDICES]
        physical = result[..., XYZ_INDICES] * source_std + source_mean
        if not np.isfinite(physical[selected]).all():
            raise ValueError("Shared EEF received non-finite valid coordinates")
        result[..., XYZ_INDICES] = np.where(selected, (physical - self.mean) / self.std, 0)
        return result

    def restore_source(self, values, mask, source_mean, source_std) -> np.ndarray:
        """Common XYZ -> original normalized transport for native control codecs."""
        result = np.array(values, dtype=np.float32, copy=True)
        valid = np.asarray(mask, bool)
        if result.ndim < 1 or result.shape != valid.shape or result.shape[-1] != 80:
            raise ValueError("Shared EEF inverse requires masked unified80 values")
        physical = result[..., XYZ_INDICES] * self.std + self.mean
        result[..., XYZ_INDICES] = np.where(valid[..., XYZ_INDICES], (physical - source_mean) / source_std, 0)
        return result
