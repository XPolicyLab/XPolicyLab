# Copyright 2026 starVLA community. Licensed under the MIT License.
"""Normalize left and right gripper opening fractions in slots 16 and 53."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from wax.observation.shared_eef_normalization import DATASETS

VERSION = "shared_gripper_opening_fraction_zscore_v1"
GRIPPER_INDICES = (16, 53)


class SharedGripperNormalizer:
    """Checkpoint-bound fraction calibration and normalization for two sides."""

    def __init__(self, path: str | Path, *, expected_sha256: str | None = None):
        payload = Path(path).read_bytes()
        self.sha256 = hashlib.sha256(payload).hexdigest()
        record = json.loads(payload)
        if expected_sha256 and self.sha256 != expected_sha256:
            raise ValueError("Shared gripper statistics SHA256 does not match the training config")
        if (
            record.get("version") != VERSION
            or record.get("complete") is not True
            or record.get("semantics") != "0_closed_1_open"
            or record.get("order") != ["left", "right"]
            or record.get("calibration_quantiles") != [0.01, 0.99]
            or set(record.get("dataset_weights", {})) != set(DATASETS)
        ):
            raise ValueError("Shared gripper statistics require the complete five-dataset opening-fraction contract")
        self.mean, self.std = (np.asarray(record[k], np.float32) for k in ("mean", "std"))
        if (
            self.mean.shape != (2,)
            or self.std.shape != (2,)
            or not np.isfinite([self.mean, self.std]).all()
            or (self.std < 1e-4).any()
        ):
            raise ValueError("Shared gripper statistics require two finite, nondegenerate affine maps")
        weights = np.asarray([record["dataset_weights"][name] for name in DATASETS], np.float64)
        if not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("Shared gripper reference weights must be finite and positive")
        self.sources = record["sources"]
        if set(self.sources) != set(DATASETS):
            raise ValueError("Shared gripper statistics have missing reference datasets")
        for name, source in self.sources.items():
            expected_metric = (
                "native_opening_fraction" if name in {"abc130k", "robodojo_alpha"} else "thumb_index_distance_m"
            )
            if source.get("metric") != expected_metric:
                raise ValueError(f"Shared gripper source metric does not match dataset {name}")
            if name in {"handson", "robocasa_gr1"} and "kinematics" not in source:
                raise ValueError(f"Shared grippers require a pinned hand FK profile for {name}")
            if source["metric"] == "thumb_index_distance_m":
                lo, hi = (np.asarray(source[k], np.float32) for k in ("closed", "open"))
                if lo.shape != (2,) or hi.shape != (2,) or not np.isfinite([lo, hi]).all() or (hi - lo < 1e-4).any():
                    raise ValueError(f"Invalid train-set gripper calibration for {name}")
            elif source["metric"] != "native_opening_fraction":
                raise ValueError(f"Unknown shared gripper source metric for {name}")
        self.metadata = dict(record, sha256=self.sha256, unified_indices=list(GRIPPER_INDICES))
