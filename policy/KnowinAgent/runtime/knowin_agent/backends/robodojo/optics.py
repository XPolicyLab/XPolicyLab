"""Optical camera calibration from public rig constants and validated observation metadata."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
import json
from typing import Mapping

import numpy as np

from knowin_agent.core.se3 import Pose

HEAD_CAMERA = "cam_head"
WRIST_CAMERAS = {"left": "cam_left_wrist", "right": "cam_right_wrist"}


class CalibrationError(RuntimeError):
    pass


@dataclass(frozen=True)
class OpticalCalibration:
    intrinsics: np.ndarray
    extrinsics: np.ndarray
    size: tuple[int, int]


def validate_intrinsics(k: np.ndarray, size: tuple[int, int], name: str) -> np.ndarray:
    width, height = int(size[0]), int(size[1])
    mat = np.asarray(k, dtype=np.float64)
    if mat.shape != (3, 3) or not np.all(np.isfinite(mat)):
        raise CalibrationError(f"{name}: intrinsics must be a finite 3x3 matrix")
    if mat[0, 0] <= 0.0 or mat[1, 1] <= 0.0 or not np.allclose(mat[2], [0.0, 0.0, 1.0], atol=1e-6):
        raise CalibrationError(f"{name}: invalid pinhole intrinsics")
    if not (0.0 < mat[0, 2] < width and 0.0 < mat[1, 2] < height):
        raise CalibrationError(f"{name}: principal point outside {width}x{height}")
    return mat


def validate_rigid(t: np.ndarray, name: str) -> np.ndarray:
    mat = np.asarray(t, dtype=np.float64)
    if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
        raise CalibrationError(f"{name}: transform must be a finite 4x4 matrix")
    r = mat[:3, :3]
    if not np.allclose(mat[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        raise CalibrationError(f"{name}: bottom row must be [0, 0, 0, 1]")
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-3) or not np.isclose(np.linalg.det(r), 1.0, atol=1e-3):
        raise CalibrationError(f"{name}: rotation block must be proper orthonormal")
    return mat


@lru_cache(maxsize=1)
def load_rig_constants() -> dict:
    raw = resources.files("knowin_agent.backends.robodojo").joinpath("rig_constants.json").read_text(encoding="utf-8")
    return json.loads(raw)


def rig_calibration(
    ee_poses: Mapping[str, Pose],
    rgb_by_name: Mapping[str, np.ndarray],
) -> dict[str, OpticalCalibration]:
    """Compute world-frame optical calibration for head and wrist cameras."""
    data = load_rig_constants()
    out: dict[str, OpticalCalibration] = {}
    for name, rgb in rgb_by_name.items():
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        if name == HEAD_CAMERA:
            entry = data["head"]
            size = (int(entry["size"][0]), int(entry["size"][1]))
            k = validate_intrinsics(np.asarray(entry["intrinsics"], dtype=np.float64), size, name)
            ext = validate_rigid(np.asarray(entry["camera_to_world"], dtype=np.float64), name)
        else:
            arm = next((a for a, cam in WRIST_CAMERAS.items() if cam == name), None)
            if arm is None or arm not in ee_poses:
                raise CalibrationError(f"no rig constants for camera {name!r}")
            entry = data["wrist"][arm]
            size = (int(entry["size"][0]), int(entry["size"][1]))
            k = validate_intrinsics(np.asarray(entry["intrinsics"], dtype=np.float64), size, name)
            ext = validate_rigid(ee_poses[arm].matrix() @ np.asarray(entry["camera_to_flange"], dtype=np.float64), name)
        if (w, h) != size:
            raise CalibrationError(f"{name}: expected {size[0]}x{size[1]}, got {w}x{h}")
        out[name] = OpticalCalibration(intrinsics=k, extrinsics=ext, size=size)
    return out
