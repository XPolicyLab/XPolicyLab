"""Camera optics validation, ARX-X5 rig calibration loading, and profile construction."""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses as dc
from functools import lru_cache
from importlib import resources
import json

import numpy as np

from .arx_kinematics import (
    CHAIN_REACH_M,
    TCP_OFFSET_M,
    TIP_OFFSET_M,
    DualArxKinematics,
    DualArxPlanner,
    gripper_orientation,
)
from .schema import EmbodimentSpec
from .transforms import Pose

PoseMap = Mapping[str, Pose]
ImageMap = Mapping[str, np.ndarray]

HEAD_CAMERA: str = "cam_head"
WRIST_CAMERAS: dict[str, str] = {"left": "cam_left_wrist", "right": "cam_right_wrist"}
CAMERAS: dict[str, str] = {"head": HEAD_CAMERA, "left_wrist": WRIST_CAMERAS["left"], "right_wrist": WRIST_CAMERAS["right"]}
WRIST_CAMERA: dict[str, str] = {"left": "left_wrist", "right": "right_wrist"}
CONTROL_HZ: float = 25.0

EMBODIMENT_NOTES: str = (
    "Coordinates are expressed in world meters with +z pointing vertically upward.\n"
    "Base mounts and plane height are estimated at startup using proprioception.\n"
    "The link6 flange places +x along the jaw axis and closes fingers along +y.\n"
    "Grasp TCP lies 0.145 m ahead of the flange along +x; fingertips extend 0.013 m further.\n"
    "Tool orientation uses Rz(90 + yaw) @ Ry(pitch) @ Rx(roll) in degrees "
    "(pitch=90 aims straight down, pitch=0 horizontal, yaw=0 faces +y, yaw=+90 faces -x).\n"
    "Normalized gripper commands lie in [0, 1] (0 closed, 1 open) running at 25 Hz."
)

_WRIST_BINDINGS: dict[str, tuple[str, str]] = {
    WRIST_CAMERAS["left"]: ("left", WRIST_CAMERA["left"]),
    WRIST_CAMERA["left"]: ("left", WRIST_CAMERA["left"]),
    WRIST_CAMERAS["right"]: ("right", WRIST_CAMERA["right"]),
    WRIST_CAMERA["right"]: ("right", WRIST_CAMERA["right"]),
}


class OpticsConfigError(RuntimeError):
    """Raised on malformed intrinsics, non-rigid extrinsics, or frame size mismatch."""


@dc.dataclass(frozen=True)
class RigOptics:
    """Validated camera projection matrix, world pose transform, and (width, height)."""

    intrinsics: np.ndarray
    extrinsics: np.ndarray
    size: tuple[int, int]


def build_arx_spec(planner: DualArxPlanner | None = None) -> EmbodimentSpec:
    """Create the default dual ARX-X5 EmbodimentSpec wired to a kinematic planner."""
    active = DualArxPlanner() if planner is None else planner
    cfg = {
        "name": "robodojo_arx_x5",
        "arms": ("left", "right"),
        "cameras": dict(CAMERAS),
        "wrist_camera": dict(WRIST_CAMERA),
        "grasp_offset": (TCP_OFFSET_M, 0.0, 0.0),
        "tool_axis": (1.0, 0.0, 0.0),
        "closing_axis": (0.0, 1.0, 0.0),
        "fingertip_beyond_grasp_m": round(TIP_OFFSET_M - TCP_OFFSET_M, 4),
        "table_z": active.model.support_z,
        "control_hz": CONTROL_HZ,
        "kinematics": active,
        "orientation_fn": gripper_orientation,
        "notes": EMBODIMENT_NOTES,
    }
    return sync_spec_workspace(EmbodimentSpec(**cfg), active.model)


def sync_spec_workspace(profile: EmbodimentSpec, model: DualArxKinematics) -> EmbodimentSpec:
    """Propagate calibrated XY workspace bounds and support elevation into profile."""
    x_span, y_span = model.workspace_xy
    floor_z = float(model.support_z)
    profile.table_z = floor_z
    profile.workspace_min = (round(x_span[0], 3), round(y_span[0], 3), round(floor_z, 4))
    profile.workspace_max = (round(x_span[1], 3), round(y_span[1], 3), round(floor_z + CHAIN_REACH_M, 3))
    return profile


def build_rig_optics(ee_poses: PoseMap, rgb_by_name: ImageMap) -> dict[str, RigOptics]:
    """Assemble validated world-frame camera parameters for every requested RGB feed."""
    entries = load_arx_rig()["cameras"]
    resolved: dict[str, RigOptics] = {}
    for cam_name, img in rgb_by_name.items():
        if cam_name in (HEAD_CAMERA, "head"):
            bundle = _load_head_bundle(entries["head"], cam_name)
        else:
            bundle = _load_wrist_bundle(entries, ee_poses, cam_name)
        _check_frame_size(img, bundle.size, cam_name)
        resolved[cam_name] = bundle
    return resolved


@lru_cache(maxsize=1)
def load_arx_rig() -> dict:
    """Read and cache bundled ARX-X5 camera calibration metadata."""
    pkg_dir = resources.files("e5prit_rua.core.robot")
    raw_json = pkg_dir.joinpath("arx_rig.json").read_text(encoding="utf-8")
    return json.loads(raw_json)


def validate_intrinsics(k: np.ndarray, size: tuple[int, int], name: str) -> np.ndarray:
    """Verify pinhole matrix shape, positive focals, bottom row, and principal point."""
    cam_mat = _require_square(k, 3, name, "intrinsics")
    img_w, img_h = int(size[0]), int(size[1])
    fx, fy = float(cam_mat[0, 0]), float(cam_mat[1, 1])
    cx, cy = float(cam_mat[0, 2]), float(cam_mat[1, 2])
    tail_ok = bool(np.allclose(cam_mat[2], (0.0, 0.0, 1.0), atol=1e-6))
    if fx <= 0.0 or fy <= 0.0 or not tail_ok:
        raise OpticsConfigError(f"{name}: invalid pinhole intrinsics")
    if not (0.0 < cx < img_w and 0.0 < cy < img_h):
        raise OpticsConfigError(f"{name}: principal point outside {img_w}x{img_h}")
    return cam_mat


def validate_rigid(t: np.ndarray, name: str) -> np.ndarray:
    """Verify that t is a finite proper rigid homogeneous SE(3) matrix."""
    hom = _require_square(t, 4, name, "transform")
    if not np.allclose(hom[3], (0.0, 0.0, 0.0, 1.0), atol=1e-6):
        raise OpticsConfigError(f"{name}: bottom row must be [0, 0, 0, 1]")
    rot = hom[0:3, 0:3]
    ortho_ok = bool(np.allclose(rot.T @ rot, np.identity(3, dtype=np.float64), atol=1e-3))
    det_ok = bool(np.isclose(np.linalg.det(rot), 1.0, atol=1e-3))
    if not (ortho_ok and det_ok):
        raise OpticsConfigError(f"{name}: rotation submatrix must be proper orthonormal")
    return hom


def _require_square(raw: np.ndarray, dim: int, label: str, kind: str) -> np.ndarray:
    mat = np.asarray(raw, dtype=np.float64)
    if mat.shape != (dim, dim) or not bool(np.isfinite(mat).all()):
        raise OpticsConfigError(f"{label}: {kind} must be a finite {dim}x{dim} matrix")
    return mat


def _extract_dims(entry: Mapping[str, object]) -> tuple[int, int]:
    sz = entry["size"]
    return (int(sz[0]), int(sz[1]))


def _load_head_bundle(entry: Mapping[str, object], cam_name: str) -> RigOptics:
    dims = _extract_dims(entry)
    k_mat = validate_intrinsics(entry["intrinsics"], dims, cam_name)
    ext_mat = validate_rigid(entry["extrinsics_to_world"], cam_name)
    return RigOptics(intrinsics=k_mat, extrinsics=ext_mat, size=dims)


def _load_wrist_bundle(
    entries: Mapping[str, Mapping[str, object]],
    ee_poses: PoseMap,
    cam_name: str,
) -> RigOptics:
    target = _WRIST_BINDINGS.get(cam_name)
    if target is None or target[0] not in ee_poses:
        raise OpticsConfigError(f"no rig constants for camera {cam_name!r}")
    arm_side, entry_key = target
    entry = entries[entry_key]
    dims = _extract_dims(entry)
    k_mat = validate_intrinsics(entry["intrinsics"], dims, cam_name)
    rel_tf = np.asarray(entry["extrinsics_to_flange"], dtype=np.float64)
    ext_mat = validate_rigid(ee_poses[arm_side].matrix() @ rel_tf, cam_name)
    return RigOptics(intrinsics=k_mat, extrinsics=ext_mat, size=dims)


def _check_frame_size(img: np.ndarray, expected: tuple[int, int], cam_name: str) -> None:
    rows, cols = img.shape[:2]
    actual = (int(cols), int(rows))
    if actual != expected:
        raise OpticsConfigError(f"{cam_name}: expected {expected[0]}x{expected[1]}, got {actual[0]}x{actual[1]}")
