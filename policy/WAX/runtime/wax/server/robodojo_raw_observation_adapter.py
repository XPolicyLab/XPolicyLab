"""Strict RoboDojo raw-observation preprocessing for WAX artifacts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from PIL import Image

from wax.observation.camera_geometry import (
    ASPECT_PAD_RESIZE_VERSION,
    WO_VIRTUAL_CAMERA,
    AspectPadResize,
)
from wax.observation.pinhole_reprojection import (
    PINHOLE_REPROJECTION_VERSION,
    PinholeImageReprojector,
)

RAW_OBSERVATION_SCHEMA = "camera_observations_v1"
ROBODOJO_CAMERA_ROLES = ("head", "left_wrist", "right_wrist")
_REQUIRED_CAMERA_FIELDS = {
    "image",
    "color_space",
    "intrinsic",
    "T_world2cam",
}


class RoboDojoRawObservationAdapter:
    """Apply the checkpoint camera geometry to raw RoboDojo observations.

    The client sends raw RGB, intrinsics, global CV world-to-camera
    extrinsics, the raw 14-D joint state, and optional metric depth.  This adapter is
    the only place where camera pixels are transformed for model inference.
    """

    def __init__(
        self,
        preprocessing: Mapping[str, Any],
        *,
        require_env_origin: bool,
    ) -> None:
        self._require_env_origin = require_env_origin
        output_size = preprocessing.get("output_size")
        version = preprocessing.get("version")
        if version == PINHOLE_REPROJECTION_VERSION:
            self._image_transform = PinholeImageReprojector(
                output_size,
                preprocessing.get("output_intrinsic"),
            )
        elif version == ASPECT_PAD_RESIZE_VERSION:
            if preprocessing.get("camera_type") != WO_VIRTUAL_CAMERA:
                raise ValueError("RoboDojo no-virtual-camera artifact camera_type is invalid")
            self._image_transform = AspectPadResize(
                output_size,
                preprocessing.get("target_aspect"),
            )
        else:
            raise ValueError(f"unsupported RoboDojo image preprocessing version {version!r}")

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "raw_observation_schema": RAW_OBSERVATION_SCHEMA,
            "server_preprocessing": True,
            "camera_roles": list(ROBODOJO_CAMERA_ROLES),
            "requires_env_origin": self._require_env_origin,
        }

    def prepare(self, example: Mapping[str, Any]) -> dict[str, Any]:
        """Return model-ready RGB views plus raw state and local head pose."""

        if not isinstance(example, Mapping):
            raise TypeError("each RoboDojo example must be a mapping")
        cameras = example.get("camera_observations")
        if not isinstance(cameras, Mapping):
            raise TypeError(
                "RoboDojo WAX requires raw camera_observations; "
                "legacy client-preprocessed image payloads are unsupported"
            )
        missing = [role for role in ROBODOJO_CAMERA_ROLES if role not in cameras]
        extra = sorted(set(cameras) - set(ROBODOJO_CAMERA_ROLES))
        if missing or extra:
            raise ValueError("raw camera roles do not match RoboDojo contract: " f"missing={missing}, extra={extra}")

        entries = {role: self._validate_camera(cameras[role], role) for role in ROBODOJO_CAMERA_ROLES}
        images = [self._prepare_image(entries[role]) for role in ROBODOJO_CAMERA_ROLES]
        state = np.asarray(example.get("state"), dtype=np.float32)
        if state.shape != (14,) or not np.isfinite(state).all():
            raise ValueError(f"RoboDojo raw state must be one finite 14-vector, got {state.shape}")
        for index in (6, 13):
            if not -1.0e-4 <= float(state[index]) <= 1.0001:
                raise ValueError(f"RoboDojo raw gripper state at index {index} must be in [0, 1]")

        output: dict[str, Any] = {
            "image": images,
            "state": np.ascontiguousarray(state),
            "lang": str(example.get("lang", "")),
        }
        if self._require_env_origin:
            origin = np.asarray(example.get("env_origin"), dtype=np.float64).reshape(-1)
            if origin.shape != (3,) or not np.isfinite(origin).all():
                raise ValueError(
                    "TCP-state RoboDojo raw observation requires one finite " f"env_origin 3-vector, got {origin.shape}"
                )
            # Convert global camera extrinsics to the local environment frame.
            local_to_global = np.eye(4, dtype=np.float64)
            local_to_global[:3, 3] = origin
            output["t_world2head"] = np.ascontiguousarray(
                entries["head"]["T_world2cam"] @ local_to_global,
                dtype=np.float32,
            )
        return output

    def _prepare_image(self, entry: dict[str, np.ndarray | str]) -> Image.Image:
        image = np.asarray(entry["image"])
        color_space = str(entry["color_space"]).lower()
        if color_space != "rgb":
            raise ValueError(f"RoboDojo color_space must be 'rgb', got {color_space!r}")
        transformed = self._image_transform.reproject(image, entry["intrinsic"])
        return Image.fromarray(np.ascontiguousarray(transformed), mode="RGB")

    @staticmethod
    def _validate_camera(value: Any, role: str) -> dict[str, Any]:
        if not isinstance(value, Mapping):
            raise TypeError(f"camera_observations[{role!r}] must be a mapping")
        missing = sorted(_REQUIRED_CAMERA_FIELDS - set(value))
        if missing:
            raise KeyError(f"camera_observations[{role!r}] is missing fields {missing}")

        image = np.asarray(value["image"])
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError(
                f"camera_observations[{role!r}].image must be uint8 HWC RGB, "
                f"got shape={image.shape}, dtype={image.dtype}"
            )
        if "depth" in value or "depth_unit" in value:
            depth = np.asarray(value.get("depth"))
            if depth.shape != image.shape[:2]:
                raise ValueError(f"camera_observations[{role!r}].depth must be HxW matching image")
            if not np.issubdtype(depth.dtype, np.floating):
                raise TypeError(f"camera_observations[{role!r}].depth must contain metric floating-point values")
            if value.get("depth_unit") != "meters":
                raise ValueError(f"camera_observations[{role!r}].depth_unit must be 'meters'")
        intrinsic = np.asarray(value["intrinsic"], dtype=np.float64)
        if intrinsic.shape not in ((3, 3), (4, 4)) or not np.isfinite(intrinsic).all():
            raise ValueError(f"camera_observations[{role!r}].intrinsic must be finite 3x3 or 4x4")
        world_to_camera = np.asarray(value["T_world2cam"], dtype=np.float64)
        if world_to_camera.shape != (4, 4) or not np.isfinite(world_to_camera).all():
            raise ValueError(f"camera_observations[{role!r}].T_world2cam must be one finite 4x4 matrix")
        if abs(float(np.linalg.det(world_to_camera))) < 1.0e-12:
            raise ValueError(f"camera_observations[{role!r}].T_world2cam must be invertible")
        return {
            "image": np.ascontiguousarray(image),
            "color_space": str(value["color_space"]),
            "intrinsic": np.ascontiguousarray(intrinsic),
            "T_world2cam": np.ascontiguousarray(world_to_camera),
        }


__all__ = [
    "RAW_OBSERVATION_SCHEMA",
    "ROBODOJO_CAMERA_ROLES",
    "RoboDojoRawObservationAdapter",
]
