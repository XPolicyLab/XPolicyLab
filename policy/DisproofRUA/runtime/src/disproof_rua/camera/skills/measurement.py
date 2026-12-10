"""Measure a selected point or region from the existing camera observation."""
from math import isfinite
from typing import Any, Literal

import numpy as np

from disproof_rua.types import CameraFrame, OperationStopped, Object
from .. import library as lib
from ..actions import SurfaceReconstruction
from ..triangulation import validate_calibration


class RegionMeasurement:
    id: str
    status: Literal['observed', 'missing']
    frame: CameraFrame | None
    actions: Any
    required_actions = ()

    def measure_point(self, pixel: tuple[float, float], *, plane_z_m: float) -> dict:
        """Intersect an image point (x, y in 0..1000) with a known horizontal world plane.

        Choose a pixel actually on that plane. This does not estimate a surface
        height, confirm visibility, read depth, or capture another image.
        """
        frame = self.frame
        if self.status != 'observed' or frame is None:
            raise OperationStopped('unknown', 'Observe this camera before measuring a point')
        xy = np.asarray(pixel, dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all() or np.any((xy < 0) | (xy >= 1000)):
            raise ValueError('Pixel must be inside the image in normalized 0..1000 coordinates')
        if not isfinite(plane_z_m):
            raise ValueError('Supply a finite, known horizontal plane height in world metres')
        height, width = frame.rgb.shape[:2]
        u, v = xy * [width / 1000, height / 1000]
        try:
            validate_calibration(frame.intrinsics, frame.world_from_camera)
            ray = np.linalg.solve(frame.intrinsics, [u, v, 1.])
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise OperationStopped('unknown', 'The calibrated image ray is unavailable') from exc
        ray_length = np.linalg.norm(ray)
        if not isfinite(ray_length) or ray_length == 0 or ray[2] <= 0:
            raise OperationStopped('unknown', 'The image ray does not point toward the visible scene')
        origin = frame.world_from_camera[:3, 3]
        direction = frame.world_from_camera[:3, :3] @ (ray / ray_length)
        if abs(direction[2]) <= 1e-6:
            raise OperationStopped('unknown', 'The image ray is parallel to the supplied plane')
        travel = (plane_z_m - origin[2]) / direction[2]
        if not isfinite(travel) or travel <= 1e-6:
            raise OperationStopped('unknown', 'The supplied plane does not intersect the forward image ray')
        x, y, _ = origin + travel * direction
        return {'position_m': (float(x), float(y), float(plane_z_m)),
                'source': 'calibrated_ray_plane', 'sequence': frame.sequence,
                'camera_id': self.id, 'plane_z_m': float(plane_z_m)}

    def measure_region(self, bbox: tuple[float, float, float, float], *,
                       seed: tuple[float, float] | None = None) -> Object:
        """Measure a tight visible patch in the current calibrated view (xyxy, 0..1000).

        Returns an anonymous Object usable by robot skills. This does not capture
        an image or add a detector ID. Select a visible rim, handle or support
        patch, excluding background; the result is not a segmented whole object
        or an inferred cavity. Its box is world-aligned, not an object orientation.
        Selections spanning separate depth surfaces raise ValueError; narrow the
        box or use another view rather than averaging those surfaces together.
        A seed=(x, y) in 0..1000 coordinates selects a connected component inside
        the box. Native depth also uses image-local GrabCut with a seed. The
        result still measures only the selected visible surface.
        """
        if self.status != 'observed' or self.frame is None:
            raise OperationStopped('unknown', 'Observe this camera before measuring a region')
        if self.frame.depth is not None:
            region = lib.estimate_region(self.frame, list(bbox), seed=seed)
        elif isinstance(self.actions, SurfaceReconstruction):
            geometry = self.actions.reconstruct_surface(self.frame, box_mask(self.frame, bbox, seed), seed=seed)
            region = lib.visible_region(geometry['points'], self.frame.sequence)
        else:
            raise OperationStopped('unknown', 'No calibrated 3D measurements are available for this camera')
        return Object(measurement=region, camera_id=self.id,
                      bbox=(bbox[0], bbox[1], bbox[2], bbox[3]))


def validate_prompt(bbox: tuple[float, float, float, float],
                    seed: tuple[float, float] | None = None) -> np.ndarray:
    box = np.asarray(bbox, dtype=float)
    if (box.shape != (4,) or not np.isfinite(box).all()
            or not 0 <= box[0] < box[2] <= 1000 or not 0 <= box[1] < box[3] <= 1000):
        raise ValueError('Box must be ordered xyxy coordinates inside 0..1000')
    if seed is not None and (len(seed) != 2 or not np.isfinite(seed).all()
            or not box[0] <= seed[0] < box[2] or not box[1] <= seed[1] < box[3]):
        raise ValueError('Foreground seed must lie inside the box')
    return box


def box_mask(frame: CameraFrame, bbox: tuple[float, float, float, float],
             seed: tuple[float, float] | None = None) -> np.ndarray:
    box = validate_prompt(bbox, seed)
    height, width = frame.rgb.shape[:2]
    left, top, right, bottom = box * [width / 1000, height / 1000, width / 1000, height / 1000]
    mask = np.zeros((height, width), dtype=bool)
    mask[int(top):int(np.ceil(bottom)), int(left):int(np.ceil(right))] = True
    return mask


class ReconstructedRegion(RegionMeasurement):
    required_actions = (SurfaceReconstruction,)

    def reconstruct_region(self, bbox: tuple[float, float, float, float], *,
                           mask: np.ndarray | None = None,
                           seed: tuple[float, float] | None = None) -> dict:
        """Estimate visible target and surrounding XYZ from synchronized calibrated RGB.

        Use the current explicit observation and an optional boolean SAM mask
        from segment_mask(). The result can be passed to propose_grasps().
        Nothing moves and frame.depth remains the sensor's original reading.
        """
        if self.status != 'observed' or self.frame is None:
            raise OperationStopped('unknown', 'Observe this camera before reconstructing a part')
        selected = box_mask(self.frame, bbox, seed)
        if mask is not None:
            if mask.dtype != np.bool_ or mask.shape != selected.shape:
                raise ValueError('Foreground mask must be boolean and match the observed image')
            selected &= mask
        return self.actions.reconstruct_surface(self.frame, selected, seed=seed)
