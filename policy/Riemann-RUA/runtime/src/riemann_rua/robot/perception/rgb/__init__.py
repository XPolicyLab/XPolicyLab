"""Pure-RGB + Camera Calibration (K, T) 3D perception package (lazy exports)."""

from __future__ import annotations

import importlib

_LAZY = {
    "hull": ("riemann_rua.robot.perception.rgb.hull", None),
    "depth": ("riemann_rua.robot.perception.rgb.level_depth", None),
    "matching": ("riemann_rua.robot.perception.rgb.matching", None),
    "scene": ("riemann_rua.robot.perception.rgb.scene", None),
    "segmenter": ("riemann_rua.robot.perception.rgb.segmenter", None),
    "triangulation": ("riemann_rua.robot.perception.rgb.triangulation", None),
    "Depth": ("riemann_rua.robot.perception.rgb.level_depth", "Depth"),
    "level_depth": ("riemann_rua.robot.perception.rgb.level_depth", "level_depth"),
    "Candidate": ("riemann_rua.robot.perception.rgb.matching", "Candidate"),
    "Matcher": ("riemann_rua.robot.perception.rgb.matching", "Matcher"),
    "choose": ("riemann_rua.robot.perception.rgb.matching", "choose"),
    "colour_gap": ("riemann_rua.robot.perception.rgb.matching", "colour_gap"),
    "colour_of": ("riemann_rua.robot.perception.rgb.matching", "colour_of"),
    "iou": ("riemann_rua.robot.perception.rgb.matching", "iou"),
    "middle_pixel": ("riemann_rua.robot.perception.rgb.matching", "middle_pixel"),
    "parts": ("riemann_rua.robot.perception.rgb.matching", "parts"),
    "seed_points": ("riemann_rua.robot.perception.rgb.matching", "seed_points"),
    "RGBScene": ("riemann_rua.robot.perception.rgb.scene", "RGBScene"),
    "RGBView": ("riemann_rua.robot.perception.rgb.scene", "RGBView"),
    "Scene": ("riemann_rua.robot.perception.rgb.scene", "Scene"),
    "View": ("riemann_rua.robot.perception.rgb.scene", "View"),
    "closing_yaw_robocasa": ("riemann_rua.robot.perception.rgb.scene", "closing_yaw_robocasa"),
    "solid_points": ("riemann_rua.robot.perception.rgb.scene", "solid_points"),
    "spot": ("riemann_rua.robot.perception.rgb.scene", "spot"),
    "spot_rgb": ("riemann_rua.robot.perception.rgb.scene", "spot_rgb"),
    "LocalGeometricSegmenter": ("riemann_rua.robot.perception.rgb.segmenter", "LocalGeometricSegmenter"),
    "LocalRGBSegmenter": ("riemann_rua.robot.perception.rgb.segmenter", "LocalRGBSegmenter"),
    "Segment": ("riemann_rua.robot.perception.rgb.segmenter", "Segment"),
    "SegmentationError": ("riemann_rua.robot.perception.rgb.segmenter", "SegmentationError"),
    "SegmentationUnavailable": ("riemann_rua.robot.perception.rgb.segmenter", "SegmentationUnavailable"),
    "image_id": ("riemann_rua.robot.perception.rgb.segmenter", "image_id"),
    "MAX_REPROJECTION_ERROR_PX": ("riemann_rua.robot.perception.rgb.triangulation", "MAX_REPROJECTION_ERROR_PX"),
    "MIN_RAY_ANGLE_DEG": ("riemann_rua.robot.perception.rgb.triangulation", "MIN_RAY_ANGLE_DEG"),
    "epipolar_feature_spot": ("riemann_rua.robot.perception.rgb.triangulation", "epipolar_feature_spot"),
    "fit_plane": ("riemann_rua.robot.perception.rgb.triangulation", "fit_plane"),
    "triangulate": ("riemann_rua.robot.perception.rgb.triangulation", "triangulate"),
    "triangulate_cameras": ("riemann_rua.robot.perception.rgb.triangulation", "triangulate_cameras"),
    "triangulate_shape": ("riemann_rua.robot.perception.rgb.triangulation", "triangulate_shape"),
    "triangulate_sights": ("riemann_rua.robot.perception.rgb.triangulation", "triangulate_sights"),
}


def __getattr__(name: str):
    spec = _LAZY.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr = spec
    mod = importlib.import_module(mod_name)
    value = mod if attr is None else getattr(mod, attr)
    globals()[name] = value
    return value


__all__ = sorted(_LAZY)
