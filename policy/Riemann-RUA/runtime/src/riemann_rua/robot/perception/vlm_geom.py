"""Calibrated differential & projective geometry and 3-point gripper pose toolkit.

Integrated with Riemann-RUA's Camera, Robot, Spot, and Thing abstractions using static
ARX X5 gripper link geometry.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from riemann_rua.robot.geometry import display_angles
from riemann_rua.robot.control.rig import TABLE_Z
from riemann_rua.robot.geometry import rotation_of

_BOUND_ROBOT: Any | None = None

# Static ARX X5 gripper finger axial offsets relative to Riemann-RUA's grasp_point (GRASP_REACH = 0.145 m from link6):
# - grasp_point / grasp_reference: 0.0 mm
# - distal_pad_bbox_center ('pad'): +5.07 mm along finger pointing direction (+X of gripper frame)
# - front_tip ('front_tip' / 'tip'): +12.57 mm along finger pointing direction (+7.50 mm ahead of pad center)
REGION_OFFSETS_M: dict[str, float] = {
    "grasp_point": 0.0,
    "grasp_reference": 0.0,
    "middle": 0.0,
    "pad": 0.00507,
    "distal_pad": 0.00507,
    "distal_pad_bbox_center": 0.00507,
    "front_tip": 0.01257,
    "tip": 0.01257,
    "fingertip": 0.01257,
}


class PlaneHit(dict):
    """Hybrid 3D point + metadata dict returned by at_height().
    Works both as a 3-float sequence/array (x, y, z = hit; hit[0]; np.asarray(hit))
    and as a dict (hit['xyz'], hit['mm_per_px'], hit['m_per_px'])."""

    def __iter__(self):
        return iter(self["xyz"])

    def __len__(self) -> int:
        return 3

    def __getitem__(self, key):
        if isinstance(key, (int, slice)):
            return self["xyz"][key]
        return super().__getitem__(key)

    def __array__(self, dtype=None):
        return np.asarray(self["xyz"], dtype=dtype)


class PoseResult(dict):
    """Hybrid (xyz, pitch, yaw, roll) tuple + metadata dict returned by pose_from_points/pivot_pose."""

    def __iter__(self):
        return iter((tuple(self["xyz"]), float(self["pitch"]), float(self["yaw"]), float(self["roll"])))


def bind(robot: Any | None) -> None:
    """Bind the active sandbox robot proxy so camera names resolve automatically."""
    global _BOUND_ROBOT
    _BOUND_ROBOT = robot


def _point3(value: Any) -> np.ndarray:
    if hasattr(value, "xyz"):
        value = value.xyz
    elif hasattr(value, "center"):
        value = value.center
    elif hasattr(value, "at"):
        value = value.at
    arr = np.asarray(value, dtype=float).reshape(3)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"point must be finite 3D coordinates, got {value!r}")
    return arr


def resolve_camera_model(camera: Any, robot: Any | None = None) -> dict[str, Any]:
    """Resolve a camera name, robot.camera() dict, or Camera object into a unified pinhole model.

    Internal convention: OpenCV camera frame (+X right, +Y down, +Z forward along optical axis).
    """
    bot = robot or _BOUND_ROBOT
    if isinstance(camera, str):
        if bot is not None and hasattr(bot, "camera"):
            camera = bot.camera(camera)
        else:
            from riemann_rua.robot.perception.cameras import HEAD_FOCAL, HEAD_POSE, HEIGHT, WIDTH, Camera
            if camera == "head":
                camera = Camera("head", HEAD_FOCAL, HEAD_POSE.copy(), WIDTH, HEIGHT).info()
            else:
                raise ValueError(f"Cannot resolve camera {camera!r} without a bound robot")

    if hasattr(camera, "info") and callable(camera.info):
        camera = camera.info()

    if hasattr(camera, "focal_px") and hasattr(camera, "rotation") and hasattr(camera, "position"):
        camera = {
            "name": getattr(camera, "name", "cam"),
            "width": getattr(camera, "width", 640),
            "height": getattr(camera, "height", 480),
            "focal_px": getattr(camera, "focal_px"),
            "fy_px": getattr(camera, "fy_px", None) or getattr(camera, "focal_px"),
            "center_px": getattr(camera, "center_px", (319.5, 239.5)),
            "position": getattr(camera, "position"),
            "rotation": getattr(camera, "rotation"),
        }

    if isinstance(camera, dict):
        if "focal_px" in camera and "rotation" in camera and "position" in camera:
            width = int(camera.get("width", 640))
            height = int(camera.get("height", 480))
            fx = float(camera["focal_px"])
            fy = float(camera.get("fy_px", fx))
            cx, cy = (float(v) for v in camera.get("center_px", ((width - 1) / 2.0, (height - 1) / 2.0)))
            T_gl = np.eye(4, dtype=float)
            T_gl[:3, :3] = np.asarray(camera["rotation"], dtype=float).reshape(3, 3)
            T_gl[:3, 3] = np.asarray(camera["position"], dtype=float).reshape(3)
            T_cv = T_gl @ np.diag([1.0, -1.0, -1.0, 1.0])
            return {
                "name": str(camera.get("name", "cam")),
                "fx": fx, "fy": fy, "cx": cx, "cy": cy,
                "width": width, "height": height,
                "T_world_from_camera": T_cv,
            }
        if "K" in camera and ("T_world_cam" in camera or "T_episode_camera" in camera):
            K = np.asarray(camera["K"], dtype=float).reshape(3, 3)
            fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
            width = int(camera.get("width", round(2 * cx)))
            height = int(camera.get("height", round(2 * cy)))
            if "T_world_cam" in camera:
                T_gl = np.asarray(camera["T_world_cam"], dtype=float).reshape(4, 4)
                T_cv = T_gl.copy()
                T_cv[:3, 1] = -T_gl[:3, 1]
                T_cv[:3, 2] = -T_gl[:3, 2]
            else:
                T_cv = np.asarray(camera["T_episode_camera"], dtype=float).reshape(4, 4)
            return {
                "name": str(camera.get("name", camera.get("camera_id", "cam"))),
                "fx": fx, "fy": fy, "cx": cx, "cy": cy,
                "width": width, "height": height,
                "T_world_from_camera": T_cv,
            }
        if "fx" in camera and "T_world_from_camera" in camera:
            return {
                "name": str(camera.get("name", "cam")),
                "fx": float(camera["fx"]), "fy": float(camera["fy"]),
                "cx": float(camera["cx"]), "cy": float(camera["cy"]),
                "width": int(camera.get("width", 640)), "height": int(camera.get("height", 480)),
                "T_world_from_camera": np.asarray(camera["T_world_from_camera"], dtype=float).reshape(4, 4),
            }
    raise ValueError(f"Unsupported camera specification: {camera!r}")


def camera_ray(camera: Any, u: float, v: float) -> dict[str, list[float]]:
    """Compute a world-frame ray (origin, unit direction) from pixel (u, v)."""
    cam = resolve_camera_model(camera)
    T_wc = cam["T_world_from_camera"]
    R_wc = T_wc[:3, :3]
    origin = T_wc[:3, 3]
    ray_cam = np.array([(float(u) - cam["cx"]) / cam["fx"], (float(v) - cam["cy"]) / cam["fy"], 1.0], dtype=float)
    ray_cam /= np.linalg.norm(ray_cam)
    direction = R_wc @ ray_cam
    direction /= np.linalg.norm(direction)
    return {"origin": origin.tolist(), "direction": direction.tolist()}


def project_camera(camera: Any, point_xyz: Any) -> dict[str, Any]:
    """Project a 3D world point into camera pixel coordinates (u, v) and optical depth."""
    cam = resolve_camera_model(camera)
    T_wc = cam["T_world_from_camera"]
    T_cw = np.linalg.inv(T_wc)
    pt = _point3(point_xyz)
    p_cam = T_cw[:3, :3] @ pt + T_cw[:3, 3]
    depth = float(p_cam[2])
    if depth <= 1e-6:
        return {"uv": None, "depth": depth, "in_bounds": False}
    u = float(cam["fx"] * (p_cam[0] / depth) + cam["cx"])
    v = float(cam["fy"] * (p_cam[1] / depth) + cam["cy"])
    in_bounds = bool(0.0 <= u < float(cam["width"]) and 0.0 <= v < float(cam["height"]))
    return {"uv": [u, v], "depth": depth, "in_bounds": in_bounds}


def pixel_scale(camera: Any, point_xyz: Any | None = None, depth: float | None = None) -> dict[str, float]:
    """Compute local image-plane scale in meters/pixel and pixels/meter at a given depth or 3D point."""
    cam = resolve_camera_model(camera)
    if depth is None:
        if point_xyz is None:
            raise ValueError("pixel_scale requires either point_xyz or depth")
        proj = project_camera(cam, point_xyz)
        depth = float(proj["depth"])
    else:
        depth = float(depth)
    if depth <= 1e-6:
        raise ValueError(f"depth must be positive, got {depth}")
    return {
        "depth": depth,
        "m_per_px_u": float(depth / cam["fx"]),
        "m_per_px_v": float(depth / cam["fy"]),
        "px_per_m_u": float(cam["fx"] / depth),
        "px_per_m_v": float(cam["fy"] / depth),
    }


def _at_height_raw(camera: Any, u: float, v: float, z: float = TABLE_Z) -> np.ndarray:
    ray = camera_ray(camera, u, v)
    origin = np.asarray(ray["origin"], dtype=float)
    direction = np.asarray(ray["direction"], dtype=float)
    if abs(float(direction[2])) < 1e-8:
        raise ValueError("Camera ray is nearly parallel to horizontal plane")
    t = (float(z) - float(origin[2])) / float(direction[2])
    if t <= 0.0:
        raise ValueError(f"Plane z={z} lies behind the camera along ray ({u}, {v})")
    return origin + t * direction


def at_height(camera: Any, u: float, v: float, z: float = TABLE_Z) -> PlaneHit:
    """Intersect a camera ray through pixel (u, v) with the horizontal plane z = const."""
    pt = _at_height_raw(camera, u, v, z)
    u_plus = _at_height_raw(camera, float(u) + 0.5, float(v), z)
    u_minus = _at_height_raw(camera, float(u) - 0.5, float(v), z)
    v_plus = _at_height_raw(camera, float(u), float(v) + 0.5, z)
    v_minus = _at_height_raw(camera, float(u), float(v) - 0.5, z)
    m_u = float(np.linalg.norm((u_plus - u_minus)[:2]))
    m_v = float(np.linalg.norm((v_plus - v_minus)[:2]))
    xyz_list = [float(pt[0]), float(pt[1]), float(pt[2])]
    return PlaneHit(
        xyz=xyz_list,
        point_xyz=xyz_list,
        m_per_px=(m_u, m_v),
        mm_per_px=(m_u * 1000.0, m_v * 1000.0),
    )


def plane_pixel_scale(camera: Any, u: float, v: float, z: float = TABLE_Z, eps_px: float = 0.5) -> dict[str, Any]:
    """Compute how 1 pixel (du, dv) around (u, v) maps to world (dx, dy) on horizontal plane z."""
    eps = float(eps_px)
    center = np.asarray(at_height(camera, u, v, z), dtype=float)
    u_plus = np.asarray(at_height(camera, u + eps, v, z), dtype=float)
    u_minus = np.asarray(at_height(camera, u - eps, v, z), dtype=float)
    v_plus = np.asarray(at_height(camera, u, v + eps, z), dtype=float)
    v_minus = np.asarray(at_height(camera, u, v - eps, z), dtype=float)
    d_du = (u_plus - u_minus) / (2.0 * eps)
    d_dv = (v_plus - v_minus) / (2.0 * eps)
    return {
        "point_xyz": center.tolist(),
        "dx_du_m_per_px": float(d_du[0]),
        "dy_du_m_per_px": float(d_du[1]),
        "dx_dv_m_per_px": float(d_dv[0]),
        "dy_dv_m_per_px": float(d_dv[1]),
        "m_per_px_u": float(np.linalg.norm(d_du[:2])),
        "m_per_px_v": float(np.linalg.norm(d_dv[:2])),
    }


def projection_jacobian(camera: Any, point_xyz: Any, eps_m: float = 1e-3) -> dict[str, Any]:
    """Compute the 2x3 image projection Jacobian d(u, v)/d(x, y, z) in px/m around point_xyz."""
    cam = resolve_camera_model(camera)
    base_pt = _point3(point_xyz)
    base_proj = project_camera(cam, base_pt)
    if base_proj["uv"] is None:
        raise ValueError("Point is behind camera")
    eps = float(eps_m)
    cols = []
    for axis in range(3):
        delta = np.zeros(3, dtype=float)
        delta[axis] = eps
        p_plus = project_camera(cam, base_pt + delta)
        p_minus = project_camera(cam, base_pt - delta)
        if p_plus["uv"] is None or p_minus["uv"] is None:
            raise ValueError("Perturbed point fell behind camera")
        deriv = (np.asarray(p_plus["uv"], float) - np.asarray(p_minus["uv"], float)) / (2.0 * eps)
        cols.append(deriv)
    jac = np.column_stack(cols)
    return {
        "uv": list(base_proj["uv"]),
        "depth": float(base_proj["depth"]),
        "in_bounds": bool(base_proj["in_bounds"]),
        "du_dxyz_px_per_m": jac[0, :].tolist(),
        "dv_dxyz_px_per_m": jac[1, :].tolist(),
        "jacobian_px_per_m": jac.tolist(),
    }


def delta_xyz_from_uv(
    camera: Any,
    point_xyz: Any,
    du_px: float,
    dv_px: float,
    *,
    fixed_z: bool = True,
) -> dict[str, list[float]]:
    """Convert an observed pixel offset (du_px, dv_px) in camera into a 3D world correction delta_xyz."""
    pt = _point3(point_xyz)
    jac_info = projection_jacobian(camera, pt)
    J = np.asarray(jac_info["jacobian_px_per_m"], dtype=float)
    duv = np.array([float(du_px), float(dv_px)], dtype=float)
    if fixed_z:
        J2 = J[:, :2]
        dxy, _, _, _ = np.linalg.lstsq(J2, duv, rcond=None)
        dxyz = np.array([float(dxy[0]), float(dxy[1]), 0.0], dtype=float)
    else:
        dxyz, _, _, _ = np.linalg.lstsq(J, duv, rcond=None)
    return {
        "delta_xyz": dxyz.tolist(),
        "new_xyz": (pt + dxyz).tolist(),
        "corrected_xyz": (pt + dxyz).tolist(),
    }


def _unpack_obs(obs: Any) -> tuple[Any, float, float]:
    if isinstance(obs, dict):
        cam = obs.get("camera", obs.get("cam"))
        if "uv" in obs:
            u, v = obs["uv"]
        else:
            u, v = obs["u"], obs["v"]
        return cam, float(u), float(v)
    if isinstance(obs, (list, tuple)):
        if len(obs) == 3:
            return obs[0], float(obs[1]), float(obs[2])
        if len(obs) == 2 and isinstance(obs[1], (list, tuple, np.ndarray)) and len(obs[1]) == 2:
            return obs[0], float(obs[1][0]), float(obs[1][1])
    raise ValueError(f"Expected (camera, u, v) or (camera, (u, v)) or dict, got {obs!r}")


def triangulate(obs_a: Any, obs_b: Any) -> dict[str, Any]:
    """Triangulate a 3D world point from two camera pixel observations."""
    cam_a_raw, ua, va = _unpack_obs(obs_a)
    cam_b_raw, ub, vb = _unpack_obs(obs_b)
    cam_a = resolve_camera_model(cam_a_raw)
    cam_b = resolve_camera_model(cam_b_raw)
    ra = camera_ray(cam_a, ua, va)
    rb = camera_ray(cam_b, ub, vb)
    p1, d1 = np.asarray(ra["origin"], float), np.asarray(ra["direction"], float)
    p2, d2 = np.asarray(rb["origin"], float), np.asarray(rb["direction"], float)
    cross = np.cross(d1, d2)
    denom = float(np.dot(cross, cross))
    if denom < 1e-8:
        raise ValueError("Camera rays are nearly parallel; cannot triangulate")
    t1 = float(np.dot(np.cross(p2 - p1, d2), cross) / denom)
    t2 = float(np.dot(np.cross(p2 - p1, d1), cross) / denom)
    c1 = p1 + t1 * d1
    c2 = p2 + t2 * d2
    mid = 0.5 * (c1 + c2)
    gap = float(np.linalg.norm(c1 - c2))
    pa = project_camera(cam_a, mid)
    pb = project_camera(cam_b, mid)
    err_a = float(np.linalg.norm(np.asarray(pa["uv"], float) - np.array([ua, va]))) if pa["uv"] else None
    err_b = float(np.linalg.norm(np.asarray(pb["uv"], float) - np.array([ub, vb]))) if pb["uv"] else None
    return {
        "point_xyz": mid.tolist(),
        "ray_gap_m": gap,
        "reproj_error_px": {"obs_a": err_a, "obs_b": err_b},
    }


def fit_circle_px(points_uv: Any) -> dict[str, Any]:
    """Fit a 2D circle in pixel space from >=3 boundary/rim points using algebraic init + nonlinear least squares."""
    pts = np.asarray(points_uv, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        raise ValueError("points_uv must have shape (N, 2) with N >= 3")
    x, y = pts[:, 0], pts[:, 1]
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones(len(pts), dtype=float)])
    b = x * x + y * y
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx0, cy0 = float(sol[0]), float(sol[1])
    r0 = float(math.sqrt(max(sol[2] + cx0 * cx0 + cy0 * cy0, 1e-6)))

    def residuals(params: np.ndarray) -> np.ndarray:
        cx, cy, r = params
        return np.hypot(x - cx, y - cy) - r

    res = least_squares(residuals, x0=np.array([cx0, cy0, r0], dtype=float))
    cx, cy, radius = (float(v) for v in res.x)
    radial_err = np.abs(residuals(res.x))
    return {
        "center_uv": [cx, cy],
        "radius_px": radius,
        "residual_rms_px": float(np.sqrt(np.mean(radial_err ** 2))),
        "residual_max_px": float(np.max(radial_err)),
        "num_points": int(len(pts)),
    }


def fit_circle_world(camera: Any, points_uv: Any, z: float = TABLE_Z) -> dict[str, Any]:
    """Fit a circle to pixel points on horizontal plane z and return both pixel and 3D world center/radius."""
    fit = fit_circle_px(points_uv)
    u, v = fit["center_uv"]
    scale = plane_pixel_scale(camera, u, v, z=z)
    r_px = float(fit["radius_px"])
    r_m = 0.5 * r_px * (scale["m_per_px_u"] + scale["m_per_px_v"])
    return {
        **fit,
        "center_xyz": scale["point_xyz"],
        "radius_m": float(r_m),
    }


def save_crop(
    image_or_cam: Any,
    bbox: tuple[int, int, int, int] | list[int],
    out_path: str | Path | None = None,
    *,
    pad: int = 0,
) -> dict[str, Any]:
    """1:1 native pixel crop without resampling blur, returning original_pixel_offset_xy."""
    bot = _BOUND_ROBOT
    if isinstance(image_or_cam, str):
        if bot is None or not hasattr(bot, "image"):
            raise ValueError(f"Camera name {image_or_cam!r} requires a bound robot with .image(cam)")
        img = np.asarray(bot.image(image_or_cam), dtype=np.uint8)
    else:
        img = np.asarray(image_or_cam, dtype=np.uint8)

    h, w = img.shape[:2]
    x0, y0, x1, y1 = (int(round(v)) for v in bbox)
    pad = max(0, int(pad))
    x0 = max(0, min(x0, x1) - pad)
    y0 = max(0, min(y0, y1) - pad)
    x1 = min(w, max(int(round(bbox[0])), int(round(bbox[2]))) + pad)
    y1 = min(h, max(int(round(bbox[1])), int(round(bbox[3]))) + pad)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"Invalid crop box {bbox} for image shape {img.shape}")
    crop = img[y0:y1, x0:x1].copy()
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(crop).save(out)
    return {
        "crop": crop,
        "crop_box_xyxy": [x0, y0, x1, y1],
        "original_pixel_offset_xy": (x0, y0),
        "crop_size_wh": [x1 - x0, y1 - y0],
        "crop_to_full_uv": lambda u, v, ox=x0, oy=y0: (float(ox + u), float(oy + v)),
    }


def grasp_reference_for(region: str = "grasp_point", offset_along_fingers_m: float = 0.0) -> dict[str, Any]:
    """Return calibrated axial offset (m) along the finger pointing direction (+X of Riemann-RUA gripper frame)."""
    key = str(region or "grasp_point").strip().lower()
    if key not in REGION_OFFSETS_M:
        raise ValueError(f"Unknown gripper region {region!r}; choose from {sorted(REGION_OFFSETS_M)}")
    total = float(REGION_OFFSETS_M[key]) + float(offset_along_fingers_m)
    return {
        "region": key,
        "axial_offset_m": total,
        "front_tip_to_pad_center_m": 0.0075,
        "pad_center_to_grasp_point_m": 0.00507,
    }


def pose_from_points(
    target_points: Any,
    orientation_point: Any,
    *,
    region: str = "grasp_point",
    offset_along_fingers_m: float = 0.0,
) -> dict[str, Any]:
    """Convert a 3-point gripper representation ([p0, p1], orientation_point) to Riemann-RUA (xyz, pitch, yaw, roll)."""
    pts = np.asarray(target_points, dtype=float).reshape(2, 3)
    p0, p1 = pts[0], pts[1]
    mid = 0.5 * (p0 + p1)
    ori = _point3(orientation_point)
    approach = mid - ori
    na = float(np.linalg.norm(approach))
    if na < 1e-8:
        raise ValueError("orientation_point cannot coincide with the midpoint of target_points")
    x_axis = approach / na

    closing = p1 - p0
    closing = closing - np.dot(closing, x_axis) * x_axis
    nc = float(np.linalg.norm(closing))
    if nc < 1e-8:
        raise ValueError("target_points line (p1 - p0) cannot be collinear with approach direction")
    y_axis = closing / nc
    z_axis = np.cross(x_axis, y_axis)
    z_axis /= np.linalg.norm(z_axis)
    R = np.column_stack([x_axis, y_axis, z_axis])

    ref = grasp_reference_for(region, offset_along_fingers_m)
    grasp_xyz = mid - ref["axial_offset_m"] * x_axis
    pitch, yaw, roll = display_angles(R)
    return PoseResult({
        "xyz": grasp_xyz.tolist(),
        "contact_midpoint_xyz": mid.tolist(),
        "pitch": float(pitch),
        "yaw": float(yaw),
        "roll": float(roll),
        "R": R.tolist(),
        "spacing_m": float(np.linalg.norm(p1 - p0)),
        "region": ref["region"],
    })


def points_from_pose(
    xyz: Any,
    pitch: float = 90.0,
    yaw: float = 0.0,
    roll: float = 0.0,
    *,
    spacing_m: float = 0.06,
    opening: float | None = None,
    stem_m: float = 0.05,
    region: str = "grasp_point",
    offset_along_fingers_m: float = 0.0,
) -> dict[str, Any]:
    """Convert an Riemann-RUA gripper pose (xyz, pitch, yaw, roll) into a 3-point (target_points, orientation_point) dict."""
    pt = _point3(xyz)
    R = rotation_of(float(pitch), float(yaw), float(roll))
    x_axis, y_axis = R[:, 0], R[:, 1]
    ref = grasp_reference_for(region, offset_along_fingers_m)
    mid = pt + ref["axial_offset_m"] * x_axis
    span = float(opening) if opening is not None else float(spacing_m)
    half = 0.5 * span
    p0 = mid - half * y_axis
    p1 = mid + half * y_axis
    ori = mid - float(stem_m) * x_axis
    return {
        "target_points": [p0.tolist(), p1.tolist()],
        "orientation_point": ori.tolist(),
        "midpoint_xyz": mid.tolist(),
    }


def target_from_state(
    state_or_arm: Any = None,
    arm: str | None = None,
    *,
    spacing_m: float = 0.06,
    stem_m: float = 0.05,
    region: str = "grasp_point",
) -> dict[str, Any]:
    """Build a 3-point (target_points, orientation_point) dict from current robot.state() or an ArmStatus."""
    bot = _BOUND_ROBOT
    if state_or_arm is None:
        if bot is None:
            raise ValueError("Pass state_or_arm or bind(robot) first")
        state_or_arm = bot.state()
    if isinstance(state_or_arm, str) and arm is None:
        arm = state_or_arm
        state_or_arm = bot.state() if bot is not None else None
    if arm is not None and hasattr(state_or_arm, arm):
        arm_state = getattr(state_or_arm, arm)
    elif isinstance(state_or_arm, dict) and arm in state_or_arm:
        arm_state = state_or_arm[arm]
    else:
        arm_state = state_or_arm
    xyz = getattr(arm_state, "at", None) or arm_state["at"]
    angles = getattr(arm_state, "angles", None) or arm_state["angles"]
    pitch, yaw, roll = (float(v) for v in angles)
    return points_from_pose(xyz, pitch, yaw, roll, spacing_m=spacing_m, stem_m=stem_m, region=region)


def translate_points(target_points: Any, orientation_point: Any, delta_xyz: Any) -> dict[str, Any]:
    """Translate (target_points, orientation_point) by delta_xyz in world coordinates."""
    pts = np.asarray(target_points, dtype=float).reshape(2, 3)
    ori = _point3(orientation_point)
    d = _point3(delta_xyz)
    return {
        "target_points": (pts + d[None, :]).tolist(),
        "orientation_point": (ori + d).tolist(),
    }


def rotate_points(
    target_points: Any,
    orientation_point: Any,
    axis_world: Any,
    angle_deg: float,
    pivot_xyz: Any | None = None,
) -> dict[str, Any]:
    """Rotate (target_points, orientation_point) around axis_world by angle_deg about pivot_xyz (defaults to midpoint)."""
    pts = np.asarray(target_points, dtype=float).reshape(2, 3)
    ori = _point3(orientation_point)
    pivot = 0.5 * (pts[0] + pts[1]) if pivot_xyz is None else _point3(pivot_xyz)
    axis = _point3(axis_world)
    na = float(np.linalg.norm(axis))
    if na < 1e-8:
        raise ValueError("axis_world must be non-zero")
    axis /= na
    rot = Rotation.from_rotvec(axis * math.radians(float(angle_deg))).as_matrix()
    pts_rot = ((rot @ (pts - pivot[None, :]).T).T + pivot[None, :])
    ori_rot = rot @ (ori - pivot) + pivot
    pose = pose_from_points(pts_rot, ori_rot)
    return PoseResult({
        "target_points": pts_rot.tolist(),
        "orientation_point": ori_rot.tolist(),
        **pose,
    })


def pivot_pose(
    xyz: Any,
    pitch: float,
    yaw: float,
    roll: float,
    *,
    axis_world: Any,
    angle_deg: float,
    pivot_xyz: Any,
) -> dict[str, Any]:
    """Rotate a gripper pose (xyz, pitch, yaw, roll) rigidly around a 3D world pivot point pivot_xyz."""
    pts_dict = points_from_pose(xyz, pitch, yaw, roll)
    return rotate_points(
        pts_dict["target_points"],
        pts_dict["orientation_point"],
        axis_world=axis_world,
        angle_deg=angle_deg,
        pivot_xyz=pivot_xyz,
    )
