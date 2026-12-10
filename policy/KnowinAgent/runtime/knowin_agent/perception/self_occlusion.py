"""Analytical URDF capsule projection for robot self-occlusion masking.

Computes per-camera binary masks of both ARX-X5 arms and parallel gripper fingers directly
from public kinematic chain geometry (``ArxModel.fk_frames``) without any offline mesh
assets or triangle rasterizers. Used to prevent robot links and fingertips from polluting
stereo matching, monocular depth calibration, tabletop estimation, and single-point queries.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw

from knowin_agent.backends.base import CameraFrame, Observation
from knowin_agent.perception import geometry as geo
from knowin_agent.robot_model.arx_x5 import ARMS, ArxModel

# Conservative public ARX-X5 finger pad travel (m) per jaw at opening = 1.0.
MAX_JAW_HALF_GAP_M: float = 0.044
PALM_START_M: float = 0.00
PALM_END_M: float = 0.072
FINGER_START_M: float = 0.068
FINGER_END_M: float = 0.160


def arm_body_capsules(
    model: ArxModel,
    obs: Observation,
    arm: str,
) -> list[tuple[str, np.ndarray, np.ndarray, float]]:
    """Return 3D world capsules ``(part, p0, p1, radius_m)`` covering arm links and fingers."""
    if arm not in obs.arms:
        return []
    st = obs.arms[arm]
    _, origins, _ = model.fk_frames(arm, st.joints)
    base_p = model.base_transforms[arm][:3, 3]
    flange_p = st.ee_pose.position
    rot = st.ee_pose.rotation()
    fx = rot[:, 0]
    fy = rot[:, 1]

    # When squeezing, actual jaw gap can sit slightly wider than reported command.
    opening = float(np.clip(st.gripper_opening, 0.0, 1.0))
    cmd = float(np.clip(st.gripper_command, 0.0, 1.0))
    eff_open = max(opening, min(1.0, opening + 0.08)) if cmd < 0.25 else max(opening, cmd)
    half_gap = MAX_JAW_HALF_GAP_M * eff_open
    finger_r = 0.017

    return [
        ("base", base_p, origins[1], 0.048),
        ("upper_arm", origins[1], origins[2], 0.040),
        ("forearm", origins[2], origins[3], 0.036),
        ("wrist", origins[3], flange_p, 0.036),
        ("palm", flange_p + fx * PALM_START_M, flange_p + fx * PALM_END_M, 0.040),
        (
            "finger_pos",
            flange_p + fx * FINGER_START_M + fy * half_gap,
            flange_p + fx * FINGER_END_M + fy * half_gap,
            finger_r,
        ),
        (
            "finger_neg",
            flange_p + fx * FINGER_START_M - fy * half_gap,
            flange_p + fx * FINGER_END_M - fy * half_gap,
            finger_r,
        ),
    ]


def project_self_occlusion_mask(
    model: ArxModel,
    obs: Observation,
    frame: CameraFrame,
    *,
    margin_px: Optional[int] = None,
    samples_per_capsule: int = 7,
) -> np.ndarray:
    """Analytically project all arm link & jaw capsules into a ``(H, W)`` boolean mask."""
    h, w = frame.shape
    mask = np.zeros((h, w), dtype=bool)
    if frame.intrinsics is None or frame.extrinsics is None:
        return mask

    is_wrist = frame.name.endswith("_wrist")
    own_arm = frame.name.split("_", 1)[0] if is_wrist else None
    pad = int(margin_px) if margin_px is not None else (6 if is_wrist else 4)
    k = np.asarray(frame.intrinsics, dtype=np.float64)
    f_px = 0.5 * (float(k[0, 0]) + float(k[1, 1]))
    n_samples = max(3, int(samples_per_capsule))
    ts = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)

    all_pts: list[np.ndarray] = []
    cap_meta: list[tuple[int, int, float, float]] = []  # (start_idx, count, radius_m, min_depth_m)

    for arm in ARMS:
        if arm not in obs.arms:
            continue
        for part, p0, p1, rad in arm_body_capsules(model, obs, arm):
            # Own wrist camera sits on the palm/wrist housing; skip housing behind/at lens.
            if own_arm == arm and part in ("base", "upper_arm", "forearm", "wrist", "palm"):
                continue
            min_z = 0.042 if own_arm == arm else 0.025
            start = sum(len(x) for x in all_pts)
            seg_pts = p0[None, :] + ts[:, None] * (p1 - p0)[None, :]
            all_pts.append(seg_pts)
            cap_meta.append((start, n_samples, float(rad), min_z))

    if not all_pts:
        return mask

    pts_world = np.vstack(all_pts)
    uv, zs = geo.project_world_points(frame.intrinsics, frame.extrinsics, pts_world)

    canvas = Image.new("L", (w, h), 0)
    dr = ImageDraw.Draw(canvas)

    for start, count, rad_m, min_z in cap_meta:
        seg_uv = uv[start : start + count]
        seg_z = zs[start : start + count]
        prev_pt: Optional[tuple[float, float, float]] = None
        for i in range(count):
            zi = float(seg_z[i])
            ui, vi = float(seg_uv[i, 0]), float(seg_uv[i, 1])
            if not (math.isfinite(zi) and math.isfinite(ui) and math.isfinite(vi)) or zi < min_z:
                prev_pt = None
                continue
            r_px = min(float(max(w, h)), (rad_m * f_px) / zi + float(pad))
            if ui + r_px >= 0.0 and ui - r_px < w and vi + r_px >= 0.0 and vi - r_px < h:
                dr.ellipse([ui - r_px, vi - r_px, ui + r_px, vi + r_px], fill=255)
            if prev_pt is not None:
                pu, pv, pr = prev_pt
                if (
                    max(ui, pu) + max(r_px, pr) >= 0.0
                    and min(ui, pu) - max(r_px, pr) < w
                    and max(vi, pv) + max(r_px, pr) >= 0.0
                    and min(vi, pv) - max(r_px, pr) < h
                ):
                    du, dv = ui - pu, vi - pv
                    dist = math.hypot(du, dv)
                    if dist > 1e-3:
                        nx, ny = -dv / dist, du / dist
                        quad = [
                            (pu + nx * pr, pv + ny * pr),
                            (ui + nx * r_px, vi + ny * r_px),
                            (ui - nx * r_px, vi - ny * r_px),
                            (pu - nx * pr, pv - ny * pr),
                        ]
                        dr.polygon(quad, fill=255)
            prev_pt = (ui, vi, r_px)

    return np.asarray(canvas, dtype=np.uint8) > 0


def pixel_on_robot(
    model: ArxModel,
    obs: Observation,
    frame: CameraFrame,
    u: float,
    v: float,
    *,
    radius_px: int = 2,
) -> bool:
    """Return True if pixel ``(u, v)`` (or its tiny local neighborhood) lies on the robot."""
    mask = project_self_occlusion_mask(model, obs, frame, margin_px=2)
    h, w = mask.shape
    ci = int(np.clip(round(float(u)), 0, w - 1))
    ri = int(np.clip(round(float(v)), 0, h - 1))
    r0, r1 = max(0, ri - radius_px), min(h, ri + radius_px + 1)
    c0, c1 = max(0, ci - radius_px), min(w, ci + radius_px + 1)
    return bool(mask[ri, ci] or float(mask[r0:r1, c0:c1].mean()) >= 0.4)
