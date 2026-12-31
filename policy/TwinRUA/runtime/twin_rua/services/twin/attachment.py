"""Confirm host grasp candidates only when measured masks favor carriage over rest."""
from __future__ import annotations

from copy import deepcopy
import math
import re

import numpy as np
from scipy.spatial.transform import Rotation

from .store import wrist
from .validation import floor_z, overlap, silhouette, object_kind, uncertain_shape, usable, world_vertices

MAX_REFIT_ROTATION_DEG = 65.

def pose(row: dict) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = Rotation.from_quat(row['quaternion_wxyz'], scalar_first=True).as_matrix()
    out[:3, 3] = row['xyz_m']
    return out

def place(row: dict, transform: np.ndarray, anchor=None) -> None:
    row['xyz_m'] = transform[:3, 3].round(6).tolist()
    row['pose_anchor_xyz_m'] = row['xyz_m'] if anchor is None else anchor
    row['quaternion_wxyz'] = Rotation.from_matrix(transform[:3, :3]).as_quat(scalar_first=True).round(7).tolist()

def tick(frame: dict) -> int:
    return frame.get('step') if frame.get('step') is not None else frame.get('state', 0)

def gap(row: dict, arm: dict) -> float:
    offset = pose(row)[:3, :3].T @ (np.asarray(arm['control_pose']['position']) - row['xyz_m'])
    return float(np.linalg.norm(np.maximum(abs(offset) - np.asarray(row['size_m']) / 2, 0)))

def begin(row: dict, side: str, arm: dict, frame: dict, state: str) -> dict:
    return dict(state=state, arm=side, start_step=tick(frame), start_snapshot=frame['sid'],
                reference_anchor=row.get('pose_anchor_xyz_m', row['xyz_m']),
                reference_pose=pose(row).tolist(), T_gripper_object=(np.linalg.inv(wrist(arm)) @ pose(row)).tolist(),
                opening_m=arm.get('gripper_opening_m'), contact_frames=0, motion_votes=0,
                conflicts=0, release_frames=0, last_evidence_snapshot=None,
                command=deepcopy(frame.get('action')))

def relative_drift(relative, anchor):
    turn = Rotation.from_matrix(relative[:3,:3] @ anchor[:3,:3].T).magnitude()
    return dict(rel_pos_drift_m=round(float(np.linalg.norm(relative[:3,3]-anchor[:3,3])), 5),
                rel_rot_drift_deg=round(float(np.degrees(turn)), 1))

def _finite_number(value) -> bool:
    return isinstance(value, (int, float, np.floating)) and not isinstance(value, bool) and bool(np.isfinite(value))

def validated_drift(drift) -> dict[str, float]:
    if not isinstance(drift, dict):
        return {}
    return {key: float(value) for key in ('rel_pos_drift_m', 'rel_rot_drift_deg')
            if _finite_number(value := drift.get(key)) and value >= 0}

def excessive_drift(drift) -> bool:
    measured = validated_drift(drift)
    return measured.get('rel_pos_drift_m', 0) >= .008 or measured.get('rel_rot_drift_deg', 0) >= 12

def _visual_scores(binding: dict) -> dict | None:
    scores = binding.get('visual_scores', {})
    if not isinstance(scores, dict):
        return None
    if any(not _finite_number(scores[k]) or not 0 <= scores[k] <= 1
           for k in ('carried', 'stationary') if k in scores):
        return None
    return scores

def _thin_at_deadband(row, deadband_max):
    size = tuple(float(x) for x in row['size_m'])
    thickness = min(size)
    if thickness <= deadband_max + .0025:
        return True
    if thickness <= .025 and max(size) >= 5.0 * max(thickness, 1e-4):
        return True
    label = row.get('label') or ''
    return object_kind(label) is None and re.search(r'\b(cloth|garment|fabric|textile)\b', label, re.I) is not None

def contact_conflict(arm, binding, releasing=False):
    opening = arm.get('gripper_opening_m')
    minimum = arm.get('min_opening_m') or .0008
    if arm.get('gripper_in_close_deadband') is True:
        deadband_max = float(arm.get('gripper_deadband_max_m') or (minimum + .0016))
        if float(binding.get('opening_m') or 0.) > deadband_max + .001:
            return 'closed_empty'
    elif arm.get('closed_empty') or opening is not None and opening <= minimum + .0005:
        return 'closed_empty'
    if arm.get('wedged_zero_travel'):
        return 'wedged_zero_travel'
    drift = binding.get('measured_drift', {}) if binding.get('state') == 'confirmed' else {}
    if excessive_drift(drift):
        return 'relative_pose_drift'
    target = arm.get('gripper_target_opening_m')
    if opening is not None and target is not None and abs(opening - target) <= .002:
        applied = arm.get('gripper_applied_target_opening_m')
        fully_open = opening >= (arm.get('max_opening_m') or np.inf) - .002
        if (fully_open or releasing or binding.get('release_requested')) and (applied is None or opening <= applied + .002):
            return 'open_without_pressure'
    return binding.get('contact_conflict') if binding.get('state') == 'confirmed' else None

def release_support(row, frame):
    for z in (row.get('release_support_z_m'), row.get('support_z_m'), floor_z(frame)):
        if _finite_number(z):
            return float(z)

def half_height(row):
    if row.get('family') and row.get('quaternion_wxyz') is not None:
        return float(row['xyz_m'][2] - world_vertices(row)[:, 2].min())
    return float(row['size_m'][2] / 2)

def _origin_in_hull(rel_pts: list[tuple[float, float]]) -> bool:
    """True when (0, 0) lies inside or on the 2D convex hull of supported lower-footprint offsets (1e-9 float tol)."""
    if not rel_pts:
        return False
    for dx, dy in rel_pts:
        if math.hypot(dx, dy) <= 1e-9:
            return True
    if len(rel_pts) < 2:
        return False
    angs = sorted(math.atan2(dy, dx) for dx, dy in rel_pts)
    gaps = [angs[i + 1] - angs[i] for i in range(len(angs) - 1)]
    gaps.append(2.0 * math.pi - angs[-1] + angs[0])
    return max(gaps) <= math.pi + 1e-9


def _box_vertical_slab(px: float, py: float, rotation: np.ndarray,
                       center: np.ndarray, half_ext: np.ndarray) -> tuple[float, float] | None:
    """Exact vertical-ray intersection [z_lo, z_hi] with an oriented box at (px, py), or None on miss."""
    o_loc = (np.array([px, py, 0.0]) - center) @ rotation
    d_loc = rotation[2, :]  # unit world +Z in box local frame
    z_lo, z_hi = -np.inf, np.inf
    for k in range(3):
        dk = float(d_loc[k])
        ok = float(o_loc[k])
        hk = float(half_ext[k])
        if abs(dk) <= 1e-9:
            if abs(ok) > hk + 1e-6:
                return None
        else:
            t0 = (-hk - ok) / dk
            t1 = (hk - ok) / dk
            if t0 > t1:
                t0, t1 = t1, t0
            z_lo = max(z_lo, t0)
            z_hi = min(z_hi, t1)
    if z_lo <= z_hi + 1e-6:
        return float(z_lo), float(z_hi)
    return None


def _cylinder_vertical_slab(px: float, py: float, rotation: np.ndarray,
                            center: np.ndarray, half_ext: np.ndarray) -> tuple[float, float] | None:
    """Exact vertical-ray intersection [z_lo, z_hi] with an arbitrarily tilted elliptical cylinder at (px, py)."""
    rx, ry, hz = float(half_ext[0]), float(half_ext[1]), float(half_ext[2])
    if rx <= 1e-9 or ry <= 1e-9 or hz <= 1e-9:
        return None
    o = (np.array([px, py, 0.0]) - center) @ rotation
    d = rotation[2, :]  # unit world +Z in local frame
    # Z slab |o_z + t * d_z| <= hz
    if abs(float(d[2])) <= 1e-9:
        if abs(float(o[2])) > hz + 1e-6:
            return None
        z_lo, z_hi = -np.inf, np.inf
    else:
        t0 = (-hz - float(o[2])) / float(d[2])
        t1 = (hz - float(o[2])) / float(d[2])
        z_lo, z_hi = (t0, t1) if t0 <= t1 else (t1, t0)
    # Elliptical side wall (o_x + t d_x)^2 / rx^2 + (o_y + t d_y)^2 / ry^2 <= 1
    dx_n, dy_n = float(d[0]) / rx, float(d[1]) / ry
    ox_n, oy_n = float(o[0]) / rx, float(o[1]) / ry
    a = dx_n * dx_n + dy_n * dy_n
    b = 2.0 * (ox_n * dx_n + oy_n * dy_n)
    c = ox_n * ox_n + oy_n * oy_n - 1.0
    if a <= 1e-12:
        if c > 1e-6:
            return None
    else:
        disc = b * b - 4.0 * a * c
        if disc < -1e-9:
            return None
        sq = math.sqrt(max(0.0, disc))
        e0 = (-b - sq) / (2.0 * a)
        e1 = (-b + sq) / (2.0 * a)
        z_lo = max(z_lo, e0)
        z_hi = min(z_hi, e1)
    if z_lo <= z_hi + 1e-6:
        return float(z_lo), float(z_hi)
    return None


def _ellipsoid_vertical_slab(px: float, py: float, rotation: np.ndarray,
                             center: np.ndarray, half_ext: np.ndarray) -> tuple[float, float] | None:
    """Exact vertical-ray intersection [z_lo, z_hi] with an arbitrarily tilted 3D ellipsoid at (px, py)."""
    rx, ry, rz = float(half_ext[0]), float(half_ext[1]), float(half_ext[2])
    if rx <= 1e-9 or ry <= 1e-9 or rz <= 1e-9:
        return None
    o = (np.array([px, py, 0.0]) - center) @ rotation
    d = rotation[2, :]  # unit world +Z in local frame
    on = np.array([float(o[0]) / rx, float(o[1]) / ry, float(o[2]) / rz], float)
    dn = np.array([float(d[0]) / rx, float(d[1]) / ry, float(d[2]) / rz], float)
    a = float(np.dot(dn, dn))
    b = 2.0 * float(np.dot(on, dn))
    c = float(np.dot(on, on)) - 1.0
    if a <= 1e-12:
        return None
    disc = b * b - 4.0 * a * c
    if disc < -1e-9:
        return None
    sq = math.sqrt(max(0.0, disc))
    return float((-b - sq) / (2.0 * a)), float((-b + sq) / (2.0 * a))


def _released_underside_z(row_fam: str | None, row_rot: np.ndarray, row_xyz: np.ndarray,
                          row_half: np.ndarray, px: float, py: float, default_bottom: float) -> float | None:
    """Return exact local underside Z of the released body at (px, py), or None if (px, py) lies outside its footprint."""
    if row_fam == 'box':
        slab = _box_vertical_slab(px, py, row_rot, row_xyz, row_half)
        return slab[0] if slab is not None else None
    if row_fam == 'ellipsoid':
        slab = _ellipsoid_vertical_slab(px, py, row_rot, row_xyz, row_half)
        return slab[0] if slab is not None else None
    if row_fam in ('cylinder', 'axial'):
        # M9-4: Exact vertical-ray cylinder intersection handles BOTH end faces AND side walls at EVERY tilt!
        slab = _cylinder_vertical_slab(px, py, row_rot, row_xyz, row_half)
        return slab[0] if slab is not None else None
    if row_fam in ('frustum', 'tapered'):
        if abs(float(row_rot[2, 2])) >= 0.96:
            n_bot = -row_rot[:, 2] if float(row_rot[2, 2]) >= 0.0 else row_rot[:, 2]
            c_bot = row_xyz + row_half[2] * n_bot
            z_bot = float(c_bot[2] - ((px - c_bot[0]) * n_bot[0] + (py - c_bot[1]) * n_bot[1]) / n_bot[2])
            local = (np.array([px, py, z_bot]) - row_xyz) @ row_rot
            if abs(float(local[2])) > float(row_half[2]) + 1e-5:
                return None
            r_scale = 0.66 if (row_fam == 'frustum' and float(row_rot[2, 2]) > 0.0) else (
                (1.0 / 3.0) if (row_fam == 'tapered' and float(row_rot[2, 2]) < 0.0) else 1.0
            )
            rx, ry = float(row_half[0]) * r_scale, float(row_half[1]) * r_scale
            if rx > 1e-6 and ry > 1e-6 and (float(local[0]) / rx) ** 2 + (float(local[1]) / ry) ** 2 <= 1.0 + 1e-6:
                return z_bot
            return None
        return None
    # Unknown family: evaluate center ray only.
    if math.hypot(px - float(row_xyz[0]), py - float(row_xyz[1])) <= 1e-6:
        return default_bottom
    return None


def _contact_face_ellipse(fam: str | None, xyz: np.ndarray, rot: np.ndarray,
                          half: np.ndarray, *, is_bottom: bool) -> tuple[np.ndarray, np.ndarray] | None:
    """Return exact projected 2D contact-face (center_xy, Q_2x2) for an upright or mildly tilted axial face."""
    if fam not in ('cylinder', 'axial', 'frustum', 'tapered') or abs(float(rot[2, 2])) < 0.96:
        return None
    if is_bottom:
        n_face = -rot[:, 2] if float(rot[2, 2]) >= 0.0 else rot[:, 2]
    else:
        n_face = rot[:, 2] if float(rot[2, 2]) >= 0.0 else -rot[:, 2]
    if abs(float(n_face[2])) <= 1e-6:
        return None
    r_scale = 1.0
    if fam == 'frustum':
        if (is_bottom and float(rot[2, 2]) > 0.0) or (not is_bottom and float(rot[2, 2]) < 0.0):
            r_scale = 0.66
    elif fam == 'tapered':
        if (is_bottom and float(rot[2, 2]) < 0.0) or (not is_bottom and float(rot[2, 2]) > 0.0):
            r_scale = 1.0 / 3.0
    rx, ry = float(half[0]) * r_scale, float(half[1]) * r_scale
    if rx <= 1e-9 or ry <= 1e-9:
        return None
    c_face = xyz + float(half[2]) * n_face
    # Lift world XY offset (dx, dy) onto the tilted contact plane: dz = -(dx*n_x + dy*n_y) / n_z, then project to local (x, y).
    lift = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [-float(n_face[0]) / float(n_face[2]), -float(n_face[1]) / float(n_face[2])],
    ], dtype=float)
    jac = rot[:, :2].T @ lift  # 2x2: maps (dx, dy) -> (local_x, local_y) on the true contact face
    q_mat = jac.T @ np.diag([1.0 / (rx * rx), 1.0 / (ry * ry)]) @ jac
    return c_face[:2].copy(), q_mat


def _ellipse_pair_witness(c_a: np.ndarray, q_a: np.ndarray,
                          c_b: np.ndarray, q_b: np.ndarray) -> tuple[float, float] | None:
    """Exact Rimon-Boyd monotonic bisection witness for ANY two 2D ellipses E_A, E_B (precision ~2e-10)."""
    # Check endpoints first (one center inside the other ellipse).
    if float((c_a - c_b) @ q_b @ (c_a - c_b)) <= 1.0 + 1e-6:
        return float(c_a[0]), float(c_a[1])
    if float((c_b - c_a) @ q_a @ (c_b - c_a)) <= 1.0 + 1e-6:
        return float(c_b[0]), float(c_b[1])

    # Along p(lam) = ((1-lam)*Q_A + lam*Q_B)^-1 ((1-lam)*Q_A*c_A + lam*Q_B*c_B):
    # v_a(lam) is strictly increasing from 0 to >1, v_b(lam) is strictly decreasing from >1 to 0,
    # so v_a(lam) - v_b(lam) has a unique root lam* where max(v_a, v_b) achieves its global minimum!
    lo, hi = 0.0, 1.0
    best_p = None
    best_val = np.inf
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        m = (1.0 - mid) * q_a + mid * q_b
        rhs = (1.0 - mid) * (q_a @ c_a) + mid * (q_b @ c_b)
        try:
            p = np.linalg.solve(m, rhs)
        except np.linalg.LinAlgError:
            return None
        da, db = p - c_a, p - c_b
        va, vb = float(da @ q_a @ da), float(db @ q_b @ db)
        val = max(va, vb)
        if val < best_val:
            best_val, best_p = val, p
        if va < vb:
            lo = mid
        else:
            hi = mid
    if best_p is not None and best_val <= 1.0 + 1e-6:
        return float(best_p[0]), float(best_p[1])
    return None


def _radial_extent_xy(ux: float, uy: float, fam: str | None, xyz: np.ndarray, rot: np.ndarray,
                      half: np.ndarray, *, is_bottom: bool) -> tuple[np.ndarray, float]:
    """Return (contact_face_center_xy, exact radial distance along world XY unit direction (ux, uy))."""
    ell = _contact_face_ellipse(fam, xyz, rot, half, is_bottom=is_bottom)
    if ell is not None:
        c2, q2 = ell
        u2 = np.array([ux, uy], dtype=float)
        denom = float(u2 @ q2 @ u2)
        if denom > 1e-12:
            return c2, 1.0 / math.sqrt(denom)
    u_loc = rot.T @ np.array([ux, uy, 0.0])
    rx, ry = float(half[0]), float(half[1])
    tx = (rx / abs(float(u_loc[0]))) if abs(float(u_loc[0])) > 1e-9 else np.inf
    ty = (ry / abs(float(u_loc[1]))) if abs(float(u_loc[1])) > 1e-9 else np.inf
    res = min(tx, ty)
    return xyz[:2].copy(), float(res) if math.isfinite(res) else float(max(rx, ry))


def _candidate_contact_points(row_fam: str | None, row_xyz: np.ndarray, row_rot: np.ndarray, row_half: np.ndarray,
                              valid_peers: list) -> list[tuple[float, float]]:
    """Build center + exact Rimon-Boyd ellipse witnesses + tilted contact-face overlap XY points."""
    cx, cy = float(row_xyz[0]), float(row_xyz[1])
    pts: list[tuple[float, float]] = [(cx, cy)]
    r_he = np.abs(row_rot) @ row_half
    r_x0, r_x1 = cx - float(r_he[0]), cx + float(r_he[0])
    r_y0, r_y1 = cy - float(r_he[1]), cy + float(r_he[1])
    row_ell = _contact_face_ellipse(row_fam, row_xyz, row_rot, row_half, is_bottom=True)
    for fam, p_rot, p_xyz, p_half in valid_peers:
        p_he = np.abs(p_rot) @ p_half
        px, py = float(p_xyz[0]), float(p_xyz[1])
        ov_x0, ov_x1 = max(r_x0, px - float(p_he[0])), min(r_x1, px + float(p_he[0]))
        ov_y0, ov_y1 = max(r_y0, py - float(p_he[1])), min(r_y1, py + float(p_he[1]))
        if ov_x0 > ov_x1 + 1e-5 or ov_y0 > ov_y1 + 1e-5:
            continue
        pts.append((px, py))
        pts.append((0.5 * (ov_x0 + ov_x1), 0.5 * (ov_y0 + ov_y1)))
        for ux in (ov_x0, 0.5 * (ov_x0 + ov_x1), ov_x1):
            for uy in (ov_y0, 0.5 * (ov_y0 + ov_y1), ov_y1):
                pts.append((ux, uy))
        # M8-3 & M8-4: Exact 2-ellipse convex intersection witness (handles arbitrary tilted & non-homothetic ellipses!).
        peer_ell = _contact_face_ellipse(fam, p_xyz, p_rot, p_half, is_bottom=False)
        if row_ell is not None and peer_ell is not None:
            wit = _ellipse_pair_witness(row_ell[0], row_ell[1], peer_ell[0], peer_ell[1])
            if wit is not None:
                pts.append(wit)
        # Centerline radial-overlap witnesses computed relative to true projected contact-face centers.
        c_row = row_ell[0] if row_ell is not None else row_xyz[:2]
        c_peer = peer_ell[0] if peer_ell is not None else p_xyz[:2]
        dx, dy = float(c_peer[0] - c_row[0]), float(c_peer[1] - c_row[1])
        dist = math.hypot(dx, dy)
        if dist > 1e-6:
            ux_d, uy_d = dx / dist, dy / dist
            _, r_dir = _radial_extent_xy(ux_d, uy_d, row_fam, row_xyz, row_rot, row_half, is_bottom=True)
            _, p_dir = _radial_extent_xy(-ux_d, -uy_d, fam, p_xyz, p_rot, p_half, is_bottom=False)
            d_lo = max(0.0, dist - p_dir)
            d_hi = min(dist, r_dir)
            if d_lo <= d_hi + 1e-6:
                for frac in (0.25, 0.5, 0.75):
                    dw = d_lo + frac * (d_hi - d_lo)
                    pts.append((float(c_row[0]) + ux_d * dw, float(c_row[1]) + uy_d * dw))
    return pts


def _peer_top_surface_z_at(px: float, py: float, fam: str,
                           rotation: np.ndarray, peer_xyz: np.ndarray, peer_half: np.ndarray) -> float | None:
    """Exact top-surface height of a validated solid peer at world (px, py), or None if outside its footprint."""
    if fam == 'box':
        slab = _box_vertical_slab(px, py, rotation, peer_xyz, peer_half)
        return float(slab[1]) if slab is not None else None
    if abs(float(rotation[2, 2])) >= 0.96:
        n_top = rotation[:, 2] if float(rotation[2, 2]) >= 0.0 else -rotation[:, 2]
        c_top = peer_xyz + peer_half[2] * n_top
        z_top = float(c_top[2] - ((px - c_top[0]) * n_top[0] + (py - c_top[1]) * n_top[1]) / n_top[2])
        local = (np.array([px, py, z_top]) - peer_xyz) @ rotation
        if abs(float(local[2])) > peer_half[2] + 1e-5:
            return None
        r_scale = 1.0
        if fam == 'frustum' and float(rotation[2, 2]) < 0.0:
            r_scale = 0.66
        elif fam == 'tapered' and float(rotation[2, 2]) > 0.0:
            r_scale = 1.0 / 3.0
        rx, ry = float(peer_half[0]) * r_scale, float(peer_half[1]) * r_scale
        if rx > 1e-6 and ry > 1e-6 and (float(local[0]) / rx) ** 2 + (float(local[1]) / ry) ** 2 <= 1.0 + 1e-6:
            return z_top
    return None


def _peer_support_surface_z(px: float, py: float, bottom: float, fam: str,
                            rotation: np.ndarray, peer_xyz: np.ndarray, peer_half: np.ndarray) -> float | None:
    z_top = _peer_top_surface_z_at(px, py, fam, rotation, peer_xyz, peer_half)
    return z_top if z_top is not None and abs(bottom - z_top) <= .015 + 1e-9 else None


def _peer_supports_point(px: float, py: float, bottom: float, fam: str,
                         rotation: np.ndarray, peer_xyz: np.ndarray, peer_half: np.ndarray) -> bool:
    return _peer_support_surface_z(px, py, bottom, fam, rotation, peer_xyz, peer_half) is not None


def valid_bearer_geometry(peer: dict, *, exclude_uid: str | None = None,
                          allow_provisional: bool = False) -> tuple[str, np.ndarray, np.ndarray, np.ndarray] | None:
    """Validate trust flags and finite rigid geometry for a solid supporting peer."""
    if not isinstance(peer, dict):
        return None
    if exclude_uid is not None and peer.get('uid') == exclude_uid:
        return None
    if (peer.get('merged_into') or peer.get('held_by') or peer.get('unsupported_midair')
            or peer.get('missing') or peer.get('released_unseen') or peer.get('contact_after_sighting')
            or peer.get('support_state') == 'in_air'
            or peer.get('identity_state') == 'unresolved'
            or peer.get('hollow') or peer.get('open_top') or peer.get('cavity') or peer.get('rim_only')
            or (peer.get('admission') or {}).get('state') == 'rejected'
            or (peer.get('attachment') or {}).get('state') in ('candidate', 'confirmed', 'suspect', 'released')):
        return None
    fam = peer.get('family')
    if fam not in ('box', 'cylinder', 'axial', 'frustum', 'tapered'):
        return None
    asset_status = (peer.get('asset') or {}).get('status') if isinstance(peer.get('asset'), dict) else None
    allowed_asset = (
        asset_status in (None, 'supported', 'provisional')
        if allow_provisional else asset_status in (None, 'supported')
    )
    peer_ok = usable(peer) or (
        peer.get('pose_valid') is True
        and not uncertain_shape(peer)
        and allowed_asset
        and peer.get('quality') in ('fit', 'conditional')
        and peer.get('tracking') in ('tracked', 'refitted', 'occluded')
    ) or (
        # A descending occluder can hide a previously measured table support.
        peer.get('pose_valid') is True and peer.get('multiview_depth')
        and asset_status == 'supported' and peer.get('support_state') == 'on_table'
        and peer.get('tracking') in ('tracked', 'refitted', 'occluded', 'lost')
    )
    if not peer_ok or peer.get('quaternion_wxyz') is None or 'size_m' not in peer or 'xyz_m' not in peer:
        return None
    try:
        q_arr = np.asarray(peer['quaternion_wxyz'], float)
        peer_xyz = np.asarray(peer['xyz_m'], float)
        peer_half = np.asarray(peer['size_m'], float) / 2.0
    except (TypeError, ValueError):
        return None
    if (q_arr.shape != (4,) or not np.isfinite(q_arr).all() or float(np.linalg.norm(q_arr)) <= 1e-6
            or peer_xyz.shape != (3,) or not np.isfinite(peer_xyz).all()
            or peer_half.shape != (3,) or not np.isfinite(peer_half).all() or not bool(np.all(peer_half > 0.0))):
        return None
    try:
        rotation = Rotation.from_quat(q_arr, scalar_first=True).as_matrix()
    except (TypeError, ValueError):
        return None
    return fam, rotation, peer_xyz, peer_half


def bearer_surface_z_at(peer: dict, xy: tuple[float, float] | list[float], *, exclude_uid: str | None = None) -> float | None:
    """Return the exact local top-surface Z of a validated solid peer at world (x, y), or None."""
    geom = valid_bearer_geometry(peer, exclude_uid=exclude_uid, allow_provisional=True)
    if geom is None:
        return None
    try:
        px, py = float(xy[0]), float(xy[1])
    except (TypeError, ValueError, IndexError):
        return None
    if not (math.isfinite(px) and math.isfinite(py)):
        return None
    return _peer_top_surface_z_at(px, py, *geom)


def mark_unsupported(row, frame, rows):
    """Keep the last airborne pose as a search origin, never a measured landing."""
    floor = floor_z(frame)
    if not _finite_number(floor):
        floor = None
    # A previous elevated landing needs fresh support evidence at the new release location.
    recheck_support = row.get('support_source') in ('bearer', 'reacquired_elevated')
    support = floor if recheck_support else release_support(row, frame)
    if not _finite_number(support):
        row.pop('release_support_z_m', None)
        row.pop('expected_drop_z_range_m', None)
        if recheck_support:
            row.pop('support_z_m', None)
            row.pop('support_source', None)
            row.pop('supported_by_uid', None)
            row['support_state'] = 'in_air' if row.get('unsupported_midair') else 'unknown'
        return
    if 'size_m' not in row:
        return
    xyz = row['xyz_m']
    half = half_height(row)
    bottom = xyz[2] - half
    if not math.isfinite(bottom):
        return
    if bottom - support <= .015 + 1e-9:
        if floor is not None and support > floor + .015:
            row['release_support_z_m'] = round(support, 5)
            row.setdefault('support_state', 'on_object')
        elif floor is not None:
            # Verified contact at floor/table level: clear any stale bearer metadata.
            row.pop('supported_by_uid', None)
            row.pop('release_support_z_m', None)
            if recheck_support:
                row.pop('support_z_m', None)
                row.pop('support_source', None)
            row['support_state'] = 'dropped' if row.get('support_state') == 'dropped' else 'on_table'
        return
    valid_peers = []
    valid_peer_uids = []
    row_uid = row.get('uid')
    for peer_key, peer in rows.items():
        if peer is row:
            continue
        geom = valid_bearer_geometry(peer, exclude_uid=row_uid)
        if geom is None:
            continue
        valid_peers.append(geom)
        valid_peer_uids.append(peer.get('uid') or (peer_key if isinstance(peer_key, str) else None))
    if valid_peers and not row.get('rim_only'):
        cx, cy = float(xyz[0]), float(xyz[1])
        row_xyz = np.asarray(xyz, float)
        try:
            row_half = np.asarray(row['size_m'], float) / 2.0
            row_geom_ok = (row_xyz.shape == (3,) and row_half.shape == (3,)
                           and np.isfinite(row_xyz).all() and np.isfinite(row_half).all() and bool(np.all(row_half > 0.0)))
        except (TypeError, ValueError):
            row_geom_ok = False
        row_rot = np.eye(3, dtype=float)
        if row_geom_ok and row.get('quaternion_wxyz') is not None:
            try:
                rq = np.asarray(row['quaternion_wxyz'], float)
                if rq.shape == (4,) and np.isfinite(rq).all() and float(np.linalg.norm(rq)) > 1e-6:
                    row_rot = Rotation.from_quat(rq, scalar_first=True).as_matrix()
            except (TypeError, ValueError):
                pass
        row_fam = row.get('family')
        sample_pts = _candidate_contact_points(row_fam, row_xyz, row_rot, row_half, valid_peers) if row_geom_ok else [(cx, cy)]
        supported_rel: list[tuple[float, float]] = []
        supported_z: list[float] = []
        per_uid_rel: dict[str, list[tuple[float, float]]] = {}
        per_uid_z: dict[str, list[float]] = {}
        for px, py in sample_pts:
            local_bot = (
                _released_underside_z(row_fam, row_rot, row_xyz, row_half, px, py, bottom)
                if row_geom_ok else bottom
            )
            if local_bot is None:
                continue
            rel_xy = (px - cx, py - cy)
            best_z: float | None = None
            for peer_uid, (fam, rot, pxyz, phalf) in zip(valid_peer_uids, valid_peers):
                z_top = _peer_support_surface_z(px, py, local_bot, fam, rot, pxyz, phalf)
                if z_top is not None:
                    if best_z is None or z_top > best_z:
                        best_z = z_top
                    if peer_uid is not None:
                        per_uid_rel.setdefault(peer_uid, []).append(rel_xy)
                        per_uid_z.setdefault(peer_uid, []).append(z_top)
            if best_z is not None:
                supported_rel.append(rel_xy)
                supported_z.append(best_z)
                if _origin_in_hull(supported_rel):
                    # Persist verified bearer height. Attribute supported_by_uid ONLY when a single
                    # peer independently spans the COM; otherwise retain collective support without a fake single UID.
                    solo_uids = [u for u, pts in per_uid_rel.items() if _origin_in_hull(pts)]
                    if solo_uids:
                        best_uid = max(solo_uids, key=lambda u: (len(per_uid_z[u]), float(np.median(per_uid_z[u]))))
                        peer_z = round(float(np.median(per_uid_z[best_uid])), 5)
                        row['supported_by_uid'] = best_uid
                    else:
                        peer_z = round(float(np.median(supported_z)), 5)
                        row.pop('supported_by_uid', None)
                    row.update(support_state='on_object', release_support_z_m=peer_z,
                               support_z_m=peer_z, support_source='bearer')
                    row.pop('unsupported_midair', None)
                    return
    row.update(unsupported_midair=True, release_xyz_m=list(xyz), release_support_z_m=round(support, 5),
               expected_drop_z_range_m=[round(support + half, 4), round(float(xyz[2]), 4)],
               pose_valid=False, quality='release_unverified', tracking='uncertain', released_unseen=True,
               support_state='in_air')
    row.pop('supported_by_uid', None)
    if recheck_support:
        row.pop('support_z_m', None)
        row.pop('support_source', None)
    if row.get('attachment', {}).get('state') == 'unresolved':
        row['identity_state'] = 'unresolved'

def reacquired(row, sid, *, floor=None):
    was_unsupported = bool(row.get('unsupported_midair'))
    on_bearer = bool(
        row.get('support_source') == 'bearer'
        and row.get('support_state') == 'on_object'
    )
    row['attachment'] = dict(row.get('attachment', {}), state='reacquired', reacquired_snapshot=sid)
    row.update(pose_source='vision', identity_state='observed', identity_verified_snapshot=sid)
    if row.get('xyz_m') is not None:
        row['pose_anchor_xyz_m'] = row['xyz_m']
    for key in ('held_by', 'unsupported_midair', 'released_unseen', 'pending_post_release_burst',
                'pending_burst_arm_pos', 'identity_limitation', 'candidates', 'release_support_z_m',
                'expected_drop_z_range_m', 'release_xyz_m', 'support_state_explicit'):
        row.pop(key, None)
    if on_bearer:
        return
    row.pop('supported_by_uid', None)
    if row.get('support_source') in ('bearer', 'reacquired_elevated'):
        row.pop('support_source', None)
    row.pop('support_z_m', None)
    if _finite_number(floor):
        bottom = None
        try:
            xyz = np.asarray(row.get('xyz_m'), float)
            size = np.asarray(row.get('size_m'), float)
            if (xyz.shape == size.shape == (3,) and np.isfinite(xyz).all()
                    and np.isfinite(size).all() and (size > 0).all()):
                bottom = float(xyz[2]) - half_height(row)
        except (KeyError, TypeError, ValueError):
            pass
        if _finite_number(bottom) and bottom > float(floor) + .015:
            row.update(support_state='on_object', support_z_m=round(bottom, 5),
                       support_source='reacquired_elevated')
            return
    if was_unsupported:
        row['support_state'] = 'dropped'
    elif row.get('support_state') in (None, 'in_air', 'on_object'):
        row['support_state'] = 'on_table'

def _record_candidate_transport(xyz, binding: dict) -> None:
    """Persist evidence of verified vertical lift or lateral transport while a candidate has contact + co-motion."""
    if binding.get('state') != 'candidate':
        return
    if not (binding.get('contact_observed') or binding.get('thin_contact_observed')):
        return
    if int(binding.get('motion_votes') or 0) < 1:
        return
    ref_pose = binding.get('reference_pose')
    if not (isinstance(ref_pose, (list, tuple)) and len(ref_pose) >= 3
            and all(isinstance(ref_pose[i], (list, tuple)) and len(ref_pose[i]) >= 4 for i in range(3))
            and isinstance(xyz, (list, tuple)) and len(xyz) >= 3):
        return
    if float(xyz[2]) - float(ref_pose[2][3]) > 0.015 + 1e-9:
        binding['ever_lifted'] = True
    if math.hypot(float(xyz[0]) - float(ref_pose[0][3]), float(xyz[1]) - float(ref_pose[1][3])) > 0.030 + 1e-9:
        binding['ever_transported'] = True


def _candidate_lifted(old: dict, binding: dict) -> bool:
    """True when a candidate attachment had real jaw contact + co-motion and lifted >15 mm or transported >30 mm."""
    if old.get('attachment', {}).get('state') != 'candidate':
        return False
    if not (binding.get('contact_observed') or binding.get('thin_contact_observed')):
        return False
    if int(binding.get('motion_votes') or 0) < 1:
        return False
    if binding.get('ever_lifted') or binding.get('ever_transported'):
        return True
    ref_pose = binding.get('reference_pose')
    xyz = old.get('xyz_m')
    if not (isinstance(ref_pose, (list, tuple)) and len(ref_pose) >= 3
            and all(isinstance(ref_pose[i], (list, tuple)) and len(ref_pose[i]) >= 4 for i in range(3))
            and isinstance(xyz, (list, tuple)) and len(xyz) >= 3):
        return False
    return (
        float(xyz[2]) - float(ref_pose[2][3]) > 0.015 + 1e-9
        or math.hypot(float(xyz[0]) - float(ref_pose[0][3]), float(xyz[1]) - float(ref_pose[1][3])) > 0.030 + 1e-9
    )

def predict(rows: dict, frame: dict, prior: dict | None, *, thin_grip: bool = False) -> dict:
    if prior is not None and tick(frame) <= tick(prior):
        return {uid:deepcopy(row) for uid,row in rows.items() if not row.get('merged_into')}
    predicted = {}
    arms = frame['public']['arms']
    for uid, old in rows.items():
        if old.get('merged_into'):
            continue
        row = dict(old)
        a = deepcopy(old.get('attachment', {}))
        # Existing published bindings migrate without changing the object UID.
        if not a and old.get('held_by') and prior and old['held_by'] in prior['public']['arms']:
            a = begin(old, old['held_by'], prior['public']['arms'][old['held_by']], prior, 'confirmed')
        side = a.get('arm')
        if side in arms and a.get('state') in ('candidate', 'confirmed', 'suspect'):
            arm = arms[side]
            before = (prior or {}).get('public', {}).get('arms', {}).get(side, arm)
            opening = arm.get('gripper_opening_m')
            target = arm.get('gripper_target_opening_m')
            if opening is not None:
                place(row, wrist(arm) @ a['T_gripper_object'], None if a['state'] == 'confirmed' else
                      old.get('pose_anchor_xyz_m', old['xyz_m']))
                row['pose_source'] = 'kinematic' if a['state'] == 'confirmed' else 'attachment_hypothesis'
                # Applied target distinguishes actuator slew from obstructed closure.
                applied = arm.get('gripper_applied_target_opening_m', target)
                command = max(target, applied) if target is not None and applied is not None else np.inf
                slew = abs(opening - before.get('gripper_opening_m', opening))
                min_gap = float(arm.get('min_opening_m') or .0008)
                obstructed = opening > command + .004 and slew < .003
                narrow = command <= min_gap+.0015 and min_gap+.0005 <= opening <= command+.004 and slew < .0015
                slip_threshold = min_gap + .0032
                if thin_grip and arm.get('gripper_in_close_deadband') is True and row.get('size_m'):
                    deadband_max = float(arm.get('gripper_deadband_max_m') or (min_gap + .0016))
                    if _thin_at_deadband(row, deadband_max):
                        narrow = command <= min_gap + .0015 and slew < .0015
                        slip_threshold = deadband_max + .0016
                    elif min(float(x) for x in row['size_m']) > deadband_max + .0035:
                        narrow = False
                        a.pop('thin_contact_observed', None)
                for prefix, contact in [('', obstructed), ('thin_', narrow)]:
                    if prefix and not thin_grip:
                        continue
                    key = prefix+'contact_frames'
                    a[key] = a.get(key, 0)+1 if contact else 0
                    if a[key] >= 2 or (not prefix and contact and prior and tick(frame)-tick(prior) >= 2):
                        a[prefix+'contact_observed'] = True
                        # Keep a confirmed grip's reference gap fixed across gradual slip.
                        if a['state'] != 'confirmed':
                            a['opening_m'] = opening
                old_target = before.get('gripper_target_opening_m', target)
                if target is not None and old_target is not None and abs(target-old_target) > .002:
                    a['release_requested'] = target > old_target
                action = frame.get('action') or {}
                explicit_release = action.get('action') == 'release' and side in (action.get('arms') or (action.get('arm', side),))
                if explicit_release and target is not None and target > min_gap + .002:
                    a['release_requested'] = True
                releasing = a.get('release_requested') and opening > a['opening_m'] + .003
                conflict = contact_conflict(arm, a)
                if (a['state'] == 'confirmed' and not a.get('release_requested') and target == old_target
                        and (arm.get('gripper_command') or 0) < .15 and slew >= .0019):
                    conflict = conflict or 'opening_drift'
                a['release_frames'] = a.get('release_frames', 0) + 1 if releasing else 0
                empty_margin = .0005 if thin_grip else .0012
                passive_slip = (not a.get('release_requested') and float(a.get('opening_m') or 0.) >= slip_threshold
                                and command <= min_gap+.0015 and opening <= min_gap+empty_margin)
                released = explicit_release and (a.get('release_requested') or opening > a['opening_m'] + .003)
                if conflict in ('wedged_zero_travel', 'opening_drift', 'relative_pose_drift') and not (passive_slip or released):
                    a.update(state='unresolved', contact_conflict=conflict)
                    row.pop('held_by', None)
                    row.update(pose_valid=False, pose_source='attachment_hypothesis')
                elif released or conflict or a['release_frames'] >= 2 or passive_slip:
                    if conflict or passive_slip:
                        a['contact_conflict'] = conflict or 'slip_detected'
                    if a['state'] != 'confirmed':
                        if not _candidate_lifted(old, a):
                            restore(row, a)
                        else:
                            # H6-4 & L7-2: Preserve last credible carried pose safely (without failing on explicit None fields).
                            row['xyz_m'] = deepcopy(old['xyz_m'])
                            if 'quaternion_wxyz' in old:
                                row['quaternion_wxyz'] = deepcopy(old['quaternion_wxyz'])
                            if 'pose_anchor_xyz_m' in old:
                                row['pose_anchor_xyz_m'] = deepcopy(old['pose_anchor_xyz_m'])
                    a.update(state='released', release_step=tick(frame), release_snapshot=frame['sid'])
                    row.pop('held_by', None)
                    passive_slip = passive_slip or conflict == 'closed_empty'
                    if passive_slip:
                        a['slip_detected'] = True
                    row.update(pose_valid=False, pose_source='slip_loss' if passive_slip else 'release_prediction',
                               quality='release_unverified', pose_rejection=['slip_detected' if passive_slip else 'release_unverified'])
                elif a['state'] == 'candidate' and tick(frame) - a['start_step'] > 75:
                    restore(row, a)
                    a['state'] = 'unresolved'
                    row.update(pose_valid=False, pose_source='last_observation')
                else:
                    # Only persist newly projected transport while contact & co-motion remain credible (never on release/conflict).
                    _record_candidate_transport(old.get('xyz_m'), a)
                    _record_candidate_transport(row.get('xyz_m'), a)
            else:
                place(row, wrist(arm) @ a['T_gripper_object'], None if a['state'] == 'confirmed' else
                      old.get('pose_anchor_xyz_m', old['xyz_m']))
                row['pose_source'] = 'kinematic' if a['state'] == 'confirmed' else 'attachment_hypothesis'
                min_gap = float(arm.get('min_opening_m') or .0008)
                old_target = before.get('gripper_target_opening_m', target)
                if target is not None and old_target is not None and abs(target - old_target) > .002:
                    a['release_requested'] = target > old_target
                action = frame.get('action') or {}
                explicit_release = action.get('action') == 'release' and side in (action.get('arms') or (action.get('arm', side),))
                if explicit_release and target is not None and target > min_gap + .002:
                    a['release_requested'] = True
                conflict = contact_conflict(arm, a)
                released = (
                    (explicit_release and (target is None or target > min_gap + .002))
                    or (bool(a.get('release_requested')) and target is not None and target > min_gap + .002)
                )
                if conflict in ('relative_pose_drift', 'wedged_zero_travel') and not released:
                    a.update(state='unresolved', contact_conflict=conflict)
                    row.pop('held_by', None)
                    row.update(pose_valid=False, pose_source='attachment_hypothesis')
                elif released or conflict:
                    if conflict:
                        a['contact_conflict'] = conflict
                    if a['state'] != 'confirmed':
                        if not _candidate_lifted(old, a):
                            restore(row, a)
                        else:
                            # H6-4 & L7-2: Preserve last credible carried pose safely (without failing on explicit None fields).
                            row['xyz_m'] = deepcopy(old['xyz_m'])
                            if 'quaternion_wxyz' in old:
                                row['quaternion_wxyz'] = deepcopy(old['quaternion_wxyz'])
                            if 'pose_anchor_xyz_m' in old:
                                row['pose_anchor_xyz_m'] = deepcopy(old['pose_anchor_xyz_m'])
                    a.update(state='released', release_step=tick(frame), release_snapshot=frame['sid'])
                    row.pop('held_by', None)
                    row.update(pose_valid=False, pose_source='release_prediction',
                               quality='release_unverified', pose_rejection=['release_unverified'])
                elif a['state'] == 'candidate' and tick(frame) - a['start_step'] > 75:
                    restore(row, a)
                    a['state'] = 'unresolved'
                    row.update(pose_valid=False, pose_source='last_observation')
                else:
                    _record_candidate_transport(old.get('xyz_m'), a)
                    _record_candidate_transport(row.get('xyz_m'), a)
        if a:
            row['attachment'] = a
            if (a['state'] in ('released', 'unresolved')
                    and (old.get('held_by') or old.get('attachment', {}).get('state') in ('confirmed', 'suspect')
                         or _candidate_lifted(old, a))):
                mark_unsupported(row, frame, rows)
        predicted[uid] = row
    if prior is None or (frame.get('action') or {}).get('execution_status', 'completed') not in ('completed', 'partial'):
        return predicted
    for side, arm in arms.items():
        before = prior['public']['arms'].get(side, {})
        opening, target = arm.get('gripper_opening_m'), arm.get('gripper_target_opening_m')
        if target is None or contact_conflict(arm, {}) or any(r.get('held_by') == side for r in predicted.values()):
            continue
        old_target = before.get('gripper_target_opening_m', target)
        min_gap = float(arm.get('min_opening_m') or 0.0008)
        prev_opening = before.get('gripper_opening_m', opening) if opening is not None else None
        if opening is not None:
            closing = ((target < opening-.004 and (target < old_target-.002 or opening < prev_opening-.001))
                       or (target < old_target-.002 and opening < prev_opening-.003 and opening >= min_gap+.0005))
        else:
            action = frame.get('action') or {}
            explicit_grasp = action.get('action') == 'grasp' and side in (action.get('arms') or (action.get('arm', side),))
            closing = (
                (old_target is not None and target < old_target - .002)
                or (explicit_grasp and target <= min_gap + .002)
            )
        for uid, row in predicted.items():
            a = row.get('attachment', {})
            if row.get('held_by') or a.get('state') in ('candidate', 'confirmed', 'suspect'):
                continue
            settled_reacquire = (
                opening is not None
                and a.get('state') == 'unresolved'
                and a.get('arm') == side
                and a.get('contact_conflict') in ('opening_drift', 'possible_slip', 'relative_pose_drift')
                and not a.get('release_requested')
                and (arm.get('gripper_command') or 0) < .15
                and opening >= min_gap + .0035
                and abs(opening - prev_opening) < .0015
            )
            if a.get('state') in ('released', 'reacquired', 'unresolved') and not settled_reacquire and (not closing or old_target == target and a.get('contact_conflict')):
                continue
            if 'size_m' not in row or row.get('admission', {}).get('state') == 'rejected' or object_kind(row.get('label', '')) == 'robot':
                continue
            last_seen = row.get('last_seen_step')
            approaching_same = (a.get('state') == 'approaching' and a.get('arm') == side
                                and tick(frame) - a.get('start_step', tick(frame)) <= 32)
            recent = settled_reacquire or approaching_same or row.get('visible_cameras') or last_seen is not None and tick(frame)-last_seen <= 32
            if not recent or gap(row, arm) > .025:
                if a.get('state') == 'approaching' and a.get('arm') == side:
                    row.pop('attachment', None)
                continue
            # Proximity alone cannot confirm a grasp.
            thin_close = (thin_grip and arm.get('gripper_in_close_deadband') is True
                          and target <= min_gap + .0015 and opening is not None and prev_opening > opening + .003
                          and _thin_at_deadband(row, float(arm.get('gripper_deadband_max_m') or (min_gap + .0016))))
            if closing or settled_reacquire or thin_close:
                if opening is not None:
                    maximum = arm.get('max_opening_m')
                    if closing and maximum and prev_opening >= .85*maximum and prev_opening-opening < .0015:
                        continue
                row['attachment'] = begin(row, side, arm, frame, 'candidate')
                if settled_reacquire:
                    row.pop('unsupported_midair', None)
                    row.pop('released_unseen', None)
                    sup_z = release_support(row, frame)
                    if (sup_z is not None and 'xyz_m' in row and 'size_m' in row
                            and float(row['xyz_m'][2]) - half_height(row) > sup_z + .03):
                        row['attachment']['midair_reference'] = True
                row.update(pose_source='attachment_hypothesis', identity_state='retained')
            elif opening is not None and target >= opening - .004:
                row['attachment'] = begin(row, side, arm, frame, 'approaching')
            elif opening is None and target > min_gap + .004:
                row['attachment'] = begin(row, side, arm, frame, 'approaching')
    return predicted

def restore(row, a):
    place(row, np.asarray(a['reference_pose']), a.get('reference_anchor'))

def reference(row: dict) -> dict | None:
    a = row.get('attachment', {})
    if a.get('state') not in ('candidate', 'confirmed', 'suspect'):
        return None
    result = dict(row)
    restore(result, a)
    return result

def interior_feature(row, rows, arm):
    size = np.asarray(row['size_m'])
    if row.get('asset', {}).get('status') == 'supported' or size[2] > .25*min(size[:2]):
        return False
    for parent in rows.values():
        if parent.get('attachment', {}).get('arm') == arm and 'size_m' in parent:
            base = pose(reference(parent) or parent)
            local = abs((row['xyz_m'] - base[:3,3]) @ base[:3,:3])
            extent = abs(base[:3,:3].T @ pose(row)[:3,:3]) @ size
            width, depth, height = parent['size_m']
            if (max(size) < .5*min(width,depth) and 2*local[2] <= height + 1e-6
                    and np.all(2*local[:2]+extent[:2] < [width,depth])):
                return True
    return False

def observe(rows: dict, frame: dict, masks: dict, robot: dict, *, robust=False, thin_grip: bool = False) -> None:
    """Consume only current measured masks; compare both causal hypotheses."""
    contenders = {}
    for uid, row in rows.items():
        a = row.get('attachment', {})
        if a.get('state') not in ('candidate', 'confirmed', 'suspect', 'released'):
            continue
        if a.get('last_evidence_snapshot') == frame['sid'] or a.get('last_evidence_step') == tick(frame):
            continue
        a.update(last_evidence_snapshot=frame['sid'], last_evidence_step=tick(frame))
        if a['state'] == 'released':
            continue  # A successful visual pose fit below completes reacquisition.
        stationary = reference(row)
        motion = float(np.linalg.norm(pose(row)[:3, 3] - np.asarray(a['reference_pose'])[:3, 3]))
        rotation = Rotation.from_matrix(pose(row)[:3, :3] @ np.asarray(a['reference_pose'])[:3, :3].T).magnitude()
        scores = []
        cameras = {}
        for name, mask in masks.get(uid, {}).items():
            camera = frame['public']['cameras'][name]
            carried = silhouette(row, camera) & ~robot[name]
            static = silhouette(stationary, camera) & ~robot[name]
            if not carried.any() and not static.any():
                continue
            scores.append((overlap(carried, mask), overlap(static, mask)))
            cameras[name] = dict(carried=round(scores[-1][0],3),stationary=round(scores[-1][1],3))
        positive = -1.
        if not scores and robust and a['state'] == 'confirmed':
            a['conflicts'] = 0
        if scores:
            positive = max((c - s for c, s in scores if c >= .25), default=-1.)
            negative = max((s - c for c, s in scores if s >= .25), default=-1.)
            a['visual_scores'] = dict(carried=round(max(c for c, _ in scores), 3),
                                     stationary=round(max(s for _, s in scores), 3))
            a['visual_cameras'] = cameras
            discriminating = motion >= .008 or rotation >= .12
            if discriminating and positive >= .12 and negative >= .12:
                # Defer conflicting views until more evidence arrives.
                a.update(motion_votes=0, conflicts=0, visual_status='conflicting_views')
            elif discriminating and positive >= .12:
                votes = a.get('motion_votes', 0) if tick(frame)-a.get('last_motion_step',tick(frame)) <= 40 else 0
                a.update(motion_votes=votes+1,last_motion_step=tick(frame),visual_status='carried')
                a['conflicts'] = 0
                a['midair_drift_skips'] = 0
                if motion >= .06:
                    a.pop('midair_reference', None)
            elif discriminating and negative >= .12:
                a['motion_votes'] = 0
                # Weak or partial silhouettes can disagree with a valid held pose.
                # For a mid-air reacquired hold rotating in place, suppress at most 2 isolated
                # ambiguous single-view disagreements while measured jaws stay closed and carried
                # still substantially overlaps; strong/repeated/multiview/translated-away evidence
                # still accumulates conflicts.
                arm_st = (frame.get('public') or {}).get('arms', {}).get(a.get('arm')) or {}
                jaw_cmd = arm_st.get('gripper_command')
                jaw_open = arm_st.get('gripper_opening_m')
                jaw_min = arm_st.get('min_opening_m') or .0008
                jaw_closed_holding = (
                    not a.get('release_requested')
                    and isinstance(jaw_cmd, (int, float)) and not isinstance(jaw_cmd, bool) and jaw_cmd < .15
                    and isinstance(jaw_open, (int, float)) and not isinstance(jaw_open, bool)
                    and jaw_open >= jaw_min + .003
                )
                c_max = max(c for c, _ in scores)
                s_max = max(s for _, s in scores)
                in_place_single_drift = (
                    robust and a['state'] == 'confirmed' and a.get('midair_reference')
                    and a.get('midair_drift_skips', 0) < 2
                    and len(scores) == 1 and motion < .05 and jaw_closed_holding
                    and c_max >= .30 and (s_max - c_max) < .60
                )
                if in_place_single_drift:
                    a['midair_drift_skips'] = a.get('midair_drift_skips', 0) + 1
                    a['visual_status'] = 'carried_drift'
                else:
                    # A previously confirmed hold needs affirmative stationary evidence.
                    conflict = not robust or a['state'] != 'confirmed' or any(s >= .5 and s-c >= .2 for c, s in scores)
                    a['conflicts'] = a.get('conflicts', 0) + 1 if conflict else 0
                    a['visual_status'] = 'stationary'
            elif discriminating and max(c for c, _ in scores) < .2:
                if robust and a['state'] == 'confirmed' and not a.get('midair_reference'):
                    a['conflicts'] = 0
                else:
                    a['conflicts'] = a.get('conflicts', 0) + 1
        vsc = _visual_scores(a) or {}
        vis_margin = vsc.get('carried', 0.0) - vsc.get('stationary', 0.0)
        last_ms = a.get('last_motion_step')
        fresh_ms = isinstance(last_ms, (int, float)) and 0 <= tick(frame) - last_ms <= 40
        votes = a.get('motion_votes', 0)
        carried = motion >= .015 and not a.get('conflicts') and vsc.get('carried', 0.) >= .35
        strong_comotion = carried and fresh_ms and votes and vis_margin >= .20 and a.get('contact_observed')
        thin_confirmed = carried and thin_grip and a.get('thin_contact_observed') and votes >= 2
        arm_state = (frame.get('public') or {}).get('arms', {}).get(a.get('arm')) or {}
        unmeasured_jaw = a.get('opening_m') is None and arm_state.get('gripper_opening_m') is None
        visual_comotion_confirmed = (
            unmeasured_jaw and carried and fresh_ms and votes >= 2 and vis_margin >= .20
        )
        if not scores and not strong_comotion:
            continue
        if a.get('conflicts', 0) >= 2:
            confirmed = a['state'] == 'confirmed'
            a['state'] = 'unresolved' if a['state'] == 'candidate' else 'suspect'
            row.pop('held_by', None)
            row.update(pose_valid=False, pose_source='attachment_hypothesis', identity_state='unresolved')
            if confirmed:
                mark_unsupported(row, frame, rows)
            if row.get('unsupported_midair'):
                a['state'] = 'unresolved'
            else:
                restore(row, a)
        elif (
            strong_comotion
            or thin_confirmed
            or visual_comotion_confirmed
            or a.get('contact_observed') and votes >= 2
        ) and a['state'] != 'confirmed':
            if thin_confirmed and not a.get('contact_observed'):
                a.update(contact_observed=True, contact_basis='thin_gap_comotion')
            elif visual_comotion_confirmed and not a.get('contact_observed'):
                a.update(contact_observed=True, contact_basis='visual_comotion')
            if not interior_feature(stationary, rows, a['arm']):
                contenders.setdefault(a['arm'], []).append((positive if scores else vis_margin, uid))
    for side, candidates in contenders.items():
        if any(r.get('held_by') == side for r in rows.values()):
            continue
        candidates.sort(reverse=True)
        if len(candidates) > 1 and candidates[0][0] - candidates[1][0] < .15:
            continue
        uid = candidates[0][1]
        row = rows[uid]
        binding = row['attachment']
        binding.update(state='confirmed', confirmed_snapshot=frame['sid'], confirmed_step=tick(frame))
        binding['correction_anchor'] = deepcopy(binding['T_gripper_object'])
        for key in ('measured_drift', 'contact_conflict', 'disputed_snapshot'):
            binding.pop(key, None)
        row.update(held_by=side, pose_source='kinematic', identity_state='observed', pose_anchor_xyz_m=row['xyz_m'])
    # The gripper transform remains available for the next prediction, even on a tie or a missed frame.
    held_arms = {r.get('held_by') for r in rows.values()}
    for row in rows.values():
        a = row.get('attachment', {})
        if a.get('state') in ('candidate', 'suspect'):
            restore(row, a)
            if a['arm'] in held_arms:
                a['state'] = 'unresolved'

def has_slip_evidence(binding: dict) -> bool:
    scores = _visual_scores(binding)
    if scores is None:
        return True
    carried = scores.get('carried')
    return bool(binding.get('conflicts') or binding.get('contact_conflict') or binding.get('slip_detected')
                or binding.get('visual_status') in ('stationary', 'conflicting_views')
                or (carried is not None and carried < .20)
                or (scores.get('stationary') or 0.) > (carried or 0.) + .05)


def resting_lift_unmeasured(row: dict, frame: dict) -> bool:
    """True when a single-view resting-Z fit cannot measure a candidate lift."""
    a = row.get('attachment', {})
    if (a.get('state') != 'candidate' or not row.get('pose_resting_constrained')
            or row.get('quality') not in (None, 'coarse')):
        return False
    arm = (frame.get('public') or {}).get('arms', {}).get(a.get('arm'))
    if arm is None or has_slip_evidence(a) or len(row.get('visible_cameras') or ()) >= 2:
        return False
    if a.get('opening_m') is not None and arm.get('gripper_opening_m') is not None:
        if abs(a['opening_m'] - arm['gripper_opening_m']) > .0012 or contact_conflict(arm, {}):
            return False
    anchor = a.get('correction_anchor', a.get('T_gripper_object'))
    if anchor is None:
        return False
    predicted, observed = wrist(arm) @ np.asarray(anchor), pose(row)
    delta = predicted[:3, 3] - observed[:3, 3]
    return (abs(delta[2]) >= .005 and np.linalg.norm(delta[:2]) < .008
            and relative_drift(predicted, observed)['rel_rot_drift_deg'] <= MAX_REFIT_ROTATION_DEG)


def coarse_single_view_constant_grip(row: dict, arm: dict, drift: dict | None = None) -> bool:
    """Discount noisy refits when a constant grip supports one or edge-clipped views."""
    visible = row.get('visible_cameras') or ()
    if not ((row.get('quality') == 'coarse' and len(visible) == 1) or row.get('edge_censored')):
        return False
    binding = row.get('attachment') or {}
    if (binding.get('release_requested') or binding.get('contact_conflict')
            or row.get('contact_conflict') or row.get('visual_status') == 'stationary'
            or binding.get('visual_status') == 'stationary' or has_slip_evidence(binding)):
        return False
    if drift is None:
        drift = binding.get('measured_drift', {})
    if not isinstance(drift, dict):
        return False
    displacement = drift.get('rel_pos_drift_m', 0.)
    angle = drift.get('rel_rot_drift_deg', 0.)
    baseline, current = binding.get('opening_m'), arm.get('gripper_opening_m')
    minimum = arm.get('min_opening_m', .0008)
    if not all(_finite_number(v) for v in (baseline, current, minimum, displacement, angle)):
        return False
    return bool(0 <= displacement < .030 and 0 <= angle <= MAX_REFIT_ROTATION_DEG
                and min(baseline, current) > minimum + .003 and abs(current - baseline) <= .0012
                and not contact_conflict(arm, {}))


def correct(row: dict, frame: dict, *, require_identity=False) -> None:
    """Update a relative pose only after a bounded, accepted visual correction."""
    a = row.get('attachment', {})
    if not row.get('pose_valid') or row.get('measurement_snapshot') != frame['sid']:
        return
    if (require_identity and a.get('state') in ('confirmed', 'released')
            and row.get('identity_verified_snapshot') != frame['sid']):
        return
    if a.get('state') in ('candidate', 'confirmed') and a['arm'] in frame['public']['arms']:
        arm = frame['public']['arms'][a['arm']]
        if resting_lift_unmeasured(row, frame):
            return
        relative = np.linalg.inv(wrist(arm)) @ pose(row)
        anchor = np.asarray(a.get('correction_anchor', a['T_gripper_object']))
        drift = relative_drift(relative, anchor)
        if coarse_single_view_constant_grip(row, arm, drift):
            if a['state'] == 'confirmed':
                place(row, wrist(arm) @ a['T_gripper_object'])
                row['pose_source'] = 'kinematic'
            return
        a['measured_drift'] = drift
        if a['state'] == 'confirmed':
            if a.get('contact_conflict') == 'relative_pose_drift' and a.get('disputed_snapshot') != frame['sid']:
                if row.get('identity_verified_snapshot') != frame['sid']:
                    return
                a.pop('contact_conflict')
            if conflict := contact_conflict(arm, a):
                a.update(contact_conflict=conflict, disputed_snapshot=frame['sid'])
                row.update(pose_valid=False, pose_rejection=[conflict], pose_source='attachment_hypothesis')
                return
            a['T_gripper_object'] = relative.tolist()
            row['pose_source'] = 'fused'
    elif a.get('state') == 'released' or row.get('unsupported_midair'):
        reacquired(row, frame['sid'], floor=floor_z(frame))
