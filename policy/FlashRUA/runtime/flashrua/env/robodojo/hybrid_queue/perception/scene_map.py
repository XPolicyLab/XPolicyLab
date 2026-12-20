"""Persistent Voxel-Hashed Metric 3D Scene Map & Obstacle/Payload Clearance Checker.

Pure RGB-only (zero simulator ground truth): fuses metric camera-Z depth maps from
calibrated ``cam_head`` and moving wrist cameras (MoGe-3 ViT-G / FoundationStereo /
tabletop-calibrated Depth-Anything-V2) into a shared world-frame 3D surfel map.

Capabilities:
  1. 3 mm voxel-hashed inverse-variance 3D surfel fusion (w = 1 / sigma^2) with
     robot self-link AABB exclusion and free-space ray eviction for dynamic objects.
  2. Exact metric region measurement (``query_region``): z_top, z_p90, XY bbox & centroid.
  3. Hollow container opening/rim detector (``query_opening``): finds exact rim Z and
     opening center (cx, cy) for mugs, cups, bowls, vases, pen holders, and slots.
  4. Swept-path 3D obstacle & held-payload clearance check (``check_clearance``) via
     ``scipy.spatial.cKDTree`` at 0 simulator steps before arm motion.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np
from scipy.spatial import cKDTree

TABLE_Z_DEFAULT = 0.765


class MetricSceneMap:
    """Voxel-hashed metric 3D surfel map in RoboDojo world coordinates."""

    def __init__(
        self,
        voxel_size_m: float = 0.003,
        table_z: float = TABLE_Z_DEFAULT,
        ws_bounds: tuple[float, float, float, float, float, float] = (-0.70, 0.70, -0.50, 0.50, 0.752, 1.32),
    ) -> None:
        self.voxel_size = float(voxel_size_m)
        self.inv_voxel = 1.0 / self.voxel_size
        self.table_z = float(table_z)
        self.ws_bounds = ws_bounds
        # key (ix, iy, iz) -> [wx, wy, wz, weight, last_step, count]
        self._voxels: dict[tuple[int, int, int], list[float]] = {}
        self._tree_dirty: bool = True
        self._cached_pts: Optional[np.ndarray] = None
        self._cached_tree: Optional[cKDTree] = None
        self._cached_min_z: float = -1.0
        self.fused_frames: int = 0
        self.last_step: int = -1

    def clear(self) -> None:
        self._voxels.clear()
        self._tree_dirty = True
        self._cached_pts = None
        self._cached_tree = None
        self.fused_frames = 0
        self.last_step = -1

    def __len__(self) -> int:
        return len(self._voxels)

    def _evict_freed_voxels(
        self,
        depth_z: np.ndarray,
        K: np.ndarray,
        T_world_cam: np.ndarray,
        step: int,
        margin_m: float = 0.042,
    ) -> int:
        """Carve older voxels that lie strictly in front of newly observed deeper surfaces."""
        if not self._voxels:
            return 0
        H, W = depth_z.shape[:2]
        R_wc = T_world_cam[:3, :3]
        t_wc = T_world_cam[:3, 3]
        R_cw = R_wc.T
        t_cw = -R_cw @ t_wc

        keys = list(self._voxels.keys())
        pts = np.array([[v[0], v[1], v[2]] for v in self._voxels.values()], dtype=np.float64)
        steps = np.array([v[4] for v in self._voxels.values()], dtype=np.float64)
        # Only carve voxels strictly older than current step and well above low tabletop trays/bowls
        cand_mask = (steps < float(step)) & (pts[:, 2] > self.table_z + 0.022)
        if not np.any(cand_mask):
            return 0

        cand_idx = np.nonzero(cand_mask)[0]
        p_cam = (pts[cand_idx] @ R_cw.T) + t_cw[None, :]
        zc = p_cam[:, 2]
        in_front = zc > 0.08
        if not np.any(in_front):
            return 0
        cand_idx = cand_idx[in_front]
        p_cam = p_cam[in_front]
        zc = zc[in_front]

        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        u = np.rint(fx * (p_cam[:, 0] / zc) + cx).astype(np.int64)
        v = np.rint(fy * (p_cam[:, 1] / zc) + cy).astype(np.int64)
        in_img = (u >= 2) & (u < W - 2) & (v >= 2) & (v < H - 2)
        if not np.any(in_img):
            return 0
        cand_idx = cand_idx[in_img]
        u = u[in_img]
        v = v[in_img]
        zc = zc[in_img]

        obs_z = depth_z[v, u]
        carved = np.isfinite(obs_z) & (obs_z > 0.08) & (zc + margin_m < obs_z)
        removed = 0
        for idx in cand_idx[carved]:
            self._voxels.pop(keys[int(idx)], None)
            removed += 1
        if removed:
            self._tree_dirty = True
        return removed

    def fuse_depth_frame(
        self,
        depth_z: np.ndarray,
        K: np.ndarray,
        T_world_cam: np.ndarray,
        *,
        step: int = 0,
        sigma_m: float = 0.008,
        robot_excl_boxes: Optional[Sequence[tuple[Sequence[float], Sequence[float]]]] = None,
        stride: int = 2,
        carve_free_space: bool = True,
    ) -> dict[str, int]:
        """Fuse a calibrated camera-Z depth map (H, W) into the 3D world surfel map."""
        d = np.asarray(depth_z, dtype=np.float64)
        if d.ndim != 2 or d.size == 0:
            return {"added": 0, "updated": 0, "carved": 0, "total_voxels": len(self._voxels)}
        H, W = d.shape
        K = np.asarray(K, dtype=np.float64)
        T = np.asarray(T_world_cam, dtype=np.float64)

        carved = 0
        if carve_free_space and self.fused_frames > 0 and step > self.last_step:
            carved = self._evict_freed_voxels(d, K, T, step=step)

        st = max(1, int(stride))
        ys = np.arange(0, H, st, dtype=np.float64)
        xs = np.arange(0, W, st, dtype=np.float64)
        uu, vv = np.meshgrid(xs, ys)
        zz = d[::st, ::st]
        valid = np.isfinite(zz) & (zz > 0.06) & (zz < 2.2)
        if not np.any(valid):
            return {"added": 0, "updated": 0, "carved": carved, "total_voxels": len(self._voxels)}

        u_v = uu[valid]
        v_v = vv[valid]
        z_v = zz[valid]
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        x_c = (u_v - cx) * z_v / fx
        y_c = (v_v - cy) * z_v / fy
        pts_c = np.stack([x_c, y_c, z_v], axis=1)
        pts_w = (pts_c @ T[:3, :3].T) + T[:3, 3][None, :]

        xmin, xmax, ymin, ymax, zmin, zmax = self.ws_bounds
        keep = (
            (pts_w[:, 0] >= xmin) & (pts_w[:, 0] <= xmax)
            & (pts_w[:, 1] >= ymin) & (pts_w[:, 1] <= ymax)
            & (pts_w[:, 2] >= zmin) & (pts_w[:, 2] <= zmax)
        )
        if not np.any(keep):
            return {"added": 0, "updated": 0, "carved": carved, "total_voxels": len(self._voxels)}
        pts_w = pts_w[keep]

        # Exclude robot arm/gripper self-links via AABBs in world frame
        if robot_excl_boxes:
            not_robot = np.ones(len(pts_w), dtype=bool)
            for bmin, bmax in robot_excl_boxes:
                inside = (
                    (pts_w[:, 0] >= bmin[0]) & (pts_w[:, 0] <= bmax[0])
                    & (pts_w[:, 1] >= bmin[1]) & (pts_w[:, 1] <= bmax[1])
                    & (pts_w[:, 2] >= bmin[2]) & (pts_w[:, 2] <= bmax[2])
                )
                not_robot &= ~inside
            pts_w = pts_w[not_robot]
            if len(pts_w) == 0:
                return {"added": 0, "updated": 0, "carved": carved, "total_voxels": len(self._voxels)}

        # Quantize to voxel grid and deduplicate per-frame before fusing
        iv = np.floor(pts_w * self.inv_voxel).astype(np.int64)
        w_new = 1.0 / max(1e-6, float(sigma_m) ** 2)
        added = 0
        updated = 0
        f_step = float(step)
        # Fast unique aggregation within this frame
        keys_1d = (iv[:, 0] + 10000) * 400000000 + (iv[:, 1] + 10000) * 20000 + (iv[:, 2] + 10000)
        uniq_keys, first_idx = np.unique(keys_1d, return_index=True)
        pts_u = pts_w[first_idx]
        iv_u = iv[first_idx]
        for k_row, p_row in zip(iv_u.tolist(), pts_u.tolist()):
            k = (k_row[0], k_row[1], k_row[2])
            cur = self._voxels.get(k)
            if cur is None:
                self._voxels[k] = [p_row[0], p_row[1], p_row[2], w_new, f_step, 1.0]
                added += 1
            else:
                # Favor newer measurement if step advanced, else inverse-variance fuse
                w_old = cur[3] * (0.45 if f_step > cur[4] else 1.0)
                w_tot = min(w_old + w_new, w_new * 12.0)
                a = w_new / max(w_old + w_new, 1e-9)
                cur[0] = cur[0] * (1.0 - a) + p_row[0] * a
                cur[1] = cur[1] * (1.0 - a) + p_row[1] * a
                cur[2] = cur[2] * (1.0 - a) + p_row[2] * a
                cur[3] = w_tot
                cur[4] = max(cur[4], f_step)
                cur[5] += 1.0
                updated += 1

        self.fused_frames += 1
        self.last_step = max(self.last_step, int(step))
        self._tree_dirty = True
        return {"added": added, "updated": updated, "carved": carved, "total_voxels": len(self._voxels)}

    def points_above(self, z_min: float = 0.775) -> np.ndarray:
        if not self._voxels:
            return np.zeros((0, 3), dtype=np.float64)
        arr = np.array([[v[0], v[1], v[2]] for v in self._voxels.values()], dtype=np.float64)
        return arr[arr[:, 2] >= float(z_min)]

    def _get_tree(self, min_z: float) -> tuple[Optional[np.ndarray], Optional[cKDTree]]:
        if not self._tree_dirty and self._cached_tree is not None and abs(self._cached_min_z - min_z) < 1e-6:
            return self._cached_pts, self._cached_tree
        pts = self.points_above(min_z)
        self._cached_pts = pts
        self._cached_min_z = float(min_z)
        self._cached_tree = cKDTree(pts) if len(pts) > 0 else None
        self._tree_dirty = False
        return self._cached_pts, self._cached_tree

    def query_region(
        self,
        cx: float,
        cy: float,
        *,
        radius: float = 0.08,
        z_min: Optional[float] = None,
        z_max: float = 1.28,
    ) -> dict[str, Any]:
        """Measure exact 3D metric geometry of surfels inside a vertical cylinder around (cx, cy)."""
        z_lo = (self.table_z + 0.008) if z_min is None else float(z_min)
        pts = self.points_above(z_lo)
        if len(pts) == 0:
            return {"ok": False, "n_pts": 0, "detail": "empty_map"}
        d_xy = np.hypot(pts[:, 0] - float(cx), pts[:, 1] - float(cy))
        m = (d_xy <= float(radius)) & (pts[:, 2] <= float(z_max))
        sub = pts[m]
        if len(sub) < 4:
            return {"ok": False, "n_pts": int(len(sub)), "detail": "no_surfels_in_region"}
        z_vals = sub[:, 2]
        z_top = float(np.percentile(z_vals, 98))
        z_p90 = float(np.percentile(z_vals, 90))
        z_med = float(np.median(z_vals))
        bmin = sub.min(axis=0)
        bmax = sub.max(axis=0)
        # Centroid of upper-half surfels (robust against tabletop apron)
        top_sub = sub[z_vals >= max(z_lo, z_top - 0.035)]
        cent = top_sub.mean(axis=0) if len(top_sub) >= 3 else sub.mean(axis=0)
        out: dict[str, Any] = {
            "ok": True,
            "n_pts": int(len(sub)),
            "z_top": round(z_top, 4),
            "z_p90": round(z_p90, 4),
            "z_median": round(z_med, 4),
            "height_above_table_m": round(max(0.0, z_top - self.table_z), 4),
            "centroid_xyz": [round(float(cent[0]), 4), round(float(cent[1]), 4), round(float(cent[2]), 4)],
            "bbox_min": [round(float(v), 4) for v in bmin],
            "bbox_max": [round(float(v), 4) for v in bmax],
            "xy_span_m": [round(float(bmax[0] - bmin[0]), 4), round(float(bmax[1] - bmin[1]), 4)],
        }
        # Generic 2D/3D PCA principal-axis geometry (oriented dimensions, grasp axis, upright tilt)
        if len(sub) >= 6:
            c_xy = sub[:, :2] - sub[:, :2].mean(axis=0, keepdims=True)
            cov_xy = (c_xy.T @ c_xy) / max(1, len(sub) - 1)
            eigvals_xy, eigvecs_xy = np.linalg.eigh(cov_xy)
            v_maj = eigvecs_xy[:, 1]
            v_min = eigvecs_xy[:, 0]
            proj_maj = c_xy @ v_maj
            proj_min = c_xy @ v_min
            maj_span = float(np.percentile(proj_maj, 98) - np.percentile(proj_maj, 2))
            min_span = float(np.percentile(proj_min, 98) - np.percentile(proj_min, 2))
            p_yaw = math.degrees(math.atan2(float(v_maj[1]), float(v_maj[0])))
            while p_yaw > 90.0:
                p_yaw -= 180.0
            while p_yaw <= -90.0:
                p_yaw += 180.0
            g_yaw = p_yaw + 90.0
            if g_yaw > 90.0:
                g_yaw -= 180.0
            c_3d = sub - sub.mean(axis=0, keepdims=True)
            cov_3d = (c_3d.T @ c_3d) / max(1, len(sub) - 1)
            _, eigvecs_3d = np.linalg.eigh(cov_3d)
            v3_maj = eigvecs_3d[:, 2]
            tilt_deg = math.degrees(math.acos(min(1.0, max(0.0, abs(float(v3_maj[2]))))))
            out["principal_yaw_deg"] = round(p_yaw, 1)
            out["grasp_yaw_deg"] = round(g_yaw, 1)
            out["oriented_xy_span_m"] = [round(maj_span, 4), round(min_span, 4)]
            out["aspect_xy"] = round(maj_span / max(min_span, 1e-4), 2)
            out["tilt_from_vertical_deg"] = round(tilt_deg, 1)
        return out

    def query_opening(
        self,
        cx: float,
        cy: float,
        *,
        radius: float = 0.075,
        rim_band_m: float = 0.018,
    ) -> dict[str, Any]:
        """Find exact rim height and opening center of a cup/mug/vase/bowl/holder from 3D surfels."""
        reg = self.query_region(cx, cy, radius=radius)
        if not reg.get("ok"):
            return reg
        pts = self.points_above(self.table_z + 0.012)
        d_xy = np.hypot(pts[:, 0] - float(cx), pts[:, 1] - float(cy))
        sub = pts[d_xy <= float(radius)]
        z_top = float(reg["z_top"])
        rim = sub[sub[:, 2] >= z_top - float(rim_band_m)]
        if len(rim) < 6:
            return {
                "ok": True,
                "opening_xyz": [reg["centroid_xyz"][0], reg["centroid_xyz"][1], round(z_top, 4)],
                "rim_z": round(z_top, 4),
                "outer_radius_m": round(0.5 * max(reg["xy_span_m"]), 4),
                "is_hollow": False,
                "n_rim_pts": int(len(rim)),
            }
        # Midpoint of bounding box of top rim ring cancels single-side occlusion bias better than raw mean
        rx_mid = 0.5 * (float(rim[:, 0].min()) + float(rim[:, 0].max()))
        ry_mid = 0.5 * (float(rim[:, 1].min()) + float(rim[:, 1].max()))
        # Blend bbox center (0.65) and mean (0.35) for robustness to outliers
        ox = 0.65 * rx_mid + 0.35 * float(rim[:, 0].mean())
        oy = 0.65 * ry_mid + 0.35 * float(rim[:, 1].mean())
        rim_r = np.hypot(rim[:, 0] - ox, rim[:, 1] - oy)
        outer_r = float(np.percentile(rim_r, 92))
        inner_pts = sub[np.hypot(sub[:, 0] - ox, sub[:, 1] - oy) <= max(0.010, 0.55 * outer_r)]
        inner_z = float(np.median(inner_pts[:, 2])) if len(inner_pts) >= 3 else z_top
        is_hollow = (z_top - inner_z) >= 0.012 or (len(inner_pts) < 0.25 * len(rim))
        return {
            "ok": True,
            "opening_xyz": [round(ox, 4), round(oy, 4), round(z_top, 4)],
            "rim_z": round(z_top, 4),
            "outer_radius_m": round(outer_r, 4),
            "inner_z": round(inner_z, 4),
            "is_hollow": bool(is_hollow),
            "n_rim_pts": int(len(rim)),
        }

    def check_clearance(
        self,
        waypoints_xyz: Sequence[Sequence[float]],
        *,
        payload_radius: float = 0.032,
        ignore_xy: Optional[Sequence[Sequence[float]]] = None,
        ignore_radius: float = 0.055,
        min_obstacle_z: Optional[float] = None,
        sample_step_m: float = 0.015,
    ) -> dict[str, Any]:
        """Check swept trajectory of gripper+payload against measured 3D tabletop obstacles (0 sim steps)."""
        wps = [np.asarray(w, dtype=np.float64)[:3] for w in waypoints_xyz]
        if not wps:
            return {"ok": True, "clear": True, "min_clearance_m": 1.0, "n_obstacles": 0}
        z_obs_min = (self.table_z + 0.018) if min_obstacle_z is None else float(min_obstacle_z)
        pts, tree = self._get_tree(z_obs_min)
        if pts is None or tree is None or len(pts) == 0:
            return {"ok": True, "clear": True, "min_clearance_m": 1.0, "n_obstacles": 0}

        # Filter out surfels near explicitly ignored XY zones (e.g., start pick or goal target)
        ign_list = [np.asarray(p, dtype=np.float64)[:2] for p in (ignore_xy or [])]
        if ign_list:
            keep = np.ones(len(pts), dtype=bool)
            ir = float(ignore_radius)
            for ig in ign_list:
                keep &= (np.hypot(pts[:, 0] - ig[0], pts[:, 1] - ig[1]) > ir)
            obs_pts = pts[keep]
            if len(obs_pts) == 0:
                return {"ok": True, "clear": True, "min_clearance_m": 1.0, "n_obstacles": 0}
            obs_tree = cKDTree(obs_pts)
        else:
            obs_pts = pts
            obs_tree = tree

        # Sample points along polyline segments
        samples: list[np.ndarray] = []
        sample_wp_idx: list[int] = []
        samples.append(wps[0])
        sample_wp_idx.append(0)
        for i in range(len(wps) - 1):
            p0, p1 = wps[i], wps[i + 1]
            dist = float(np.linalg.norm(p1 - p0))
            n_seg = max(1, int(math.ceil(dist / max(0.005, float(sample_step_m)))))
            for k in range(1, n_seg + 1):
                samples.append(p0 + (p1 - p0) * (k / n_seg))
                sample_wp_idx.append(i + 1)

        S = np.asarray(samples, dtype=np.float64)
        dists, idxs = obs_tree.query(S, k=1)
        min_i = int(np.argmin(dists))
        min_d = float(dists[min_i])
        pr = float(payload_radius)
        clear = min_d >= pr
        hit_pt = obs_pts[int(idxs[min_i])]
        # Compute safe transit Z above any obstacle near the path corridor
        near_mask = dists < max(pr * 2.5, 0.08)
        if np.any(near_mask):
            near_obs_z = float(obs_pts[idxs[near_mask], 2].max())
            sug_z = round(min(1.18, max(near_obs_z + pr + 0.06, self.table_z + 0.16)), 4)
        else:
            sug_z = round(max(float(S[:, 2].max()), self.table_z + 0.16), 4)
        return {
            "ok": bool(clear),
            "clear": bool(clear),
            "min_clearance_m": round(min_d, 4),
            "payload_radius_m": round(pr, 4),
            "first_collision_wp": None if clear else int(sample_wp_idx[min_i]),
            "collision_xyz": None if clear else [round(float(v), 4) for v in hit_pt],
            "suggested_transit_z": sug_z,
            "n_obstacles": int(len(obs_pts)),
        }
