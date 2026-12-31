"""Unified multi-view RGB / RGB-D Perceiver with stereo-anchored self-calibration.

Key design properties:
1. Full multi-camera scene cache key incorporating all participating camera image digests
   and extrinsics (eliminates stale cache reuse after wrist movement).
2. Online multi-view stereo support-plane calibration (no hardcoded table height).
3. Three-tier metric scene depth calibration for official monocular depth (MoGe-3):
   (a) condition-number-guarded stereo tie-point scale/affine fit,
   (b) head-to-wrist cross-view Z-buffer surface transfer,
   (c) multiplicative support-plane scaling.
4. Pure-RGB planar + stereo depth synthesis when ``depth_source is None``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence

import numpy as np

from knowin_agent.backends.base import CameraFrame, Observation
from knowin_agent.core.se3 import wrap180
from knowin_agent.perception import geometry as geo
from knowin_agent.perception.self_occlusion import project_self_occlusion_mask
from knowin_agent.perception.services import _LruCache, array_digest
from knowin_agent.perception.stereo import stereo_tie_points
from knowin_agent.perception.types import DepthSource, Mask, ObjectPose, PerceptionError, Segmenter


@dataclass
class PreparedView:
    frame: CameraFrame
    depth: np.ndarray
    meta: dict[str, Any]
    support_z: float


class Perceiver:
    """Text-grounded calibrated 3D object perception over pluggable segmenter and depth."""

    def __init__(
        self,
        segmenter: Segmenter,
        depth_source: Optional[DepthSource] = None,
        *,
        table_z: Optional[float] = None,
        workspace_xy: Optional[tuple[tuple[float, float], tuple[float, float]]] = None,
        kinematic_model: Optional[Any] = None,
    ) -> None:
        self.segmenter = segmenter
        self.depth_source = depth_source
        self.table_z: Optional[float] = None if table_z is None else float(table_z)
        self.workspace_xy = workspace_xy or ((-0.55, 0.55), (-0.48, 0.25))
        self.kinematic_model = kinematic_model
        self._scene_cache = _LruCache(maxsize=16)
        self._robot_mask_cache = _LruCache(maxsize=32)

    def clear_cache(self) -> None:
        self._scene_cache.clear()
        self._robot_mask_cache.clear()

    def robot_mask(self, obs: Observation, frame: CameraFrame, *, margin_px: Optional[int] = None) -> np.ndarray:
        """Cached analytical URDF capsule self-occlusion mask for ``frame``."""
        if self.kinematic_model is None or frame.intrinsics is None or frame.extrinsics is None:
            return np.zeros(frame.shape, dtype=bool)
        key = (obs.obs_id, frame.name, margin_px, array_digest(frame.extrinsics))
        return self._robot_mask_cache.get(
            key,
            lambda: project_self_occlusion_mask(self.kinematic_model, obs, frame, margin_px=margin_px),
        )

    def set_support_plane(
        self,
        table_z: float,
        workspace_xy: Optional[tuple[tuple[float, float], tuple[float, float]]] = None,
    ) -> None:
        if math.isfinite(float(table_z)):
            self.table_z = float(table_z)
        if workspace_xy is not None:
            self.workspace_xy = workspace_xy
        self._scene_cache.clear()

    def _companion_frames(self, obs: Observation, ref: CameraFrame) -> list[CameraFrame]:
        out: list[CameraFrame] = []
        if ref.extrinsics is None:
            return out
        ref_pos = ref.extrinsics[:3, 3]
        for name, cand in obs.cameras.items():
            if name == ref.name or cand.intrinsics is None or cand.extrinsics is None:
                continue
            baseline = float(np.linalg.norm(cand.extrinsics[:3, 3] - ref_pos))
            if baseline >= 0.04:
                out.append(cand)
        return out

    def calibrate_support_plane(self, obs: Observation) -> Optional[dict[str, Any]]:
        """Refine the workspace support-plane Z online via multi-view stereo tie points."""
        head = obs.cameras.get("head")
        if head is None or head.intrinsics is None or head.extrinsics is None:
            return None
        comps = self._companion_frames(obs, head)
        if not comps:
            return None
        ref_ex = self.robot_mask(obs, head)
        comp_ex = {c.name: self.robot_mask(obs, c) for c in comps}
        _, _, _, world_pts = stereo_tie_points(
            head, comps, ref_exclude_mask=ref_ex, other_exclude_masks=comp_ex, target_count=32, max_candidates=96
        )
        if len(world_pts) < 6:
            return None
        (x_lo, x_hi), (y_lo, y_hi) = self.workspace_xy
        in_ws = (
            (world_pts[:, 0] >= x_lo)
            & (world_pts[:, 0] <= x_hi)
            & (world_pts[:, 1] >= y_lo)
            & (world_pts[:, 1] <= y_hi)
        )
        pts = world_pts[in_ws]
        if len(pts) < 6:
            return None
        # Dominant horizontal support plane lies near the lowest elevation cluster.
        # Use a lower percentile (10th) and tight planar band so tabletop clutter objects sitting
        # above the surface do not pull the estimated plane upward.
        z_low = float(np.percentile(pts[:, 2], 10))
        near = np.abs(pts[:, 2] - z_low) <= 0.012
        if int(near.sum()) < 5:
            return None
        z_est = float(np.median(pts[near, 2]))
        if self.table_z is not None:
            # When anchored to proprioceptive base elevation, objects on a cluttered or textureless
            # surface strictly bias stereo Z upward; reject upward drift > 6 mm or downward > 15 mm.
            if z_est > self.table_z + 0.006 or z_est < self.table_z - 0.015:
                return None
        self.table_z = z_est
        self._scene_cache.clear()
        return {"support_z": round(z_est, 4), "inliers": int(near.sum()), "source": "multi_view_stereo"}

    def _fit_stereo_calibration(
        self,
        raw_depth: np.ndarray,
        rows: np.ndarray,
        cols: np.ndarray,
        z_stereo: np.ndarray,
    ) -> Optional[tuple[np.ndarray, dict[str, Any]]]:
        if len(z_stereo) < 4:
            return None
        r_i = np.clip(np.round(rows).astype(np.intp), 0, raw_depth.shape[0] - 1)
        c_i = np.clip(np.round(cols).astype(np.intp), 0, raw_depth.shape[1] - 1)
        z_raw = raw_depth[r_i, c_i]
        ok = np.isfinite(z_raw) & (z_raw > 0.04) & np.isfinite(z_stereo) & (z_stereo > 0.04)
        z_raw, z_st = z_raw[ok], z_stereo[ok]
        if len(z_raw) < 4:
            return None

        # Robust 1-DoF multiplicative scale first (median ratio).
        ratios = z_st / z_raw
        scale_med = float(np.median(ratios))
        if not (0.25 <= scale_med <= 4.0):
            return None
        inliers = np.abs(ratios - scale_med) <= 0.12 * scale_med
        if int(inliers.sum()) < 4:
            return None
        zr, zs = z_raw[inliers], z_st[inliers]

        # Upgrade to 2-DoF affine fit ONLY when depth spread is well-conditioned.
        z_span = float(np.percentile(zr, 90) - np.percentile(zr, 10))
        if len(zr) >= 6 and z_span >= 0.08:
            a_mat = np.column_stack([zr, np.ones_like(zr)])
            if np.linalg.cond(a_mat) < 80.0:
                coef, _, _, _ = np.linalg.lstsq(a_mat, zs, rcond=None)
                s_aff, b_aff = float(coef[0]), float(coef[1])
                resid_aff = float(np.median(np.abs(s_aff * zr + b_aff - zs)))
                resid_1d = float(np.median(np.abs(scale_med * zr - zs)))
                if 0.25 <= s_aff <= 4.0 and abs(b_aff) <= 0.15 and resid_aff <= resid_1d + 0.002:
                    cal = s_aff * raw_depth + b_aff
                    cal[cal <= 0.02] = np.nan
                    return cal, {
                        "scene_source": "stereo_affine",
                        "scale": round(s_aff, 4),
                        "offset": round(b_aff, 4),
                        "inliers": int(len(zr)),
                        "med_err_mm": round(resid_aff * 1000.0, 2),
                    }
        cal = scale_med * raw_depth
        resid_1d = float(np.median(np.abs(scale_med * zr - zs)))
        return cal, {
            "scene_source": "stereo_scale",
            "scale": round(scale_med, 4),
            "inliers": int(len(zr)),
            "med_err_mm": round(resid_1d * 1000.0, 2),
        }

    def _table_scale(self, obs: Observation, frame: CameraFrame, raw_depth: np.ndarray) -> Optional[tuple[float, int]]:
        if self.table_z is None or frame.intrinsics is None or frame.extrinsics is None:
            return None
        h, w = frame.shape
        rows = np.linspace(12, h - 12, 24, dtype=int)
        cols = np.linspace(12, w - 12, 32, dtype=int)
        rr, cc = np.meshgrid(rows, cols, indexing="ij")
        r_flat, c_flat = rr.ravel(), cc.ravel()
        rmask = self.robot_mask(obs, frame)
        off_robot = ~rmask[r_flat, c_flat]
        z_raw = raw_depth[r_flat, c_flat]
        rays_c = geo.camera_rays(frame.intrinsics, c_flat, r_flat)
        rays_w = rays_c @ frame.extrinsics[:3, :3].T
        orig = frame.extrinsics[:3, 3]
        with np.errstate(divide="ignore", invalid="ignore"):
            z_table_opt = (self.table_z - float(orig[2])) / rays_w[:, 2]
        ok = (
            off_robot
            & np.isfinite(z_raw)
            & (z_raw > 0.05)
            & np.isfinite(z_table_opt)
            & (z_table_opt > 0.05)
            & (z_table_opt < 2.2)
            & (rays_w[:, 2] < -0.15)
        )
        if int(ok.sum()) < 24:
            return None
        (x_lo, x_hi), (y_lo, y_hi) = self.workspace_xy
        xy = orig[:2] + z_table_opt[ok, None] * rays_w[ok, :2]
        in_ws = (xy[:, 0] >= x_lo) & (xy[:, 0] <= x_hi) & (xy[:, 1] >= y_lo) & (xy[:, 1] <= y_hi)
        if int(in_ws.sum()) < 20:
            return None
        ratios = z_table_opt[ok][in_ws] / z_raw[ok][in_ws]
        # Table pixels are the farthest (largest expected/raw ratio) coherent planar cluster.
        hi_ratio = float(np.percentile(ratios, 80))
        near = np.abs(ratios - hi_ratio) <= 0.06 * hi_ratio
        if int(near.sum()) < 14:
            return None
        scale = float(np.median(ratios[near]))
        if not (0.25 <= scale <= 4.0):
            return None
        return scale, int(near.sum())

    def _cross_view_transfer(
        self,
        obs: Observation,
        frame: CameraFrame,
        raw_depth: np.ndarray,
    ) -> Optional[tuple[np.ndarray, dict[str, Any]]]:
        """Transfer metric scale from calibrated head view onto a close-up wrist view via Z-buffer."""
        if frame.name == "head" or "head" not in obs.cameras or frame.intrinsics is None or frame.extrinsics is None:
            return None
        head = obs.cameras["head"]
        if head.intrinsics is None or head.extrinsics is None:
            return None
        head_depth, head_meta = self.calibrated_scene_depth(obs, head)
        if head_meta.get("scene_source") == "unanchored":
            return None
        hh, hw = head.shape
        rows = np.arange(8, hh - 8, 4)
        cols = np.arange(8, hw - 8, 4)
        rr, cc = np.meshgrid(rows, cols, indexing="ij")
        r_f, c_f = rr.ravel(), cc.ravel()
        zh = head_depth[r_f, c_f]
        ok = np.isfinite(zh) & (zh > 0.05) & (zh < 2.0)
        if int(ok.sum()) < 40:
            return None
        pts_w = geo.unproject_depth_pixels(head.intrinsics, head.extrinsics, r_f[ok], c_f[ok], zh[ok])
        uv_w, z_w = geo.project_world_points(frame.intrinsics, frame.extrinsics, pts_w)
        fh, fw = frame.shape
        in_f = (
            np.isfinite(z_w)
            & (z_w > 0.04)
            & (z_w < 1.5)
            & (uv_w[:, 0] >= 4)
            & (uv_w[:, 0] < fw - 4)
            & (uv_w[:, 1] >= 4)
            & (uv_w[:, 1] < fh - 4)
        )
        if int(in_f.sum()) < 24:
            return None
        u_i = np.round(uv_w[in_f, 0]).astype(np.intp)
        v_i = np.round(uv_w[in_f, 1]).astype(np.intp)
        z_target = z_w[in_f]
        # Z-buffer: keep closest visible surface per wrist pixel.
        zbuf: dict[tuple[int, int], float] = {}
        for ui, vi, zi in zip(u_i, v_i, z_target):
            key = (int(vi // 4), int(ui // 4))
            prev = zbuf.get(key)
            if prev is None or zi < prev:
                zbuf[key] = float(zi)
        if len(zbuf) < 12:
            return None
        ratios: list[float] = []
        for (bv, bu), zi in zbuf.items():
            zr = float(raw_depth[min(fh - 1, bv * 4), min(fw - 1, bu * 4)])
            if math.isfinite(zr) and zr > 0.04:
                ratios.append(zi / zr)
        if len(ratios) < 12:
            return None
        arr = np.array(ratios, dtype=np.float64)
        scale = float(np.median(arr))
        if not (0.25 <= scale <= 4.0):
            return None
        mad = float(np.median(np.abs(arr - scale)))
        if mad > 0.14 * scale:
            return None
        return scale * raw_depth, {
            "scene_source": "cross_view_head",
            "scale": round(scale, 4),
            "inliers": len(ratios),
        }

    def _planar_stereo_depth(self, obs: Observation, frame: CameraFrame) -> tuple[np.ndarray, dict[str, Any]]:
        """Pure-RGB depth synthesis when ``depth_source is None``."""
        if frame.intrinsics is None or frame.extrinsics is None:
            raise PerceptionError(f"camera {frame.name!r} lacks calibration")
        h, w = frame.shape
        plane_z = 0.0 if self.table_z is None else float(self.table_z)
        cols_g, rows_g = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        rays_w = geo.camera_rays(frame.intrinsics, cols_g.ravel(), rows_g.ravel()) @ frame.extrinsics[:3, :3].T
        with np.errstate(divide="ignore", invalid="ignore"):
            z_opt = (plane_z - float(frame.extrinsics[2, 3])) / rays_w[:, 2]
        z_map = np.where(np.isfinite(z_opt) & (z_opt > 0.04) & (z_opt < 2.5), z_opt, np.nan).reshape(h, w)
        comps = self._companion_frames(obs, frame)
        if comps:
            ref_ex = self.robot_mask(obs, frame)
            comp_ex = {c.name: self.robot_mask(obs, c) for c in comps}
            rs, cs, zs, _ = stereo_tie_points(
                frame, comps, prior_depth=z_map, ref_exclude_mask=ref_ex, other_exclude_masks=comp_ex, target_count=24
            )
            if len(zs) >= 4:
                for ri, ci, zi in zip(rs, cs, zs):
                    r0, r1 = max(0, int(ri) - 6), min(h, int(ri) + 7)
                    c0, c1 = max(0, int(ci) - 6), min(w, int(ci) + 7)
                    patch = z_map[r0:r1, c0:c1]
                    z_map[r0:r1, c0:c1] = np.where(np.isfinite(patch), np.minimum(patch, float(zi)), float(zi))
                return z_map, {"scene_source": "stereo_planar", "stereo_inliers": int(len(zs))}
        return z_map, {"scene_source": "planar_only", "stereo_inliers": 0}

    def calibrated_scene_depth(self, obs: Observation, frame: CameraFrame) -> tuple[np.ndarray, dict[str, Any]]:
        """Return metric scene depth map and calibration metadata, keyed by all active camera views."""
        if frame.intrinsics is None or frame.extrinsics is None:
            raise PerceptionError(f"camera {frame.name!r} lacks optical calibration")
        comps = self._companion_frames(obs, frame)
        comp_sig = tuple((c.name, array_digest(c.rgb), array_digest(c.extrinsics)) for c in comps)
        key = (
            "rgb_only" if self.depth_source is None else "rgbd",
            obs.obs_id,
            frame.name,
            array_digest(frame.rgb),
            array_digest(frame.extrinsics),
            comp_sig,
            None if self.table_z is None else round(self.table_z, 4),
        )

        def compute() -> tuple[np.ndarray, dict[str, Any]]:
            if self.depth_source is None:
                return self._planar_stereo_depth(obs, frame)
            raw = self.depth_source.depth(frame)
            if raw is None:
                raise PerceptionError(f"depth source returned None for camera {frame.name!r}")
            raw = np.asarray(raw, dtype=np.float64)
            if comps:
                ref_ex = self.robot_mask(obs, frame)
                comp_ex = {c.name: self.robot_mask(obs, c) for c in comps}
                rs, cs, zs, _ = stereo_tie_points(
                    frame, comps, ref_exclude_mask=ref_ex, other_exclude_masks=comp_ex, target_count=20, max_candidates=80
                )
                fit = self._fit_stereo_calibration(raw, rs, cs, zs)
                if fit is not None:
                    return fit
            if frame.name != "head":
                xview = self._cross_view_transfer(obs, frame, raw)
                if xview is not None:
                    return xview
            t_fit = self._table_scale(obs, frame, raw)
            if t_fit is not None:
                scale, count = t_fit
                return scale * raw, {"scene_source": "table_scale", "scale": round(scale, 4), "inliers": count}
            return raw, {"scene_source": "unanchored"}

        return self._scene_cache.get(key, compute)

    def _select_mask(
        self,
        masks: Sequence[Mask],
        *,
        pixel: Optional[Sequence[float]] = None,
    ) -> Mask:
        if not masks:
            raise PerceptionError("no segmentation mask matched query")
        if pixel is not None:
            u, v = float(pixel[0]), float(pixel[1])
            containing = [
                m
                for m in masks
                if 0 <= int(round(v)) < m.binary.shape[0]
                and 0 <= int(round(u)) < m.binary.shape[1]
                and bool(m.binary[int(round(v)), int(round(u))])
            ]
            if containing:
                # Prefer tightest containing mask (prevents selecting whole table over small object).
                containing.sort(key=lambda m: (m.area, -m.score))
                return containing[0]
            # Otherwise pick mask whose centroid is closest to pixel.
            best = min(
                masks,
                key=lambda m: float(
                    math.hypot(
                        0.5 * (m.box_xyxy[0] + m.box_xyxy[2]) - u,
                        0.5 * (m.box_xyxy[1] + m.box_xyxy[3]) - v,
                    )
                ),
            )
            return best
        return masks[0]

    def prepare_mask(
        self,
        obs: Observation,
        camera: str,
        query: str,
        *,
        pixel: Optional[Sequence[float]] = None,
        support_z: Optional[float] = None,
        min_score: float = 0.40,
    ) -> tuple[PreparedView, Mask]:
        if camera not in obs.cameras:
            raise PerceptionError(f"unknown camera {camera!r}")
        frame = obs.cameras[camera]
        masks = self.segmenter.segment(frame, query, min_score=min_score)
        mask = self._select_mask(masks, pixel=pixel)
        depth, meta = self.calibrated_scene_depth(obs, frame)
        sup_z = float(support_z) if support_z is not None else float(self.table_z if self.table_z is not None else 0.0)
        return PreparedView(frame=frame, depth=depth, meta=meta, support_z=sup_z), mask

    def _multiview_reprojection_carve(
        self,
        obs: Observation,
        frame: CameraFrame,
        ys: np.ndarray,
        xs: np.ndarray,
        zs: np.ndarray,
        query: str,
        *,
        min_score: float = 0.35,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Align and carve monocular 3D point cloud using companion-camera silhouette reprojection.

        Uniquely fuses dense calibrated depth with multi-view silhouettes (minus robot self-occlusion):
        optimizes a per-object depth shift along reference rays to maximize reprojection agreement on
        smooth/textureless surfaces, then trims depth-tail outliers projecting outside companion masks.
        """
        assert frame.intrinsics is not None and frame.extrinsics is not None
        pts_w = geo.unproject_depth_pixels(frame.intrinsics, frame.extrinsics, ys, xs, zs)
        meta: dict[str, Any] = {"views_confirmed": 1}
        comps = self._companion_frames(obs, frame)
        if not comps or len(pts_w) < 12:
            return pts_w, meta

        # Subsample for fast shift search while keeping exact ray vectors for all points.
        rays_c = geo.camera_rays(frame.intrinsics, xs, ys)
        r_ref = frame.extrinsics[:3, :3]
        t_ref = frame.extrinsics[:3, 3]
        rays_w_unit_z = rays_c @ r_ref.T  # pts_w(dz) = t_ref + (zs + dz)[:, None] * rays_w_unit_z

        stride = max(1, len(pts_w) // 300)
        sub_idx = np.arange(0, len(pts_w), stride)
        p_med = np.median(pts_w, axis=0)

        confirmed_cams: list[str] = [frame.name]
        best_shift_applied = 0.0
        inlier_ratios: list[float] = []
        keep_mask = np.ones(len(pts_w), dtype=bool)

        for comp in comps:
            if comp.intrinsics is None or comp.extrinsics is None:
                continue
            ch, cw = comp.shape
            uv_m, z_m = geo.project_world_points(comp.intrinsics, comp.extrinsics, p_med.reshape(1, 3))
            if (
                not np.isfinite(z_m[0])
                or float(z_m[0]) <= 0.04
                or not (6.0 <= float(uv_m[0, 0]) < cw - 6.0 and 6.0 <= float(uv_m[0, 1]) < ch - 6.0)
            ):
                continue
            comp_robot = self.robot_mask(obs, comp)
            if bool(comp_robot[int(round(float(uv_m[0, 1]))), int(round(float(uv_m[0, 0])))]):
                continue

            try:
                comp_masks = self.segmenter.segment(comp, query, min_score=max(0.25, float(min_score) - 0.12))
            except Exception:
                continue
            if not comp_masks:
                continue

            # Select companion mask best overlapping the projected reference point cloud.
            sub_pts = t_ref + (zs[sub_idx] + best_shift_applied)[:, None] * rays_w_unit_z[sub_idx]
            uv_sub, z_sub = geo.project_world_points(comp.intrinsics, comp.extrinsics, sub_pts)
            in_b = (
                np.isfinite(z_sub)
                & (z_sub > 0.04)
                & (uv_sub[:, 0] >= 0)
                & (uv_sub[:, 0] < cw)
                & (uv_sub[:, 1] >= 0)
                & (uv_sub[:, 1] < ch)
            )
            if int(in_b.sum()) < max(8, int(0.30 * len(sub_idx))):
                continue
            u_s = np.clip(np.round(uv_sub[in_b, 0]).astype(np.intp), 0, cw - 1)
            v_s = np.clip(np.round(uv_sub[in_b, 1]).astype(np.intp), 0, ch - 1)
            unocc = ~comp_robot[v_s, u_s]
            if int(unocc.sum()) < 8:
                continue

            best_cm: Optional[Mask] = None
            best_overlap = 0.0
            for cm in comp_masks:
                dil = geo.binary_dilate(cm.binary, 4)
                ov = float(dil[v_s[unocc], u_s[unocc]].mean())
                if ov > best_overlap:
                    best_overlap = ov
                    best_cm = cm
            if best_cm is None or best_overlap < 0.20:
                continue

            dil_rad = max(2, int(round(cw / 160.0)))
            comp_dil = geo.binary_dilate(best_cm.binary, dil_rad)
            comp_ys, comp_xs = np.nonzero(best_cm.binary)
            c_u0, c_u1 = float(np.percentile(comp_xs, 5)), float(np.percentile(comp_xs, 95))
            c_v0, c_v1 = float(np.percentile(comp_ys, 5)), float(np.percentile(comp_ys, 95))
            c_area = max(1.0, (c_u1 - c_u0 + 1.0) * (c_v1 - c_v0 + 1.0))
            touches_border = bool(
                int(comp_xs.min()) <= 2
                or int(comp_xs.max()) >= cw - 3
                or int(comp_ys.min()) <= 2
                or int(comp_ys.max()) >= ch - 3
            )
            rob_touch = float(comp_robot[comp_ys, comp_xs].mean()) > 0.05 if len(comp_xs) else True
            use_box_iou = (not touches_border) and (not rob_touch)

            # Coarse-to-fine depth shift search along reference rays (only on first companion).
            if len(confirmed_cams) == 1:
                def _eval_shift(ds: float) -> tuple[float, float, float]:
                    z_try = zs[sub_idx] + ds
                    if np.any(z_try <= 0.04):
                        return -1.0, 0.0, 0.0
                    p_try = t_ref + z_try[:, None] * rays_w_unit_z[sub_idx]
                    uv_t, z_t = geo.project_world_points(comp.intrinsics, comp.extrinsics, p_try)
                    ib = (
                        np.isfinite(z_t)
                        & (z_t > 0.04)
                        & (uv_t[:, 0] >= 0)
                        & (uv_t[:, 0] < cw)
                        & (uv_t[:, 1] >= 0)
                        & (uv_t[:, 1] < ch)
                    )
                    if int(ib.sum()) < max(8, int(0.30 * len(sub_idx))):
                        return -1.0, 0.0, 0.0
                    ui = np.clip(np.round(uv_t[ib, 0]).astype(np.intp), 0, cw - 1)
                    vi = np.clip(np.round(uv_t[ib, 1]).astype(np.intp), 0, ch - 1)
                    uo = ~comp_robot[vi, ui]
                    if int(uo.sum()) < 8:
                        return -1.0, 0.0, 0.0
                    u_ok, v_ok = ui[uo], vi[uo]
                    in_exact = float(best_cm.binary[v_ok, u_ok].mean())
                    in_dil = float(comp_dil[v_ok, u_ok].mean())
                    if use_box_iou:
                        pu0, pu1 = float(np.percentile(u_ok, 5)), float(np.percentile(u_ok, 95))
                        pv0, pv1 = float(np.percentile(v_ok, 5)), float(np.percentile(v_ok, 95))
                        iw = max(0.0, min(c_u1, pu1) - max(c_u0, pu0) + 1.0)
                        ih = max(0.0, min(c_v1, pv1) - max(c_v0, pv0) + 1.0)
                        inter = iw * ih
                        p_area = max(1.0, (pu1 - pu0 + 1.0) * (pv1 - pv0 + 1.0))
                        box_iou = inter / max(1.0, c_area + p_area - inter)
                        score = 0.70 * in_exact + 0.30 * box_iou
                    else:
                        score = 0.85 * in_exact + 0.15 * in_dil
                    # Gentle quadratic regularization prefers zero shift when agreement is flat.
                    return score - 0.05 * (ds / 0.05) ** 2, in_exact, in_dil

                base_sc, base_exact, base_dil = _eval_shift(0.0)
                if base_exact < 0.94:
                    best_sc, best_exact, best_dil, best_ds = base_sc, base_exact, base_dil, 0.0
                    for ds in np.linspace(-0.045, 0.045, 19):
                        sc, ex, dl = _eval_shift(float(ds))
                        if sc > best_sc:
                            best_sc, best_exact, best_dil, best_ds = sc, ex, dl, float(ds)
                    # Fine 1 mm refinement around coarse peak.
                    for ds in np.linspace(best_ds - 0.005, best_ds + 0.005, 11):
                        sc, ex, dl = _eval_shift(float(ds))
                        if sc > best_sc:
                            best_sc, best_exact, best_dil, best_ds = sc, ex, dl, float(ds)
                    if (
                        best_sc >= base_sc + 0.04
                        and best_exact >= base_exact + 0.03
                        and best_dil >= 0.55
                    ):
                        best_shift_applied = best_ds
                        pts_w = t_ref + (zs + best_shift_applied)[:, None] * rays_w_unit_z

            # Carve out monocular depth-tail outliers projecting outside companion silhouette.
            uv_all, z_all = geo.project_world_points(comp.intrinsics, comp.extrinsics, pts_w)
            in_all = (
                np.isfinite(z_all)
                & (z_all > 0.04)
                & (uv_all[:, 0] >= 0)
                & (uv_all[:, 0] < cw)
                & (uv_all[:, 1] >= 0)
                & (uv_all[:, 1] < ch)
            )
            if int(in_all.sum()) >= 12:
                ua = np.clip(np.round(uv_all[:, 0]).astype(np.intp), 0, cw - 1)
                va = np.clip(np.round(uv_all[:, 1]).astype(np.intp), 0, ch - 1)
                judgeable = in_all & (~comp_robot[va, ua])
                if int(judgeable.sum()) >= 12:
                    inside_c = comp_dil[va, ua]
                    ratio = float(inside_c[judgeable].mean())
                    if ratio >= 0.35:
                        cand_keep = keep_mask & (~judgeable | inside_c)
                        if int(cand_keep.sum()) >= max(12, int(0.30 * len(pts_w))):
                            keep_mask = cand_keep
                        confirmed_cams.append(comp.name)
                        inlier_ratios.append(ratio)

        if len(confirmed_cams) > 1:
            pts_w = pts_w[keep_mask]
            meta["views_confirmed"] = len(confirmed_cams)
            meta["confirmed_cameras"] = confirmed_cams
            meta["reproj_inlier_ratio"] = round(float(min(inlier_ratios)), 3)
            if abs(best_shift_applied) > 1e-4:
                meta["multiview_depth_shift_mm"] = round(best_shift_applied * 1000.0, 2)
        return pts_w, meta

    def measure_mask(
        self,
        obs: Observation,
        prep: PreparedView,
        mask: Mask,
        *,
        query: Optional[str] = None,
        min_score: float = 0.40,
        use_stereo_refinement: bool = True,
        use_multiview_carving: bool = True,
    ) -> ObjectPose:
        frame = prep.frame
        assert frame.intrinsics is not None and frame.extrinsics is not None
        clean = geo.largest_component(mask.binary)
        rmask = self.robot_mask(obs, frame)
        occlusion_removed = 0
        if np.any(rmask):
            unoccluded = clean & (~rmask)
            if int(np.count_nonzero(unoccluded)) >= max(12, int(0.15 * int(np.count_nonzero(clean)))):
                occlusion_removed = int(np.count_nonzero(clean)) - int(np.count_nonzero(unoccluded))
                clean = geo.largest_component(unoccluded)
        eroded = geo.binary_erode(clean, 2)
        sample_mask = eroded if int(np.count_nonzero(eroded)) >= 12 else clean
        ys, xs = np.nonzero(sample_mask)
        if len(ys) < 4:
            raise PerceptionError(f"mask too small ({len(ys)} px)")

        depth_map = prep.depth.copy()
        meta = dict(prep.meta)
        if occlusion_removed > 0:
            meta["occlusion_masked_px"] = occlusion_removed

        # Optional per-object stereo refinement corrects monocular relief compression on elevated parts.
        if use_stereo_refinement:
            comps = self._companion_frames(obs, frame)
            if comps:
                comp_ex = {c.name: self.robot_mask(obs, c) for c in comps}
                rs, cs, zs, _ = stereo_tie_points(
                    frame,
                    comps,
                    prior_depth=depth_map,
                    mask=sample_mask,
                    ref_exclude_mask=rmask,
                    other_exclude_masks=comp_ex,
                    target_count=10,
                    max_candidates=32,
                    grid_rows=3,
                    grid_cols=3,
                )
                if len(zs) >= 3:
                    z_pred = depth_map[rs.astype(np.intp), cs.astype(np.intp)]
                    ok = np.isfinite(z_pred) & (z_pred > 0.04)
                    if int(ok.sum()) >= 3:
                        delta = float(np.median(zs[ok] - z_pred[ok]))
                        if abs(delta) <= 0.08:
                            depth_map[sample_mask] = depth_map[sample_mask] + delta
                            meta["object_stereo_shift_mm"] = round(delta * 1000.0, 2)

        zs = depth_map[ys, xs]
        valid = np.isfinite(zs) & (zs > 0.04) & (zs < 2.2)
        if int(valid.sum()) < 4:
            raise PerceptionError("insufficient valid depth samples inside object mask")

        ys_v, xs_v, zs_v = ys[valid], xs[valid], zs[valid]
        if use_multiview_carving and query:
            pts_w, mv_meta = self._multiview_reprojection_carve(
                obs, frame, ys_v, xs_v, zs_v, query, min_score=min_score
            )
            meta.update(mv_meta)
        else:
            pts_w = geo.unproject_depth_pixels(frame.intrinsics, frame.extrinsics, ys_v, xs_v, zs_v)
            meta.setdefault("views_confirmed", 1)

        top_z = float(np.percentile(pts_w[:, 2], 88))
        sup_z = float(prep.support_z)
        height_m = max(0.0, top_z - sup_z)

        # Footprint from top surface slice (or full mask when thin).
        top_slice = pts_w[pts_w[:, 2] >= top_z - max(0.015, 0.35 * height_m)]
        if len(top_slice) < 6:
            top_slice = pts_w
        rect = geo.min_area_rect_2d(top_slice[:, :2])
        center_z = sup_z + 0.5 * height_m
        center_xyz = np.array([rect.center[0], rect.center[1], center_z], dtype=np.float64)
        # Grasp yaw closes fingers perpendicular to the long axis (+90 deg).
        grasp_yaw = wrap180(rect.angle_deg + 90.0)
        is_round = bool(rect.length <= 1.22 * max(rect.width, 1e-4))
        rad_ax = math.radians(rect.angle_deg)
        ux, uy = math.cos(rad_ax), math.sin(rad_ax)
        half_l = 0.5 * float(rect.length)
        ep_a = [round(float(rect.center[0] - half_l * ux), 4), round(float(rect.center[1] - half_l * uy), 4), round(top_z, 4)]
        ep_b = [round(float(rect.center[0] + half_l * ux), 4), round(float(rect.center[1] + half_l * uy), 4), round(top_z, 4)]
        min_z_obs = float(np.percentile(pts_w[:, 2], 10))
        bmin = np.percentile(pts_w, 5, axis=0)
        bmax = np.percentile(pts_w, 95, axis=0)
        return ObjectPose(
            center_xyz=center_xyz,
            top_z=top_z,
            height_m=height_m,
            length_m=rect.length,
            width_m=rect.width,
            long_axis_deg=rect.angle_deg,
            grasp_yaw_deg=grasp_yaw,
            support_z=sup_z,
            camera=frame.name,
            meta={
                **meta,
                "min_z": round(min_z_obs, 4),
                "endpoint_a_xyz": ep_a,
                "endpoint_b_xyz": ep_b,
                "bbox_min_xyz": [round(float(v), 4) for v in bmin],
                "bbox_max_xyz": [round(float(v), 4) for v in bmax],
                "mask_score": round(mask.score, 3),
                "mask_pixels": mask.area,
                "is_round": is_round,
            },
        )

    def locate(
        self,
        obs: Observation,
        query: str,
        *,
        camera: str = "head",
        pixel: Optional[Sequence[float]] = None,
        support_z: Optional[float] = None,
        min_score: float = 0.40,
        stereo_refine: bool = True,
        multiview_carve: bool = True,
    ) -> ObjectPose:
        prep, mask = self.prepare_mask(obs, camera, query, pixel=pixel, support_z=support_z, min_score=min_score)
        return self.measure_mask(
            obs,
            prep,
            mask,
            query=query,
            min_score=min_score,
            use_stereo_refinement=stereo_refine,
            use_multiview_carving=multiview_carve,
        )

    def locate_all(
        self,
        obs: Observation,
        query: str,
        *,
        camera: str = "head",
        support_z: Optional[float] = None,
        min_score: float = 0.35,
        max_instances: int = 8,
        stereo_refine: bool = True,
        multiview_carve: bool = True,
    ) -> list[tuple[Mask, ObjectPose]]:
        """Segment and measure all matching instances in ``camera`` sorted left-to-right by pixel U."""
        if camera not in obs.cameras:
            raise PerceptionError(f"unknown camera {camera!r}")
        frame = obs.cameras[camera]
        masks = self.segmenter.segment(frame, query, min_score=min_score)
        if not masks:
            return []
        depth, meta = self.calibrated_scene_depth(obs, frame)
        sup_z = float(support_z) if support_z is not None else float(self.table_z if self.table_z is not None else 0.0)
        prep = PreparedView(frame=frame, depth=depth, meta=meta, support_z=sup_z)

        # Sort by horizontal pixel center so instance indices #0, #1, ... read left-to-right.
        ordered = sorted(masks[: max(1, int(max_instances))], key=lambda m: 0.5 * (m.box_xyxy[0] + m.box_xyxy[2]))
        results: list[tuple[Mask, ObjectPose]] = []
        for m in ordered:
            try:
                pose = self.measure_mask(
                    obs,
                    prep,
                    m,
                    query=query,
                    min_score=min_score,
                    use_stereo_refinement=stereo_refine,
                    use_multiview_carving=multiview_carve,
                )
                results.append((m, pose))
            except PerceptionError:
                continue
        return results

    def stereo_locate(
        self,
        obs: Observation,
        query: str,
        *,
        camera: Optional[str] = None,
        pixel: Optional[Sequence[float]] = None,
        support_z: Optional[float] = None,
        min_score: float = 0.40,
    ) -> ObjectPose:
        """Locate an object prioritizing the best calibrated view with stereo relief refinement."""
        cam_order = [camera] if camera is not None else ["head", "left_wrist", "right_wrist"]
        last_err: Optional[Exception] = None
        for cam in cam_order:
            if cam not in obs.cameras:
                continue
            try:
                return self.locate(
                    obs,
                    query,
                    camera=cam,
                    pixel=pixel if cam == cam_order[0] else None,
                    support_z=support_z,
                    min_score=min_score,
                    stereo_refine=True,
                )
            except PerceptionError as exc:
                last_err = exc
        raise PerceptionError(f"stereo_locate failed for {query!r}: {last_err}")

    def find_clear_surface(
        self,
        obs: Observation,
        *,
        near_xyz: Optional[Sequence[float]] = None,
        radius_m: float = 0.055,
        camera: str = "head",
        x_bounds: tuple[float, float] = (-0.42, 0.42),
        y_bounds: tuple[float, float] = (-0.34, 0.22),
    ) -> dict[str, Any]:
        """Find a flat, clutter-free tabletop spot using calibrated scene depth minus URDF self-occlusion (0 ticks)."""
        if camera not in obs.cameras:
            raise PerceptionError(f"unknown camera {camera!r}")
        frame = obs.cameras[camera]
        if frame.intrinsics is None or frame.extrinsics is None:
            raise PerceptionError(f"camera {camera!r} lacks calibration")
        sup_z = float(self.table_z if self.table_z is not None else 0.0)
        depth, meta = self.calibrated_scene_depth(obs, frame)
        rmask = self.robot_mask(obs, frame)
        h, w = frame.shape
        rows = np.arange(8, h - 8, 4)
        cols = np.arange(8, w - 8, 4)
        rr, cc = np.meshgrid(rows, cols, indexing="ij")
        r_f, c_f = rr.ravel(), cc.ravel()
        zs = depth[r_f, c_f]
        ok = np.isfinite(zs) & (zs > 0.05) & (zs < 2.2) & (~rmask[r_f, c_f])
        if int(ok.sum()) < 30:
            raise PerceptionError("insufficient unoccluded depth samples to map clear surface")
        pts = geo.unproject_depth_pixels(frame.intrinsics, frame.extrinsics, r_f[ok], c_f[ok], zs[ok])

        res_m = 0.01
        gx0, gx1 = float(x_bounds[0]), float(x_bounds[1])
        gy0, gy1 = float(y_bounds[0]), float(y_bounds[1])
        nx = max(4, int(round((gx1 - gx0) / res_m)))
        ny = max(4, int(round((gy1 - gy0) / res_m)))
        in_box = (pts[:, 0] >= gx0) & (pts[:, 0] < gx1) & (pts[:, 1] >= gy0) & (pts[:, 1] < gy1)
        pts_b = pts[in_box]
        if len(pts_b) < 20:
            raise PerceptionError("insufficient workspace depth samples")

        ix = np.clip(((pts_b[:, 0] - gx0) / res_m).astype(np.intp), 0, nx - 1)
        iy = np.clip(((pts_b[:, 1] - gy0) / res_m).astype(np.intp), 0, ny - 1)
        seen = np.zeros((ny, nx), dtype=bool)
        occ = np.zeros((ny, nx), dtype=bool)
        seen[iy, ix] = True
        elev = pts_b[:, 2] > (sup_z + 0.014)
        occ[iy[elev], ix[elev]] = True

        rad_cells = max(1, int(math.ceil(float(radius_m) / res_m)))
        occ_dil = geo.binary_dilate(occ, rad_cells)
        free = seen & (~occ_dil)
        if not np.any(free):
            occ_dil = geo.binary_dilate(occ, max(1, rad_cells - 2))
            free = seen & (~occ_dil)
        if not np.any(free):
            return {"status": "none_found", "support_z": round(sup_z, 4), "radius_m": round(float(radius_m), 4)}

        fy, fx = np.nonzero(free)
        cand_xy = np.column_stack([gx0 + (fx + 0.5) * res_m, gy0 + (fy + 0.5) * res_m])
        oy, ox = np.nonzero(occ)
        if len(ox) > 0:
            occ_xy = np.column_stack([gx0 + (ox + 0.5) * res_m, gy0 + (oy + 0.5) * res_m])
            min_d = np.full(len(cand_xy), 1.0, dtype=np.float64)
            for start in range(0, len(cand_xy), 256):
                chunk = cand_xy[start : start + 256]
                d2 = np.sum((chunk[:, None, :] - occ_xy[None, :, :]) ** 2, axis=-1)
                min_d[start : start + len(chunk)] = np.sqrt(np.min(d2, axis=1))
        else:
            min_d = np.full(len(cand_xy), 0.25, dtype=np.float64)

        if near_xyz is not None:
            ref_xy = np.asarray(near_xyz[:2], dtype=np.float64)
            dist_ref = np.linalg.norm(cand_xy - ref_xy[None, :], axis=1)
            score = dist_ref - 0.35 * np.minimum(min_d, float(radius_m) + 0.04)
            best_i = int(np.argmin(score))
        else:
            best_i = int(np.argmax(min_d))

        best_xy = cand_xy[best_i]
        return {
            "status": "found",
            "xyz": [round(float(best_xy[0]), 4), round(float(best_xy[1]), 4), round(sup_z, 4)],
            "clearance_m": round(float(min_d[best_i]), 4),
            "requested_radius_m": round(float(radius_m), 4),
            "depth_source": meta.get("scene_source"),
        }
