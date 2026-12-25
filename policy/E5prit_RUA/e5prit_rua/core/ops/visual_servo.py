"""Object-oriented jaw-gap sensing, classical CV segmentation, visual hulls, and IK alternatives."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional, Sequence

import cv2
import numpy as np

if TYPE_CHECKING:
    from e5prit_rua.core.engine.controller import ManipulationEngine

_PROFILE_CACHE: dict[str, Optional[dict[str, np.ndarray]]] = {}


def _locate_silhouette_archive() -> Optional[Path]:
    configured = os.environ.get("E5PRIT_RUA_CAD_SILHOUETTES")
    paths = [
        Path(configured) if configured else None,
        Path(__file__).resolve().parent / "assets" / "wrist_finger_silhouettes.npz",
    ]
    for path in paths:
        if path is not None and path.is_file():
            return path
    return None


def _load_silhouette_profiles() -> Optional[dict[str, np.ndarray]]:
    if "profiles" in _PROFILE_CACHE:
        return _PROFILE_CACHE["profiles"]
    archive = _locate_silhouette_archive()
    if archive is None:
        _PROFILE_CACHE["profiles"] = None
        return None
    loaded = np.load(archive, allow_pickle=False)
    data = {key: loaded[key] for key in loaded.files}
    _PROFILE_CACHE["profiles"] = data
    return data


def _estimate_gap_from_wrist_rgb(rgb: np.ndarray, commanded_gap_mm: Optional[float] = None) -> dict[str, Any]:
    """Match horizontal edge profiles against calibrated CAD finger silhouettes."""
    profiles = _load_silhouette_profiles()
    if profiles is None or not {"gaps_mm", "rows", "a", "b"} <= set(profiles.keys()):
        return {"ok": False, "possession": "unknown", "reason": "cad_silhouettes_unavailable"}
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) if rgb.ndim == 3 else rgb.astype(np.float32)
    if gray.shape[:2] != (480, 640):
        gray = cv2.resize(gray, (640, 480), interpolation=cv2.INTER_AREA)

    gaps = np.asarray(profiles["gaps_mm"], dtype=np.float64)
    rows = np.asarray(profiles["rows"], dtype=np.int32)
    span_a = np.asarray(profiles["a"], dtype=np.int32)
    span_b = np.asarray(profiles["b"], dtype=np.int32)

    band = gray[rows]
    edges = np.abs(np.diff(band, axis=1, prepend=band[:, :1]))
    edges_norm = edges / (float(np.percentile(edges, 95)) + 1e-6)
    row_idx = np.arange(rows.size)[None, :]

    def finger_score(span: np.ndarray) -> np.ndarray:
        c0 = np.clip(span[:, :, 0], 0, 639)
        c1 = np.clip(span[:, :, 1], 0, 639)
        valid = (span[:, :, 1] > span[:, :, 0]) & (span[:, :, 0] >= 0) & (span[:, :, 1] < 640)
        contrast = 0.5 * (edges_norm[row_idx, c0] + edges_norm[row_idx, c1])
        denom = np.maximum(valid.sum(axis=1), 1)
        return (contrast * valid).sum(axis=1) / denom

    scores_a = finger_score(span_a)
    scores_b = finger_score(span_b)
    idx_a = int(np.argmax(scores_a))
    idx_b = int(np.argmax(scores_b))
    conf_a = float(scores_a[idx_a] - np.median(scores_a))
    conf_b = float(scores_b[idx_b] - np.median(scores_b))

    if conf_a >= 0.05 and conf_b >= 0.05 and abs(gaps[idx_a] - gaps[idx_b]) <= 6.0:
        gap_mm = 0.5 * (float(gaps[idx_a]) + float(gaps[idx_b]))
        confidence = min(conf_a, conf_b)
        occluded = "none"
    elif conf_a >= conf_b and conf_a >= 0.04:
        gap_mm = float(gaps[idx_a])
        confidence = conf_a
        occluded = "finger_b"
    elif conf_b >= 0.04:
        gap_mm = float(gaps[idx_b])
        confidence = conf_b
        occluded = "finger_a"
    else:
        return {"ok": False, "possession": "unknown", "confidence": round(max(conf_a, conf_b), 3)}

    possession = "unknown"
    if commanded_gap_mm is not None:
        if gap_mm > float(commanded_gap_mm) + 1.5:
            possession = "holding"
        elif gap_mm <= float(commanded_gap_mm) + 1.5 and float(commanded_gap_mm) < 10.0:
            possession = "empty"
    return {
        "ok": True,
        "gap_mm": round(gap_mm, 2),
        "commanded_gap_mm": None if commanded_gap_mm is None else round(float(commanded_gap_mm), 2),
        "possession": possession,
        "confidence": round(confidence, 3),
        "occluded_finger": occluded,
    }


def _describe_mask(mask: np.ndarray, rgb: np.ndarray) -> dict[str, Any]:
    height, width = mask.shape[:2]
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return {"ok": False, "area_px": 0}
    cx, cy = float(xs.mean()), float(ys.mean())
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    centered = np.column_stack([xs.astype(np.float64) - cx, ys.astype(np.float64) - cy])
    axis_deg = 0.0
    length_px = float(max(x1 - x0, y1 - y0))
    width_px = float(min(x1 - x0, y1 - y0))
    extremes = [[float(x0), cy], [float(x1), cy]]
    if centered.shape[0] >= 5:
        cov = (centered.T @ centered) / max(1, centered.shape[0] - 1)
        evals, evecs = np.linalg.eigh(cov)
        major = evecs[:, int(np.argmax(evals))]
        axis_deg = float(np.degrees(np.arctan2(major[1], major[0])))
        proj_maj = centered @ major
        minor = np.array([-major[1], major[0]])
        proj_min = centered @ minor
        length_px = float(proj_maj.max() - proj_maj.min())
        width_px = float(proj_min.max() - proj_min.min())
        i0, i1 = int(np.argmin(proj_maj)), int(np.argmax(proj_maj))
        extremes = [[float(xs[i0]), float(ys[i0])], [float(xs[i1]), float(ys[i1])]]
    border_touch = bool(x0 <= 1 or y0 <= 1 or x1 >= width - 1 or y1 >= height - 1)
    avg_rgb = [round(float(v), 1) for v in rgb[mask].mean(axis=0)]
    return {
        "ok": True,
        "centroid_uv": [round(cx, 1), round(cy, 1)],
        "bbox_xyxy": [x0, y0, x1, y1],
        "area_px": int(xs.size),
        "axis_deg": round(axis_deg, 1),
        "length_px": round(length_px, 1),
        "width_px": round(width_px, 1),
        "extremes_uv": [[round(v, 1) for v in pt] for pt in extremes],
        "touches_border": border_touch,
        "mean_rgb": avg_rgb,
        "mask": mask,
    }


class VisualServoOps:
    """Zero-tick wrist gap measurement, CV segmentation, voxel hulls, and IK fallback search."""

    def __init__(self, engine: "ManipulationEngine") -> None:
        self._engine = engine

    def export_ops(self) -> dict[str, Callable[..., Any]]:
        """Return the 7 bound visual servoing callables for sandbox exposure."""
        return {
            "sense_jaw_gap": self.sense_jaw_gap,
            "segment_color_region": self.segment_color_region,
            "segment_box_fg": self.segment_box_fg,
            "match_template_patch": self.match_template_patch,
            "reconstruct_visual_hull": self.reconstruct_visual_hull,
            "compute_wrist_align_delta": self.compute_wrist_align_delta,
            "suggest_reachable_poses": self.suggest_reachable_poses,
        }

    def sense_jaw_gap(self, side: str) -> dict[str, Any]:
        """Estimate live jaw opening in millimetres from wrist RGB using finger silhouette profiles."""
        eng = self._engine
        cam_key = f"{side}_wrist"
        if cam_key not in eng.obs.cameras:
            return {"ok": False, "possession": "unknown", "reason": f"missing camera {cam_key}"}
        rgb = eng.obs.cameras[cam_key].rgb
        cmd_mm = float(np.clip(eng.obs.arms[side].gripper_command, 0.0, 1.0)) * 88.8
        return _estimate_gap_from_wrist_rgb(rgb, commanded_gap_mm=cmd_mm)

    def segment_color_region(
        self,
        view: str,
        seed_px: Sequence[float],
        lab_tol: float = 20.0,
        *,
        roi_box: Optional[Sequence[float]] = None,
    ) -> dict[str, Any]:
        """Grow a CIELAB region around ``seed_px`` with bilateral filtering and neck splitting."""
        cam = self._engine.obs.cameras[str(view).removeprefix("cam_")]
        rgb = cam.rgb
        height, width = rgb.shape[:2]
        u0 = int(np.clip(round(float(seed_px[0])), 0, width - 1))
        v0 = int(np.clip(round(float(seed_px[1])), 0, height - 1))
        x0, y0, x1, y1 = (0, 0, width, height)
        if roi_box is not None:
            x0 = max(0, int(np.floor(float(roi_box[0]))))
            y0 = max(0, int(np.floor(float(roi_box[1]))))
            x1 = min(width, int(np.ceil(float(roi_box[2]))))
            y1 = min(height, int(np.ceil(float(roi_box[3]))))
        roi = rgb[y0:y1, x0:x1]
        su = int(np.clip(u0 - x0, 0, max(0, x1 - x0 - 1)))
        sv = int(np.clip(v0 - y0, 0, max(0, y1 - y0 - 1)))
        filtered = cv2.bilateralFilter(roi, 7, 35, 35)
        lab = cv2.cvtColor(filtered, cv2.COLOR_RGB2LAB).astype(np.float32)
        seed_lab = lab[max(0, sv - 1) : sv + 2, max(0, su - 1) : su + 2].reshape(-1, 3).mean(axis=0)
        dist = np.linalg.norm(lab - seed_lab[None, None, :], axis=-1)
        binary = (dist <= float(lab_tol)).astype(np.uint8)
        _num, labels = cv2.connectedComponents(binary)
        target_lbl = int(labels[sv, su])
        if target_lbl == 0:
            return {"ok": False, "area_px": 0}
        comp = (labels == target_lbl).astype(np.uint8)
        dt = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
        seed_radius = float(dt[sv, su])
        if seed_radius >= 4.0:
            core = (dt >= max(1.5, 0.25 * seed_radius)).astype(np.uint8)
            _, core_labels = cv2.connectedComponents(core)
            core_lbl = int(core_labels[sv, su])
            if core_lbl > 0:
                comp = cv2.dilate((core_labels == core_lbl).astype(np.uint8), np.ones((5, 5), np.uint8)) & comp
        mask = np.zeros((height, width), dtype=bool)
        mask[y0:y1, x0:x1] = comp > 0
        return _describe_mask(mask, rgb)

    def segment_box_fg(
        self,
        view: str,
        roi_box: Sequence[float],
        *,
        num_iters: int = 5,
    ) -> dict[str, Any]:
        """Extract foreground mask inside ``[x0, y0, x1, y1]`` via GrabCut."""
        cam = self._engine.obs.cameras[str(view).removeprefix("cam_")]
        rgb = cam.rgb
        height, width = rgb.shape[:2]
        x0 = max(1, int(np.floor(float(roi_box[0]))))
        y0 = max(1, int(np.floor(float(roi_box[1]))))
        x1 = min(width - 1, int(np.ceil(float(roi_box[2]))))
        y1 = min(height - 1, int(np.ceil(float(roi_box[3]))))
        if x1 - x0 < 6 or y1 - y0 < 6:
            return {"ok": False, "area_px": 0}
        mask = np.zeros((height, width), dtype=np.uint8)
        bg_model = np.zeros((1, 65), np.float64)
        fg_model = np.zeros((1, 65), np.float64)
        cv2.grabCut(rgb, mask, (x0, y0, x1 - x0, y1 - y0), bg_model, fg_model, max(1, int(num_iters)), cv2.GC_INIT_WITH_RECT)
        fg = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
        return _describe_mask(fg, rgb)

    def match_template_patch(
        self,
        view: str,
        patch_rgb: np.ndarray,
        *,
        center_px: Optional[Sequence[float]] = None,
        search_r_px: int = 120,
        scale_grid: Sequence[float] = (1.0,),
        score_min: float = 0.55,
    ) -> dict[str, Any]:
        """Locate the best multi-scale normalized cross-correlation match for ``patch_rgb``."""
        cam = self._engine.obs.cameras[str(view).removeprefix("cam_")]
        rgb = cam.rgb
        height, width = rgb.shape[:2]
        x0, y0, x1, y1 = (0, 0, width, height)
        if center_px is not None:
            cx, cy = int(round(float(center_px[0]))), int(round(float(center_px[1])))
            x0, y0 = max(0, cx - int(search_r_px)), max(0, cy - int(search_r_px))
            x1, y1 = min(width, cx + int(search_r_px)), min(height, cy + int(search_r_px))
        search_gray = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
        tpl_gray = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2GRAY) if patch_rgb.ndim == 3 else patch_rgb
        best: dict[str, Any] = {"ok": False, "score": -1.0}
        for scale in scale_grid:
            tw = max(4, int(round(tpl_gray.shape[1] * float(scale))))
            th = max(4, int(round(tpl_gray.shape[0] * float(scale))))
            if th >= search_gray.shape[0] or tw >= search_gray.shape[1]:
                continue
            resized = cv2.resize(tpl_gray, (tw, th), interpolation=cv2.INTER_AREA)
            score_map = cv2.matchTemplate(search_gray, resized, cv2.TM_CCOEFF_NORMED)
            _, peak, _, loc = cv2.minMaxLoc(score_map)
            if float(peak) > best["score"]:
                u_val = float(x0 + loc[0] + tw * 0.5)
                v_val = float(y0 + loc[1] + th * 0.5)
                best = {
                    "ok": float(peak) >= float(score_min),
                    "score": round(float(peak), 4),
                    "uv": [round(u_val, 2), round(v_val, 2)],
                    "scale": float(scale),
                    "bbox_xyxy": [x0 + loc[0], y0 + loc[1], x0 + loc[0] + tw, y0 + loc[1] + th],
                }
        return best

    def reconstruct_visual_hull(
        self,
        view_masks: Sequence[tuple[str, Any]],
        *,
        voxel_mm: float = 5.0,
        z_lo_m: Optional[float] = None,
        z_hi_m: Optional[float] = None,
    ) -> dict[str, Any]:
        """Intersect silhouettes from two or more calibrated views into a 3D voxel envelope."""
        eng = self._engine
        if len(view_masks) < 2:
            return {"ok": False, "reason": "need at least 2 views"}
        parsed: list[tuple[Any, np.ndarray]] = []
        for cam_name, entry in view_masks:
            cam = eng.obs.cameras[str(cam_name).removeprefix("cam_")]
            mask = entry["mask"] if isinstance(entry, Mapping) else np.asarray(entry, dtype=bool)
            if mask is None or not np.asarray(mask, dtype=bool).any():
                return {"ok": False, "reason": f"empty mask for {cam_name}"}
            parsed.append((cam, np.asarray(mask, dtype=bool)))

        base_z = float(eng.support_z if eng.support_z is not None else 0.765)
        z0 = base_z if z_lo_m is None else float(z_lo_m)
        z1 = (base_z + 0.25) if z_hi_m is None else float(z_hi_m)
        cam0, mask0 = parsed[0]
        ys0, xs0 = np.nonzero(mask0)
        corners = [
            (float(xs0.min()), float(ys0.min())),
            (float(xs0.max()), float(ys0.min())),
            (float(xs0.min()), float(ys0.max())),
            (float(xs0.max()), float(ys0.max())),
        ]
        xy_bounds: list[np.ndarray] = []
        for z_test in (z0, z1):
            for u, v in corners:
                hit = eng.estimator.ray_plane_point(cam0, (u, v), z_test)
                if hit is not None:
                    xy_bounds.append(hit[:2])
        if not xy_bounds:
            return {"ok": False, "reason": "could not bound visual hull extent"}
        xy_arr = np.asarray(xy_bounds, dtype=np.float64)
        step = max(0.002, float(voxel_mm) / 1000.0)
        xs = np.arange(float(xy_arr[:, 0].min()) - 0.02, float(xy_arr[:, 0].max()) + 0.02 + step, step)
        ys = np.arange(float(xy_arr[:, 1].min()) - 0.02, float(xy_arr[:, 1].max()) + 0.02 + step, step)
        zs = np.arange(z0, z1 + step, step)
        if xs.size * ys.size * zs.size > 400_000:
            step *= 1.5
            xs = np.arange(float(xy_arr[:, 0].min()) - 0.02, float(xy_arr[:, 0].max()) + 0.02 + step, step)
            ys = np.arange(float(xy_arr[:, 1].min()) - 0.02, float(xy_arr[:, 1].max()) + 0.02 + step, step)
            zs = np.arange(z0, z1 + step, step)
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        points = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
        alive = np.ones(points.shape[0], dtype=bool)
        for cam, mask in parsed:
            height, width = mask.shape[:2]
            inv_ext = np.linalg.inv(cam.extrinsics)
            cam_pts = (points[alive] @ inv_ext[:3, :3].T) + inv_ext[:3, 3]
            in_front = cam_pts[:, 2] > 0.02
            proj = cam_pts @ cam.intrinsics.T
            u = np.round(proj[:, 0] / np.where(in_front, cam_pts[:, 2], 1.0)).astype(int)
            v = np.round(proj[:, 1] / np.where(in_front, cam_pts[:, 2], 1.0)).astype(int)
            inside = in_front & (u >= 0) & (u < width) & (v >= 0) & (v < height)
            hits = np.zeros(cam_pts.shape[0], dtype=bool)
            if inside.any():
                hits[inside] = mask[v[inside], u[inside]]
            active_idx = np.nonzero(alive)[0]
            alive[active_idx[~hits]] = False
            if not alive.any():
                return {"ok": False, "reason": "empty hull intersection"}
        voxels = points[alive]
        center = voxels.mean(axis=0)
        mins, maxs = voxels.min(axis=0), voxels.max(axis=0)
        xy_rel = voxels[:, :2] - center[:2]
        yaw_deg = 0.0
        if xy_rel.shape[0] >= 5:
            evals, evecs = np.linalg.eigh(np.cov(xy_rel.T))
            major = evecs[:, int(np.argmax(evals))]
            yaw_deg = float(np.degrees(np.arctan2(major[1], major[0])))
        top_idx = int(np.argmax(voxels[:, 2]))
        return {
            "ok": True,
            "voxels": int(voxels.shape[0]),
            "center": [round(float(v), 4) for v in center],
            "size": [round(float(v), 4) for v in (maxs - mins)],
            "yaw_deg": round(yaw_deg, 1),
            "top_z": round(float(maxs[2]), 4),
            "height_mm": round(float((maxs[2] - z0) * 1000.0), 1),
            "top_point": [round(float(v), 4) for v in voxels[top_idx]],
        }

    def compute_wrist_align_delta(
        self,
        side: str,
        pixel_or_blob: Any,
        z_height_m: Optional[float] = None,
    ) -> dict[str, Any]:
        """Compute XY translation bringing ``side`` grasp center above a wrist pixel or region result."""
        eng = self._engine
        cam_key = f"{side}_wrist"
        if cam_key not in eng.obs.cameras:
            return {"ok": False, "reason": f"missing camera {cam_key}"}
        uv = pixel_or_blob["centroid_uv"] if isinstance(pixel_or_blob, Mapping) and "centroid_uv" in pixel_or_blob else pixel_or_blob
        cam = eng.obs.cameras[cam_key]
        cur_gp = np.asarray(eng.grasp_point(side), dtype=np.float64)
        plane_z = float(z_height_m if z_height_m is not None else (eng.support_z if eng.support_z is not None else 0.765))
        world_pt = eng.estimator.ray_plane_point(cam, (float(uv[0]), float(uv[1])), plane_z)
        if world_pt is None:
            return {"ok": False, "reason": "camera ray did not intersect plane"}
        shift = np.array([world_pt[0] - cur_gp[0], world_pt[1] - cur_gp[1], 0.0], dtype=np.float64)
        next_xyz = cur_gp + shift
        return {
            "ok": True,
            "target_world_xyz": [round(float(v), 4) for v in world_pt],
            "shift": [round(float(v), 4) for v in shift],
            "next_xyz": [round(float(v), 4) for v in next_xyz],
            "shift_mm": round(float(np.linalg.norm(shift[:2]) * 1000.0), 1),
        }

    def suggest_reachable_poses(
        self,
        side: str,
        pos_m: Sequence[float],
        *,
        yaw_deg: float = 0.0,
        pitch_deg: float = 90.0,
        roll_deg: float = 0.0,
    ) -> dict[str, Any]:
        """Search neighboring pitch and yaw offsets when IK rejects a nominal pose."""
        eng = self._engine
        target = np.asarray(pos_m, dtype=np.float64).reshape(3)
        seed = eng.obs.arms[side].joints
        options: list[dict[str, Any]] = []
        nom_yaw = round(((float(yaw_deg) + 180.0) % 360.0) - 180.0, 1)
        nom_pitch = round(float(pitch_deg), 1)
        seen: set[tuple[float, float]] = {(nom_yaw, nom_pitch)}
        for d_pitch in (0.0, -15.0, 15.0, -30.0, 30.0, -45.0, 45.0):
            for d_yaw in (0.0, 90.0, -90.0, 180.0, 45.0, -45.0):
                p_try = float(np.clip(float(pitch_deg) + d_pitch, 0.0, 110.0))
                y_try = ((float(yaw_deg) + d_yaw + 180.0) % 360.0) - 180.0
                key = (round(y_try, 1), round(p_try, 1))
                if key in seen:
                    continue
                seen.add(key)
                flange = eng.target_flange_pose(
                    target, yaw=y_try, pitch=p_try, roll=float(roll_deg), frame="grasp", arm=side
                )
                chk = eng.planner.check_reach(
                    side, flange, seed=seed, grasp_xyz=target, yaw=y_try, pitch=p_try, roll=float(roll_deg), frame="grasp"
                )
                if chk.get("reachable") is True:
                    options.append({
                        "xyz": [round(float(v), 4) for v in target],
                        "yaw": key[0],
                        "pitch": key[1],
                        "roll": round(float(roll_deg), 1),
                        "delta_deg": round(abs(p_try - float(pitch_deg)) + abs(d_yaw), 1),
                    })
                    if len(options) >= 3:
                        return {"ok": True, "alternatives": options}
        return {"ok": bool(options), "alternatives": options}
