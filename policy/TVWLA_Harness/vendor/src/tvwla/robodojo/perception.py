"""Pure-RGB multi-object perception and wrist visual refinement for RoboDojo (zero depth / zero cheat).

Uses ONLY official allowed visual observations (`cam_head`, `cam_left_wrist`, `cam_right_wrist` RGB)
and camera geometry from `RoboDojoCameraConfig` (matching RoboDojo `camera_config.yml` Gemini_345Lg):
  * Primary competition mode (with frozen Qwen VLM): sends `cam_head` RGB + instruction to frozen VLM
    for multi-object 2D boxes + physical priors, then ray-plane back-projects onto the tabletop z plane.
  * Offline / zero-API deterministic RGB fallback (when `vlm_client is None`): tabletop background
    estimation + connected-component foreground segmentation + PCA orientation + color classification +
    pinhole ray-plane back-projection to construct 16D `GraspObjectState` strictly from RGB pixels.
  * Wrist RGB refinement: computes bounded lateral XY offset right before grasp descent from wrist pixels.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from tvwla.config import RoboDojoCameraConfig
from tvwla.llm.protocol import VLMClientProtocol
from tvwla.math_utils.lie import rpy_to_rot
from tvwla.schemas.state_core import GraspObjectState

logger = logging.getLogger(__name__)

_ROBODOJO_RGB_SYSTEM_PROMPT = (
    "You are the frozen visual perception module of TVWLA v6.5 inside RoboDojo. "
    "Detect all task-relevant objects and placement zones in the head RGB image and return ONLY strict JSON "
    "with normalized [ymin, xmin, ymax, xmax] boxes in [0, 1000] and physical grasp priors. No code or prose."
)

_ROBODOJO_WRIST_SYSTEM_PROMPT = (
    "You are the frozen wrist visual alignment module of TVWLA v6.5. "
    "Locate the target object center in the wrist RGB image and return ONLY strict JSON: "
    '{"visible": true/false, "u_norm": <0..1>, "v_norm": <0..1>, "confidence": <0..1>}.'
)


@dataclass
class RGBPerceptionResult:
    """Outputs of pure-RGB tabletop perception (objects + optional placement zones)."""

    objects: List[Tuple[str, GraspObjectState]] = field(default_factory=list)
    zones: Dict[str, np.ndarray] = field(default_factory=dict)
    vlm_used: bool = False


class RoboDojoPinholeCamera:
    """Exact pinhole camera projection & tabletop ray-plane back-projection for RoboDojo cam_head."""

    def __init__(self, cfg: RoboDojoCameraConfig) -> None:
        self.cfg = cfg
        self.width = int(cfg.width)
        self.height = int(cfg.height)
        self.fx = float(self.width * cfg.focal_length_mm / max(cfg.horizontal_aperture_mm, 1e-6))
        self.fy = float(self.height * cfg.focal_length_mm / max(cfg.vertical_aperture_mm, 1e-6))
        self.cx = 0.5 * self.width
        self.cy = 0.5 * self.height
        self.pos_world = np.asarray(cfg.pos_world, dtype=np.float64).reshape(3)
        # Base camera orientation looking straight down -Z (+u -> +X, +v -> -Y, +z_cam -> -Z)
        R_down = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        rx, ry, rz = [math.radians(float(a)) for a in cfg.ori_deg]
        self.R_world_cam = rpy_to_rot(rx, ry, rz) @ R_down
        self.table_z_m = float(cfg.table_z_m)

    def project(
        self,
        p_world: np.ndarray,
        K: Optional[np.ndarray] = None,
        T_world_cam: Optional[np.ndarray] = None,
    ) -> Tuple[float, float, float]:
        """Project a world-frame 3D point into image pixel (u, v, depth_cam)."""
        p_w = np.asarray(p_world, dtype=np.float64).reshape(3)
        R_wc = T_world_cam[:3, :3] if T_world_cam is not None else self.R_world_cam
        t_wc = T_world_cam[:3, 3] if T_world_cam is not None else self.pos_world
        p_cam = R_wc.T @ (p_w - t_wc)
        z = max(float(p_cam[2]), 1e-4)
        if K is not None:
            fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        else:
            fx, fy, cx, cy = self.fx, self.fy, self.cx, self.cy
        u = fx * (p_cam[0] / z) + cx
        v = fy * (p_cam[1] / z) + cy
        return float(u), float(v), z

    def backproject_to_plane(
        self,
        u: float,
        v: float,
        z_plane: Optional[float] = None,
        img_shape: Optional[Tuple[int, int]] = None,
        K: Optional[np.ndarray] = None,
        T_world_cam: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        """Intersect pixel ray (u, v) with horizontal plane z = z_plane in world coordinates."""
        zp = self.table_z_m if z_plane is None else float(z_plane)
        if K is not None:
            fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        else:
            sx = (img_shape[1] / float(self.width)) if img_shape is not None else 1.0
            sy = (img_shape[0] / float(self.height)) if img_shape is not None else 1.0
            fx, fy, cx, cy = self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy
        R_wc = T_world_cam[:3, :3] if T_world_cam is not None else self.R_world_cam
        t_wc = T_world_cam[:3, 3] if T_world_cam is not None else self.pos_world

        d_cam = np.array([(u - cx) / max(fx, 1e-6), (v - cy) / max(fy, 1e-6), 1.0], dtype=np.float64)
        d_world = R_wc @ d_cam
        if abs(float(d_world[2])) < 1e-6:
            return None
        t = (zp - t_wc[2]) / d_world[2]
        if t <= 0.05 or t > 4.0:
            return None
        return t_wc + t * d_world


def _classify_color_label(rgb_mean: np.ndarray) -> str:
    r, g, b = [float(x) for x in rgb_mean]
    mx, mn = max(r, g, b), min(r, g, b)
    sat = (mx - mn) / max(mx, 1.0)
    if sat < 0.18:
        return "dark_object" if mx < 90 else ("white_object" if mx > 190 else "gray_object")
    if r >= g and r >= b:
        if g > 140 and b < 100:
            return "yellow_object" if g > 0.72 * r else "orange_object"
        return "red_object"
    if g >= r and g >= b:
        return "cyan_object" if b > 0.75 * g else "green_object"
    if r > 0.65 * b:
        return "purple_object"
    return "blue_object"


def _connected_components(mask: np.ndarray) -> List[np.ndarray]:
    """Extract foreground connected component coordinate arrays (N, 2) as (row, col), pure NumPy / OpenCV."""
    try:
        import cv2  # type: ignore

        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        comps: List[np.ndarray] = []
        for idx in range(1, int(n_lbl)):
            if int(stats[idx, cv2.CC_STAT_AREA]) >= 20:
                pts = np.argwhere(labels == idx)
                comps.append(pts)
        return comps
    except Exception:
        pass

    # Pure-NumPy BFS fallback (works with zero optional dependencies)
    h, w = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    ys, xs = np.nonzero(mask)
    comps = []
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        stack = [(y0, x0)]
        visited[y0, x0] = True
        pts_list = []
        while stack:
            cy, cx = stack.pop()
            pts_list.append((cy, cx))
            for dy in (-1, 0, 1):
                ny = cy + dy
                if ny < 0 or ny >= h:
                    continue
                for dx in (-1, 0, 1):
                    nx = cx + dx
                    if 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
        if len(pts_list) >= 20:
            comps.append(np.asarray(pts_list, dtype=np.int32))
    return comps


class RoboDojoRGBPerceptor:
    """Multi-object RGB -> 16D O_grasp detector & wrist visual refiner for RoboDojo."""

    def __init__(
        self,
        cam_cfg: RoboDojoCameraConfig,
        vlm_client: Optional[VLMClientProtocol] = None,
        use_vlm: bool = False,
        workspace_xy_limits: Tuple[float, float, float, float] = (-0.55, 0.55, -0.38, 0.40),
    ) -> None:
        self.camera = RoboDojoPinholeCamera(cam_cfg)
        self.vlm_client = vlm_client
        self.use_vlm = bool(use_vlm and vlm_client is not None)
        self.workspace_xy_limits = workspace_xy_limits

    def observe_head_rgb(
        self,
        rgb: np.ndarray,
        instruction: str = "",
        detailed_instruction: str = "",
        K: Optional[np.ndarray] = None,
        T_world_cam: Optional[np.ndarray] = None,
        exclude_world_points: Optional[List[np.ndarray]] = None,
    ) -> RGBPerceptionResult:
        """Detect tabletop objects and placement zones purely from `cam_head` RGB pixels."""
        img = np.asarray(rgb)
        if img.ndim != 3 or img.shape[2] < 3:
            return RGBPerceptionResult()
        img = img[:, :, :3]
        if img.dtype != np.uint8:
            img = np.clip(img * (255.0 if img.max() <= 1.01 else 1.0), 0, 255).astype(np.uint8)

        if self.use_vlm and self.vlm_client is not None:
            vlm_res = self._detect_with_vlm(img, instruction, detailed_instruction, K=K, T_world_cam=T_world_cam)
            if vlm_res.objects or vlm_res.zones:
                return vlm_res

        return self._detect_from_rgb_blobs(
            img, instruction=instruction, K=K, T_world_cam=T_world_cam, exclude_world_points=exclude_world_points
        )

    def _detect_with_vlm(
        self,
        rgb: np.ndarray,
        instruction: str,
        detailed_instruction: str,
        K: Optional[np.ndarray],
        T_world_cam: Optional[np.ndarray],
    ) -> RGBPerceptionResult:
        assert self.vlm_client is not None
        h, w = rgb.shape[:2]
        prompt = (
            f"Instruction: {instruction}\n"
            + (f"Task Details: {detailed_instruction}\n" if detailed_instruction else "")
            + "Return ONLY JSON:\n"
            '{"objects": [{"label": "<name>", "role": "object|target_zone", '
            '"bbox_norm_1000": [ymin, xmin, ymax, xmax], "shape_id": <0..4>, '
            '"height_m": <float>, "stiffness": <0..1>, "weight_level": <0..1>, '
            '"friction_prior": <0..1>, "confidence": <0..1>}]}'
        )
        try:
            raw = self.vlm_client.infer_json(prompt=prompt, image=rgb, system_prompt=_ROBODOJO_RGB_SYSTEM_PROMPT)
        except Exception as exc:
            logger.warning("RoboDojo VLM perception fallback triggered: %s", exc)
            return RGBPerceptionResult()

        items = raw.get("objects", []) if isinstance(raw, dict) else []
        objs: List[Tuple[str, GraspObjectState]] = []
        zones: Dict[str, np.ndarray] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            bbox = item.get("bbox_norm_1000") or item.get("bbox")
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                continue
            y0, x0, y1, x1 = [float(v) for v in bbox]
            scale = 1.0 / 1000.0 if max(y0, x0, y1, x1) > 1.5 else 1.0
            u_c = 0.5 * (x0 + x1) * scale * w
            v_c = 0.5 * (y0 + y1) * scale * h
            h_est = float(np.clip(float(item.get("height_m", 0.045)), 0.01, 0.25))
            role = str(item.get("role", "object")).lower()
            z_plane = self.camera.table_z_m + (0.005 if role == "target_zone" else 0.5 * h_est)
            p_w = self.camera.backproject_to_plane(u_c, v_c, z_plane=z_plane, img_shape=(h, w), K=K, T_world_cam=T_world_cam)
            if p_w is None:
                continue
            label = str(item.get("label", "object")).strip() or "object"
            if role == "target_zone":
                zones[label] = p_w
                continue
            p_tl = self.camera.backproject_to_plane(x0 * scale * w, y0 * scale * h, z_plane=z_plane, img_shape=(h, w), K=K, T_world_cam=T_world_cam)
            p_br = self.camera.backproject_to_plane(x1 * scale * w, y1 * scale * h, z_plane=z_plane, img_shape=(h, w), K=K, T_world_cam=T_world_cam)
            if p_tl is not None and p_br is not None:
                dx = float(np.clip(abs(p_br[0] - p_tl[0]), 0.02, 0.25))
                dy = float(np.clip(abs(p_br[1] - p_tl[1]), 0.02, 0.25))
            else:
                dx, dy = 0.05, 0.05
            dims = [max(dx, dy), min(dx, dy), h_est]
            og = GraspObjectState(
                p_obj=p_w.tolist(),
                dims=dims,
                main_axis=[1.0, 0.0, 0.0] if dx >= dy else [0.0, 1.0, 0.0],
                shape_id=int(item.get("shape_id", 2)) if item.get("shape_id") in (0, 1, 2, 3, 4) else 2,
                stiffness=float(np.clip(float(item.get("stiffness", 0.75)), 0.0, 1.0)),
                weight_level=float(np.clip(float(item.get("weight_level", 0.30)), 0.0, 1.0)),
                friction_prior=float(np.clip(float(item.get("friction_prior", 0.65)), 0.0, 1.0)),
                confidence=float(np.clip(float(item.get("confidence", 0.88)), 0.0, 1.0)),
            )
            objs.append((label, og))
        return RGBPerceptionResult(objects=objs, zones=zones, vlm_used=True)

    def _detect_from_rgb_blobs(
        self,
        rgb: np.ndarray,
        instruction: str = "",
        K: Optional[np.ndarray] = None,
        T_world_cam: Optional[np.ndarray] = None,
        exclude_world_points: Optional[List[np.ndarray]] = None,
    ) -> RGBPerceptionResult:
        """Pure-pixel tabletop object segmentation + pinhole back-projection (no oracle, no API)."""
        h, w = rgb.shape[:2]
        # Estimate dominant tabletop background color from image median (table occupies most pixels)
        bg_rgb = np.median(rgb.reshape(-1, 3), axis=0).astype(np.float32)
        diff = np.linalg.norm(rgb.astype(np.float32) - bg_rgb[None, None, :], axis=2)
        fg_mask = diff > 32.0
        # Ignore flat blank frames
        if int(fg_mask.sum()) < 20 or float(fg_mask.mean()) > 0.65:
            return RGBPerceptionResult()

        # Exclude robot gripper/arm projections if provided
        if exclude_world_points:
            for pw in exclude_world_points:
                ue, ve, _ = self.camera.project(pw, K=K, T_world_cam=T_world_cam)
                r_px = max(8, int(0.03 * w))
                y0, y1 = max(0, int(ve) - r_px), min(h, int(ve) + r_px)
                x0, x1 = max(0, int(ue) - r_px), min(w, int(ue) + r_px)
                fg_mask[y0:y1, x0:x1] = False

        comps = _connected_components(fg_mask)
        x_lo, x_hi, y_lo, y_hi = self.workspace_xy_limits
        objs: List[Tuple[str, GraspObjectState]] = []
        zones: Dict[str, np.ndarray] = {}
        inst_l = instruction.lower()

        for pts in comps:
            ys, xs = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
            u_c, v_c = float(xs.mean()), float(ys.mean())
            h_est = 0.045
            p_w = self.camera.backproject_to_plane(
                u_c, v_c, z_plane=self.camera.table_z_m + 0.5 * h_est, img_shape=(h, w), K=K, T_world_cam=T_world_cam
            )
            if p_w is None:
                continue
            if not (x_lo <= p_w[0] <= x_hi and y_lo <= p_w[1] <= y_hi):
                continue

            # Back-project bounding corners to estimate metric footprint & principal axis
            p_tl = self.camera.backproject_to_plane(
                float(xs.min()), float(ys.min()), z_plane=self.camera.table_z_m + 0.5 * h_est, img_shape=(h, w), K=K, T_world_cam=T_world_cam
            )
            p_br = self.camera.backproject_to_plane(
                float(xs.max()), float(ys.max()), z_plane=self.camera.table_z_m + 0.5 * h_est, img_shape=(h, w), K=K, T_world_cam=T_world_cam
            )
            if p_tl is not None and p_br is not None:
                dx = float(np.clip(abs(p_br[0] - p_tl[0]), 0.02, 0.28))
                dy = float(np.clip(abs(p_br[1] - p_tl[1]), 0.02, 0.28))
            else:
                dx, dy = 0.05, 0.05

            mean_col = rgb[pts[:, 0], pts[:, 1]].mean(axis=0)
            label = _classify_color_label(mean_col)
            color_word = label.split("_")[0]

            # Heuristic: very large flat region mentioned as zone/pad/mat/tray/plate/box destination -> target_zone.
            # Also inspect INSIDE the zone for any distinct-color object resting on top of it (e.g. red cube on blue pad)!
            is_zone = (
                (max(dx, dy) > 0.12 and min(dx, dy) > 0.09)
                and any(tok in inst_l for tok in ("pad", "mat", "zone", "tray", "plate", "target", "goal", f"to {color_word}", f"on {color_word}", f"onto {color_word}"))
            )
            if is_zone:
                zones[label] = np.array([p_w[0], p_w[1], self.camera.table_z_m + 0.025], dtype=np.float64)
                # Secondary segmentation inside the zone: detect objects resting ON TOP of the colored pad/mat!
                zone_med = np.median(rgb[pts[:, 0], pts[:, 1]].astype(np.float32), axis=0)
                sub_mask = np.zeros((h, w), dtype=bool)
                pix_diff = np.linalg.norm(rgb[pts[:, 0], pts[:, 1]].astype(np.float32) - zone_med[None, :], axis=1)
                inner_pts = pts[pix_diff > 45.0]
                if len(inner_pts) >= 20:
                    sub_mask[inner_pts[:, 0], inner_pts[:, 1]] = True
                    for s_pts in _connected_components(sub_mask):
                        s_ys, s_xs = s_pts[:, 0].astype(np.float64), s_pts[:, 1].astype(np.float64)
                        su_c, sv_c = float(s_xs.mean()), float(s_ys.mean())
                        sp_w = self.camera.backproject_to_plane(
                            su_c, sv_c, z_plane=self.camera.table_z_m + 0.5 * h_est, img_shape=(h, w), K=K, T_world_cam=T_world_cam
                        )
                        if sp_w is None:
                            continue
                        s_col = rgb[s_pts[:, 0], s_pts[:, 1]].mean(axis=0)
                        s_lbl = _classify_color_label(s_col)
                        s_og = GraspObjectState(
                            p_obj=sp_w.tolist(),
                            dims=[0.05, 0.05, h_est],
                            main_axis=[1.0, 0.0, 0.0],
                            shape_id=2,
                            stiffness=0.75,
                            weight_level=0.30,
                            friction_prior=0.65,
                            confidence=0.85,
                        )
                        objs.append((s_lbl, s_og))
                continue

            # PCA principal axis on image plane -> world XY direction
            centered = np.column_stack([xs - u_c, -(ys - v_c)])
            cov = centered.T @ centered / max(len(pts), 1)
            eigvals, eigvecs = np.linalg.eigh(cov)
            maj = eigvecs[:, -1]
            axis_norm = float(np.linalg.norm(maj))
            main_axis = [float(maj[0] / axis_norm), float(maj[1] / axis_norm), 0.0] if axis_norm > 1e-6 else [1.0, 0.0, 0.0]
            aspect = float(math.sqrt(max(eigvals[-1], 1e-6) / max(eigvals[0], 1e-6)))
            shape_id = 0 if aspect < 1.15 and len(pts) < 900 else 2
            dims = [max(dx, dy), min(dx, dy), h_est]
            og = GraspObjectState(
                p_obj=p_w.tolist(),
                dims=dims,
                main_axis=main_axis,
                shape_id=shape_id,
                stiffness=0.75,
                weight_level=0.30,
                friction_prior=0.65,
                confidence=0.85,
            )
            objs.append((label, og))

        # Sort deterministically left-to-right then front-to-back
        objs.sort(key=lambda item: (round(item[1].p_obj[0], 3), round(item[1].p_obj[1], 3)))
        return RGBPerceptionResult(objects=objs, zones=zones, vlm_used=False)

    def refine_from_wrist_rgb(
        self,
        wrist_rgb: Optional[np.ndarray],
        p_tcp: np.ndarray,
        R_tcp: np.ndarray,
        p_prior: np.ndarray,
        max_shift_m: float = 0.03,
        focal_px: float = 320.0,
    ) -> Tuple[np.ndarray, float]:
        """Close-range wrist-camera RGB lateral refinement before contact descent."""
        p_prior = np.asarray(p_prior, dtype=np.float64).reshape(3)
        if wrist_rgb is None:
            return p_prior, 0.0
        img = np.asarray(wrist_rgb)
        if img.ndim != 3 or img.shape[2] < 3:
            return p_prior, 0.0
        img = img[:, :, :3]
        if img.dtype != np.uint8:
            img = np.clip(img * (255.0 if img.max() <= 1.01 else 1.0), 0, 255).astype(np.uint8)
        h, w = img.shape[:2]

        uv_norm: Optional[Tuple[float, float]] = None
        if self.use_vlm and self.vlm_client is not None:
            try:
                raw = self.vlm_client.infer_json(
                    prompt="Locate the target object center in this wrist RGB frame.",
                    image=img,
                    system_prompt=_ROBODOJO_WRIST_SYSTEM_PROMPT,
                )
                if raw.get("visible") and "u_norm" in raw and "v_norm" in raw:
                    uv_norm = (float(raw["u_norm"]), float(raw["v_norm"]))
            except Exception as exc:
                logger.warning("Wrist VLM refine fallback: %s", exc)

        if uv_norm is None:
            bg = np.median(img.reshape(-1, 3), axis=0).astype(np.float32)
            diff = np.linalg.norm(img.astype(np.float32) - bg[None, None, :], axis=2)
            fg = diff > 32.0
            comps = _connected_components(fg)
            if not comps:
                return p_prior, 0.0
            cx, cy = 0.5 * w, 0.5 * h
            best_c = min(comps, key=lambda pts: float(np.hypot(pts[:, 1].mean() - cx, pts[:, 0].mean() - cy)))
            uv_norm = (float(best_c[:, 1].mean()) / w, float(best_c[:, 0].mean()) / h)

        du_px = (uv_norm[0] - 0.5) * w
        dv_px = (uv_norm[1] - 0.5) * h
        dz = max(0.05, float(p_tcp[2] - p_prior[2]))
        f_eff = focal_px * (w / 640.0)
        # Camera +u aligns with TCP +X, +v aligns with TCP -Y in downward wrist view
        delta_cam = np.array([du_px * dz / max(f_eff, 1e-3), -dv_px * dz / max(f_eff, 1e-3), 0.0], dtype=np.float64)
        delta_world = R_tcp @ delta_cam
        delta_world[2] = 0.0
        shift = float(np.linalg.norm(delta_world))
        if shift > max_shift_m:
            return p_prior, 0.0
        return p_prior + delta_world, shift
