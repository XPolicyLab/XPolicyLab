"""Camera extrinsics/intrinsics model and synthetic RGB tabletop renderer."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from tvwla.math_utils.lie import exp_so3, invert_se3, make_se3
from tvwla.sim.objects import SimObject


@dataclass
class CameraIntrinsics:
    fx: float = 420.0
    fy: float = 420.0
    cx: float = 160.0
    cy: float = 120.0
    width: int = 320
    height: int = 240

    def matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )


class CameraModel:
    """Eye-to-hand camera model with true vs calibrated T_base_cam extrinsics."""

    def __init__(self, intrinsics: Optional[CameraIntrinsics] = None) -> None:
        self.intrinsics = intrinsics or CameraIntrinsics()
        # Overhead oblique camera at (0.85, 0.0, 0.72) looking toward tabletop center (0.42, 0.0, 0.04)
        self.T_base_cam_true = self._look_at_se3(
            eye=np.array([0.85, 0.0, 0.72]),
            target=np.array([0.42, 0.0, 0.04]),
            up=np.array([0.0, 0.0, 1.0]),
        )
        self.T_base_cam_est = self.T_base_cam_true.copy()

    @staticmethod
    def _look_at_se3(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
        z_cam = target - eye
        z_cam = z_cam / np.linalg.norm(z_cam)
        x_cam = np.cross(z_cam, up)
        x_cam = x_cam / np.linalg.norm(x_cam)
        y_cam = np.cross(z_cam, x_cam)
        R = np.column_stack([x_cam, y_cam, z_cam])
        return make_se3(R, eye)

    def inject_extrinsic_perturbation(self, translation_mm: float = 10.0, rot_deg: float = 0.8) -> None:
        """Perturb estimated T_base_cam to test AutoCalib detection and recovery."""
        delta_t = np.array([translation_mm / 1000.0, 0.0, 0.0], dtype=np.float64)
        delta_R = exp_so3(np.array([0.0, 0.0, math.radians(rot_deg)], dtype=np.float64))
        T_err = make_se3(delta_R, delta_t)
        self.T_base_cam_est = T_err @ self.T_base_cam_true

    def update_extrinsics(self, T_base_cam_new: np.ndarray) -> None:
        self.T_base_cam_est = T_base_cam_new.copy()

    def base_to_cam_true(self, p_base: np.ndarray, noise_std_m: float = 0.0003) -> np.ndarray:
        """Simulate camera 3D observation of a point in true camera coordinates."""
        T_cam_base = invert_se3(self.T_base_cam_true)
        p_cam = T_cam_base[:3, :3] @ p_base + T_cam_base[:3, 3]
        if noise_std_m > 0.0:
            p_cam = p_cam + np.random.default_rng().normal(0.0, noise_std_m, size=3)
        return p_cam

    def cam_to_base_est(self, p_cam: np.ndarray) -> np.ndarray:
        return self.T_base_cam_est[:3, :3] @ p_cam + self.T_base_cam_est[:3, 3]

    def project(self, p_base: np.ndarray) -> Tuple[float, float, float]:
        p_cam = self.base_to_cam_true(p_base, noise_std_m=0.0)
        z = max(float(p_cam[2]), 1e-4)
        u = self.intrinsics.fx * (p_cam[0] / z) + self.intrinsics.cx
        v = self.intrinsics.fy * (p_cam[1] / z) + self.intrinsics.cy
        return u, v, z


class SceneRenderer:
    """Renders synthetic tabletop RGB images for VLM perception and SKU SIFT refinement."""

    def render(self, camera: CameraModel, obj: SimObject, tcp_pos: np.ndarray) -> np.ndarray:
        w, h = camera.intrinsics.width, camera.intrinsics.height
        img = Image.new("RGB", (w, h), color=(232, 234, 238))
        draw = ImageDraw.Draw(img)

        # Draw subtle tabletop grid
        for x in np.linspace(0.22, 0.62, 5):
            u0, v0, _ = camera.project(np.array([x, -0.25, 0.0]))
            u1, v1, _ = camera.project(np.array([x, 0.25, 0.0]))
            draw.line([(u0, v0), (u1, v1)], fill=(210, 214, 220), width=1)
        for y in np.linspace(-0.25, 0.25, 5):
            u0, v0, _ = camera.project(np.array([0.22, y, 0.0]))
            u1, v1, _ = camera.project(np.array([0.62, y, 0.0]))
            draw.line([(u0, v0), (u1, v1)], fill=(210, 214, 220), width=1)

        # Draw target object with distinctive texture/corners for SIFT/keypoint matching
        u, v, z = camera.project(obj.position)
        px_scale = camera.intrinsics.fx / max(z, 0.1)
        rx = max(8, int(0.5 * obj.dims[0] * px_scale))
        ry = max(8, int(0.5 * obj.dims[1] * px_scale))
        rh = max(6, int(0.5 * obj.dims[2] * px_scale))
        col = obj.color_rgb
        dark = tuple(max(0, c - 40) for c in col)

        if obj.shape_id == 0:  # sphere
            draw.ellipse([u - rx, v - rx, u + rx, v + rx], fill=col, outline=dark, width=2)
            draw.ellipse([u - rx // 2, v - rx // 2, u, v], fill=(245, 160, 150))
        elif obj.shape_id == 1:  # cylinder
            draw.rectangle([u - rx, v - rh, u + rx, v + rh], fill=col, outline=dark, width=2)
            draw.ellipse([u - rx, v - rh - 5, u + rx, v - rh + 5], fill=(130, 190, 245), outline=dark)
        elif obj.shape_id == 2:  # box
            draw.rectangle([u - rx, v - ry, u + rx, v + ry], fill=col, outline=dark, width=2)
            draw.line([(u - rx, v - ry), (u + rx, v + ry)], fill=dark, width=1)
            draw.line([(u - rx, v + ry), (u + rx, v - ry)], fill=dark, width=1)
        elif obj.shape_id == 3:  # thin sheet / pouch
            draw.rectangle([u - rx, v - ry, u + rx, v + ry], fill=col, outline=dark, width=2)
            for k in range(-rx + 4, rx - 4, 6):
                draw.line([(u + k, v - ry), (u + k, v - ry + 4)], fill=dark, width=1)
        else:  # ergonomic mouse
            draw.rounded_rectangle([u - rx, v - ry, u + rx, v + ry], radius=10, fill=col, outline=dark, width=2)
            draw.line([(u, v - ry), (u, v)], fill=(190, 195, 205), width=2)
            draw.ellipse([u - 3, v - ry + 5, u + 3, v - ry + 13], fill=(20, 22, 26))

        # Draw TCP fiducial marker
        ut, vt, _ = camera.project(tcp_pos)
        draw.ellipse([ut - 5, vt - 5, ut + 5, vt + 5], fill=(40, 195, 95), outline=(15, 90, 40), width=2)
        return np.asarray(img, dtype=np.uint8)

    def render_wrist(
        self,
        p_tcp: np.ndarray,
        R_tcp: np.ndarray,
        objects: List[SimObject],
        size: int = 240,
        focal_px: float = 240.0,
    ) -> np.ndarray:
        """Render a synthetic eye-in-hand wrist RGB frame looking along TCP -Z (approach axis)."""
        img = Image.new("RGB", (size, size), color=(232, 234, 238))
        draw = ImageDraw.Draw(img)
        cx = cy = 0.5 * size
        p_t = np.asarray(p_tcp, dtype=np.float64).reshape(3)
        R_t = np.asarray(R_tcp, dtype=np.float64).reshape(3, 3)
        # Wrist camera frame: +z_cam = -R_t[:,2] (downward approach), +x_cam = R_t[:,0], +y_cam = -R_t[:,1]
        R_wc = np.column_stack([R_t[:, 0], -R_t[:, 1], -R_t[:, 2]])
        for obj in objects:
            p_cam = R_wc.T @ (np.asarray(obj.position, dtype=np.float64) - p_t)
            z = float(p_cam[2])
            if z < 0.02 or z > 1.0:
                continue
            u = focal_px * (p_cam[0] / z) + cx
            v = focal_px * (p_cam[1] / z) + cy
            px_scale = focal_px / max(z, 0.04)
            rx = max(6, int(0.5 * obj.dims[0] * px_scale))
            ry = max(6, int(0.5 * obj.dims[1] * px_scale))
            col = obj.color_rgb
            dark = tuple(max(0, c - 40) for c in col)
            if obj.shape_id == 0:
                draw.ellipse([u - rx, v - rx, u + rx, v + rx], fill=col, outline=dark, width=2)
            else:
                draw.rectangle([u - rx, v - ry, u + rx, v + ry], fill=col, outline=dark, width=2)
        return np.asarray(img, dtype=np.uint8)
