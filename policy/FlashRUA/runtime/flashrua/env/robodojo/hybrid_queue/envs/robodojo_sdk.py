"""Typed, Zero-Oracle 6-DoF + Dual-Arm + Calibrated Multi-View Visual-Geometry SDK.

Exposes a clean synchronous Python API (`robot`) inside `EpisodeSandbox` while bridging
all simulator steps cleanly onto the main thread through `RoboDojoRealtimeExecutor`.

Strictly zero-privileged-state:
- Uses ONLY public RGB cameras (`cam_head`, `cam_left_wrist`, `cam_right_wrist`),
  encoder proprioception, calibrated camera intrinsics/extrinsics, and SAM3/Depth HTTP perception.
- Never exposes `TASK_ENV`, simulator object states, or reward/success internals.
"""

from __future__ import annotations

import asyncio
import inspect
import math
from typing import Any, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw

from ..commands import Command
from ..runtime.evidence import AdmittedAction
from .robodojo_constants import (
    _FAST_ARM_CRUISE_RAD,
    _FAST_ARM_STEP_RAD,
    _FREE_ARM_CRUISE_RAD,
    _FREE_ARM_STEP_RAD,
    _LOADED_ARM_CRUISE_RAD,
    _LOADED_ARM_STEP_RAD,
    _MAX_SEG_STEPS,
    _SLOW_ARM_CRUISE_RAD,
    _SLOW_ARM_STEP_RAD,
    _TRAP_RAMP_STEPS,
)
from .robodojo_cv_primitives import (
    crop_zoom,
    diff_frames,
    find_circles,
    find_color_blobs,
    overlay_points_on_image,
    stack_grid,
)
from .robodojo_kinematics import (
    TABLE_SURFACE_Z,
    X5A_JOINT_LIMITS,
    flange_pose_to_grasp_values,
    grasp_values_to_flange_pose,
    matrix_to_quat_wxyz,
    quat_wxyz_to_matrix,
    resample_path_fixed_steps,
    rot_x,
    trapezoidal_step_count,
)
from .robodojo_perception import (
    HEAD_CAM,
    CameraModel,
    calibrate_head_depth_to_table,
    ee_pose_to_wrist_cam,
    encode_png,
    make_temporal_filmstrip_png,
    pixel_to_ray,
    pixel_to_world_at_z,
    query_depth_http,
    triangulate_rays,
    world_to_pixel,
)


def _run_coro(coro: Any) -> Any:
    """Run an executor coroutine synchronously inside the sandbox worker thread."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is not None and loop.is_running():
        raise RuntimeError("RoboDojoRobotSDK must be called from the synchronous sandbox worker thread")
    return asyncio.run(coro)


class RoboDojoRobotSDK:
    """Non-privileged robotics SDK preloaded as `robot` in `EpisodeSandbox`."""

    def __init__(self, executor: Any) -> None:
        self.__ex = executor
        self._frame_history: list[dict[str, Any]] = []
        self._turn_receipts: list[str] = []
        self._turn_images: list[tuple[str, bytes]] = []
        self._turn_steps: int = 0
        self._record_snapshot("init")

    # ------------------------------------------------- turn capture bookkeeping
    def begin_turn_capture(self) -> None:
        self._turn_receipts = []
        self._turn_images = []
        self._turn_steps = 0

    def end_turn_capture(self) -> tuple[list[str], list[tuple[str, bytes]], int]:
        return list(self._turn_receipts), list(self._turn_images), int(self._turn_steps)

    def _record_snapshot(self, tag: str = "") -> int:
        head = self.__ex._raw_cam_rgb("cam_head")
        lw = self.__ex._raw_cam_rgb("cam_left_wrist")
        rw = self.__ex._raw_cam_rgb("cam_right_wrist")
        entry = {
            "idx": len(self._frame_history),
            "step": int(self.__ex._sim_step()),
            "tag": tag,
            "head": head.copy() if head is not None else None,
            "left_wrist": lw.copy() if lw is not None else None,
            "right_wrist": rw.copy() if rw is not None else None,
            "left_ee": self.__ex._ee_pose("left").copy() if self.__ex._ee_pose("left") is not None else None,
            "right_ee": self.__ex._ee_pose("right").copy() if self.__ex._ee_pose("right") is not None else None,
        }
        # Keep bounded history (pin first 12 + latest 48 frames so RAM stays tiny)
        if len(self._frame_history) >= 64:
            self._frame_history = self._frame_history[:12] + self._frame_history[-48:]
        self._frame_history.append(entry)
        if hasattr(self.__ex, "_record_posed_frames"):
            self.__ex._record_posed_frames(auto_stereo=(tag not in ("init", "observe")))
        return entry["idx"]

    def _cam_model(self, cam: str, frame_idx: int | None = None) -> CameraModel:
        c = str(cam).strip().lower()
        if c in ("head", "cam_head"):
            return HEAD_CAM
        if frame_idx is not None and 0 <= frame_idx < len(self._frame_history):
            ee = self._frame_history[frame_idx]["left_ee" if "left" in c else "right_ee"]
        else:
            ee = self.__ex._ee_pose("left" if "left" in c else "right")
        if ee is None:
            raise RuntimeError(f"Wrist camera pose unavailable for {cam!r}")
        return ee_pose_to_wrist_cam(ee, name=f"cam_{c}")

    # ------------------------------------------------- 0-step observation & vision
    def observe(self) -> dict[str, Any]:
        """Return live RGB arrays, measured dual-arm poses, gripper widths, and Scene Table (0 sim steps)."""
        ex = self.__ex
        head = ex._raw_cam_rgb("cam_head")
        lw = ex._raw_cam_rgb("cam_left_wrist")
        rw = ex._raw_cam_rgb("cam_right_wrist")
        idx = self._record_snapshot("observe")
        arms: dict[str, Any] = {}
        for arm in ("left", "right"):
            gv = ex._grasp_values(arm)
            ee = ex._ee_pose(arm)
            arms[arm] = {
                "pos": [round(float(gv["x"]), 4), round(float(gv["y"]), 4), round(float(gv["z"]), 4)] if gv else None,
                "rpy_deg": [
                    round(float(ex._arm_roll_deg[arm]), 1),
                    round(float(ex._arm_pitch_deg[arm]), 1),
                    round(float(ex._arm_yaw_deg[arm]), 1),
                ],
                "flange_pose": [round(float(v), 5) for v in ee[:7]] if ee is not None else None,
                "gripper_cmd": round(float(ex._latched_grip[arm]), 3),
                "gripper_meas": round(float(ex._measured_grip_norm(arm)), 3),
                "held": ex._arm_held_ref[arm] if ex._arm_held[arm] else None,
            }
        snap = ex.scene_mgr.current()
        scene_list = [
            {
                "ref": el.ref,
                "label": el.label,
                "center_xyz": [round(float(v), 4) for v in el.center_xyz],
                "z_top": round(float(el.z_top), 4),
                "z_min": round(float(el.z_min), 4),
                "rim_xyz": [round(float(v), 4) for v in el.rim_xyz],
                "bbox_px": list(el.mask_bbox_px) if el.mask_bbox_px else None,
                "visible": bool(el.visible),
                "attached": bool(el.attached),
                "color": ex._obj_color.get((int(el.obj_id), int(el.incarnation)), ""),
            }
            for el in sorted(snap.elements.values(), key=lambda e: e.obj_id)
        ]
        return {
            "frame_idx": idx,
            "step": int(ex._sim_step()),
            "head": head.copy() if head is not None else None,
            "left_wrist": lw.copy() if lw is not None else None,
            "right_wrist": rw.copy() if rw is not None else None,
            "left": arms["left"],
            "right": arms["right"],
            "scene": scene_list,
            "table_z": float(TABLE_SURFACE_Z),
        }

    def replay(self, frame_idx: int, camera: str = "head") -> Optional[np.ndarray]:
        """Return a recorded RGB frame (0 sim steps; supports negative indices like -1)."""
        if not self._frame_history:
            return None
        try:
            entry = self._frame_history[int(frame_idx)]
        except IndexError:
            return None
        c = str(camera).strip().lower().replace("cam_", "")
        arr = entry.get(c)
        return arr.copy() if arr is not None else None

    def num_frames(self) -> int:
        return len(self._frame_history)

    def display(self, img: Any, caption: str = "") -> str:
        """Attach a custom RGB numpy array or PIL.Image (crop, overlay, diff, grid) to next VLM turn (0 steps)."""
        if isinstance(img, Image.Image):
            arr = np.ascontiguousarray(np.asarray(img.convert("RGB"), dtype=np.uint8))
        elif isinstance(img, np.ndarray):
            if img.ndim == 2:
                arr = np.ascontiguousarray(np.stack([img, img, img], axis=-1), dtype=np.uint8)
            elif img.ndim == 3 and img.shape[2] >= 3:
                arr = np.ascontiguousarray(img[:, :, :3], dtype=np.uint8)
            else:
                raise ValueError(f"display(img) requires HxW or HxWx3 RGB array/PIL.Image, got shape {img.shape}")
        else:
            raise ValueError(f"display(img) requires RGB numpy array or PIL.Image, got {type(img).__name__}")
        if caption:
            im = Image.fromarray(arr)
            draw = ImageDraw.Draw(im)
            draw.rectangle([(0, 0), (im.width - 1, 20)], fill=(14, 18, 26))
            draw.text((6, 3), str(caption)[:64], fill=(255, 232, 95))
            arr = np.asarray(im, dtype=np.uint8)
        png = encode_png(arr)
        if len(self._turn_images) < 4:
            self._turn_images.append((str(caption or f"img_{len(self._turn_images)}"), png))
        return f"displayed {arr.shape[1]}x{arr.shape[0]} ({caption})"

    def sam3(self, prompt: str) -> list[dict[str, Any]]:
        """Query SAM3 + calibrated 3D grounding on live cam_head for a phrase (0 sim steps)."""
        ex = self.__ex
        if not ex.sam3_url:
            return []
        snap, _ = ex._scan_head_sam3([str(prompt).strip()])
        out = []
        for el in sorted(snap.elements.values(), key=lambda e: e.obj_id):
            if str(prompt).strip().lower() in el.label.lower() or el.visible:
                out.append(
                    {
                        "ref": el.ref,
                        "label": el.label,
                        "center_xyz": [round(float(v), 4) for v in el.center_xyz],
                        "z_top": round(float(el.z_top), 4),
                        "z_min": round(float(el.z_min), 4),
                        "rim_xyz": [round(float(v), 4) for v in el.rim_xyz],
                        "bbox_px": list(el.mask_bbox_px) if el.mask_bbox_px else None,
                        "score": round(float(el.score), 3),
                        "color": ex._obj_color.get((int(el.obj_id), int(el.incarnation)), ""),
                    }
                )
        self._turn_receipts.append(f"sam3({prompt!r}) -> {len(out)} visible objects")
        return out

    def depth_head(self) -> Optional[np.ndarray]:
        """Return calibrated metric camera-Z depth map (H, W) for cam_head (0 sim steps, cached per step)."""
        ex = self.__ex
        if hasattr(ex, "_depth_head_metric"):
            d = ex._depth_head_metric()
            return d.copy() if d is not None else None
        cur_step = int(ex._sim_step())
        if ex._cached_depth_step == cur_step and ex._cached_depth_map is not None:
            return ex._cached_depth_map.copy()
        head_rgb = ex._raw_cam_rgb("cam_head")
        if head_rgb is None or not ex.sam3_url:
            return None
        raw_d = query_depth_http(head_rgb, ex.sam3_url, timeout_s=4.0)
        if raw_d is None:
            return None
        cal = calibrate_head_depth_to_table(raw_d)
        if cal is None:
            return None
        ex._cached_depth_step = cur_step
        ex._cached_depth_map = cal[0]
        return cal[0].copy()

    def _resolve_target_xy(self, target: str | Sequence[float]) -> Optional[tuple[float, float]]:
        if isinstance(target, str):
            el = self.__ex.scene_mgr.current().get(target)
            if el is None:
                return None
            return float(el.center_xyz[0]), float(el.center_xyz[1])
        arr = [float(v) for v in target]
        if len(arr) < 2:
            return None
        return arr[0], arr[1]

    def map_measure(self, target: str | Sequence[float], radius: float = 0.08) -> dict[str, Any]:
        """Measure exact 3D metric geometry (z_top, z_p90, XY bbox & size_cm) from persistent MetricSceneMap (0 steps)."""
        ex = self.__ex
        xy = self._resolve_target_xy(target)
        if xy is None:
            return {"ok": False, "detail": f"unresolved_target:{target}"}
        ex._ensure_head_fused()
        res = ex.scene_map.query_region(xy[0], xy[1], radius=float(radius))
        self._turn_receipts.append(
            f"map_measure({target!r}) -> ok={res.get('ok')} z_top={res.get('z_top')} n={res.get('n_pts', 0)}"
        )
        return res

    def map_opening(self, target: str | Sequence[float], radius: float = 0.075) -> dict[str, Any]:
        """Detect exact hollow container rim Z & opening center [cx, cy, rim_z] from MetricSceneMap (0 steps)."""
        ex = self.__ex
        xy = self._resolve_target_xy(target)
        if xy is None:
            return {"ok": False, "detail": f"unresolved_target:{target}"}
        ex._ensure_head_fused()
        res = ex.scene_map.query_opening(xy[0], xy[1], radius=float(radius))
        self._turn_receipts.append(
            f"map_opening({target!r}) -> ok={res.get('ok')} opening={res.get('opening_xyz')} outer_r={res.get('outer_radius_m')}"
        )
        return res

    def check_clearance(
        self,
        arm: str,
        waypoints: Sequence[Sequence[float]],
        payload_radius: float = 0.032,
        ignore_xy: Optional[Sequence[Sequence[float]]] = None,
    ) -> dict[str, Any]:
        """Check swept 3D obstacle & held-payload clearance along waypoints against MetricSceneMap (0 steps)."""
        ex = self.__ex
        a = str(arm).strip().lower()
        ex._ensure_head_fused()
        pts = [list(map(float, wp[:3])) for wp in waypoints]
        gv = ex._grasp_values(a)
        if gv is not None and pts:
            pts = [[float(gv["x"]), float(gv["y"]), float(gv["z"])]] + pts
        res = ex.scene_map.check_clearance(pts, payload_radius=float(payload_radius), ignore_xy=ignore_xy)
        self._turn_receipts.append(
            f"check_clearance({a}, {len(waypoints)}wps) -> ok={res.get('ok')} min_clr={res.get('min_clearance_m')} transit_z={res.get('suggested_transit_z')}"
        )
        return res

    def stereo_scan(self, cam: str = "left_wrist") -> dict[str, Any]:
        """Fuse FoundationStereo sub-2mm two-view metric depth for `cam` into MetricSceneMap (0 steps)."""
        ex = self.__ex
        ex._ensure_head_fused()
        res = ex.fuse_stereo_for_camera(cam=str(cam))
        self._turn_receipts.append(
            f"stereo_scan({cam!r}) -> ok={res.get('ok')} B={res.get('baseline_m')} vox={res.get('total_voxels')}"
        )
        return res

    def measure_3d(
        self,
        u_px: float,
        v_px: float,
        cam: str = "head",
        z_plane: Optional[float] = None,
    ) -> Optional[list[float]]:
        """Project pixel (u_px, v_px) into calibrated 3D world [x, y, z] meters (0 sim steps)."""
        cm = self._cam_model(cam)
        if z_plane is not None:
            pt = pixel_to_world_at_z(cm, float(u_px), float(v_px), float(z_plane))
            return [round(float(v), 4) for v in pt] if pt is not None else None
        if cm.name == "cam_head":
            dmap = self.depth_head()
            if dmap is not None:
                h, w = dmap.shape[:2]
                ui = max(0, min(w - 1, int(round(u_px))))
                vi = max(0, min(h - 1, int(round(v_px))))
                patch = dmap[max(0, vi - 2) : min(h, vi + 3), max(0, ui - 2) : min(w, ui + 3)]
                valid = patch[np.isfinite(patch) & (patch > 0.15) & (patch < 2.2)]
                if valid.size > 0:
                    z_cam = float(np.median(valid))
                    orig, ray = pixel_to_ray(cm, float(u_px), float(v_px))
                    cos_ang = max(0.25, float(np.dot(ray, cm.T_c2w[:3, 2])))
                    pt = orig + ray * (z_cam / cos_ang)
                    if np.all(np.isfinite(pt)):
                        return [round(float(pt[0]), 4), round(float(pt[1]), 4), round(max(TABLE_SURFACE_Z, float(pt[2])), 4)]
        pt_tbl = pixel_to_world_at_z(cm, float(u_px), float(v_px), TABLE_SURFACE_Z)
        return [round(float(v), 4) for v in pt_tbl] if pt_tbl is not None else None

    def triangulate(
        self,
        u1_px: float,
        v1_px: float,
        u2_px: float,
        v2_px: float,
        cam1: str = "head",
        cam2: str = "left_wrist",
        frame1_idx: Optional[int] = None,
        frame2_idx: Optional[int] = None,
    ) -> Optional[dict[str, Any]]:
        """Two-view calibrated ray triangulation returning {xyz, ray_gap_m} (0 sim steps)."""
        c1 = self._cam_model(cam1, frame1_idx)
        c2 = self._cam_model(cam2, frame2_idx)
        r1 = pixel_to_ray(c1, float(u1_px), float(v1_px))
        r2 = pixel_to_ray(c2, float(u2_px), float(v2_px))
        res = triangulate_rays(r1, r2)
        if res is None:
            return None
        pt = res["xyz"]
        gap_m = float(res.get("skew_m", res.get("ray_gap_m", 0.0)))
        return {"xyz": [round(float(v), 4) for v in pt], "ray_gap_m": round(gap_m, 4)}

    def world_to_pixel(self, *args: Any, cam: str = "head") -> Optional[list[float]]:
        """Project a 3D world [x, y, z] point (or x, y, z) onto camera pixel [u, v] (0 sim steps)."""
        if len(args) == 1:
            xyz = args[0]
        elif len(args) == 2 and isinstance(args[1], str):
            xyz, cam = args[0], args[1]
        elif len(args) == 3:
            xyz = (float(args[0]), float(args[1]), float(args[2]))
        elif len(args) == 4 and isinstance(args[3], str):
            xyz, cam = (float(args[0]), float(args[1]), float(args[2])), args[3]
        else:
            raise TypeError("world_to_pixel expects ([x, y, z], cam='head') or (x, y, z, cam='head')")
        cm = self._cam_model(cam)
        uv = world_to_pixel(cm, xyz, check_bounds=False)
        return [round(float(uv[0]), 1), round(float(uv[1]), 1)] if uv is not None else None

    def overlay_3d(self, points_3d: dict[str, Sequence[float]], cam: str = "head") -> Optional[np.ndarray]:
        """Project {label: [x, y, z]} onto camera image and draw labeled crosshairs (0 sim steps)."""
        ex = self.__ex
        c = str(cam).strip().lower()
        cam_key = "cam_head" if c in ("head", "cam_head") else ("cam_left_wrist" if "left" in c else "cam_right_wrist")
        img = ex._raw_cam_rgb(cam_key)
        if img is None:
            return None
        uv_map: dict[str, Sequence[float]] = {}
        for k, xyz in points_3d.items():
            uv = self.world_to_pixel(xyz, cam=cam)
            if uv is not None:
                uv_map[str(k)] = uv
        return overlay_points_on_image(img, uv_map)

    @staticmethod
    def _path_step_count(path: np.ndarray, end_rad: float, cruise_rad: float) -> int:
        arr = np.asarray(path, dtype=np.float64)
        max_rad = float(np.sum(np.max(np.abs(np.diff(arr, axis=0)), axis=1))) if arr.ndim == 2 and len(arr) > 1 else 0.0
        return trapezoidal_step_count(max_rad, end_rad, cruise_rad, ramp=_TRAP_RAMP_STEPS)

    # ------------------------------------------------- 6-DoF & dual-arm motion
    @staticmethod
    def _wrap180(deg: float) -> float:
        v = (float(deg) + 180.0) % 360.0 - 180.0
        return 180.0 if v == -180.0 else v

    def find_feasible_pose(
        self,
        arm: str,
        pos: Sequence[float],
        rpy_deg: Optional[Sequence[float]] = None,
        *,
        yaw_candidates: Optional[Sequence[float]] = None,
        pitch_offsets: Sequence[float] = (0.0, 15.0, -15.0, 30.0, -30.0),
        roll_offsets: Sequence[float] = (0.0, 15.0, -15.0),
        allow_jaw_flip: bool = True,
        max_candidates: int = 24,
    ) -> dict[str, Any]:
        """Search local 6-DoF IK neighborhood around (pos, rpy_deg) for nearest feasible orientation (0 sim steps)."""
        ex = self.__ex
        a = str(arm).strip().lower()
        if a not in ("left", "right"):
            raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")
        tx, ty, tz = float(pos[0]), float(pos[1]), float(pos[2])
        r0 = float(rpy_deg[0]) if rpy_deg is not None else float(ex._arm_roll_deg[a])
        p0 = float(rpy_deg[1]) if rpy_deg is not None else float(ex._arm_pitch_deg[a])
        y0 = float(rpy_deg[2]) if rpy_deg is not None else float(ex._arm_yaw_deg[a])

        if yaw_candidates is not None:
            yaws = [self._wrap180(float(y)) for y in yaw_candidates]
        else:
            yaws = [self._wrap180(y0 + dy) for dy in (0.0, 180.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 150.0, -150.0)]

        scored: list[tuple[float, float, float, float]] = []
        seen: set[tuple[int, int, int]] = set()
        for dp in pitch_offsets:
            p = p0 + float(dp)
            if p < -90.0 or p > 120.0:
                continue
            for dr in roll_offsets:
                r = self._wrap180(r0 + float(dr))
                for y in yaws:
                    key = (int(round(r)), int(round(p)), int(round(y)))
                    if key in seen:
                        continue
                    seen.add(key)
                    dy_raw = abs(self._wrap180(y - y0))
                    if allow_jaw_flip and abs(p0) <= 30.0 and abs(r0) <= 25.0:
                        dy_eff = min(dy_raw, abs(180.0 - dy_raw) + 0.5)
                    else:
                        dy_eff = dy_raw
                    cost = abs(float(dp)) * 1.4 + abs(float(dr)) * 1.4 + dy_eff
                    scored.append((cost, r, p, y))
        scored.sort(key=lambda item: item[0])
        cands = scored[: max(1, int(max_candidates))]

        end_rad, cruise_rad = (
            (_LOADED_ARM_STEP_RAD, _LOADED_ARM_CRUISE_RAD)
            if ex._arm_held[a]
            else (_FREE_ARM_STEP_RAD, _FREE_ARM_CRUISE_RAD)
        )
        tried = 0
        last_err = "no_candidates"
        for allow_rad in (False, True):
            subset = cands if not allow_rad else cands[: min(6, len(cands))]
            for cost, r, p, y in subset:
                tried += 1
                path, _, _, err = _run_coro(
                    ex._plan_arm_hybrid_async(
                        a,
                        (tx, ty, tz),
                        pitch_deg=p,
                        roll_deg=r,
                        yaw_deg=y,
                        strict_contact=False,
                        allow_radial_tilt=allow_rad,
                    )
                )
                if err is None and path is not None:
                    est_steps = self._path_step_count(path, end_rad, cruise_rad)
                    rec = (
                        f"find_feasible_pose({a}, [{tx:.3f},{ty:.3f},{tz:.3f}]) -> "
                        f"feasible rpy=[{r:.1f},{p:.1f},{y:.1f}] (~{est_steps}steps, tried {tried})"
                    )
                    self._turn_receipts.append(rec)
                    return {
                        "ok": True,
                        "status": "feasible",
                        "arm": a,
                        "pos": [round(tx, 4), round(ty, 4), round(tz, 4)],
                        "rpy_deg": [round(r, 1), round(p, 1), round(y, 1)],
                        "ang_delta_deg": round(float(cost), 1),
                        "est_steps": int(est_steps),
                        "tried": tried,
                        "steps": 0,
                    }
                last_err = str(err)
        rec = f"find_feasible_pose({a}, [{tx:.3f},{ty:.3f},{tz:.3f}]) -> ik_failed (tried {tried}: {last_err})"
        self._turn_receipts.append(rec)
        return {"ok": False, "status": "ik_failed", "arm": a, "tried": tried, "detail": last_err, "steps": 0}

    def move_to(
        self,
        arm: str,
        pos: Sequence[float],
        rpy_deg: Optional[Sequence[float]] = None,
        *,
        speed: str = "normal",
        strict: bool = False,
        dry_run: bool = False,
        auto_ori: bool = False,
    ) -> dict[str, Any]:
        """Move arm to 6-DoF world pose (pos=[x,y,z], optional rpy_deg=[roll,pitch,yaw]). Set dry_run=True for 0-step IK check or auto_ori=True for local feasible-orientation fallback."""
        ex = self.__ex
        a = str(arm).strip().lower()
        if a not in ("left", "right"):
            raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")
        tx, ty, tz = float(pos[0]), float(pos[1]), float(pos[2])
        roll = float(rpy_deg[0]) if rpy_deg is not None else float(ex._arm_roll_deg[a])
        pitch = float(rpy_deg[1]) if rpy_deg is not None else float(ex._arm_pitch_deg[a])
        yaw = float(rpy_deg[2]) if rpy_deg is not None else float(ex._arm_yaw_deg[a])
        path, target_fl, _, err = _run_coro(
            ex._plan_arm_hybrid_async(
                a, (tx, ty, tz), pitch_deg=pitch, roll_deg=roll, yaw_deg=yaw, strict_contact=bool(strict), allow_radial_tilt=False
            )
        )
        used_radial_tilt = False
        if (err is not None or path is None) and (rpy_deg is None or not strict):
            path_r, target_fl_r, _, err_r = _run_coro(
                ex._plan_arm_hybrid_async(
                    a, (tx, ty, tz), pitch_deg=pitch, roll_deg=roll, yaw_deg=yaw, strict_contact=bool(strict), allow_radial_tilt=True
                )
            )
            if err_r is None and path_r is not None:
                path, target_fl, err = path_r, target_fl_r, None
                used_radial_tilt = True
        if (err is not None or path is None) and auto_ori:
            sol = self.find_feasible_pose(a, [tx, ty, tz], [roll, pitch, yaw], max_candidates=16)
            if sol.get("ok"):
                roll, pitch, yaw = [float(v) for v in sol["rpy_deg"]]
                path, target_fl, _, err = _run_coro(
                    ex._plan_arm_hybrid_async(
                        a, (tx, ty, tz), pitch_deg=pitch, roll_deg=roll, yaw_deg=yaw, strict_contact=bool(strict), allow_radial_tilt=False
                    )
                )
                if err is not None or path is None:
                    path, target_fl, _, err = _run_coro(
                        ex._plan_arm_hybrid_async(
                            a, (tx, ty, tz), pitch_deg=pitch, roll_deg=roll, yaw_deg=yaw, strict_contact=bool(strict), allow_radial_tilt=True
                        )
                    )
                    if err is None and path is not None:
                        used_radial_tilt = True
        if err is not None or path is None:
            rec = f"move_to({a}, [{tx:.3f},{ty:.3f},{tz:.3f}], dry_run={dry_run}) -> ik_failed: {err}"
            self._turn_receipts.append(rec)
            return {"ok": False, "status": "ik_failed", "detail": str(err), "steps": 0}
        if speed == "slow":
            end_rad, cruise_rad = _SLOW_ARM_STEP_RAD, _SLOW_ARM_CRUISE_RAD
        elif speed == "fast":
            end_rad, cruise_rad = _FAST_ARM_STEP_RAD, _FAST_ARM_CRUISE_RAD
        elif ex._arm_held[a]:
            end_rad, cruise_rad = _LOADED_ARM_STEP_RAD, _LOADED_ARM_CRUISE_RAD
        else:
            end_rad, cruise_rad = _FREE_ARM_STEP_RAD, _FREE_ARM_CRUISE_RAD
        est_steps = self._path_step_count(path, end_rad, cruise_rad)
        if dry_run:
            rec = f"dry_run move_to({a}, [{tx:.3f},{ty:.3f},{tz:.3f}]) -> feasible (~{est_steps} steps)"
            self._turn_receipts.append(rec)
            return {
                "ok": True,
                "status": "feasible",
                "est_steps": int(est_steps),
                "rpy_deg": [round(roll, 1), round(pitch, 1), round(yaw, 1)],
                "steps": 0,
            }
        cancel_ev = asyncio.Event()
        steps, _, fault = _run_coro(
            ex._play_joint_path(a, path, grip_target=float(ex._latched_grip[a]), profile=speed, cancel_ev=cancel_ev)
        )
        self._turn_steps += int(steps)
        ex._push_frame()
        self._record_snapshot(f"move_to_{a}")
        if fault is None or ex.is_episode_end():
            if used_radial_tilt:
                gv_after = ex._grasp_values(a)
                if gv_after is not None:
                    ex._arm_roll_deg[a] = float(gv_after["roll_deg"])
                    ex._arm_pitch_deg[a] = float(gv_after["pitch_deg"])
                    ex._arm_yaw_deg[a] = float(gv_after["yaw_deg"])
            else:
                ex._arm_roll_deg[a] = roll
                ex._arm_pitch_deg[a] = pitch
                ex._arm_yaw_deg[a] = yaw
            ex._arm_yaw_explicit[a] = True
        arr_ok, pos_mm, ang_deg, arr_s = ex._check_arrival(a, target_fl, strict=bool(strict))
        ok = (fault is None and arr_ok) or ex.is_episode_end()
        rec = f"move_to({a}, [{tx:.3f},{ty:.3f},{tz:.3f}]) -> {'ok' if ok else (fault or 'arrival_error')} ({steps}steps, {arr_s})"
        self._turn_receipts.append(rec)
        return {"ok": bool(ok), "status": "ok" if ok else (fault or "arrival_error"), "steps": int(steps), "pos_err_mm": round(float(pos_mm), 1), "ang_err_deg": round(float(ang_deg), 1), "detail": arr_s}

    def move_by(
        self,
        arm: str,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        frame: str = "world",
        speed: str = "normal",
        strict: bool = False,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Translate arm by (dx, dy, dz) meters in 'world' or 'tcp' frame."""
        ex = self.__ex
        a = str(arm).strip().lower()
        gv = ex._grasp_values(a)
        if gv is None:
            return {"ok": False, "status": "no_pose", "steps": 0}
        d_vec = np.array([float(dx), float(dy), float(dz)], dtype=np.float64)
        if str(frame).strip().lower() == "tcp":
            ee = ex._ee_pose(a)
            if ee is not None:
                R = quat_wxyz_to_matrix(ee[3:7])
                d_vec = R @ d_vec
        target = [float(gv["x"]) + float(d_vec[0]), float(gv["y"]) + float(d_vec[1]), float(gv["z"]) + float(d_vec[2])]
        return self.move_to(a, target, speed=speed, strict=strict, dry_run=dry_run)

    def rotate_by(
        self,
        arm: str,
        droll: float = 0.0,
        dpitch: float = 0.0,
        dyaw: float = 0.0,
        speed: str = "normal",
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Rotate arm in place by delta (droll, dpitch, dyaw) degrees."""
        ex = self.__ex
        a = str(arm).strip().lower()
        gv = ex._grasp_values(a)
        if gv is None:
            return {"ok": False, "status": "no_pose", "steps": 0}
        rpy = [
            float(ex._arm_roll_deg[a]) + float(droll),
            float(ex._arm_pitch_deg[a]) + float(dpitch),
            float(ex._arm_yaw_deg[a]) + float(dyaw),
        ]
        return self.move_to(a, [float(gv["x"]), float(gv["y"]), float(gv["z"])], rpy_deg=rpy, speed=speed, dry_run=dry_run)

    def set_gripper(self, arm: str, open_ratio: float, steps: int = 8) -> dict[str, Any]:
        """Set arm gripper openness in [0.0 (firm closed), 1.0 (fully open)]."""
        ex = self.__ex
        a = str(arm).strip().lower()
        other = "right" if a == "left" else "left"
        g_val = float(max(0.0, min(1.0, open_ratio)))
        n = max(2, int(steps))
        q_a = ex._arm_joints(a).astype(np.float32)
        q_o = ex._arm_joints(other).astype(np.float32)
        ran = 0
        prev_meas = float(ex._measured_grip_norm(a))
        still_ticks = 0
        for _ in range(n):
            if ex.is_episode_end():
                break
            _run_coro(
                ex._step_official_action_async(
                    {
                        f"{a}_arm_joint_state": q_a.copy(),
                        f"{other}_arm_joint_state": q_o.copy(),
                        f"{a}_ee_joint_state": np.asarray([g_val], dtype=np.float32),
                        f"{other}_ee_joint_state": np.asarray([float(ex._latched_grip[other])], dtype=np.float32),
                    }
                )
            )
            ran += 1
            cur_meas = float(ex._measured_grip_norm(a))
            if abs(cur_meas - prev_meas) < 0.004:
                still_ticks += 1
            else:
                still_ticks = 0
            prev_meas = cur_meas
            # Early-stop once fingers have settled for 2 consecutive ticks after initial travel
            if ran >= 3 and still_ticks >= 2:
                break
        ex._latched_grip[a] = g_val
        meas = round(float(ex._measured_grip_norm(a)), 3)
        if g_val > 0.5:
            ex._clear_arm_held(a)
        elif g_val <= 0.25 and meas > 0.012:
            # Pure proprioceptive grasp detection: jaws stopped on an object (>1mm wide),
            # so subsequent motions automatically use gentle loaded-arm speed and pour() works!
            ex._arm_held[a] = True
            if not ex._arm_held_ref[a]:
                ex._arm_held_ref[a] = "grasped_object"
        self._turn_steps += ran
        ex._push_frame()
        self._record_snapshot(f"grip_{a}")
        rec = f"set_gripper({a}, {g_val:.2f}) -> meas={meas:.3f} held={bool(ex._arm_held[a])} ({ran}steps)"
        self._turn_receipts.append(rec)
        return {"ok": True, "steps": ran, "gripper_meas": meas, "held": bool(ex._arm_held[a])}

    def help(self, method_name: Optional[str] = None) -> str:
        """Return exact signatures & docstrings for robot SDK methods (0 sim steps)."""
        public = sorted(m for m in dir(self) if not m.startswith("_") and callable(getattr(self, m, None)))
        if method_name:
            fn = getattr(self, str(method_name), None)
            if fn is None or str(method_name).startswith("_"):
                return f"Unknown robot method {method_name!r}. Available: {public}"
            return f"robot.{method_name}{inspect.signature(fn)}\n  {(inspect.getdoc(fn) or '').splitlines()[0] if inspect.getdoc(fn) else ''}"
        lines = []
        for m in public:
            fn = getattr(self, m)
            doc = (inspect.getdoc(fn) or "").splitlines()[0] if inspect.getdoc(fn) else ""
            lines.append(f"robot.{m}{inspect.signature(fn)} -- {doc}")
        return "\n".join(lines)

    def get_joints(self, arm: str) -> list[float]:
        """Return current proprioceptive 6-DoF arm joint angles [j1..j6] in radians (0 sim steps)."""
        a = str(arm).strip().lower()
        if a not in ("left", "right"):
            raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")
        return [round(float(v), 5) for v in self.__ex._arm_joints(a)]

    def fk(self, arm: str, q_rad: Optional[Sequence[float]] = None) -> dict[str, Any]:
        """Analytical ARX-X5A forward kinematics for joint angles q_rad (default: current joints, 0 sim steps)."""
        ex = self.__ex
        a = str(arm).strip().lower()
        if a not in ("left", "right"):
            raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")
        q = np.asarray(q_rad if q_rad is not None else ex._arm_joints(a), dtype=np.float64)
        kin = ex._kin_map.get(a)
        if kin is None:
            return {"ok": False, "detail": "kinematics model unavailable"}
        fl_pos, fl_R, gr_pos, _, tips = kin.fk(q)
        return {
            "ok": True,
            "flange_pos": [round(float(v), 4) for v in fl_pos],
            "grasp_pos": [round(float(v), 4) for v in gr_pos],
            "flange_R": [[round(float(x), 5) for x in row] for row in fl_R],
            "tips": [[round(float(x), 4) for x in pt] for pt in tips],
        }

    def move_joints(
        self,
        arm: str,
        q_rad: Sequence[float],
        speed: str = "normal",
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Move arm smoothly in joint space to target 6-DoF angles q_rad (clamped to ARX-X5A joint limits)."""
        ex = self.__ex
        a = str(arm).strip().lower()
        if a not in ("left", "right"):
            raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")
        if len(q_rad) != 6:
            raise ValueError(f"q_rad must have length 6, got {len(q_rad)}")
        q_cur = np.asarray(ex._arm_joints(a), dtype=np.float64)
        q_tgt = np.array(
            [max(lo, min(hi, float(val))) for val, (lo, hi) in zip(q_rad, X5A_JOINT_LIMITS)],
            dtype=np.float64,
        )
        path = np.stack([q_cur, q_tgt], axis=0)
        if speed == "slow":
            end_rad, cruise_rad = _SLOW_ARM_STEP_RAD, _SLOW_ARM_CRUISE_RAD
        elif speed == "fast":
            end_rad, cruise_rad = _FAST_ARM_STEP_RAD, _FAST_ARM_CRUISE_RAD
        elif ex._arm_held[a]:
            end_rad, cruise_rad = _LOADED_ARM_STEP_RAD, _LOADED_ARM_CRUISE_RAD
        else:
            end_rad, cruise_rad = _FREE_ARM_STEP_RAD, _FREE_ARM_CRUISE_RAD
        est_steps = self._path_step_count(path, end_rad, cruise_rad)
        if dry_run:
            return {"ok": True, "status": "feasible", "est_steps": int(est_steps), "q_clamped": [round(float(v), 4) for v in q_tgt], "steps": 0}
        cancel_ev = asyncio.Event()
        steps, _, fault = _run_coro(
            ex._play_joint_path(a, path, grip_target=float(ex._latched_grip[a]), profile=speed, cancel_ev=cancel_ev)
        )
        self._turn_steps += int(steps)
        ex._push_frame()
        self._record_snapshot(f"move_joints_{a}")
        gv = ex._grasp_values(a)
        if gv is not None:
            ex._arm_roll_deg[a] = float(gv["roll_deg"])
            ex._arm_pitch_deg[a] = float(gv["pitch_deg"])
            ex._arm_yaw_deg[a] = float(gv["yaw_deg"])
        ok = fault is None or ex.is_episode_end()
        rec = f"move_joints({a}) -> {'ok' if ok else fault} ({steps}steps)"
        self._turn_receipts.append(rec)
        return {"ok": bool(ok), "status": "ok" if ok else str(fault), "steps": int(steps), "q": self.get_joints(a)}

    def rotate_joint(
        self,
        arm: str,
        joint_idx: int,
        delta_deg: float,
        speed: str = "slow",
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Rotate a single joint (0..5; joint_idx=5 is wrist roll J6 for pure in-place pouring/twisting) by delta_deg."""
        idx = int(joint_idx)
        if not (0 <= idx <= 5):
            raise ValueError(f"joint_idx must be in 0..5, got {joint_idx}")
        q = list(self.get_joints(arm))
        q[idx] += math.radians(float(delta_deg))
        return self.move_joints(arm, q, speed=speed, dry_run=dry_run)

    def execute_trajectory(
        self,
        waypoints: Sequence[dict[str, Any]],
        *,
        speed: str = "normal",
        stop_on_contact: bool = False,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Execute synchronized dual-arm waypoints: [{'left': {'pos': [x,y,z], 'rpy_deg': ...}, 'right': {...}}]."""
        ex = self.__ex
        total_steps = 0
        contact_stops = 0
        for wi, wp in enumerate(waypoints):
            paths: dict[str, np.ndarray] = {}
            fls: dict[str, np.ndarray] = {}
            rpys: dict[str, tuple[float, float, float]] = {}
            for a in ("left", "right"):
                spec = wp.get(a)
                if spec is None:
                    q_cur = ex._arm_joints(a).astype(np.float64)
                    paths[a] = np.stack([q_cur, q_cur], axis=0)
                    continue
                pos = spec["pos"]
                rpy = spec.get("rpy_deg")
                r = float(rpy[0]) if rpy is not None else float(ex._arm_roll_deg[a])
                p = float(rpy[1]) if rpy is not None else float(ex._arm_pitch_deg[a])
                y = float(rpy[2]) if rpy is not None else float(ex._arm_yaw_deg[a])
                path, fl, _, err = _run_coro(
                    ex._plan_arm_hybrid_async(
                        a, (float(pos[0]), float(pos[1]), float(pos[2])), pitch_deg=p, roll_deg=r, yaw_deg=y, strict_contact=False, allow_radial_tilt=False
                    )
                )
                if (err is not None or path is None) and rpy is None:
                    path_r, fl_r, _, err_r = _run_coro(
                        ex._plan_arm_hybrid_async(
                            a, (float(pos[0]), float(pos[1]), float(pos[2])), pitch_deg=p, roll_deg=r, yaw_deg=y, strict_contact=False, allow_radial_tilt=True
                        )
                    )
                    if err_r is None and path_r is not None:
                        path, fl, err = path_r, fl_r, None
                if err is not None or path is None:
                    rec = f"execute_trajectory wp {wi + 1}/{len(waypoints)} {a} -> ik_failed: {err}"
                    self._turn_receipts.append(rec)
                    return {"ok": False, "status": "ik_failed", "waypoint": wi + 1, "arm": a, "detail": str(err), "steps": total_steps}
                paths[a] = path
                fls[a] = fl
                rpys[a] = (r, p, y)
            if speed == "slow":
                end_rad, cruise_rad = _SLOW_ARM_STEP_RAD, _SLOW_ARM_CRUISE_RAD
            elif speed == "fast":
                end_rad, cruise_rad = _FAST_ARM_STEP_RAD, _FAST_ARM_CRUISE_RAD
            elif ex._arm_held["left"] or ex._arm_held["right"]:
                end_rad, cruise_rad = _LOADED_ARM_STEP_RAD, _LOADED_ARM_CRUISE_RAD
            else:
                end_rad, cruise_rad = _FREE_ARM_STEP_RAD, _FREE_ARM_CRUISE_RAD
            n_l = self._path_step_count(paths["left"], end_rad, cruise_rad)
            n_r = self._path_step_count(paths["right"], end_rad, cruise_rad)
            n_sync = max(2, min(_MAX_SEG_STEPS, max(n_l, n_r)))
            if dry_run:
                total_steps += n_sync
                continue
            tl = resample_path_fixed_steps(paths["left"], n_sync)
            tr = resample_path_fixed_steps(paths["right"], n_sync)
            g_l = float(wp.get("left", {}).get("gripper", ex._latched_grip["left"]))
            g_r = float(wp.get("right", {}).get("gripper", ex._latched_grip["right"]))
            prev_q = {"left": ex._arm_joints("left").astype(np.float64), "right": ex._arm_joints("right").astype(np.float64)}
            stall_cnt = {"left": 0, "right": 0}
            for step_i, (ql, qr) in enumerate(zip(tl, tr)):
                if ex.is_episode_end():
                    break
                _run_coro(
                    ex._step_official_action_async(
                        {
                            "left_arm_joint_state": np.asarray(ql, dtype=np.float32),
                            "right_arm_joint_state": np.asarray(qr, dtype=np.float32),
                            "left_ee_joint_state": np.asarray([g_l], dtype=np.float32),
                            "right_ee_joint_state": np.asarray([g_r], dtype=np.float32),
                        }
                    )
                )
                total_steps += 1
                if stop_on_contact and step_i >= 1:
                    hit_contact = False
                    for a_chk, q_cmd in (("left", ql), ("right", qr)):
                        if wp.get(a_chk) is None:
                            continue
                        q_m = ex._arm_joints(a_chk).astype(np.float64)
                        err_max = float(np.max(np.abs(np.asarray(q_cmd, dtype=np.float64) - q_m)))
                        dq_max = float(np.max(np.abs(q_m - prev_q[a_chk])))
                        prev_q[a_chk] = q_m
                        if err_max > 0.12 and dq_max < 0.004:
                            stall_cnt[a_chk] += 1
                            if stall_cnt[a_chk] >= 3:
                                hit_contact = True
                        else:
                            stall_cnt[a_chk] = 0
                    if hit_contact:
                        contact_stops += 1
                        break
            ex._latched_grip["left"] = g_l
            ex._latched_grip["right"] = g_r
            for a, (r, p, y) in rpys.items():
                ex._arm_roll_deg[a], ex._arm_pitch_deg[a], ex._arm_yaw_deg[a] = r, p, y
                ex._arm_yaw_explicit[a] = True
        if dry_run:
            rec = f"dry_run execute_trajectory({len(waypoints)} wps) -> feasible (~{total_steps} steps)"
            self._turn_receipts.append(rec)
            return {"ok": True, "status": "feasible", "est_steps": total_steps, "steps": 0}
        self._turn_steps += total_steps
        ex._push_frame()
        self._record_snapshot("traj")
        rec = f"execute_trajectory({len(waypoints)} wps) -> completed ({total_steps} steps{f', {contact_stops} contact_stops' if contact_stops else ''})"
        self._turn_receipts.append(rec)
        return {"ok": True, "status": "completed", "steps": total_steps, "contact_stops": contact_stops}

    # ------------------------------------------------- guarded high-level primitives
    def _exec_verb(self, verb: str, args: dict[str, Any], target_xyz: Optional[tuple[float, float, float]] = None) -> dict[str, Any]:
        cmd = Command(verb, args, f"{verb} {args}", 0)
        adm = AdmittedAction(ok=True, cmd=cmd, target_xyz=target_xyz)
        receipt = _run_coro(self.__ex.execute_admitted(adm, epoch=0, cancel_ev=asyncio.Event()))
        self._turn_steps += int(receipt.steps_executed)
        self._record_snapshot(verb)
        rec = f"{verb} -> {receipt.status}{': ' + receipt.detail if receipt.detail else ''} ({receipt.steps_executed}steps)"
        self._turn_receipts.append(rec)
        return {
            "ok": bool(receipt.ok),
            "status": receipt.status,
            "fault": receipt.fault_code,
            "detail": receipt.detail,
            "steps": int(receipt.steps_executed),
            "held_ref": receipt.held_ref,
        }

    def pick(
        self,
        target: str | Sequence[float],
        *,
        yaw_deg: Optional[float] = None,
        servo: bool = False,
        arm: Optional[str] = None,
    ) -> dict[str, Any]:
        """Guarded top-down/rim pick by Scene Table ref ('o1:1') or world [x, y, z]."""
        if arm in ("left", "right"):
            self.__ex._active_arm = arm
            self.__ex._explicit_arm = arm
        if isinstance(target, str):
            el = self.__ex.scene_mgr.current().get(target)
            if el is None:
                return {"ok": False, "status": "missing_ref", "detail": f"{target} not in scene table", "steps": 0}
            args: dict[str, Any] = {"ref": el.ref, "obj_id": el.obj_id, "incarnation": el.incarnation, "servo": bool(servo)}
            if yaw_deg is not None:
                args["yaw_deg"] = float(yaw_deg)
            return self._exec_verb("pick", args, target_xyz=(el.center_xyz[0], el.center_xyz[1], el.z_top))
        x, y, z = float(target[0]), float(target[1]), float(target[2])
        args = {"ref": None, "obj_id": None, "incarnation": None, "x": x, "y": y, "z": z, "servo": False}
        if yaw_deg is not None:
            args["yaw_deg"] = float(yaw_deg)
        return self._exec_verb("pick", args, target_xyz=(x, y, z))

    def tool_offset(self, arm: str, tip_xyz: Sequence[float]) -> dict[str, Any]:
        """Compute live world-frame offset [dx, dy, dz] from gripper grasp_site to a held tool tip / pouring spout (0 steps)."""
        ex = self.__ex
        a = str(arm).strip().lower()
        if a not in ("left", "right"):
            raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")
        gv = ex._grasp_values(a)
        if gv is None:
            ee = ex._ee_pose(a)
            gx, gy, gz = float(ee[0]), float(ee[1]), float(ee[2])
        else:
            gx, gy, gz = float(gv["x"]), float(gv["y"]), float(gv["z"])
        tx, ty, tz = float(tip_xyz[0]), float(tip_xyz[1]), float(tip_xyz[2])
        off = [round(tx - gx, 4), round(ty - gy, 4), round(tz - gz, 4)]
        return {
            "arm": a,
            "grip_xyz": [round(gx, 4), round(gy, 4), round(gz, 4)],
            "tip_xyz": [round(tx, 4), round(ty, 4), round(tz, 4)],
            "offset": off,
            "norm_m": round(math.sqrt(off[0] ** 2 + off[1] ** 2 + off[2] ** 2), 4),
        }

    def pick_side(self, target: str | Sequence[float], *, pitch_deg: Optional[float] = None, arm: Optional[str] = None) -> dict[str, Any]:
        """Guarded horizontal/side pick with 9cm axial pre-grasp backoff by Scene Table ref ('o1:1') or world [x, y, z]."""
        if arm in ("left", "right"):
            self.__ex._active_arm = arm
            self.__ex._explicit_arm = arm
        if isinstance(target, str):
            el = self.__ex.scene_mgr.current().get(target)
            if el is None:
                return {"ok": False, "status": "missing_ref", "detail": f"{target} not in scene table", "steps": 0}
            args: dict[str, Any] = {"ref": el.ref, "obj_id": el.obj_id, "incarnation": el.incarnation}
            if pitch_deg is not None:
                args["pitch_deg"] = float(pitch_deg)
            return self._exec_verb("pick_side", args, target_xyz=el.center_xyz)
        x, y, z = float(target[0]), float(target[1]), float(target[2])
        args = {"ref": None, "obj_id": None, "incarnation": None, "x": x, "y": y, "z": z}
        if pitch_deg is not None:
            args["pitch_deg"] = float(pitch_deg)
        return self._exec_verb("pick_side", args, target_xyz=(x, y, z))

    def place(self, target: str | Sequence[float], *, yaw_deg: Optional[float] = None, arm: Optional[str] = None) -> dict[str, Any]:
        if arm in ("left", "right"):
            self.__ex._active_arm = arm
            self.__ex._explicit_arm = arm
        if isinstance(target, str):
            el = self.__ex.scene_mgr.current().get(target)
            if el is None:
                return {"ok": False, "status": "missing_ref", "detail": f"{target} not in scene table", "steps": 0}
            args: dict[str, Any] = {"ref": el.ref, "obj_id": el.obj_id, "incarnation": el.incarnation}
            if yaw_deg is not None:
                args["yaw_deg"] = float(yaw_deg)
            return self._exec_verb("place", args, target_xyz=(el.center_xyz[0], el.center_xyz[1], el.z_top))
        x, y, z = float(target[0]), float(target[1]), float(target[2])
        args = {"ref": None, "obj_id": None, "incarnation": None, "x": x, "y": y, "z": z}
        if yaw_deg is not None:
            args["yaw_deg"] = float(yaw_deg)
        return self._exec_verb("place", args, target_xyz=(x, y, z))

    def pour(
        self,
        target: str | Sequence[float],
        *,
        deg: float = 135.0,
        l_mouth: Optional[float] = None,
        arm: Optional[str] = None,
    ) -> dict[str, Any]:
        """Kinematics-verified pour (auto J6 wrist roll + yaw-aware spout-arc compensation) onto ref or [x, y, z_rim]."""
        if arm in ("left", "right"):
            self.__ex._active_arm = arm
            self.__ex._explicit_arm = arm
        extra: dict[str, Any] = {"deg": float(deg)}
        if l_mouth is not None:
            extra["l_mouth"] = float(l_mouth)
        if isinstance(target, str):
            el = self.__ex.scene_mgr.current().get(target)
            if el is None:
                return {"ok": False, "status": "missing_ref", "detail": f"{target} not in scene table", "steps": 0}
            return self._exec_verb("pour", {"ref": el.ref, "obj_id": el.obj_id, "incarnation": el.incarnation, **extra}, target_xyz=(el.center_xyz[0], el.center_xyz[1], el.z_top))
        x, y, z = float(target[0]), float(target[1]), float(target[2])
        return self._exec_verb("pour", {"ref": None, "obj_id": None, "incarnation": None, **extra}, target_xyz=(x, y, z))

    def press(self, ref: str, *, count: int = 1) -> dict[str, Any]:
        el = self.__ex.scene_mgr.current().get(ref)
        if el is None:
            return {"ok": False, "status": "missing_ref", "detail": f"{ref} not in scene table", "steps": 0}
        return self._exec_verb("press", {"ref": el.ref, "obj_id": el.obj_id, "incarnation": el.incarnation, "count": int(count)}, target_xyz=(el.center_xyz[0], el.center_xyz[1], el.z_top))

    def push(self, x1: float, y1: float, x2: float, y2: float, *, z: float = 0.790) -> dict[str, Any]:
        return self._exec_verb("push", {"x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2), "z": float(z)}, target_xyz=(float(x1), float(y1), float(z)))

    def home(self, which: str = "both") -> dict[str, Any]:
        return self._exec_verb("home", {"which": str(which)})

    def pick_and_place(
        self,
        src: str | Sequence[float],
        dst: str | Sequence[float],
        *,
        arm: Optional[str] = None,
        pick_yaw_deg: Optional[float] = None,
        place_yaw_deg: Optional[float] = None,
        servo: bool = False,
    ) -> dict[str, Any]:
        """Fused single-call guarded pick -> place sequence (saves turns & boilerplate)."""
        r1 = self.pick(src, yaw_deg=pick_yaw_deg, servo=servo, arm=arm)
        if not r1.get("ok"):
            return {"ok": False, "stage": "pick", "pick": r1, "steps": int(r1.get("steps", 0))}
        r2 = self.place(dst, yaw_deg=place_yaw_deg, arm=arm)
        return {
            "ok": bool(r2.get("ok")),
            "stage": "done" if r2.get("ok") else "place",
            "pick": r1,
            "place": r2,
            "steps": int(r1.get("steps", 0)) + int(r2.get("steps", 0)),
        }

    def tap_points(
        self,
        arm: str,
        points_xyz: Sequence[Sequence[float]],
        *,
        hover_m: float = 0.05,
        rpy_deg: Optional[Sequence[float]] = None,
        speed: str = "fast",
        stop_on_contact: bool = True,
    ) -> dict[str, Any]:
        """Visit a sequence of 3D contact/press points with standard hover-descend-retract clearance (soft-stops on contact)."""
        wps: list[dict[str, Any]] = []
        a = str(arm).strip().lower()
        for pt in points_xyz:
            x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
            hi: dict[str, Any] = {"pos": [x, y, z + float(hover_m)]}
            lo: dict[str, Any] = {"pos": [x, y, z]}
            if rpy_deg is not None:
                hi["rpy_deg"] = list(rpy_deg)
                lo["rpy_deg"] = list(rpy_deg)
            wps.extend([{a: hi}, {a: lo}, {a: hi}])
        return self.execute_trajectory(wps, speed=speed, stop_on_contact=bool(stop_on_contact))

    @staticmethod
    def _spout_pivot_waypoints(
        rim_xyz: Sequence[float],
        spout_offset_xyz: Sequence[float],
        rpy0: Sequence[float],
        *,
        arm: str = "left",
        clearance_m: float = 0.018,
        tilt_axis: str = "roll",
        tilt_deg: float = 140.0,
        fracs: Sequence[float] = (0.0, 0.30, 0.55, 0.78, 0.92, 1.0),
    ) -> list[tuple[list[float], list[float]]]:
        """Compute rigid-body (pos, rpy_deg) waypoints keeping the pouring spout PINNED at rim_xyz + [0,0,clearance_m].

        When side-grasped (abs(pitch) >= 45 deg) and tilt_axis == 'roll', rotates around the
        gripper's own J6 wrist roll axis (flange +X) so every waypoint stays 100% IK-reachable!
        """
        r0, p0, y0 = float(rpy0[0]), float(rpy0[1]), float(rpy0[2])
        R0 = quat_wxyz_to_matrix(grasp_values_to_flange_pose(0.0, 0.0, 0.0, pitch_deg=p0, roll_deg=r0, yaw_deg=y0)[3:7])
        r_local = R0.T @ np.asarray(spout_offset_xyz, dtype=np.float64).reshape(3)
        p_spout = np.array([float(rim_xyz[0]), float(rim_xyz[1]), float(rim_xyz[2]) + float(clearance_m)], dtype=np.float64)
        ax = str(tilt_axis).strip().lower()
        use_j6_axis = (ax == "roll") and (abs(p0) >= 45.0)
        j6_sign = -1.0 if str(arm).strip().lower() == "right" else 1.0
        out: list[tuple[list[float], list[float]]] = []
        for frac in fracs:
            ang = float(tilt_deg) * float(frac)
            if use_j6_axis:
                R_k = R0 @ rot_x(j6_sign * math.radians(ang))
                q_k = matrix_to_quat_wxyz(R_k)
                gv_k = flange_pose_to_grasp_values(np.array([0.0, 0.0, 0.0, q_k[0], q_k[1], q_k[2], q_k[3]], dtype=np.float64))
                rpy_k = [float(gv_k["roll_deg"]), float(gv_k["pitch_deg"]), float(gv_k["yaw_deg"])]
            else:
                rpy_k = [r0, p0 + ang, y0] if ax == "pitch" else [r0 + ang, p0, y0]
                R_k = quat_wxyz_to_matrix(
                    grasp_values_to_flange_pose(0.0, 0.0, 0.0, pitch_deg=rpy_k[1], roll_deg=rpy_k[0], yaw_deg=rpy_k[2])[3:7]
                )
            p_grip = p_spout - (R_k @ r_local)
            p_grip[2] = max(TABLE_SURFACE_Z + 0.025, float(p_grip[2]))
            out.append(([round(float(p_grip[0]), 5), round(float(p_grip[1]), 5), round(float(p_grip[2]), 5)], rpy_k))
        return out

    def pour_trajectory(
        self,
        arm: str,
        rim_xyz: Sequence[float],
        *,
        spout_offset_xyz: Sequence[float] = (0.0, 0.0, 0.0),
        clearance_m: float = 0.018,
        tilt_axis: str = "roll",
        tilt_deg: float = 140.0,
        hold_steps: int = 32,
        speed: str = "slow",
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Spout-pivot pour: keeps spout PINNED directly above rim_xyz + clearance_m throughout 0 -> tilt_deg, drains, and returns upright."""
        ex = self.__ex
        a = str(arm).strip().lower()
        rpy0 = [float(ex._arm_roll_deg[a]), float(ex._arm_pitch_deg[a]), float(ex._arm_yaw_deg[a])]
        pts_all = self._spout_pivot_waypoints(
            rim_xyz,
            spout_offset_xyz,
            rpy0,
            arm=a,
            clearance_m=float(clearance_m),
            tilt_axis=tilt_axis,
            tilt_deg=float(tilt_deg),
            fracs=(0.0, 0.30, 0.55, 0.78, 0.92, 1.0),
        )
        p0, rpy_start = pts_all[0]
        r_pos = self.move_to(a, p0, rpy_deg=rpy_start, speed="normal", dry_run=bool(dry_run))
        if not r_pos.get("ok"):
            return {"ok": False, "stage": "approach_rim", "detail": r_pos, "steps": 0}
        wps = [{a: {"pos": pos_k, "rpy_deg": rpy_k}} for pos_k, rpy_k in pts_all[1:]]
        r_tilt = self.execute_trajectory(wps, speed=speed, dry_run=bool(dry_run))
        if dry_run:
            est = int(r_pos.get("est_steps", 0)) + int(r_tilt.get("est_steps", 0)) + int(hold_steps)
            return {"ok": bool(r_tilt.get("ok")), "status": "feasible" if r_tilt.get("ok") else "ik_failed", "est_steps": est, "steps": 0, "tilt": r_tilt}
        r_wait = self.wait(int(hold_steps), filmstrip=False)
        pts_ret = [pts_all[2], pts_all[0]]
        r_up = self.execute_trajectory([{a: {"pos": pos_k, "rpy_deg": rpy_k}} for pos_k, rpy_k in pts_ret], speed="fast")
        return {
            "ok": bool(r_tilt.get("ok") and r_up.get("ok")),
            "steps": int(r_pos.get("steps", 0)) + int(r_tilt.get("steps", 0)) + int(r_wait.get("steps", 0)) + int(r_up.get("steps", 0)),
            "tilt": r_tilt,
            "upright": r_up,
        }

    def wait(self, steps: int = 20, *, record_stride: int = 5, filmstrip: bool = True) -> dict[str, Any]:
        """Hold arms stationary for `steps` ticks, recording intermediate frames into replay history + optional filmstrip."""
        ex = self.__ex
        budget = max(1, int(steps))
        q_l = ex._arm_joints("left").astype(np.float32)
        q_r = ex._arm_joints("right").astype(np.float32)
        g_l = np.asarray([float(ex._latched_grip["left"])], dtype=np.float32)
        g_r = np.asarray([float(ex._latched_grip["right"])], dtype=np.float32)
        stride = max(1, int(record_stride))
        samples: list[tuple[int, np.ndarray]] = []
        h0 = ex._raw_cam_rgb("cam_head")
        if h0 is not None:
            samples.append((int(ex._sim_step()), h0.copy()))
        ran = 0
        for i in range(1, budget + 1):
            if ex.is_episode_end():
                break
            _run_coro(
                ex._step_official_action_async(
                    {
                        "left_arm_joint_state": q_l.copy(),
                        "right_arm_joint_state": q_r.copy(),
                        "left_ee_joint_state": g_l.copy(),
                        "right_ee_joint_state": g_r.copy(),
                    }
                )
            )
            ran += 1
            if i % stride == 0 or i == budget:
                self._record_snapshot(f"wait_{i}")
                hm = ex._raw_cam_rgb("cam_head")
                if hm is not None:
                    samples.append((int(ex._sim_step()), hm.copy()))
        self._turn_steps += ran
        ex._push_frame()
        if filmstrip and len(samples) >= 3:
            # Downsample evenly to <= 6 tiles
            if len(samples) > 6:
                idxs = np.linspace(0, len(samples) - 1, 6, dtype=int)
                chosen = [samples[int(k)] for k in idxs]
            else:
                chosen = samples
            strip_png = make_temporal_filmstrip_png(chosen)
            if strip_png is not None and len(self._turn_images) < 4:
                self._turn_images.append((f"wait_filmstrip_{ran}steps", strip_png))
        rec = f"wait({ran}steps) -> recorded {len(samples)} frames (total history={len(self._frame_history)})"
        self._turn_receipts.append(rec)
        return {"ok": True, "steps": ran, "recorded_frames": len(samples), "latest_frame_idx": len(self._frame_history) - 1}
