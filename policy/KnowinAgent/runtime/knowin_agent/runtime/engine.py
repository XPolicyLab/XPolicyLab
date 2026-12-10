"""RobotRuntime: central host-side coordinator for perception, motion, budget, preview, and test-time video-to-skill."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw

from knowin_agent.backends.base import Observation, RobotBackend
from knowin_agent.backends.robodojo.kinematics import ArxPlanner
from knowin_agent.core.memory import EpisodeMemory
from knowin_agent.core.recorder import RunRecorder
from knowin_agent.core.se3 import Pose, finite_vector
from knowin_agent.perception import geometry as geo
from knowin_agent.perception.demo_video import DemoVideoAnalyzer
from knowin_agent.perception.outline import outline_on_plane
from knowin_agent.perception.perceiver import Perceiver
from knowin_agent.perception.recess import inspect_cavity as _inspect_cavity
from knowin_agent.perception.types import DepthSource, PerceptionError, Segmenter
from knowin_agent.robot_model.arx_x5 import ARMS, TCP_OFFSET_M, TIP_OFFSET_M, gripper_orientation
from knowin_agent.runtime.budget import BudgetGovernor, Checkpoints
from knowin_agent.runtime.executor import Executor
from knowin_agent.runtime.motion import MotionController
from knowin_agent.runtime.scene_ledger import SceneLedger


class RobotRuntime:
    """Host-side runtime unifying calibrated perception, closed-loop control, and episode-local state."""

    def __init__(
        self,
        backend: RobotBackend,
        segmenter: Segmenter,
        depth_source: Optional[DepthSource] = None,
        *,
        recorder: Optional[RunRecorder] = None,
        run_dir: Optional[Path] = None,
        demo_root: Optional[str | Path] = None,
        budget_mode: str = "enforce",
        wall_window: Optional[tuple[float, float]] = None,
    ) -> None:
        self.backend = backend
        self.profile = backend.profile
        self.planner: ArxPlanner = self.profile.kinematics if isinstance(self.profile.kinematics, ArxPlanner) else ArxPlanner()
        self.executor = Executor(backend)
        self.recorder = recorder
        self.run_dir = Path(run_dir) if run_dir is not None else (recorder.run_dir if recorder else None)
        self.wall_window = wall_window

        self.perceiver = Perceiver(
            segmenter=segmenter,
            depth_source=depth_source,
            table_z=self.profile.table_z,
            workspace_xy=self.planner.model.workspace_xy,
            kinematic_model=self.planner.model,
        )
        # Refine support-plane height online via multi-view stereo at t=0 when textured matches exist.
        try:
            cal_info = self.perceiver.calibrate_support_plane(self.obs)
            if cal_info and cal_info.get("support_z") is not None:
                self.planner.model.set_support_z(float(cal_info["support_z"]))
                self.profile.table_z = float(cal_info["support_z"])
        except Exception:
            pass

        self.memory = EpisodeMemory()
        self.ledger = SceneLedger()
        self.governor = BudgetGovernor(self, mode=budget_mode)
        self.checkpoints = Checkpoints(self)
        self.motion = MotionController(self)
        self.demo_analyzer = DemoVideoAnalyzer(backend.task, demo_root=demo_root)
        self._initial_head_rgb: Optional[np.ndarray] = (
            self.obs.cameras["head"].rgb.copy() if "head" in self.obs.cameras else None
        )
        self._initial_wrist_rgbs: dict[str, np.ndarray] = {
            cam: self.obs.cameras[cam].rgb.copy()
            for cam in ("left_wrist", "right_wrist")
            if cam in self.obs.cameras
        }

        # Purely physical, zero-oracle self-audit telemetry (never reads evaluator state).
        self._last_active_motion_tick: int = 0
        self._settled_ticks_since_motion: int = 0
        self._last_wait_motion_mad: float = 0.0
        self._verified_3d_after_motion: bool = False
        self._compared_demo_goal_after_motion: bool = False
        self._last_gate_motion_tick: Optional[int] = None
        self._last_hygiene_key: Optional[tuple[int, str]] = None
        self.visual_critic: Optional[Callable[[dict[str, Any]], Optional[dict[str, Any]]]] = None
        self._critic_calls: int = 0
        self._last_critic_motion_tick: Optional[int] = None
        self._cleanup_callbacks: list[Callable[[], None]] = []
        self._pending_images: list[Path] = []
        self._image_seq: int = 0

    @property
    def obs(self) -> Observation:
        return self.executor.obs

    @property
    def tick(self) -> int:
        return int(self.obs.tick)

    @property
    def support_z(self) -> Optional[float]:
        if self.perceiver.table_z is not None:
            return float(self.perceiver.table_z)
        if self.profile.table_z is not None:
            return float(self.profile.table_z)
        return float(self.planner.model.support_z)

    def note_motion(self, tick: int) -> None:
        self._last_active_motion_tick = int(tick)
        self._settled_ticks_since_motion = 0
        self._last_wait_motion_mad = 0.0
        self._verified_3d_after_motion = False
        self._compared_demo_goal_after_motion = False
        self._last_hygiene_key = None

    def note_settle(self, ticks: int) -> None:
        self._settled_ticks_since_motion += max(0, int(ticks))

    def note_3d_verification(self) -> None:
        self._verified_3d_after_motion = True

    def note_demo_goal_comparison(self) -> None:
        self._compared_demo_goal_after_motion = True

    def pop_pending_images(self) -> list[Path]:
        imgs = list(self._pending_images)
        self._pending_images.clear()
        return imgs

    def _save_diagnostic_image(self, stem: str, img: Image.Image) -> Optional[Path]:
        if self.run_dir is None:
            return None
        self._image_seq += 1
        fname = f"{self.tick:04d}_{self._image_seq:03d}_{stem}.jpg"
        path = self.run_dir / "images" / fname
        path.parent.mkdir(parents=True, exist_ok=True)
        img.convert("RGB").save(path, format="JPEG", quality=90)
        self._pending_images.append(path)
        return path

    def grasp_pose(self, arm: str) -> Pose:
        return self.planner.model.grasp_pose_from_flange(self.obs.arms[arm].ee_pose)

    def grasp_point(self, arm: str) -> np.ndarray:
        return self.grasp_pose(arm).position.copy()

    def fingertip_point(self, arm: str) -> np.ndarray:
        flange = self.obs.arms[arm].ee_pose
        return flange.position + flange.rotation()[:, 0] * TIP_OFFSET_M

    def target_flange_pose(
        self,
        xyz: Sequence[float] | np.ndarray,
        *,
        yaw: Optional[float] = None,
        pitch: float = 90.0,
        roll: float = 0.0,
        quaternion: Optional[Sequence[float] | np.ndarray] = None,
        frame: str = "grasp",
        arm: Optional[str] = None,
    ) -> Pose:
        pos = self.memory.resolve_xyz(xyz)
        if quaternion is not None:
            pose = Pose(pos, finite_vector(quaternion, 4, "quaternion"))
        elif yaw is not None:
            rot = gripper_orientation(float(yaw), float(pitch), float(roll))
            pose = Pose.from_rot_pos(rot, pos)
        elif arm is not None and arm in self.obs.arms:
            pose = Pose(pos, self.obs.arms[arm].ee_pose.quaternion)
        else:
            rot = gripper_orientation(0.0, float(pitch), float(roll))
            pose = Pose.from_rot_pos(rot, pos)
        if frame == "grasp":
            return self.planner.model.flange_pose_from_grasp(pose)
        if frame == "flange" or frame == "ee":
            return pose
        if frame == "tip":
            flange_pos = pose.position - pose.rotation()[:, 0] * TIP_OFFSET_M
            return Pose(flange_pos, pose.quaternion)
        raise ValueError(f"frame must be 'grasp', 'flange', 'ee', or 'tip', got {frame!r}")

    def wait(self, ticks: int = 5) -> dict[str, Any]:
        n = max(0, int(ticks))
        rgb_before = self.obs.cameras["head"].rgb.copy() if "head" in self.obs.cameras else None
        if n >= 2:
            self.executor.hold_step(ticks=n - 1)
            rgb_prev = self.obs.cameras["head"].rgb.copy() if "head" in self.obs.cameras else rgb_before
            self.executor.hold_step(ticks=1)
        elif n == 1:
            rgb_prev = rgb_before
            self.executor.hold_step(ticks=1)
        else:
            rgb_prev = rgb_before
        self.note_settle(n)
        rgb_after = self.obs.cameras["head"].rgb if "head" in self.obs.cameras else None
        motion_mad = 0.0
        if rgb_prev is not None and rgb_after is not None and rgb_prev.shape == rgb_after.shape:
            motion_mad = float(np.mean(np.abs(rgb_after[::4, ::4].astype(np.float32) - rgb_prev[::4, ::4].astype(np.float32))))
        self._last_wait_motion_mad = motion_mad
        return {
            "status": "ok",
            "waited_ticks": n,
            "tick": self.tick,
            "scene_motion_mad": round(motion_mad, 2),
            "scene_settled": bool(motion_mad <= 3.5),
        }

    def locate(
        self,
        query: str,
        *,
        camera: str = "head",
        pixel: Optional[Sequence[float]] = None,
        support_z: Optional[float] = None,
        remember_as: Optional[str] = None,
    ) -> dict[str, Any]:
        pose = self.perceiver.locate(self.obs, query, camera=camera, pixel=pixel, support_z=support_z)
        self.note_3d_verification()
        self.ledger.record(
            query,
            pose.center_xyz,
            length_m=pose.length_m,
            width_m=pose.width_m,
            top_z=pose.top_z,
            min_z=pose.support_z,
            yaw_deg=pose.long_axis_deg,
            tick=self.tick,
        )
        ref_name = remember_as or self.memory.next_id("loc")
        self.memory.remember(ref_name, pose.center_xyz, kind="object", meta=pose.as_dict(), tick=self.tick, obs_id=self.obs.obs_id)
        return {"status": "located", "ref": ref_name, "xyz": pose.xyz, "object_pose": pose.as_dict()}

    def stereo_locate(
        self,
        query: str,
        *,
        camera: Optional[str] = None,
        pixel: Optional[Sequence[float]] = None,
        support_z: Optional[float] = None,
        remember_as: Optional[str] = None,
    ) -> dict[str, Any]:
        pose = self.perceiver.stereo_locate(self.obs, query, camera=camera, pixel=pixel, support_z=support_z)
        self.note_3d_verification()
        self.ledger.record(
            query,
            pose.center_xyz,
            length_m=pose.length_m,
            width_m=pose.width_m,
            top_z=pose.top_z,
            min_z=pose.support_z,
            yaw_deg=pose.long_axis_deg,
            tick=self.tick,
        )
        ref_name = remember_as or self.memory.next_id("st")
        self.memory.remember(ref_name, pose.center_xyz, kind="object", meta=pose.as_dict(), tick=self.tick, obs_id=self.obs.obs_id)
        return {"status": "located", "ref": ref_name, "xyz": pose.xyz, "object_pose": pose.as_dict()}

    def find_clear_surface(
        self,
        *,
        near_xyz: Optional[Any] = None,
        radius_m: float = 0.055,
        camera: str = "head",
    ) -> dict[str, Any]:
        """Locate a flat, clutter-free tabletop point using calibrated depth minus URDF self-occlusion (0 ticks)."""
        ref_pt = None if near_xyz is None else self.memory.resolve_xyz(near_xyz)
        return self.perceiver.find_clear_surface(self.obs, near_xyz=ref_pt, radius_m=radius_m, camera=camera)

    def locate_all(
        self,
        query: Optional[str] = None,
        *,
        camera: str = "head",
        support_z: Optional[float] = None,
        min_score: float = 0.35,
        max_instances: int = 8,
        annotate: bool = True,
        remember_prefix: Optional[str] = None,
    ) -> dict[str, Any]:
        """Locate and measure all visible matching instances in ``camera`` sorted left-to-right (0 ticks)."""
        if not query or not str(query).strip():
            return {
                "status": "query_required",
                "message": "Pass a visual object query string, e.g. locate_all('cup'), to segment and measure all visible matching instances.",
                "recorded_obstacles": self.ledger.summary(),
            }
        pairs = self.perceiver.locate_all(
            self.obs,
            query,
            camera=camera,
            support_z=support_z,
            min_score=min_score,
            max_instances=max_instances,
        )
        if not pairs:
            return {"status": "not_found", "query": query, "camera": camera, "count": 0, "instances": []}
        self.note_3d_verification()
        items: list[dict[str, Any]] = []
        im = Image.fromarray(self.obs.cameras[camera].rgb.copy()) if (annotate and camera in self.obs.cameras) else None
        dr = ImageDraw.Draw(im) if im is not None else None
        palette = [(255, 80, 80), (60, 235, 120), (80, 190, 255), (255, 210, 60), (235, 110, 255), (255, 145, 50)]
        for idx, (mask, pose) in enumerate(pairs):
            ref = f"{remember_prefix}_{idx}" if remember_prefix else self.memory.next_id("obj")
            self.ledger.record(
                f"{query}#{idx}",
                pose.center_xyz,
                length_m=pose.length_m,
                width_m=pose.width_m,
                top_z=pose.top_z,
                min_z=pose.support_z,
                yaw_deg=pose.long_axis_deg,
                tick=self.tick,
            )
            self.memory.remember(ref, pose.center_xyz, kind="object", meta=pose.as_dict(), tick=self.tick, obs_id=self.obs.obs_id)
            x0, y0, x1, y1 = mask.box_xyxy
            cx, cy = round(0.5 * (x0 + x1), 1), round(0.5 * (y0 + y1), 1)
            items.append(
                {
                    "index": idx,
                    "ref": ref,
                    "pixel": [cx, cy],
                    "box_xyxy": list(mask.box_xyxy),
                    "score": round(float(mask.score), 3),
                    "xyz": pose.xyz,
                    "top_z": round(float(pose.top_z), 4),
                    "size_m": [round(float(pose.length_m), 4), round(float(pose.width_m), 4), round(float(pose.height_m), 4)],
                    "grasp_yaw_deg": round(float(pose.grasp_yaw_deg), 2),
                    "views_confirmed": int(pose.meta.get("views_confirmed", 1)),
                    "object_pose": pose.as_dict(),
                }
            )
            if dr is not None:
                col = palette[idx % len(palette)]
                dr.rectangle([x0, y0, x1, y1], outline=col, width=2)
                dr.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=col)
                dr.rectangle([x0, max(0, y0 - 14), min(im.width, x0 + 92), max(14, y0)], fill=(15, 15, 18))
                dr.text((x0 + 3, max(1, y0 - 13)), f"#{idx} z={pose.top_z:.3f}", fill=col)
        if im is not None:
            self._save_diagnostic_image(f"locate_all_{camera}", im)
        return {"status": "located", "query": query, "camera": camera, "count": len(items), "instances": items}

    def outline_landmarks(
        self,
        query: str,
        *,
        camera: str = "head",
        pixel: Optional[Sequence[float]] = None,
        plane_z: Optional[float] = None,
        max_corners: int = 8,
        inset_m: float = 0.02,
        min_score: float = 0.35,
        union_masks: bool = False,
        annotate: bool = True,
        remember_prefix: Optional[str] = None,
    ) -> dict[str, Any]:
        """Planar outline of a flat or sheet-like object from its segmentation mask (0 ticks).

        The mask boundary (robot pixels removed) is intersected with ``plane_z`` (default: support
        surface + 3 mm). Returns dominant convex corners with interior angles and ``inset_xyz`` pinch
        points ``inset_m`` inside each corner, directional extremes, the oriented box and the centroid.
        """
        if camera not in self.obs.cameras:
            raise PerceptionError(f"unknown camera {camera!r}")
        frame = self.obs.cameras[camera]
        if frame.intrinsics is None or frame.extrinsics is None:
            raise PerceptionError(f"camera {camera!r} lacks calibration")
        masks = self.perceiver.segmenter.segment(frame, query, min_score=min_score)
        if not masks:
            raise PerceptionError(f"no segmentation mask matched {query!r}")
        if union_masks:
            binary = np.logical_or.reduce([m.binary for m in masks])
            score = max(float(m.score) for m in masks)
        else:
            chosen = self.perceiver._select_mask(masks, pixel=pixel)
            binary, score = chosen.binary, float(chosen.score)
        binary = binary & ~self.perceiver.robot_mask(self.obs, frame)
        sup = self.support_z
        z = float(plane_z) if plane_z is not None else (float(sup) + 0.003 if sup is not None else None)
        if z is None:
            raise PerceptionError("no support plane; pass plane_z")
        try:
            out = outline_on_plane(binary, frame.intrinsics, frame.extrinsics, z, max_corners=max_corners, inset_m=inset_m)
        except ValueError as exc:
            raise PerceptionError(f"outline_landmarks failed for {query!r}: {exc}") from None
        self.note_3d_verification()
        if remember_prefix:
            for c in out["corners"]:
                self.memory.remember(f"{remember_prefix}_c{c['index']}", c["xyz"], kind="point", tick=self.tick, obs_id=self.obs.obs_id)
                self.memory.remember(f"{remember_prefix}_i{c['index']}", c["inset_xyz"], kind="point", tick=self.tick, obs_id=self.obs.obs_id)
        if annotate:
            im = Image.fromarray(frame.rgb.copy())
            dr = ImageDraw.Draw(im)
            px = [tuple(c["pixel"]) for c in out["corners"]]
            if len(px) >= 2:
                dr.line(px + [px[0]], fill=(255, 220, 40), width=2)
            for c in out["corners"]:
                u, v = c["pixel"]
                dr.ellipse([u - 4, v - 4, u + 4, v + 4], outline=(255, 60, 60), width=2)
                iu, iv = c["inset_pixel"]
                if math.isfinite(iu) and math.isfinite(iv):
                    dr.ellipse([iu - 3, iv - 3, iu + 3, iv + 3], fill=(60, 235, 120))
                dr.text((u + 5, v - 12), f"c{c['index']}", fill=(255, 255, 255))
            self._save_diagnostic_image(f"outline_{camera}", im)
        return {"status": "outlined", "query": query, "camera": camera, "mask_score": round(score, 3), **out}

    def triangulate(
        self,
        observations_or_views: Any,
        *,
        remember_as: Optional[str] = None,
    ) -> dict[str, Any]:
        """Triangulate one 3D point from 2+ ``(camera, [u, v])`` or ``(obs, camera, [u, v])`` tuples."""
        origins: list[np.ndarray] = []
        dirs: list[np.ndarray] = []
        items = list(observations_or_views.items()) if isinstance(observations_or_views, dict) else list(observations_or_views)
        if len(items) < 2:
            raise ValueError("triangulate requires at least 2 calibrated views")
        for item in items:
            if len(item) == 2:
                cam_name, uv = item
                obs_obj = self.obs
            elif len(item) == 3:
                obs_obj, cam_name, uv = item
            else:
                raise ValueError("each view must be (camera, [u, v]) or (obs, camera, [u, v])")
            frame = obs_obj.cameras[str(cam_name)]
            if frame.intrinsics is None or frame.extrinsics is None:
                raise PerceptionError(f"camera {cam_name!r} lacks calibration")
            u, v = float(uv[0]), float(uv[1])
            orig, d_arr = geo.world_rays(frame.intrinsics, frame.extrinsics, np.array([u]), np.array([v]))
            origins.append(orig)
            dirs.append(d_arr[0])
        pt, gap, ang = geo.triangulate_rays(origins, dirs)
        self.note_3d_verification()
        ref_name = remember_as or self.memory.next_id("tri")
        self.memory.remember(ref_name, pt, kind="triangulated", tick=self.tick, obs_id=self.obs.obs_id)
        return {
            "status": "triangulated",
            "ref": ref_name,
            "xyz": [round(float(v), 4) for v in pt],
            "midpoint_xyz": [round(float(v), 4) for v in pt],
            "ray_gap_m": round(gap, 5),
            "ray_gap_mm": round(gap * 1000.0, 2),
            "ray_angle_deg": round(ang, 2),
            "obs_id": self.obs.obs_id,
        }

    def inspect_cavity(
        self,
        query: str,
        *,
        camera: str = "head",
        pixel: Optional[Sequence[float]] = None,
        support_z: Optional[float] = None,
    ) -> dict[str, Any]:
        res = _inspect_cavity(self.perceiver, self.obs, query, camera=camera, pixel=pixel, support_z=support_z)
        self.note_3d_verification()
        return res

    def _parse_world_markers(self, world_points: Any) -> list[tuple[np.ndarray, str]]:
        markers: list[tuple[np.ndarray, str]] = []
        if not world_points:
            return markers
        if isinstance(world_points, Mapping):
            for lbl, val in world_points.items():
                markers.append((self.memory.resolve_xyz(val), str(lbl)))
            return markers
        for idx, item in enumerate(world_points):
            if isinstance(item, dict):
                xyz = self.memory.resolve_xyz(item["xyz"])
                lbl = str(item.get("label") or f"P{idx}")
            elif isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[0], str):
                lbl = str(item[0])
                xyz = self.memory.resolve_xyz(item[1])
            elif isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[1], str):
                xyz = self.memory.resolve_xyz(item[0])
                lbl = str(item[1])
            else:
                xyz = self.memory.resolve_xyz(item)
                lbl = f"P{idx}"
            markers.append((xyz, lbl))
        return markers

    def _draw_gripper_overlay(
        self,
        dr: ImageDraw.ImageDraw,
        frame: Any,
        target_flange: Pose,
        opening_m: float,
    ) -> dict[str, Any]:
        r = target_flange.rotation()
        flange = target_flange.position
        grasp = flange + r[:, 0] * TCP_OFFSET_M
        tip = flange + r[:, 0] * TIP_OFFSET_M
        close_ax = r[:, 1]
        half_w = 0.5 * float(opening_m)
        pad_l = grasp + close_ax * half_w
        pad_r = grasp - close_ax * half_w
        tip_l = tip + close_ax * half_w
        tip_r = tip - close_ax * half_w
        pts = np.vstack([flange, grasp, pad_l, pad_r, tip_l, tip_r])
        uv, zs = geo.project_world_points(frame.intrinsics, frame.extrinsics, pts)
        if np.all(np.isfinite(uv)) and np.all(zs > 0.02):
            dr.line([tuple(uv[0]), tuple(uv[1])], fill=(80, 220, 255), width=2)
            dr.line([tuple(uv[2]), tuple(uv[3])], fill=(50, 255, 90), width=3)
            dr.line([tuple(uv[2]), tuple(uv[4])], fill=(255, 190, 40), width=3)
            dr.line([tuple(uv[3]), tuple(uv[5])], fill=(255, 190, 40), width=3)
            for p_idx, col in ((4, (255, 220, 60)), (5, (255, 220, 60))):
                tx, ty = float(uv[p_idx, 0]), float(uv[p_idx, 1])
                dr.ellipse([tx - 3, ty - 3, tx + 3, ty + 3], fill=col)
            gx, gy = float(uv[1, 0]), float(uv[1, 1])
            dr.ellipse([gx - 4, gy - 4, gx + 4, gy + 4], fill=(255, 60, 60))
        return {
            "grasp_pixel": [round(float(uv[1, 0]), 1), round(float(uv[1, 1]), 1)] if np.all(np.isfinite(uv[1])) else None,
            "grasp_depth_m": round(float(zs[1]), 4) if math.isfinite(float(zs[1])) else None,
            "in_view": bool(
                np.all(np.isfinite(uv[1]))
                and 0 <= uv[1, 0] < frame.shape[1]
                and 0 <= uv[1, 1] < frame.shape[0]
                and zs[1] > 0.02
            ),
        }

    def zoom_view(
        self,
        camera: str,
        crop_xyxy: Sequence[int],
        *,
        zoom: int = 4,
        grid_step: int = 20,
        world_points: Optional[Sequence[Any]] = None,
    ) -> tuple[dict[str, Any], Optional[Path]]:
        """Magnify a native-pixel crop with labeled native [u, v] coordinate grid and optional 3D projections (0 ticks)."""
        if camera not in self.obs.cameras:
            raise ValueError(f"unknown camera {camera!r}")
        frame = self.obs.cameras[camera]
        rgb = frame.rgb
        h, w = rgb.shape[:2]
        x0 = int(np.clip(crop_xyxy[0], 0, w - 4))
        y0 = int(np.clip(crop_xyxy[1], 0, h - 4))
        x1 = int(np.clip(crop_xyxy[2], x0 + 4, w))
        y1 = int(np.clip(crop_xyxy[3], y0 + 4, h))
        scale = max(1, min(int(zoom), 6))
        crop = Image.fromarray(rgb[y0:y1, x0:x1]).resize(((x1 - x0) * scale, (y1 - y0) * scale), Image.Resampling.NEAREST)
        dr = ImageDraw.Draw(crop)
        cw, ch = crop.size
        step = max(10, int(grid_step))
        for u in range(((x0 // step) + 1) * step, x1, step):
            px = (u - x0) * scale
            dr.line([(px, 0), (px, ch)], fill=(255, 255, 80), width=1)
            dr.text((px + 2, 2), str(u), fill=(255, 255, 80))
        for v in range(((y0 // step) + 1) * step, y1, step):
            py = (v - y0) * scale
            dr.line([(0, py), (cw, py)], fill=(255, 255, 80), width=1)
            dr.text((2, py + 2), str(v), fill=(255, 255, 80))

        projected_markers: list[dict[str, Any]] = []
        markers = self._parse_world_markers(world_points)
        if markers and frame.intrinsics is not None and frame.extrinsics is not None:
            pts = np.vstack([m[0] for m in markers])
            uv, zs = geo.project_world_points(frame.intrinsics, frame.extrinsics, pts)
            palette = [(255, 60, 60), (60, 255, 110), (80, 200, 255), (255, 190, 40), (240, 100, 255)]
            for idx, ((_, lbl), uvi, zi) in enumerate(zip(markers, uv, zs)):
                ui, vi = float(uvi[0]), float(uvi[1])
                in_crop = bool(math.isfinite(zi) and zi > 0.02 and x0 <= ui <= x1 and y0 <= vi <= y1)
                projected_markers.append(
                    {"label": lbl, "pixel": [round(ui, 1), round(vi, 1)], "in_crop": in_crop}
                )
                if in_crop:
                    col = palette[idx % len(palette)]
                    px, py = (ui - x0) * scale, (vi - y0) * scale
                    dr.line([(px - 8, py), (px + 8, py)], fill=col, width=2)
                    dr.line([(px, py - 8), (px, py + 8)], fill=col, width=2)
                    dr.ellipse([px - 4, py - 4, px + 4, py + 4], outline=col, width=2)
                    dr.text((px + 6, max(2, py - 12)), lbl, fill=col)

        path = self._save_diagnostic_image(f"zoom_{camera}", crop)
        info: dict[str, Any] = {
            "status": "ok",
            "camera": camera,
            "obs_id": self.obs.obs_id,
            "crop_xyxy": [x0, y0, x1, y1],
            "native_size": [w, h],
            "zoom": scale,
            "note": "Grid numbers are native [u, v] pixel coordinates.",
        }
        if projected_markers:
            info["projected_points"] = projected_markers
        return info, path

    def annotate_views(
        self,
        world_points: Sequence[Any],
        *,
        cameras: Sequence[str] = ("head", "left_wrist", "right_wrist"),
        gripper_flange: Optional[Pose] = None,
        opening_m: float = 0.06,
    ) -> tuple[dict[str, Any], Optional[Path]]:
        """Project 3D world points (and optional dual-fingertip gripper pose) onto a multi-camera plate (0 ticks)."""
        markers = self._parse_world_markers(world_points)
        cam_list = [c for c in cameras if c in self.obs.cameras]
        if not cam_list:
            raise ValueError("no valid cameras requested for annotate_views")
        palette = [(255, 65, 65), (60, 255, 110), (80, 205, 255), (255, 200, 45), (240, 100, 255)]
        tiles: list[Image.Image] = []
        proj_summary: dict[str, list[dict[str, Any]]] = {}

        for cam in cam_list:
            frame = self.obs.cameras[cam]
            im = Image.fromarray(frame.rgb.copy())
            dr = ImageDraw.Draw(im)
            cam_rows: list[dict[str, Any]] = []
            if frame.intrinsics is not None and frame.extrinsics is not None:
                if gripper_flange is not None:
                    self._draw_gripper_overlay(dr, frame, gripper_flange, opening_m)
                if markers:
                    pts = np.vstack([m[0] for m in markers])
                    uv, zs = geo.project_world_points(frame.intrinsics, frame.extrinsics, pts)
                    h, w = frame.shape
                    for idx, ((_, lbl), uvi, zi) in enumerate(zip(markers, uv, zs)):
                        ui, vi = float(uvi[0]), float(uvi[1])
                        in_v = bool(math.isfinite(zi) and zi > 0.02 and 0 <= ui < w and 0 <= vi < h)
                        cam_rows.append({"label": lbl, "pixel": [round(ui, 1), round(vi, 1)], "in_view": in_v})
                        if in_v:
                            col = palette[idx % len(palette)]
                            dr.line([(ui - 7, vi), (ui + 7, vi)], fill=col, width=2)
                            dr.line([(ui, vi - 7), (ui, vi + 7)], fill=col, width=2)
                            dr.ellipse([ui - 3, vi - 3, ui + 3, vi + 3], fill=col)
                            dr.rectangle([ui + 5, max(0, vi - 13), min(w, ui + 75), max(13, vi)], fill=(15, 15, 18))
                            dr.text((ui + 7, max(1, vi - 12)), lbl[:12], fill=col)
            dr.rectangle([0, 0, min(im.width, 180), 18], fill=(15, 15, 18))
            dr.text((6, 3), cam.upper(), fill=(255, 240, 140))
            tiles.append(im)
            proj_summary[cam] = cam_rows

        if len(tiles) == 1:
            plate = tiles[0]
        else:
            # Arrange crisp plate: full head on top if present with wrists below, else side-by-side.
            if len(tiles) == 3 and cam_list[0] == "head":
                head_im = tiles[0]
                bw, bh = head_im.width // 2, head_im.height // 2
                lw = tiles[1].resize((bw, bh), Image.Resampling.BILINEAR)
                rw = tiles[2].resize((head_im.width - bw, bh), Image.Resampling.BILINEAR)
                plate = Image.new("RGB", (head_im.width, head_im.height + bh), (18, 18, 22))
                plate.paste(head_im, (0, 0))
                plate.paste(lw, (0, head_im.height))
                plate.paste(rw, (bw, head_im.height))
            else:
                tw, th = 480, 360
                plate = Image.new("RGB", (tw * len(tiles), th), (18, 18, 22))
                for i, t in enumerate(tiles):
                    plate.paste(t.resize((tw, th), Image.Resampling.BILINEAR), (i * tw, 0))
        path = self._save_diagnostic_image("annotate_views", plate)
        return {"status": "ok", "cameras": cam_list, "projections": proj_summary, "obs_id": self.obs.obs_id}, path

    def preview_plan(
        self,
        arm: str,
        target_flange: Pose,
        *,
        camera: str = "head",
        opening_m: float = 0.06,
    ) -> tuple[dict[str, Any], Optional[Path]]:
        """3D->2D zero-action visual preview projecting fingertips and closing span onto 1 or all live cameras."""
        if camera == "all":
            cam_list = [c for c in ("head", "left_wrist", "right_wrist") if c in self.obs.cameras]
        elif "," in str(camera):
            cam_list = [c.strip() for c in str(camera).split(",") if c.strip() in self.obs.cameras]
        else:
            if camera not in self.obs.cameras:
                raise ValueError(f"unknown camera {camera!r}")
            cam_list = [camera]
        if not cam_list:
            raise ValueError(f"no valid cameras for preview_plan({camera!r})")

        tiles: list[Image.Image] = []
        per_cam: dict[str, dict[str, Any]] = {}
        for cam in cam_list:
            frame = self.obs.cameras[cam]
            if frame.intrinsics is None or frame.extrinsics is None:
                raise PerceptionError(f"camera {cam!r} lacks calibration")
            im = Image.fromarray(frame.rgb.copy())
            dr = ImageDraw.Draw(im)
            per_cam[cam] = self._draw_gripper_overlay(dr, frame, target_flange, opening_m)
            dr.rectangle([0, 0, min(im.width, 180), 18], fill=(15, 15, 18))
            dr.text((6, 3), f"PREVIEW {arm} ({cam})", fill=(100, 255, 140))
            tiles.append(im)

        if len(tiles) == 1:
            plate = tiles[0]
        elif len(tiles) == 3 and cam_list[0] == "head":
            head_im = tiles[0]
            bw, bh = head_im.width // 2, head_im.height // 2
            plate = Image.new("RGB", (head_im.width, head_im.height + bh), (18, 18, 22))
            plate.paste(head_im, (0, 0))
            plate.paste(tiles[1].resize((bw, bh), Image.Resampling.BILINEAR), (0, head_im.height))
            plate.paste(tiles[2].resize((head_im.width - bw, bh), Image.Resampling.BILINEAR), (bw, head_im.height))
        else:
            tw, th = 480, 360
            plate = Image.new("RGB", (tw * len(tiles), th), (18, 18, 22))
            for i, t in enumerate(tiles):
                plate.paste(t.resize((tw, th), Image.Resampling.BILINEAR), (i * tw, 0))

        path = self._save_diagnostic_image(f"preview_{arm}_{cam_list[0]}", plate)
        primary = per_cam[cam_list[0]]
        return {
            "status": "ok",
            "camera": camera,
            "grasp_pixel": primary["grasp_pixel"],
            "grasp_depth_m": primary["grasp_depth_m"],
            "in_view": primary["in_view"],
            "views": per_cam,
        }, path

    def _live_head_elevated_mask(self, min_height_m: float = 0.015) -> Optional[np.ndarray]:
        """Compute non-robot elevated-object mask in ``head`` camera from calibrated depth (0 ticks)."""
        if self.perceiver.depth_source is None or "head" not in self.obs.cameras:
            return None
        frame = self.obs.cameras["head"]
        if frame.intrinsics is None or frame.extrinsics is None:
            return None
        try:
            dmap, _ = self.perceiver.calibrated_scene_depth(self.obs, frame)
            rmask = self.perceiver.robot_mask(self.obs, frame)
            h, w = frame.shape
            cols, rows = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
            rays_c = geo.camera_rays(frame.intrinsics, cols.ravel(), rows.ravel())
            rays_w = rays_c @ frame.extrinsics[:3, :3].T
            z_world = float(frame.extrinsics[2, 3]) + dmap.ravel() * rays_w[:, 2]
            sup_z = float(self.support_z if self.support_z is not None else 0.0)
            elev = np.isfinite(z_world) & (z_world >= sup_z + float(min_height_m)) & (z_world <= sup_z + 0.55)
            return elev.reshape(h, w) & (~rmask)
        except Exception:
            return None

    def compare_with_demo_goal(
        self,
        *,
        focus_camera: str = "head",
        crop_xyxy: Optional[Sequence[int]] = None,
    ) -> tuple[dict[str, Any], list[Path]]:
        """Zero-Oracle side-by-side comparison of live state vs official demo terminal goal."""
        out_dir = (self.run_dir / "images") if self.run_dir is not None else Path("/tmp/knowin_agent_cmp")
        info, paths = self.demo_analyzer.compare_with_demo_goal(
            self.obs,
            out_dir,
            focus_camera=focus_camera,
            crop_xyxy=crop_xyxy,
            initial_head_rgb=self._initial_head_rgb,
            initial_wrist_rgbs=self._initial_wrist_rgbs,
            live_elevated_mask=self._live_head_elevated_mask(),
        )
        self.note_demo_goal_comparison()
        panel = self.governor.panel()
        info.update(
            {
                "at_initial_pose": panel["at_initial_pose"],
                "origin_distance": panel["origin_distance"],
                "gripper_openings": {a: round(st.gripper_opening, 3) for a, st in self.obs.arms.items()},
                "settled_ticks_since_motion": int(self._settled_ticks_since_motion),
                "scene_motion_mad": round(float(self._last_wait_motion_mad), 2),
            }
        )
        return info, paths

    def compare_with_demo_frame(
        self,
        pct: float = 50.0,
        *,
        focus_camera: str = "head",
        episode_idx: int = 0,
    ) -> tuple[dict[str, Any], list[Path]]:
        """Compare live state against an intermediate milestone frame ``pct`` of the official demo (0 ticks)."""
        out_dir = (self.run_dir / "images") if self.run_dir is not None else Path("/tmp/knowin_agent_cmp")
        return self.demo_analyzer.compare_with_demo_frame(
            self.obs,
            out_dir,
            pct=pct,
            focus_camera=focus_camera,
            episode_idx=episode_idx,
            initial_head_rgb=self._initial_head_rgb,
        )

    def cleanup_episode_local(self) -> None:
        """Completely destroy all episode-local caches, memories, and temporary resources."""
        self.memory.clear()
        self.ledger.clear()
        self.perceiver.clear_cache()
        self.demo_analyzer.clear_cache()
        self._pending_images.clear()
        self._critic_calls = 0
        self._last_critic_motion_tick = None
        self._last_hygiene_key = None
        for cb in list(self._cleanup_callbacks):
            try:
                cb()
            except Exception:
                pass
        self._cleanup_callbacks.clear()
