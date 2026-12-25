"""Coordinator binding scene perception, kinematics, servo execution, and overlays."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path as FsPath
from typing import Any, Callable

import numpy as np
from PIL import Image as PilImage, ImageDraw as PilDraw

from e5prit_rua.core.engine.motion_exec import Executor, TrajectoryServo
from e5prit_rua.core.engine.wam_guard import GuardedWamController
from e5prit_rua.core.engine.world_state import (
    World4D,
    MilestoneTracker,
    PaceMonitor,
    SpatialCache,
)
from e5prit_rua.core.link.artifacts import TelemetryLogger
from e5prit_rua.core.link.wam_client import WamActionProvider
from e5prit_rua.core.robot import arx_kinematics as arx_kin
from e5prit_rua.core.robot.schema import EnvInterface, Observation
from e5prit_rua.core.robot.transforms import Pose, finite_vector
from e5prit_rua.core.vision import multiview
from e5prit_rua.core.vision.estimator import SceneEstimator
from e5prit_rua.core.vision.features import analyze_recess, extract_planar_outline
from e5prit_rua.core.vision.models import DepthProvider, MaskProvider, VisionError
from e5prit_rua.core.vision.reference_clip import ReferenceClipAnalyzer

_DEFAULT_COMPARE_ROOT = FsPath("/tmp/e5prit_rua_cmp")
_VIEW_PRIORITY = ("head", "left_wrist", "right_wrist")
_LABEL_COLORS = (
    (255, 80, 80),
    (60, 235, 120),
    (80, 190, 255),
    (255, 210, 60),
    (235, 110, 255),
    (255, 145, 50),
)
_DARK_BACKDROP = (18, 18, 22)
_BADGE_FILL = (15, 15, 18)


def _compute_mean_abs_delta(first: np.ndarray | None, second: np.ndarray | None) -> float:
    if first is None or second is None or first.shape != second.shape:
        return 0.0
    sub_a = first[::4, ::4].astype(np.float32)
    sub_b = second[::4, ::4].astype(np.float32)
    return float(np.mean(np.abs(sub_b - sub_a)))


def _stitch_views(images: list[PilImage.Image], labels: list[str]) -> PilImage.Image:
    if len(images) == 1:
        return images[0]
    if len(images) == 3 and labels[0] == "head":
        primary = images[0]
        pw, ph = primary.size
        sub_w, sub_h = pw // 2, ph // 2
        sheet = PilImage.new("RGB", (pw, ph + sub_h), _DARK_BACKDROP)
        sheet.paste(primary, (0, 0))
        left_img = images[1].resize((sub_w, sub_h), PilImage.Resampling.BILINEAR)
        right_img = images[2].resize((pw - sub_w, sub_h), PilImage.Resampling.BILINEAR)
        sheet.paste(left_img, (0, ph))
        sheet.paste(right_img, (sub_w, ph))
        return sheet
    cell_w, cell_h = 480, 360
    sheet = PilImage.new("RGB", (cell_w * len(images), cell_h), _DARK_BACKDROP)
    for pos, img in enumerate(images):
        resized = img.resize((cell_w, cell_h), PilImage.Resampling.BILINEAR)
        sheet.paste(resized, (pos * cell_w, 0))
    return sheet


def _select_camera_names(available: Mapping[str, Any], selector: str) -> list[str]:
    if selector == "all":
        return [tag for tag in _VIEW_PRIORITY if tag in available]
    if "," in str(selector):
        tokens = (part.strip() for part in str(selector).split(","))
        return [tag for tag in tokens if tag in available]
    if selector not in available:
        raise ValueError(f"unknown camera {selector!r}")
    return [selector]


def _paint_banner(pen: PilDraw.ImageDraw, width: int, text: str, ink: tuple[int, int, int]) -> None:
    pen.rectangle([0, 0, min(width, 180), 18], fill=_BADGE_FILL)
    pen.text((6, 3), text, fill=ink)


def _paint_coord_grid(pen: PilDraw.ImageDraw, origin_xy: tuple[int, int], end_xy: tuple[int, int], size_px: tuple[int, int], factor: int, step_px: int) -> None:
    x0, y0 = origin_xy
    x1, y1 = end_xy
    cw, ch = size_px
    tint = (255, 255, 80)
    first_u = ((x0 // step_px) + 1) * step_px
    for u_val in range(first_u, x1, step_px):
        sx = (u_val - x0) * factor
        pen.line([(sx, 0), (sx, ch)], fill=tint, width=1)
        pen.text((sx + 2, 2), str(u_val), fill=tint)
    first_v = ((y0 // step_px) + 1) * step_px
    for v_val in range(first_v, y1, step_px):
        sy = (v_val - y0) * factor
        pen.line([(0, sy), (cw, sy)], fill=tint, width=1)
        pen.text((2, sy + 2), str(v_val), fill=tint)


def _paint_tcp_wireframe(pen: PilDraw.ImageDraw, cam_frame: Any, flange_pose: Pose, jaw_width_m: float) -> dict[str, Any]:
    rot_m = flange_pose.rotation()
    base = flange_pose.position
    tcp = base + rot_m[:, 0] * arx_kin.TCP_OFFSET_M
    tips = base + rot_m[:, 0] * arx_kin.TIP_OFFSET_M
    axis_y = rot_m[:, 1]
    spread = 0.5 * float(jaw_width_m)
    verts = np.vstack((base, tcp, tcp + axis_y * spread, tcp - axis_y * spread, tips + axis_y * spread, tips - axis_y * spread))
    proj_uv, depths = multiview.project_world_points(cam_frame.intrinsics, cam_frame.extrinsics, verts)
    if np.all(np.isfinite(proj_uv)) and np.all(depths > 0.02):
        pts_2d = [tuple(row) for row in proj_uv]
        pen.line([pts_2d[0], pts_2d[1]], fill=(80, 220, 255), width=2)
        pen.line([pts_2d[2], pts_2d[3]], fill=(50, 255, 90), width=3)
        pen.line([pts_2d[2], pts_2d[4]], fill=(255, 190, 40), width=3)
        pen.line([pts_2d[3], pts_2d[5]], fill=(255, 190, 40), width=3)
        for tip_idx in (4, 5):
            tu, tv = float(proj_uv[tip_idx, 0]), float(proj_uv[tip_idx, 1])
            pen.ellipse([tu - 3, tv - 3, tu + 3, tv + 3], fill=(255, 220, 60))
        gu, gv = float(proj_uv[1, 0]), float(proj_uv[1, 1])
        pen.ellipse([gu - 4, gv - 4, gu + 4, gv + 4], fill=(255, 60, 60))
    tcp_finite = bool(np.all(np.isfinite(proj_uv[1])))
    fh, fw = cam_frame.shape
    in_bounds = tcp_finite and 0 <= proj_uv[1, 0] < fw and 0 <= proj_uv[1, 1] < fh and depths[1] > 0.02
    return dict(
        grasp_pixel=[round(float(proj_uv[1, 0]), 1), round(float(proj_uv[1, 1]), 1)] if tcp_finite else None,
        grasp_depth_m=round(float(depths[1]), 4) if math.isfinite(float(depths[1])) else None,
        in_view=bool(in_bounds),
    )


def _paint_corner_overlay(img: PilImage.Image, corners: list[dict[str, Any]]) -> None:
    pen = PilDraw.Draw(img)
    ring = [tuple(item["pixel"]) for item in corners]
    if len(ring) >= 2:
        pen.line(ring + [ring[0]], fill=(255, 220, 40), width=2)
    for item in corners:
        cu, cv = item["pixel"]
        pen.ellipse([cu - 4, cv - 4, cu + 4, cv + 4], outline=(255, 60, 60), width=2)
        in_u, in_v = item["inset_pixel"]
        if math.isfinite(in_u) and math.isfinite(in_v):
            pen.ellipse([in_u - 3, in_v - 3, in_u + 3, in_v + 3], fill=(60, 235, 120))
        pen.text((cu + 5, cv - 12), f"c{item['index']}", fill=(255, 255, 255))


def _paint_detection_box(pen: PilDraw.ImageDraw, width: int, slot_idx: int, bbox: Sequence[float], center_xy: tuple[float, float], top_z: float) -> None:
    bx0, by0, bx1, by1 = bbox
    cx, cy = center_xy
    tint = _LABEL_COLORS[slot_idx % len(_LABEL_COLORS)]
    pen.rectangle([bx0, by0, bx1, by1], outline=tint, width=2)
    pen.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=tint)
    pen.rectangle([bx0, max(0, by0 - 14), min(width, bx0 + 92), max(14, by0)], fill=_BADGE_FILL)
    pen.text((bx0 + 3, max(1, by0 - 13)), f"#{slot_idx} z={top_z:.3f}", fill=tint)


def _decode_markers(resolver: Callable[[Any], np.ndarray], raw_items: Any) -> list[tuple[np.ndarray, str]]:
    if not raw_items:
        return []
    if isinstance(raw_items, Mapping):
        return [(resolver(val), str(tag)) for tag, val in raw_items.items()]
    parsed: list[tuple[np.ndarray, str]] = []
    for pos, elem in enumerate(raw_items):
        if isinstance(elem, dict):
            vec = resolver(elem["xyz"])
            tag = str(elem.get("label") or f"P{pos}")
        elif isinstance(elem, (list, tuple)) and len(elem) == 2 and isinstance(elem[0], str):
            tag, vec = str(elem[0]), resolver(elem[1])
        elif isinstance(elem, (list, tuple)) and len(elem) == 2 and isinstance(elem[1], str):
            vec, tag = resolver(elem[0]), str(elem[1])
        else:
            vec, tag = resolver(elem), f"P{pos}"
        parsed.append((vec, tag))
    return parsed


def _project_markers_to_view(pen: PilDraw.ImageDraw, cam_frame: Any, items: list[tuple[np.ndarray, str]], *, crop_box: tuple[int, int, int, int] | None = None, factor: int = 1) -> list[dict[str, Any]]:
    if not items or cam_frame.intrinsics is None or cam_frame.extrinsics is None:
        return []
    coords = np.vstack([pt for pt, _ in items])
    uvs, zs = multiview.project_world_points(cam_frame.intrinsics, cam_frame.extrinsics, coords)
    fh, fw = cam_frame.shape
    rows: list[dict[str, Any]] = []
    for pos, ((_, tag), uv_row, z_val) in enumerate(zip(items, uvs, zs)):
        u_f, v_f = float(uv_row[0]), float(uv_row[1])
        depth_ok = math.isfinite(z_val) and z_val > 0.02
        if crop_box is None:
            shown = bool(depth_ok and 0 <= u_f < fw and 0 <= v_f < fh)
            rows.append({"label": tag, "pixel": [round(u_f, 1), round(v_f, 1)], "in_view": shown})
            if shown:
                tint = _LABEL_COLORS[pos % len(_LABEL_COLORS)]
                pen.line([(u_f - 7, v_f), (u_f + 7, v_f)], fill=tint, width=2)
                pen.line([(u_f, v_f - 7), (u_f, v_f + 7)], fill=tint, width=2)
                pen.ellipse([u_f - 3, v_f - 3, u_f + 3, v_f + 3], fill=tint)
                pen.rectangle([u_f + 5, max(0, v_f - 13), min(fw, u_f + 75), max(13, v_f)], fill=_BADGE_FILL)
                pen.text((u_f + 7, max(1, v_f - 12)), tag[:12], fill=tint)
        else:
            cx0, cy0, cx1, cy1 = crop_box
            shown = bool(depth_ok and cx0 <= u_f <= cx1 and cy0 <= v_f <= cy1)
            rows.append({"label": tag, "pixel": [round(u_f, 1), round(v_f, 1)], "in_crop": shown})
            if shown:
                tint = _LABEL_COLORS[pos % len(_LABEL_COLORS)]
                sx, sy = (u_f - cx0) * factor, (v_f - cy0) * factor
                pen.line([(sx - 8, sy), (sx + 8, sy)], fill=tint, width=2)
                pen.line([(sx, sy - 8), (sx, sy + 8)], fill=tint, width=2)
                pen.ellipse([sx - 4, sy - 4, sx + 4, sy + 4], outline=tint, width=2)
                pen.text((sx + 6, max(2, sy - 12)), tag, fill=tint)
    return rows


class ManipulationEngine:
    """Orchestrates visual perception, spatial state, servoing, and visual verification."""

    def __init__(self, backend: EnvInterface, segmenter: MaskProvider, depth_source: DepthProvider | None = None, *, recorder: TelemetryLogger | None = None, run_dir: FsPath | None = None, demo_root: str | FsPath | None = None, harness_dir: str | FsPath | None = None, budget_mode: str = "enforce", wall_window: tuple[float, float] | None = None, wam_provider: WamActionProvider | None = None, wam_cfg: Mapping[str, Any] | None = None) -> None:
        self._attach_core(backend, recorder, run_dir, harness_dir, wall_window)
        self._attach_modules(backend, segmenter, depth_source, demo_root, budget_mode, wam_provider=wam_provider, wam_cfg=wam_cfg)
        self._reset_tracking_counters()

    def _attach_core(self, backend: EnvInterface, recorder: TelemetryLogger | None, run_dir: FsPath | None, harness_dir: str | FsPath | None, wall_window: tuple[float, float] | None) -> None:
        self.backend, self.profile = backend, backend.profile
        kin = self.profile.kinematics
        self.planner: arx_kin.DualArxPlanner = kin if isinstance(kin, arx_kin.DualArxPlanner) else arx_kin.DualArxPlanner()
        self.executor, self.recorder = Executor(backend), recorder
        self.run_dir: FsPath | None = FsPath(run_dir) if run_dir is not None else (recorder.run_dir if recorder is not None else None)
        self.harness_dir: FsPath | None = FsPath(harness_dir) if harness_dir else None
        self.wall_window = wall_window

    def _attach_modules(self, backend: EnvInterface, segmenter: MaskProvider, depth_source: DepthProvider | None, demo_root: str | FsPath | None, budget_mode: str, *, wam_provider: WamActionProvider | None = None, wam_cfg: Mapping[str, Any] | None = None) -> None:
        est_cfg = dict(segmenter=segmenter, depth_source=depth_source, table_z=self.profile.table_z, workspace_xy=self.planner.model.workspace_xy, kinematic_model=self.planner.model)
        self.estimator = SceneEstimator(**est_cfg)
        self._calibrate_initial_support()
        self.memory, self.world4d = SpatialCache(), World4D()
        self.governor = PaceMonitor(self, mode=budget_mode)
        self.checkpoints = MilestoneTracker(self)
        self.motion = TrajectoryServo(self)
        wcfg = dict(wam_cfg or {})
        self.wam = GuardedWamController(
            self,
            provider=wam_provider,
            enabled=bool(wcfg.get("enabled", False)),
            timeout_s=float(wcfg.get("timeout_s", 8.0)),
            budget_s=float(wcfg.get("budget_s", 45.0)),
            max_joint_delta_rad=float(wcfg.get("max_joint_delta_rad", 0.5)),
            min_clearance_m=float(wcfg.get("min_clearance_m", 0.002)),
            stall_frames=int(wcfg.get("stall_frames", 3)),
        )
        self.clip_analyzer = ReferenceClipAnalyzer(backend.task, clip_root=demo_root)
        cams = self.obs.cameras
        self._initial_head_rgb = cams["head"].rgb.copy() if "head" in cams else None
        self._initial_wrist_rgbs = {tag: cams[tag].rgb.copy() for tag in ("left_wrist", "right_wrist") if tag in cams}

    def _reset_tracking_counters(self) -> None:
        # Rollout-local settling and inspection bookkeeping.
        self._last_active_motion_tick = self._settled_ticks_since_motion = 0
        self._last_wait_motion_mad = 0.0
        self._verified_3d_after_motion = self._compared_demo_goal_after_motion = False
        self._last_gate_motion_tick = self._last_hygiene_key = None
        self._last_passed_gate_motion_tick: int | None = None
        self._last_critic_rejection: tuple[int, dict[str, Any], list[FsPath]] | None = None
        self.visual_critic: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None
        self._critic_calls = self._image_seq = 0
        self._last_critic_motion_tick = None
        self._cleanup_callbacks: list[Callable[[], None]] = []
        self._pending_images: list[FsPath] = []

    def _require_cam(self, camera: str, *, need_calib: bool = False, missing_exc: type[Exception] = ValueError) -> Any:
        if camera not in self.obs.cameras:
            raise missing_exc(f"unknown camera {camera!r}")
        frame = self.obs.cameras[camera]
        if need_calib and (frame.intrinsics is None or frame.extrinsics is None):
            raise VisionError(f"camera {camera!r} lacks calibration matrices")
        return frame

    def _calibrate_initial_support(self) -> None:
        try:
            plane_info = self.estimator.calibrate_support_plane(self.obs)
            sup_val = plane_info.get("support_z") if plane_info else None
            if sup_val is not None:
                height_m = float(sup_val)
                self.planner.model.set_support_z(height_m)
                self.profile.table_z = height_m
        except Exception:
            pass

    @property
    def obs(self) -> Observation:
        """Return the latest environment observation via the executor."""
        return self.executor.obs

    @property
    def tick(self) -> int:
        """Return the current integer simulation tick."""
        return int(self.obs.tick)

    @property
    def support_z(self) -> float | None:
        for candidate in (self.estimator.table_z, self.profile.table_z, self.planner.model.support_z):
            if candidate is not None:
                return float(candidate)
        return None

    def note_motion(self, tick: int) -> None:
        """Record active arm motion and invalidate post-motion inspection flags."""
        self._last_active_motion_tick, self._settled_ticks_since_motion = int(tick), 0
        self._last_wait_motion_mad, self._last_hygiene_key = 0.0, None
        self._last_passed_gate_motion_tick = None
        self._last_critic_rejection = None
        self._verified_3d_after_motion = self._compared_demo_goal_after_motion = False

    def note_settle(self, ticks: int) -> None:
        """Accumulate idle settling ticks observed since the latest arm motion."""
        self._settled_ticks_since_motion += max(0, int(ticks))

    def note_3d_verification(self) -> None:
        """Mark that a 3D perception measurement occurred after the last motion."""
        setattr(self, "_verified_3d_after_motion", True)

    def note_demo_goal_comparison(self) -> None:
        """Mark that live views were compared to the reference goal after motion."""
        setattr(self, "_compared_demo_goal_after_motion", True)

    def pop_pending_images(self) -> list[FsPath]:
        """Drain and return diagnostic image paths queued since the last fetch."""
        batch = list(self._pending_images)
        del self._pending_images[:]
        return batch

    def cleanup_episode_local(self) -> None:
        """Clear all transient memory, caches, queued images, and cleanup hooks."""
        self.wam.close()
        for obj in (self.memory, self.world4d):
            obj.clear()
        self.estimator.clear_cache(), self.clip_analyzer.clear_cache()
        del self._pending_images[:]
        self._critic_calls, self._last_critic_motion_tick, self._last_hygiene_key = 0, None, None
        self._last_passed_gate_motion_tick = None
        self._last_critic_rejection = None
        hooks = list(self._cleanup_callbacks)
        del self._cleanup_callbacks[:]
        for hook in hooks:
            try:
                hook()
            except Exception:
                pass

    def _emit_image(self, tag: str, canvas: PilImage.Image, *, queue: bool = True) -> FsPath | None:
        if self.run_dir is None:
            return None
        self._image_seq += 1
        out_path = self.run_dir / "images" / f"{self.tick:04d}_{self._image_seq:03d}_{tag}.jpg"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.convert("RGB").save(out_path, format="JPEG", quality=90)
        if queue:
            self._pending_images.append(out_path)
        return out_path

    def frame_pose(self, arm: str, frame: str = "flange") -> Pose:
        """Transform the current flange pose of ``arm`` into the requested frame."""
        return self.planner.model.pose_in_frame(self.obs.arms[arm].ee_pose, frame)

    def grasp_pose(self, arm: str) -> Pose:
        """Transform the current flange pose of ``arm`` into the grasp-center frame."""
        return self.frame_pose(arm, "grasp")

    def grasp_point(self, arm: str) -> np.ndarray:
        """Return a copied 3D grasp-center position for ``arm``."""
        return self.grasp_pose(arm).position.copy()

    def fingertip_point(self, arm: str) -> np.ndarray:
        """Return the projected 3D fingertip midpoint for ``arm``."""
        return self.frame_pose(arm, "tip").position.copy()

    def _apply_frame_offset(self, pose: Pose, frame: str) -> Pose:
        return self.planner.model.flange_from_frame(pose, frame)

    def target_flange_pose(self, xyz: Sequence[float] | np.ndarray, *, yaw: float | None = None, pitch: float = 90.0, roll: float = 0.0, quaternion: Sequence[float] | np.ndarray | None = None, frame: str = "grasp", arm: str | None = None) -> Pose:
        """Convert a target coordinate and orientation specification into a flange Pose."""
        coords = self.memory.resolve_xyz(xyz)
        if quaternion is not None:
            desired = Pose(coords, finite_vector(quaternion, 4, "quaternion"))
        elif yaw is not None:
            desired = Pose.from_rot_pos(arx_kin.gripper_orientation(float(yaw), float(pitch), float(roll)), coords)
        elif arm is not None and arm in self.obs.arms:
            desired = Pose(coords, self.obs.arms[arm].ee_pose.quaternion)
        else:
            desired = Pose.from_rot_pos(arx_kin.gripper_orientation(0.0, float(pitch), float(roll)), coords)
        return self._apply_frame_offset(desired, frame)

    def wait(self, ticks: int = 5) -> dict[str, Any]:
        """Hold current arm setpoints for ``ticks`` cycles and report scene motion MAD."""
        steps = max(0, int(ticks))
        head_before = self.obs.cameras["head"].rgb.copy() if "head" in self.obs.cameras else None
        if steps >= 2:
            self.executor.hold_step(ticks=steps - 1)
            prev_img = self.obs.cameras["head"].rgb.copy() if "head" in self.obs.cameras else head_before
            self.executor.hold_step(ticks=1)
        elif steps == 1:
            prev_img = head_before
            self.executor.hold_step(ticks=1)
        else:
            prev_img = head_before
        self.note_settle(steps)
        head_after = self.obs.cameras["head"].rgb if "head" in self.obs.cameras else None
        mad_val = _compute_mean_abs_delta(prev_img, head_after)
        self._last_wait_motion_mad = mad_val
        return dict(status="ok", waited_ticks=steps, tick=self.tick, scene_motion_mad=round(mad_val, 2), scene_settled=bool(mad_val <= 3.5))

    def inspect_crop(self, camera: str, crop_xyxy: Sequence[int], *, zoom: int = 4, grid_step: int = 20, world_points: Sequence[Any] | None = None, queue_image: bool = True) -> tuple[dict[str, Any], FsPath | None]:
        """Zoom a camera sub-region with native coordinate axes and projected 3D points."""
        cam_frame = self._require_cam(camera)
        fh, fw = cam_frame.rgb.shape[:2]
        cx0 = int(np.clip(crop_xyxy[0], 0, fw - 4))
        cy0 = int(np.clip(crop_xyxy[1], 0, fh - 4))
        cx1 = int(np.clip(crop_xyxy[2], cx0 + 4, fw))
        cy1 = int(np.clip(crop_xyxy[3], cy0 + 4, fh))
        factor = max(1, min(int(zoom), 6))
        enlarged = PilImage.fromarray(cam_frame.rgb[cy0:cy1, cx0:cx1]).resize(((cx1 - cx0) * factor, (cy1 - cy0) * factor), PilImage.Resampling.NEAREST)
        pen = PilDraw.Draw(enlarged)
        _paint_coord_grid(pen, (cx0, cy0), (cx1, cy1), enlarged.size, factor, max(10, int(grid_step)))
        markers = _decode_markers(self.memory.resolve_xyz, world_points)
        projected = _project_markers_to_view(pen, cam_frame, markers, crop_box=(cx0, cy0, cx1, cy1), factor=factor)
        saved_at = self._emit_image(f"crop_{camera}", enlarged, queue=queue_image)
        info = dict(status="ok", camera=camera, obs_id=self.obs.obs_id, crop_xyxy=[cx0, cy0, cx1, cy1], native_size=[fw, fh], zoom=factor, note="Axis ticks reflect original image [u, v] coordinates.")
        if projected:
            info["projected_points"] = projected
        return info, saved_at

    def draw_world_markers(self, world_points: Sequence[Any], *, cameras: Sequence[str] = _VIEW_PRIORITY, gripper_flange: Pose | None = None, opening_m: float = 0.06) -> tuple[dict[str, Any], FsPath | None]:
        """Overlay 3D landmarks and an optional gripper silhouette on requested views."""
        markers = _decode_markers(self.memory.resolve_xyz, world_points)
        chosen = [tag for tag in cameras if tag in self.obs.cameras]
        if not chosen:
            raise ValueError("no requested cameras exist for marker overlay")
        panels: list[PilImage.Image] = []
        proj_map: dict[str, list[dict[str, Any]]] = {}
        for tag in chosen:
            cam_frame = self.obs.cameras[tag]
            sheet = PilImage.fromarray(cam_frame.rgb.copy())
            pen = PilDraw.Draw(sheet)
            if cam_frame.intrinsics is not None and cam_frame.extrinsics is not None:
                if gripper_flange is not None:
                    _paint_tcp_wireframe(pen, cam_frame, gripper_flange, opening_m)
                proj_map[tag] = _project_markers_to_view(pen, cam_frame, markers)
            else:
                proj_map[tag] = []
            _paint_banner(pen, sheet.width, tag.upper(), (255, 240, 140))
            panels.append(sheet)
        saved_at = self._emit_image("markers", _stitch_views(panels, chosen))
        return dict(status="ok", cameras=chosen, projections=proj_map, obs_id=self.obs.obs_id), saved_at

    def render_pose_overlay(self, arm: str, target_flange: Pose, *, camera: str = "head", opening_m: float = 0.06) -> tuple[dict[str, Any], FsPath | None]:
        """Render a candidate flange pose and jaw span across selected camera frames."""
        chosen = _select_camera_names(self.obs.cameras, camera)
        if not chosen:
            raise ValueError(f"no valid cameras matched overlay selector {camera!r}")
        panels: list[PilImage.Image] = []
        view_stats: dict[str, dict[str, Any]] = {}
        for tag in chosen:
            cam_frame = self._require_cam(tag, need_calib=True)
            sheet = PilImage.fromarray(cam_frame.rgb.copy())
            pen = PilDraw.Draw(sheet)
            view_stats[tag] = _paint_tcp_wireframe(pen, cam_frame, target_flange, opening_m)
            _paint_banner(pen, sheet.width, f"POSE {arm} ({tag})", (100, 255, 140))
            panels.append(sheet)
        saved_at = self._emit_image(f"overlay_{arm}_{chosen[0]}", _stitch_views(panels, chosen))
        primary = view_stats[chosen[0]]
        result = dict(status="ok", camera=camera, views=view_stats, **{k: primary[k] for k in ("grasp_pixel", "grasp_depth_m", "in_view")})
        return result, saved_at

    def _elevated_head_pixels(self, min_height_m: float = 0.015) -> np.ndarray | None:
        if self.estimator.depth_source is None or "head" not in self.obs.cameras:
            return None
        head_cam = self.obs.cameras["head"]
        if head_cam.intrinsics is None or head_cam.extrinsics is None:
            return None
        try:
            depth_map, _ = self.estimator.calibrated_scene_depth(self.obs, head_cam)
            arm_mask = self.estimator.robot_mask(self.obs, head_cam)
            fh, fw = head_cam.shape
            grid_u, grid_v = np.meshgrid(np.arange(fw, dtype=np.float64), np.arange(fh, dtype=np.float64))
            cam_rays = multiview.camera_rays(head_cam.intrinsics, grid_u.ravel(), grid_v.ravel())
            world_rays = cam_rays @ head_cam.extrinsics[:3, :3].T
            world_z = float(head_cam.extrinsics[2, 3]) + depth_map.ravel() * world_rays[:, 2]
            base_z = float(self.support_z) if self.support_z is not None else 0.0
            above = np.isfinite(world_z) & (world_z >= base_z + float(min_height_m)) & (world_z <= base_z + 0.55)
            return above.reshape(fh, fw) & (~arm_mask)
        except Exception:
            return None

    def verify_goal_visual(self, *, focus_camera: str = "head", crop_xyxy: Sequence[int] | None = None) -> tuple[dict[str, Any], list[FsPath]]:
        """Build a live-versus-reference terminal comparison image and status summary."""
        dest_dir = (self.run_dir / "images") if self.run_dir is not None else _DEFAULT_COMPARE_ROOT
        cmp_kwargs = dict(focus_camera=focus_camera, crop_xyxy=crop_xyxy, initial_head_rgb=self._initial_head_rgb, initial_wrist_rgbs=self._initial_wrist_rgbs, live_elevated_mask=self._elevated_head_pixels())
        info, files = self.clip_analyzer.verify_goal_visual(self.obs, dest_dir, **cmp_kwargs)
        if bool(info.get("has_demo_goal")):
            self.note_demo_goal_comparison()
        pace_info = self.governor.panel()
        info.update(
            at_initial_pose=pace_info["at_initial_pose"],
            origin_distance=pace_info["origin_distance"],
            gripper_openings={side: round(arm_st.gripper_opening, 3) for side, arm_st in self.obs.arms.items()},
            settled_ticks_since_motion=int(self._settled_ticks_since_motion),
            scene_motion_mad=round(float(self._last_wait_motion_mad), 2),
        )
        return info, files

    def compare_reference_frame(self, pct: float = 50.0, *, focus_camera: str = "head", episode_idx: int = 0) -> tuple[dict[str, Any], list[FsPath]]:
        """Compare live view against an intermediate milestone frame of the reference clip."""
        dest_dir = (self.run_dir / "images") if self.run_dir is not None else _DEFAULT_COMPARE_ROOT
        cmp_kwargs = dict(pct=pct, focus_camera=focus_camera, episode_idx=episode_idx, initial_head_rgb=self._initial_head_rgb)
        return self.clip_analyzer.compare_reference_frame(self.obs, dest_dir, **cmp_kwargs)

    def _register_pose(self, tag: str, obj_pose: Any, prefix: str, alias: str | None) -> str:
        self.note_3d_verification()
        obs_kwargs = dict(length_m=obj_pose.length_m, width_m=obj_pose.width_m, top_z=obj_pose.top_z, min_z=obj_pose.support_z, yaw_deg=obj_pose.long_axis_deg, tick=self.tick)
        self.world4d.record(tag, obj_pose.center_xyz, **obs_kwargs)
        key = alias or self.memory.next_id(prefix)
        self.memory.remember(key, obj_pose.center_xyz, kind="object", meta=obj_pose.as_dict(), tick=self.tick, obs_id=self.obs.obs_id)
        return key

    def locate(self, query: str, *, camera: str = "head", pixel: Sequence[float] | None = None, support_z: float | None = None, remember_as: str | None = None) -> dict[str, Any]:
        obj_pose = self.estimator.locate(self.obs, query, camera=camera, pixel=pixel, support_z=support_z)
        ref_id = self._register_pose(query, obj_pose, "loc", remember_as)
        cam_name = str(getattr(obj_pose, "camera", "") or camera or "head")
        return dict(status="located", ref=ref_id, tick=int(self.tick), obs_id=self.obs.obs_id, camera=cam_name, xyz=obj_pose.xyz, object_pose=obj_pose.as_dict())

    def localize_stereo(self, query: str, *, camera: str | None = None, pixel: Sequence[float] | None = None, support_z: float | None = None, remember_as: str | None = None) -> dict[str, Any]:
        obj_pose = self.estimator.stereo_locate(self.obs, query, camera=camera, pixel=pixel, support_z=support_z)
        ref_id = self._register_pose(query, obj_pose, "st", remember_as)
        cam_name = str(getattr(obj_pose, "camera", "") or camera or "head")
        return dict(status="located", ref=ref_id, tick=int(self.tick), obs_id=self.obs.obs_id, camera=cam_name, xyz=obj_pose.xyz, object_pose=obj_pose.as_dict())

    def find_free_spot(self, *, near_xyz: Any | None = None, radius_m: float = 0.055, camera: str = "head") -> dict[str, Any]:
        """Locate an unobstructed tabletop placement point from calibrated depth."""
        seed = None if near_xyz is None else self.memory.resolve_xyz(near_xyz)
        return self.estimator.find_clear_surface(self.obs, near_xyz=seed, radius_m=radius_m, camera=camera)

    def detect_all_3d(self, query: str | None = None, *, camera: str = "head", support_z: float | None = None, min_score: float = 0.35, max_instances: int = 8, annotate: bool = True, remember_prefix: str | None = None) -> dict[str, Any]:
        """Segment and measure all matching instances left-to-right in ``camera``."""
        if not (query and str(query).strip()):
            return dict(status="query_required", message="Supply a text query to detect_all_3d() to segment visible instances.", recorded_obstacles=self.world4d.summary())
        query_kw = dict(camera=camera, support_z=support_z, min_score=min_score, max_instances=max_instances)
        hits = self.estimator.locate_all(self.obs, query, **query_kw)
        if not hits:
            return dict(status="not_found", query=query, camera=camera, count=0, instances=[])
        self.note_3d_verification()
        sheet = PilImage.fromarray(self.obs.cameras[camera].rgb.copy()) if (annotate and camera in self.obs.cameras) else None
        pen = PilDraw.Draw(sheet) if sheet is not None else None
        records: list[dict[str, Any]] = []
        tick_now = int(self.tick)
        obs_now = self.obs.obs_id
        for idx, (det_mask, obj_pose) in enumerate(hits):
            alias = f"{remember_prefix}_{idx}" if remember_prefix else None
            ref_id = self._register_pose(f"{query}#{idx}", obj_pose, "obj", alias)
            bx0, by0, bx1, by1 = det_mask.box_xyxy
            center_uv = (round(0.5 * (bx0 + bx1), 1), round(0.5 * (by0 + by1), 1))
            dims = [round(float(val), 4) for val in (obj_pose.length_m, obj_pose.width_m, obj_pose.height_m)]
            cam_name = str(getattr(obj_pose, "camera", "") or camera or "head")
            records.append(dict(index=idx, ref=ref_id, tick=tick_now, obs_id=obs_now, camera=cam_name, pixel=[center_uv[0], center_uv[1]], box_xyxy=list(det_mask.box_xyxy), score=round(float(det_mask.score), 3), xyz=obj_pose.xyz, top_z=round(float(obj_pose.top_z), 4), size_m=dims, grasp_yaw_deg=round(float(obj_pose.grasp_yaw_deg), 2), views_confirmed=int(obj_pose.meta.get("views_confirmed", 1)), object_pose=obj_pose.as_dict()))
            if pen is not None and sheet is not None:
                _paint_detection_box(pen, sheet.width, idx, det_mask.box_xyxy, center_uv, float(obj_pose.top_z))
        if sheet is not None:
            self._emit_image(f"detect_all_{camera}", sheet)
        return dict(status="located", query=query, camera=camera, tick=tick_now, obs_id=obs_now, count=len(records), instances=records)

    def extract_planar_corners(self, query: str, *, camera: str = "head", pixel: Sequence[float] | None = None, plane_z: float | None = None, max_corners: int = 8, inset_m: float = 0.02, min_score: float = 0.35, union_masks: bool = False, annotate: bool = True, remember_prefix: str | None = None) -> dict[str, Any]:
        """Back-project a flat object contour onto ``plane_z`` and locate principal corners."""
        cam_frame = self._require_cam(camera, need_calib=True, missing_exc=VisionError)
        found = self.estimator.segmenter.segment(cam_frame, query, min_score=min_score)
        if not found:
            raise VisionError(f"no masks matched query {query!r}")
        if union_masks:
            mask_bin = np.logical_or.reduce([item.binary for item in found])
            best_score = max(float(item.score) for item in found)
        else:
            chosen_mask = self.estimator._select_mask(found, pixel=pixel)
            mask_bin, best_score = chosen_mask.binary, float(chosen_mask.score)
        clean_mask = mask_bin & ~self.estimator.robot_mask(self.obs, cam_frame)
        table_h = self.support_z
        target_z = float(plane_z) if plane_z is not None else (float(table_h) + 0.003 if table_h is not None else None)
        if target_z is None:
            raise VisionError("no support plane height available; pass plane_z explicitly")
        try:
            geom = extract_planar_outline(clean_mask, cam_frame.intrinsics, cam_frame.extrinsics, target_z, max_corners=max_corners, inset_m=inset_m)
        except ValueError as err:
            raise VisionError(f"contour corner extraction failed for {query!r}: {err}") from None
        self.note_3d_verification()
        if remember_prefix:
            for item in geom["corners"]:
                slot = item["index"]
                self.memory.remember(f"{remember_prefix}_c{slot}", item["xyz"], kind="point", tick=self.tick, obs_id=self.obs.obs_id)
                self.memory.remember(f"{remember_prefix}_i{slot}", item["inset_xyz"], kind="point", tick=self.tick, obs_id=self.obs.obs_id)
        if annotate:
            sheet = PilImage.fromarray(cam_frame.rgb.copy())
            _paint_corner_overlay(sheet, geom["corners"])
            self._emit_image(f"corners_{camera}", sheet)
        payload = dict(status="outlined", query=query, camera=camera, mask_score=round(best_score, 3))
        payload.update(geom)
        return payload

    def triangulate(self, observations_or_views: Any = None, *, views: Any = None, remember_as: str | None = None) -> dict[str, Any]:
        """Intersect calibrated pixel rays from two or more views via least squares."""
        if observations_or_views is not None and views is not None:
            raise ValueError("pass either observations_or_views or views, not both")
        source = views if observations_or_views is None else observations_or_views
        if source is None:
            raise ValueError("triangulation requires observations_or_views or views")
        entries = list(source.items()) if isinstance(source, dict) else list(source)
        if len(entries) < 2:
            raise ValueError("triangulation requires at least two calibrated observations")
        cam_origins, ray_dirs = [], []
        for entry in entries:
            if len(entry) == 2:
                snap, cam_tag, uv_pair = self.obs, entry[0], entry[1]
            elif len(entry) == 3:
                snap, cam_tag, uv_pair = entry
            else:
                raise ValueError("each entry must be (camera, [u, v]) or (snapshot, camera, [u, v])")
            cam_frame = snap.cameras[str(cam_tag)]
            if cam_frame.intrinsics is None or cam_frame.extrinsics is None:
                raise VisionError(f"camera {cam_tag!r} lacks calibration matrices")
            org, dirs = multiview.world_rays(cam_frame.intrinsics, cam_frame.extrinsics, np.array([float(uv_pair[0])]), np.array([float(uv_pair[1])]))
            cam_origins.append(org)
            ray_dirs.append(dirs[0])
        hit_xyz, sep_m, spread_deg = multiview.triangulate_rays(cam_origins, ray_dirs)
        self.note_3d_verification()
        ref_id = remember_as or self.memory.next_id("tri")
        self.memory.remember(ref_id, hit_xyz, kind="triangulated", tick=self.tick, obs_id=self.obs.obs_id)
        rounded = [round(float(val), 4) for val in hit_xyz]
        return dict(status="triangulated", ref=ref_id, xyz=rounded, midpoint_xyz=rounded, ray_gap_m=round(sep_m, 5), ray_gap_mm=round(sep_m * 1000.0, 2), ray_angle_deg=round(spread_deg, 2), obs_id=self.obs.obs_id)

    def measure_recess(self, query: str, *, camera: str = "head", pixel: Sequence[float] | None = None, support_z: float | None = None) -> dict[str, Any]:
        """Estimate rim elevation and inner cavity bounds for a segmented container."""
        stats = analyze_recess(self.estimator, self.obs, query, camera=camera, pixel=pixel, support_z=support_z)
        self.note_3d_verification()
        return stats
