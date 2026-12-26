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
        self._quiet_scene_ticks: int = 0
        self._saw_external_scene_motion: bool = False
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
        self._tool_offsets_flange: dict[str, Optional[np.ndarray]] = {a: None for a in ARMS}
        self._tool_axes_flange: dict[str, Optional[np.ndarray]] = {a: None for a in ARMS}
        self._tool_names: dict[str, Optional[str]] = {a: None for a in ARMS}
        self.executor.on_step = self._emit_ar_tick
        self._emit_ar_tick(self.obs)

    def _emit_ar_tick(self, obs: Observation) -> None:
        if self.recorder is None:
            return
        arms_rec: dict[str, Any] = {}
        tools_rec: dict[str, Any] = {}
        for arm, st in obs.arms.items():
            arms_rec[arm] = {
                "joints": [round(float(v), 5) for v in st.joints],
                "ee_pos": [round(float(v), 5) for v in st.ee_pose.position],
                "ee_quat": [round(float(v), 6) for v in st.ee_pose.quaternion],
                "opening": round(float(st.gripper_opening), 4),
            }
            off = self._tool_offsets_flange.get(arm)
            if off is not None:
                tp = st.ee_pose.position + st.ee_pose.rotation() @ off
                tools_rec[arm] = {
                    "name": self._tool_names.get(arm) or "tool_point",
                    "local_xyz": [round(float(v), 5) for v in off],
                    "world_xyz": [round(float(v), 5) for v in tp],
                }
        self.recorder.record_ar_tick(
            {
                "tick": int(obs.tick),
                "support_z": round(float(self.support_z or 0.765), 4),
                "arms": arms_rec,
                "tools": tools_rec,
                "ledger": self.ledger.summary(),
            }
        )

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
        self._quiet_scene_ticks = 0
        self._saw_external_scene_motion = False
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

    def bind_tool_point(
        self,
        arm: str,
        world_xyz: Any,
        *,
        axis_world: Optional[Sequence[float]] = None,
        name: str = "tool_point",
    ) -> dict[str, Any]:
        """Bind a live-measured 3D feature on a held tool/part rigidly to ``arm``'s flange frame (0 ticks)."""
        if arm not in self.obs.arms:
            raise ValueError(f"unknown arm {arm!r}")
        p_world = self.memory.resolve_xyz(world_xyz)
        ee = self.obs.arms[arm].ee_pose
        r_wf = ee.rotation()
        local_off = r_wf.T @ (p_world - ee.position)
        self._tool_offsets_flange[arm] = local_off
        self._tool_names[arm] = str(name or "tool_point")
        local_ax: Optional[np.ndarray] = None
        if axis_world is not None:
            ax = finite_vector(axis_world, 3, "axis_world")
            an = float(np.linalg.norm(ax))
            if an < 1e-8:
                raise ValueError("axis_world must be non-zero")
            local_ax = r_wf.T @ (ax / an)
        self._tool_axes_flange[arm] = local_ax
        grasp_off = p_world - self.grasp_point(arm)
        return {
            "status": "bound",
            "arm": arm,
            "name": self._tool_names[arm],
            "world_xyz": [round(float(v), 4) for v in p_world],
            "offset_from_grasp_xyz": [round(float(v), 4) for v in grasp_off],
            "flange_local_xyz": [round(float(v), 4) for v in local_off],
            "lever_arm_mm": round(float(np.linalg.norm(grasp_off)) * 1000.0, 2),
        }

    def clear_tool_point(self, arm: Optional[str] = None) -> dict[str, Any]:
        """Clear bound held-tool working point(s) on ``arm`` (or both arms when ``arm=None``)."""
        targets = [str(arm)] if arm is not None else list(ARMS)
        for a in targets:
            if a in self._tool_offsets_flange:
                self._tool_offsets_flange[a] = None
                self._tool_axes_flange[a] = None
                self._tool_names[a] = None
        return {"status": "cleared", "arms": targets}

    def tool_point(self, arm: str, *, flange_pose: Optional[Pose] = None) -> Optional[np.ndarray]:
        """Current (or predicted at ``flange_pose``) world 3D coordinate of ``arm``'s bound tool point."""
        off = self._tool_offsets_flange.get(arm)
        if off is None:
            return None
        ee = self.obs.arms[arm].ee_pose if flange_pose is None else flange_pose
        return ee.position + ee.rotation() @ off

    def tool_axis(self, arm: str, *, flange_pose: Optional[Pose] = None) -> Optional[np.ndarray]:
        """Current (or predicted at ``flange_pose``) world unit axis of ``arm``'s bound tool."""
        ax = self._tool_axes_flange.get(arm)
        if ax is None:
            return None
        ee = self.obs.arms[arm].ee_pose if flange_pose is None else flange_pose
        return ee.rotation() @ ax

    def resolve_tool_offset_flange(
        self,
        arm: Optional[str],
        *,
        frame: str = "grasp",
        tool_point_xyz: Optional[Any] = None,
    ) -> Optional[np.ndarray]:
        """Return flange-frame local offset for an explicit ``tool_point_xyz`` or ``frame='tool'``."""
        if tool_point_xyz is not None:
            if arm is None or arm not in self.obs.arms:
                raise ValueError("arm must be 'left' or 'right' when tool_point_xyz is supplied")
            p_cur = self.memory.resolve_xyz(tool_point_xyz)
            ee_cur = self.obs.arms[arm].ee_pose
            return ee_cur.rotation().T @ (p_cur - ee_cur.position)
        if frame == "tool":
            if arm is None or arm not in self.obs.arms:
                raise ValueError("arm must be 'left' or 'right' when frame='tool'")
            off = self._tool_offsets_flange.get(arm)
            if off is None:
                raise ValueError(
                    f"no held tool point is bound on {arm!r}; call bind_tool_point({arm!r}, tip_xyz) "
                    "first or pass tool_point_xyz=current_tip_xyz"
                )
            return off.copy()
        return None

    def working_point(
        self,
        arm: str,
        *,
        frame: str = "grasp",
        tool_offset_flange: Optional[np.ndarray] = None,
        flange_pose: Optional[Pose] = None,
    ) -> np.ndarray:
        """World 3D position of the active working point ('grasp', 'tip', 'flange', or rigid tool offset)."""
        ee = self.obs.arms[arm].ee_pose if flange_pose is None else flange_pose
        if tool_offset_flange is not None:
            return ee.position + ee.rotation() @ np.asarray(tool_offset_flange, dtype=np.float64)
        if frame == "tool":
            tp = self.tool_point(arm, flange_pose=ee)
            if tp is not None:
                return tp
        if frame == "tip":
            return ee.position + ee.rotation()[:, 0] * TIP_OFFSET_M
        if frame in ("flange", "ee"):
            return ee.position.copy()
        return self.planner.model.grasp_pose_from_flange(ee).position.copy()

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
        tool_point_xyz: Optional[Any] = None,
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
        tool_off = self.resolve_tool_offset_flange(arm, frame=frame, tool_point_xyz=tool_point_xyz)
        if tool_off is not None:
            flange_pos = pose.position - pose.rotation() @ tool_off
            return Pose(flange_pos, pose.quaternion)
        if frame == "grasp":
            return self.planner.model.flange_pose_from_grasp(pose)
        if frame == "flange" or frame == "ee":
            return pose
        if frame == "tip":
            flange_pos = pose.position - pose.rotation()[:, 0] * TIP_OFFSET_M
            return Pose(flange_pos, pose.quaternion)
        raise ValueError(f"frame must be 'grasp', 'flange', 'ee', 'tip', or 'tool', got {frame!r}")

    def solve_vertical_clearance_pose(
        self,
        arm: str,
        xy: Sequence[float] | np.ndarray,
        z_target: float,
        base_flange: Pose,
        *,
        frame: str = "grasp",
        tool_offset_flange: Optional[np.ndarray] = None,
        seed: Optional[np.ndarray] = None,
    ) -> Pose:
        """Compute a reachable flange pose keeping the working point strictly at ``[xy[0], xy[1], z_target]``.

        Tries ``base_flange``'s exact orientation first; if pure top-down (``pitch ~ 90 deg``) hits the
        arm's upper flange height ceiling at elevated ``z_target``, smoothly relaxes hand pitch about
        the working point (``dx = dy = 0``) to the minimum-joint-travel reachable orientation.
        """
        from knowin_agent.core.se3 import rot_y, rot_z

        work_pt = np.array([float(xy[0]), float(xy[1]), float(z_target)], dtype=np.float64)
        r0 = base_flange.rotation()
        if tool_offset_flange is not None:
            work_off = np.asarray(tool_offset_flange, dtype=np.float64).reshape(3)
        elif frame in ("flange", "ee"):
            work_off = np.zeros(3, dtype=np.float64)
        elif frame == "tip":
            work_off = np.array([TIP_OFFSET_M, 0.0, 0.0], dtype=np.float64)
        else:
            work_off = np.array([TCP_OFFSET_M, 0.0, 0.0], dtype=np.float64)

        q_seed = self.obs.arms[arm].joints if seed is None else np.asarray(seed, dtype=np.float64)
        fl_exact = Pose.from_rot_pos(r0, work_pt - r0 @ work_off)
        q_exact, _, _ = self.planner.solve_ik(arm, fl_exact, seed=q_seed)
        if q_exact is not None:
            return fl_exact

        base_xy = self.planner.model.base_transforms[arm][:2, 3]
        for deg in (12.0, 22.0, 32.0, 42.0, 52.0):
            cands: list[tuple[float, Pose]] = []
            for r_loc in (rot_y(-deg), rot_y(deg), rot_z(-deg), rot_z(deg)):
                r_cand = r0 @ r_loc
                fl_cand = Pose.from_rot_pos(r_cand, work_pt - r_cand @ work_off)
                d_base = float(np.linalg.norm(fl_cand.position[:2] - base_xy))
                cands.append((d_base, fl_cand))
            cands.sort(key=lambda item: item[0])
            best_pose: Optional[Pose] = None
            best_cost = float("inf")
            for idx_c, (_, fl_cand) in enumerate(cands):
                if idx_c >= 2 and best_pose is not None:
                    break
                q_cand, _, _ = self.planner.solve_ik(arm, fl_cand, seed=q_seed)
                if q_cand is not None:
                    cost = float(np.linalg.norm(q_cand - q_seed)) + 0.015 * abs(deg)
                    if cost < best_cost:
                        best_cost = cost
                        best_pose = fl_cand
            if best_pose is not None:
                return best_pose
        return fl_exact

    def target_flange_pose_with_ceiling(
        self,
        arm: str,
        xyz: Sequence[float] | np.ndarray,
        *,
        yaw: Optional[float] = None,
        pitch: float = 90.0,
        roll: float = 0.0,
        quaternion: Optional[Sequence[float] | np.ndarray] = None,
        frame: str = "grasp",
        tool_point_xyz: Optional[Any] = None,
        seed: Optional[np.ndarray] = None,
    ) -> Pose:
        """Resolve target flange pose, relaxing top-down wrist tilt only when high-Z transit hits the flange ceiling."""
        flange = self.target_flange_pose(
            xyz,
            yaw=yaw,
            pitch=pitch,
            roll=roll,
            quaternion=quaternion,
            frame=frame,
            arm=arm,
            tool_point_xyz=tool_point_xyz,
        )
        if arm not in self.obs.arms or quaternion is not None or float(pitch) < 75.0:
            return flange
        pos = self.memory.resolve_xyz(xyz)
        sup_z = float(self.support_z if self.support_z is not None else 0.765)
        if float(pos[2]) < sup_z + 0.115:
            return flange
        tool_off = self.resolve_tool_offset_flange(arm, frame=frame, tool_point_xyz=tool_point_xyz)
        return self.solve_vertical_clearance_pose(
            arm,
            pos[:2],
            float(pos[2]),
            flange,
            frame=frame,
            tool_offset_flange=tool_off,
            seed=seed,
        )

    @staticmethod
    def _rgb_motion_metrics(rgb_a: Optional[np.ndarray], rgb_b: Optional[np.ndarray]) -> tuple[float, float]:
        if rgb_a is None or rgb_b is None or rgb_a.shape != rgb_b.shape:
            return 0.0, 0.0
        fa = rgb_a.astype(np.float32)
        fb = rgb_b.astype(np.float32)
        h2, w2 = (fa.shape[0] // 2) * 2, (fa.shape[1] // 2) * 2
        if h2 >= 2 and w2 >= 2:
            # 2x2 spatial box-pooling cancels <=1 px Nyquist moire shimmer on high-frequency surface textures
            # while preserving full macroscopic tile MAD for translating objects, arms, or streams.
            pa = 0.25 * (fa[0:h2:2, 0:w2:2] + fa[0:h2:2, 1:w2:2] + fa[1:h2:2, 0:w2:2] + fa[1:h2:2, 1:w2:2])
            pb = 0.25 * (fb[0:h2:2, 0:w2:2] + fb[0:h2:2, 1:w2:2] + fb[1:h2:2, 0:w2:2] + fb[1:h2:2, 1:w2:2])
            diff = np.abs(pb - pa)
            global_mad = float(np.mean(diff[::2, ::2]))
            sh, sw = diff.shape[:2]
            tile_sz = 16 if (sh >= 16 and sw >= 16) else max(1, min(sh, sw))
            bh, bw = max(1, sh // tile_sz), max(1, sw // tile_sz)
            cropped = (
                diff[: bh * tile_sz, : bw * tile_sz].mean(axis=2)
                if diff.ndim == 3
                else diff[: bh * tile_sz, : bw * tile_sz]
            )
            tiles = cropped.reshape(bh, tile_sz, bw, tile_sz).mean(axis=(1, 3))
            return global_mad, float(tiles.max())
        diff = np.abs(fb - fa)
        return float(np.mean(diff)), float(np.max(diff))

    def wait(
        self,
        ticks: int = 5,
        *,
        stop_when_settled: bool = False,
        settle_window: int = 20,
    ) -> dict[str, Any]:
        """Hold locked arm poses for ``ticks`` control steps while tracking localized scene motion.

        Reports ``scene_motion_mad``, localized 32x32 ``peak_tile_mad``, ``quiet_ticks``, and
        ``scene_settled``. When ``stop_when_settled=True``, exits early once ``quiet_ticks >= settle_window``.
        """
        n = max(0, int(ticks))
        win = max(4, int(settle_window))
        waited = 0
        early_settled = False
        rgb_prev = self.obs.cameras["head"].rgb.copy() if "head" in self.obs.cameras else None
        rgb_hist: list[np.ndarray] = [rgb_prev] if rgb_prev is not None else []
        motion_mad = 0.0
        peak_tile = 0.0
        max_tile_seen = 0.0
        stationary_shimmer = False

        for _ in range(n):
            self.executor.hold_step(ticks=1)
            waited += 1
            rgb_cur = self.obs.cameras["head"].rgb if "head" in self.obs.cameras else None
            motion_mad, peak_tile = self._rgb_motion_metrics(rgb_prev, rgb_cur)
            if peak_tile > max_tile_seen:
                max_tile_seen = peak_tile
            stationary_shimmer = False
            if peak_tile > 3.8 and motion_mad <= 0.60 and rgb_cur is not None and len(rgb_hist) >= 3:
                _, drift_tile = self._rgb_motion_metrics(rgb_hist[-3], rgb_cur)
                if drift_tile <= min(12.0, max(4.2, 1.15 * peak_tile)):
                    stationary_shimmer = True
            if peak_tile > 5.5 and not stationary_shimmer:
                self._saw_external_scene_motion = True
                self._quiet_scene_ticks = 0
            elif (peak_tile <= 3.8 and motion_mad <= 2.5) or stationary_shimmer:
                self._quiet_scene_ticks += 1
            else:
                self._quiet_scene_ticks = 0
            if rgb_cur is not None:
                rgb_prev = rgb_cur.copy()
                rgb_hist.append(rgb_prev)
                if len(rgb_hist) > 4:
                    rgb_hist.pop(0)

            if bool(stop_when_settled) and self._quiet_scene_ticks >= win:
                early_settled = waited < n
                break

        self.note_settle(waited)
        self._last_wait_motion_mad = motion_mad
        settled_now = bool((peak_tile <= 4.0 and motion_mad <= 3.5) or stationary_shimmer)
        return {
            "status": "ok",
            "waited_ticks": waited,
            "requested_ticks": n,
            "tick": self.tick,
            "scene_motion_mad": round(motion_mad, 2),
            "peak_tile_mad": round(peak_tile, 2),
            "max_tile_mad_in_window": round(max_tile_seen, 2),
            "quiet_ticks": int(self._quiet_scene_ticks),
            "early_settled": bool(early_settled),
            "scene_settled": settled_now,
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
        base_min_z = float(support_z) if support_z is not None else float(self.support_z if self.support_z is not None else res["floor_z"])
        cav_label = f"cavity:{query}"
        cav_key = cav_label.strip().lower()
        eff_top_z = float(res.get("top_z", res["rim_z"]))
        prev_entries = getattr(self.ledger, "_entries", {})
        for e_key, prev_entry in list(prev_entries.items()):
            if getattr(prev_entry, "label", "") == cav_key:
                if float(prev_entry.top_z) > eff_top_z:
                    eff_top_z = float(prev_entry.top_z)
                    res["top_z"] = round(eff_top_z, 4)
                del prev_entries[e_key]
        self.ledger.record(
            cav_label,
            np.asarray(res["outer_center_xyz"], dtype=np.float64),
            length_m=float(res["outer_length_m"]),
            width_m=float(res["outer_width_m"]),
            top_z=eff_top_z,
            min_z=base_min_z,
            yaw_deg=float(res["long_axis_deg"]),
            tick=self.tick,
        )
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
        *,
        tool_offset_flange: Optional[np.ndarray] = None,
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
        out: dict[str, Any] = {
            "grasp_pixel": [round(float(uv[1, 0]), 1), round(float(uv[1, 1]), 1)] if np.all(np.isfinite(uv[1])) else None,
            "grasp_depth_m": round(float(zs[1]), 4) if math.isfinite(float(zs[1])) else None,
            "in_view": bool(
                np.all(np.isfinite(uv[1]))
                and 0 <= uv[1, 0] < frame.shape[1]
                and 0 <= uv[1, 1] < frame.shape[0]
                and zs[1] > 0.02
            ),
        }
        if tool_offset_flange is not None:
            tool_w = flange + r @ np.asarray(tool_offset_flange, dtype=np.float64)
            t_uv, t_z = geo.project_world_points(frame.intrinsics, frame.extrinsics, tool_w.reshape(1, 3))
            tu, tv, tz = float(t_uv[0, 0]), float(t_uv[0, 1]), float(t_z[0])
            t_in = bool(math.isfinite(tz) and tz > 0.02 and 0 <= tu < frame.shape[1] and 0 <= tv < frame.shape[0])
            out["tool_pixel"] = [round(tu, 1), round(tv, 1)] if (math.isfinite(tu) and math.isfinite(tv)) else None
            out["tool_in_view"] = t_in
            if math.isfinite(tu) and math.isfinite(tv) and tz > 0.02:
                if np.all(np.isfinite(uv[1])) and zs[1] > 0.02:
                    dr.line([tuple(uv[1]), (tu, tv)], fill=(255, 90, 255), width=2)
                dr.line([(tu - 8, tv), (tu + 8, tv)], fill=(255, 60, 255), width=2)
                dr.line([(tu, tv - 8), (tu, tv + 8)], fill=(255, 60, 255), width=2)
                dr.ellipse([tu - 4, tv - 4, tu + 4, tv + 4], outline=(255, 60, 255), width=2)
                dr.text((tu + 6, max(1, tv - 12)), "TOOL", fill=(255, 110, 255))
        return out

    @staticmethod
    def _connected_fg_component(mask: np.ndarray, sv: int, su: int) -> np.ndarray:
        from collections import deque

        h, w = mask.shape
        comp = np.zeros((h, w), dtype=bool)
        if not mask[sv, su]:
            return comp
        comp[sv, su] = True
        q: deque[tuple[int, int]] = deque([(sv, su)])
        while q:
            r, c = q.popleft()
            if r > 0 and mask[r - 1, c] and not comp[r - 1, c]:
                comp[r - 1, c] = True
                q.append((r - 1, c))
            if r + 1 < h and mask[r + 1, c] and not comp[r + 1, c]:
                comp[r + 1, c] = True
                q.append((r + 1, c))
            if c > 0 and mask[r, c - 1] and not comp[r, c - 1]:
                comp[r, c - 1] = True
                q.append((r, c - 1))
            if c + 1 < w and mask[r, c + 1] and not comp[r, c + 1]:
                comp[r, c + 1] = True
                q.append((r, c + 1))
        return comp

    @classmethod
    def _build_deskew_footer(
        cls,
        raw_crop_rgb: np.ndarray,
        x0_off: int,
        y0_off: int,
        target_width: int,
    ) -> tuple[Optional[Image.Image], list[dict[str, Any]]]:
        """Build an axis-aligned stroke-de-skewed preview footer for skewed planar foreground objects."""
        ch, cw = raw_crop_rgb.shape[:2]
        if ch < 20 or cw < 20 or ch * cw > 260000:
            return None, []
        arr = raw_crop_rgb.astype(np.float32)
        ring = np.zeros((ch, cw), dtype=bool)
        bw = max(2, min(6, min(ch, cw) // 12))
        ring[:bw, :] = ring[-bw:, :] = ring[:, :bw] = ring[:, -bw:] = True
        bg_med = np.median(arr[ring], axis=0)
        bg_rgb = tuple(int(round(float(v))) for v in bg_med)
        drgb = arr - bg_med
        fg = np.hypot(0.45 * np.abs(drgb.mean(axis=-1)), 1.35 * np.std(drgb, axis=-1)) >= 18.0

        visited = np.zeros((ch, cw), dtype=bool)
        raw_comps: list[tuple[int, np.ndarray, np.ndarray, tuple[int, int, int, int], int, np.ndarray]] = []
        ys_all, xs_all = np.nonzero(fg)
        for rv, cu in zip(ys_all.tolist(), xs_all.tolist()):
            if visited[rv, cu]:
                continue
            cm = cls._connected_fg_component(fg, rv, cu)
            visited |= cm
            area = int(cm.sum())
            if area < max(42, int(0.0015 * ch * cw)) or area > int(0.65 * ch * cw):
                continue
            cy, cx = np.nonzero(cm)
            bx0, by0, bx1, by1 = int(cx.min()), int(cy.min()), int(cx.max()) + 1, int(cy.max()) + 1
            touches = int(bx0 <= 1) + int(by0 <= 1) + int(bx1 >= cw - 1) + int(by1 >= ch - 1)
            raw_comps.append((area, cx, cy, (bx0, by0, bx1, by1), touches, cm))

        if not raw_comps:
            return None, []
        max_touches = 1 if len(raw_comps) == 1 else 0

        cand_comps: list[tuple[float, float, float, tuple[int, int, int, int], list[float]]] = []
        for area, cx, cy, (bx0, by0, bx1, by1), touches, cm in raw_comps:
            if touches > max_touches:
                continue
            fill_ratio = area / float(max(1, (bx1 - bx0) * (by1 - by0)))
            pts = np.column_stack([cx.astype(np.float64), cy.astype(np.float64)])
            vals = np.linalg.eigvalsh(np.cov(pts.T)) if len(pts) > 5 else np.array([1.0, 1.0])
            elong = float(np.sqrt(max(float(vals[1]), 1e-3) / max(float(vals[0]), 1e-3)))
            if elong < 1.20 or fill_ratio > 0.76:
                continue

            sm = np.pad(cm[by0:by1, bx0:bx1].astype(np.float32), 5)
            for _ in range(3):
                sm = 0.25 * (
                    np.roll(sm, 1, 0) + np.roll(sm, -1, 0) + np.roll(sm, 1, 1) + np.roll(sm, -1, 1)
                )
            gx = np.zeros_like(sm)
            gy = np.zeros_like(sm)
            gx[:, 1:-1] = 0.5 * (sm[:, 2:] - sm[:, :-2])
            gy[1:-1, :] = 0.5 * (sm[2:, :] - sm[:-2, :])
            mag = np.hypot(gx, gy).ravel()
            valid = mag > 0.05
            if int(valid.sum()) < 10:
                continue
            # On-screen CCW tangent angle in [0, 180) deg (+x right, -y up).
            tang_ccw = (np.degrees(np.arctan2(-gx.ravel()[valid], -gy.ravel()[valid])) + 180.0) % 180.0
            hist, bins = np.histogram(tang_ccw, bins=60, range=(0.0, 180.0), weights=mag[valid])
            hist_s = 0.25 * np.roll(hist, 1) + 0.5 * hist + 0.25 * np.roll(hist, -1)
            peaks: list[float] = []
            for b_i in np.argsort(hist_s)[::-1]:
                ang = float(0.5 * (bins[b_i] + bins[b_i + 1]))
                if all(min(abs(ang - p), 180.0 - abs(ang - p)) > 16.0 for p in peaks):
                    peaks.append(ang)
                if len(peaks) == 2:
                    break

            _, vecs = np.linalg.eigh(np.cov(pts.T))
            maj = vecs[:, 1]
            pca_ccw = (math.degrees(math.atan2(-float(maj[1]), float(maj[0]))) + 180.0) % 180.0
            if all(min(abs(pca_ccw - p), 180.0 - abs(pca_ccw - p)) > 14.0 for p in peaks):
                peaks.append(pca_ccw)

            rots: list[float] = []
            for pk in peaks:
                for target_ccw in (0.0, 90.0, 180.0, -90.0):
                    sh_w = ((target_ccw - pk + 180.0) % 360.0) - 180.0
                    if -65.0 <= sh_w <= 65.0 and abs(sh_w) >= 7.0 and all(abs(sh_w - r) > 11.0 for r in rots):
                        rots.append(round(sh_w, 1))
            if not rots:
                continue
            rots.sort(key=lambda r: abs(r))
            rots_sel = sorted(rots[:3])
            pad = max(5, int(0.22 * max(bx1 - bx0, by1 - by0)))
            px0, py0 = max(0, bx0 - pad), max(0, by0 - pad)
            px1, py1 = min(cw, bx1 + pad), min(ch, by1 + pad)
            cand_comps.append((elong * (1.0 - fill_ratio), float(cx.mean()), float(cy.mean()), (px0, py0, px1, py1), rots_sel))

        if not cand_comps:
            return None, []
        cand_comps.sort(key=lambda t: t[0], reverse=True)
        cand_comps = sorted(cand_comps[:6], key=lambda t: t[1])

        tiles: list[Image.Image] = []
        meta: list[dict[str, Any]] = []
        tw, th = 148, 148
        for _, cx_m, cy_m, (px0, py0, px1, py1), rots_sel in cand_comps:
            pil_sub = Image.fromarray(raw_crop_rgb[py0:py1, px0:px1])
            u_nat, v_nat = int(round(x0_off + cx_m)), int(round(y0_off + cy_m))
            meta.append({"center_pixel": [u_nat, v_nat], "ccw_rotations_deg": rots_sel})
            for rot in rots_sel:
                r_im = pil_sub.rotate(rot, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=bg_rgb)
                sc = min((tw - 12) / max(1, r_im.width), (th - 30) / max(1, r_im.height))
                nw, nh = max(1, int(round(r_im.width * sc))), max(1, int(round(r_im.height * sc)))
                r_rs = r_im.resize((nw, nh), Image.Resampling.BICUBIC)
                canvas = Image.new("RGB", (tw, th), bg_rgb)
                canvas.paste(r_rs, ((tw - nw) // 2, 24 + (th - 24 - nh) // 2))
                dr_t = ImageDraw.Draw(canvas)
                dr_t.rectangle([0, 0, tw - 1, 21], fill=(24, 24, 28))
                dr_t.text((4, 4), f"[{u_nat},{v_nat}] {rot:+.0f}d", fill=(255, 235, 95))
                dr_t.rectangle([0, 0, tw - 1, th - 1], outline=(70, 70, 80), width=1)
                tiles.append(canvas)

        out_w = max(target_width, tw * min(len(tiles), 4))
        per_row = max(1, out_w // tw)
        n_rows = int(math.ceil(len(tiles) / per_row))
        strip_h = 22 + n_rows * th
        footer = Image.new("RGB", (out_w, strip_h), (18, 18, 22))
        dr_f = ImageDraw.Draw(footer)
        dr_f.text((6, 4), "AXIS-ALIGNED DE-SKEW PREVIEWS ([u,v] native center, CCW deg):", fill=(160, 230, 255))
        for i, t_im in enumerate(tiles):
            r_i, c_i = divmod(i, per_row)
            footer.paste(t_im, (c_i * tw, 22 + r_i * th))
        return footer, meta

    def zoom_view(
        self,
        camera: str,
        crop_xyxy: Sequence[int],
        *,
        zoom: int = 4,
        grid_step: int = 20,
        world_points: Optional[Sequence[Any]] = None,
        de_skew: bool = True,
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
        raw_crop = rgb[y0:y1, x0:x1]
        crop = Image.fromarray(raw_crop).resize(((x1 - x0) * scale, (y1 - y0) * scale), Image.Resampling.NEAREST)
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

        deskew_meta: list[dict[str, Any]] = []
        out_img = crop
        if de_skew:
            footer, deskew_meta = self._build_deskew_footer(raw_crop, x0, y0, cw)
            if footer is not None:
                merged_w = max(cw, footer.width)
                out_img = Image.new("RGB", (merged_w, ch + footer.height), (18, 18, 22))
                out_img.paste(crop, (0, 0))
                out_img.paste(footer, (0, ch))

        path = self._save_diagnostic_image(f"zoom_{camera}", out_img)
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
        if deskew_meta:
            info["deskew_previews"] = deskew_meta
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

    def _draw_ledger_overlay(self, dr: ImageDraw.ImageDraw, frame: Any) -> int:
        """Project all recorded SceneLedger 3D OBB wireframes onto ``frame`` (0 ticks)."""
        if frame.intrinsics is None or frame.extrinsics is None:
            return 0
        entries = list(self.ledger._entries.values())
        if not entries:
            return 0
        edges = (
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        )
        palette = ((50, 235, 220), (85, 250, 145), (255, 200, 75), (140, 195, 255))
        drawn = 0
        h, w = frame.shape
        for idx, entry in enumerate(entries):
            corners = entry.corners_3d()
            uv, zs = geo.project_world_points(frame.intrinsics, frame.extrinsics, corners)
            if not (np.all(np.isfinite(uv)) and np.all(zs > 0.03)):
                continue
            col = palette[idx % len(palette)]
            for i0, i1 in edges:
                w_line = 2 if (i0 >= 4 and i1 >= 4) else 1
                dr.line([tuple(uv[i0]), tuple(uv[i1])], fill=col, width=w_line)
            top_uv = np.mean(uv[4:8], axis=0)
            tx, ty = float(top_uv[0]), float(top_uv[1])
            if 0 <= tx < w and 0 <= ty < h:
                tag = f"{entry.label[:14]} z={entry.top_z:.3f}"
                tw = min(w - 2, int(tx) + 6 * len(tag) + 8)
                dr.rectangle([max(0, int(tx) - 2), max(0, int(ty) - 14), tw, max(14, int(ty))], fill=(12, 16, 22))
                dr.text((max(2, int(tx) + 1), max(1, int(ty) - 13)), tag, fill=col)
            drawn += 1
        return drawn

    def _draw_arm_envelopes_overlay(self, dr: ImageDraw.ImageDraw, frame: Any) -> dict[str, Any]:
        """Project live tapered dual-jaw finger capsules & bound tool working points onto ``frame``."""
        if frame.intrinsics is None or frame.extrinsics is None:
            return {}
        arm_colors = {"left": (85, 205, 255), "right": (255, 145, 85)}
        info: dict[str, Any] = {}
        for arm in ("left", "right"):
            if arm not in self.obs.arms:
                continue
            st = self.obs.arms[arm]
            caps = self.planner.model.jaw_link_capsules(arm, st.joints, gripper_opening=float(st.gripper_opening))
            col = arm_colors[arm]
            for cname, p0, p1, _ in caps:
                if cname not in ("palm", "finger_pos", "finger_neg"):
                    continue
                uv, zs = geo.project_world_points(frame.intrinsics, frame.extrinsics, np.vstack([p0, p1]))
                if np.all(np.isfinite(uv)) and np.all(zs > 0.02):
                    dr.line([tuple(uv[0]), tuple(uv[1])], fill=col, width=(3 if "finger" in cname else 2))
                    if "finger" in cname:
                        tx, ty = float(uv[1, 0]), float(uv[1, 1])
                        dr.ellipse([tx - 3, ty - 3, tx + 3, ty + 3], fill=col)
            tp = self.tool_point(arm)
            gp = self.grasp_point(arm)
            if tp is not None:
                uv_t, z_t = geo.project_world_points(frame.intrinsics, frame.extrinsics, np.vstack([gp, tp]))
                if np.all(np.isfinite(uv_t)) and np.all(z_t > 0.02):
                    dr.line([tuple(uv_t[0]), tuple(uv_t[1])], fill=(255, 75, 255), width=2)
                    ux, uy = float(uv_t[1, 0]), float(uv_t[1, 1])
                    dr.line([(ux - 8, uy), (ux + 8, uy)], fill=(255, 60, 255), width=2)
                    dr.line([(ux, uy - 8), (ux, uy + 8)], fill=(255, 60, 255), width=2)
                    dr.ellipse([ux - 4, uy - 4, ux + 4, uy + 4], outline=(255, 60, 255), width=2)
                    lbl = self._tool_names.get(arm) or "TOOL"
                    dr.text((ux + 6, max(1, uy - 12)), f"{lbl[:12]}", fill=(255, 120, 255))
                    info[f"{arm}_tool_pixel"] = [round(ux, 1), round(uy, 1)]
        return info

    def visualize_scene_ledger(
        self,
        *,
        cameras: Sequence[str] = ("head", "left_wrist", "right_wrist"),
        show_envelopes: bool = True,
    ) -> tuple[dict[str, Any], Optional[Path]]:
        """Render zero-action 3D SceneLedger OBB wireframes, tapered dual-jaw envelopes, and tool vectors (0 ticks)."""
        cam_list = [c for c in cameras if c in self.obs.cameras]
        if not cam_list:
            raise ValueError("no valid cameras requested for visualize_scene_ledger")
        ql = self.obs.arms["left"].joints
        qr = self.obs.arms["right"].joints
        lo = float(self.obs.arms["left"].gripper_opening)
        ro = float(self.obs.arms["right"].gripper_opening)
        clr = self.planner.inter_arm_clearance(ql, qr, split_jaws=True, left_opening=lo, right_opening=ro)
        tiles: list[Image.Image] = []
        drawn_counts: dict[str, int] = {}
        for cam in cam_list:
            frame = self.obs.cameras[cam]
            im = Image.fromarray(frame.rgb.copy())
            dr = ImageDraw.Draw(im)
            drawn_counts[cam] = self._draw_ledger_overlay(dr, frame)
            if show_envelopes:
                self._draw_arm_envelopes_overlay(dr, frame)
            hud = (
                f"{cam.upper()} | tick={self.obs.tick} | ledger={len(self.ledger._entries)} "
                f"| jaw_clr={float(clr['jaw_clearance_m']) * 1000.0:.1f}mm"
            )
            dr.rectangle([0, 0, min(im.width, 6 * len(hud) + 14), 19], fill=(12, 16, 22))
            dr.text((6, 3), hud, fill=(95, 245, 220))
            tiles.append(im)

        if len(tiles) == 1:
            plate = tiles[0]
        elif len(tiles) == 3 and cam_list[0] == "head":
            head_im = tiles[0]
            bw, bh = head_im.width // 2, head_im.height // 2
            plate = Image.new("RGB", (head_im.width, head_im.height + bh), (16, 18, 24))
            plate.paste(head_im, (0, 0))
            plate.paste(tiles[1].resize((bw, bh), Image.Resampling.BILINEAR), (0, head_im.height))
            plate.paste(tiles[2].resize((head_im.width - bw, bh), Image.Resampling.BILINEAR), (bw, head_im.height))
        else:
            tw, th = 480, 360
            plate = Image.new("RGB", (tw * len(tiles), th), (16, 18, 24))
            for i, t in enumerate(tiles):
                plate.paste(t.resize((tw, th), Image.Resampling.BILINEAR), (i * tw, 0))
        path = self._save_diagnostic_image("scene_ledger_ar", plate)
        return {
            "status": "ok",
            "tick": int(self.obs.tick),
            "obstacles": self.ledger.summary(),
            "drawn_per_camera": drawn_counts,
            "jaw_clearance_m": clr["jaw_clearance_m"],
            "body_clearance_m": clr["body_clearance_m"],
        }, path

    def preview_plan(
        self,
        arm: str,
        target_flange: Pose,
        *,
        camera: str = "head",
        opening_m: float = 0.06,
        tool_offset_flange: Optional[np.ndarray] = None,
        show_ledger: bool = False,
    ) -> tuple[dict[str, Any], Optional[Path]]:
        """3D->2D zero-action visual preview projecting fingertips, tool point, and closing span onto live cameras."""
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

        eff_tool_off = tool_offset_flange if tool_offset_flange is not None else self._tool_offsets_flange.get(arm)
        tiles: list[Image.Image] = []
        per_cam: dict[str, dict[str, Any]] = {}
        for cam in cam_list:
            frame = self.obs.cameras[cam]
            if frame.intrinsics is None or frame.extrinsics is None:
                raise PerceptionError(f"camera {cam!r} lacks calibration")
            im = Image.fromarray(frame.rgb.copy())
            dr = ImageDraw.Draw(im)
            if show_ledger:
                self._draw_ledger_overlay(dr, frame)
            per_cam[cam] = self._draw_gripper_overlay(
                dr, frame, target_flange, opening_m, tool_offset_flange=eff_tool_off
            )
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
        out_info: dict[str, Any] = {
            "status": "ok",
            "camera": camera,
            "grasp_pixel": primary["grasp_pixel"],
            "grasp_depth_m": primary["grasp_depth_m"],
            "in_view": primary["in_view"],
            "views": per_cam,
        }
        if "tool_pixel" in primary:
            out_info["tool_pixel"] = primary["tool_pixel"]
            out_info["tool_in_view"] = primary.get("tool_in_view")
        return out_info, path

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
        self.clear_tool_point()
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
