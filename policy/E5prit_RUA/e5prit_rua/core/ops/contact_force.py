"""Contact-aware probing, insertion, threading, planar actuation, pouring, and motion prediction."""

from __future__ import annotations

import math as _math
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

import numpy as _np

from e5prit_rua.core.robot.transforms import Pose, axis_angle_to_rot, finite_vector, quat_from_rot

if TYPE_CHECKING:
    from e5prit_rua.core.engine.controller import ManipulationEngine


def _normalize_axis(raw: Sequence[float], label: str = "axis") -> _np.ndarray:
    vec = finite_vector(raw, 3, label)
    mag = _math.sqrt(float(vec @ vec))
    if mag < 1e-8:
        raise ValueError(f"{label} must be non-zero")
    return vec / mag


def _perp_basis(unit_dir: _np.ndarray) -> tuple[_np.ndarray, _np.ndarray]:
    seed = _np.array([1.0, 0.0, 0.0]) if abs(float(unit_dir[0])) < 0.8 else _np.array([0.0, 1.0, 0.0])
    b1 = seed - float(seed @ unit_dir) * unit_dir
    b1 = b1 / _math.sqrt(float(b1 @ b1))
    return b1, _np.cross(unit_dir, b1)


def _ring_coord(center: _np.ndarray, angle_rad: float, radius: float, height: float) -> _np.ndarray:
    return _np.array(
        [center[0] + radius * _math.cos(angle_rad), center[1] + radius * _math.sin(angle_rad), height],
        dtype=_np.float64,
    )


def _round_list(vec: Sequence[float] | _np.ndarray, digits: int = 4) -> list[float]:
    return [round(float(val), digits) for val in vec]


def _resolve_pour_axis(side: str, mouth0: _np.ndarray, dest: _np.ndarray, explicit: Optional[Sequence[float]]) -> _np.ndarray:
    if explicit is not None:
        return _normalize_axis(explicit, "tilt_axis_world")
    planar = dest - mouth0
    planar[2] = 0.0
    if float(_np.linalg.norm(planar)) < 1e-4:
        planar = _np.array([1.0 if side == "left" else -1.0, 0.0, 0.0])
    planar = planar / float(_np.linalg.norm(planar))
    return _normalize_axis(_np.cross(_np.array([0.0, 0.0, 1.0]), planar), "tilt_axis")


def _dual_ring_poses(
    ctrl: "ManipulationEngine",
    center: _np.ndarray,
    left_rad: float,
    right_rad: float,
    radius: float,
    z_val: float,
    yl: float,
    yr: float,
    pitch_deg: float,
) -> dict[str, Pose]:
    return {
        "left": ctrl.target_flange_pose(_ring_coord(center, left_rad, radius, z_val), yaw=yl, pitch=pitch_deg, frame="grasp", arm="left"),
        "right": ctrl.target_flange_pose(_ring_coord(center, right_rad, radius, z_val), yaw=yr, pitch=pitch_deg, frame="grasp", arm="right"),
    }


class ContactForceOps:
    """Force-guarded contact maneuvers, dynamic strikes, and linear intercept timing."""

    def __init__(self, engine: "ManipulationEngine") -> None:
        self._engine = engine

    def export_ops(self) -> dict[str, Callable[..., Any]]:
        """Expose the 10 contact, torque, pouring, and tracking ops."""
        return {
            "compute_rod_threading_path": self.compute_rod_threading_path,
            "strike_dynamic": self.strike_dynamic,
            "mate_with_force_check": self.mate_with_force_check,
            "pause_until_step": self.pause_until_step,
            "pour_around_spout": self.pour_around_spout,
            "predict_linear_motion": self.predict_linear_motion,
            "probe_until_contact": self.probe_until_contact,
            "ratchet_twist_axis": self.ratchet_twist_axis,
            "sweep_on_surface": self.sweep_on_surface,
            "turn_flat_bimanual": self.turn_flat_bimanual,
        }

    def pause_until_step(self, goal_step: float, *, cap_steps: int = 80) -> dict[str, Any]:
        """Keep arms stationary until simulator tick reaches ``round(goal_step)``."""
        ctrl = self._engine
        delta = int(round(float(goal_step) - float(ctrl.tick)))
        if delta <= 0:
            return {"status": "ready", "waited_ticks": 0, "tick": ctrl.tick}
        clamped = min(delta, max(1, int(cap_steps)))
        ctrl.wait(ticks=clamped)
        return {"status": "ready" if clamped == delta else "capped", "waited_ticks": clamped, "tick": ctrl.tick}

    def predict_linear_motion(
        self,
        timed_points: Sequence[tuple[int, Sequence[float]]],
        *,
        lookahead_steps: float = 0.0,
        grip_delay_steps: float = 4.0,
    ) -> dict[str, Any]:
        """Fit a constant-velocity ray over ``(tick, xyz)`` samples and extrapolate forward."""
        if len(timed_points) < 2:
            raise ValueError("at least two (tick, xyz) samples are required")
        ts = _np.array([float(t) for t, _ in timed_points], dtype=_np.float64)
        pts = _np.vstack([finite_vector(xyz, 3, "sample_xyz") for _, xyz in timed_points])
        t_mean = float(ts.mean())
        dt = ts - t_mean
        if float(_np.ptp(dt)) < 1e-6:
            raise ValueError("sample timestamps must not all be identical")
        denom = float(dt @ dt)
        p_mean = pts.mean(axis=0)
        vel = (dt[:, None] * (pts - p_mean)).sum(axis=0) / denom
        err = pts - (p_mean + dt[:, None] * vel)
        rms_err = float(_np.sqrt(_np.mean(_np.sum(err * err, axis=1))))

        intercept_t = float(self._engine.tick) + float(lookahead_steps) + float(grip_delay_steps)
        forecast = p_mean + (intercept_t - t_mean) * vel
        return {
            "status": "estimated",
            "velocity_m_per_tick": _round_list(vel, 5),
            "speed_m_per_tick": round(float(_np.linalg.norm(vel)), 5),
            "rms_fit_error_m": round(rms_err, 5),
            "predicted_tick": round(intercept_t, 2),
            "predicted_xyz": _round_list(forecast, 4),
        }

    def _search_spin_couple(
        self,
        center: _np.ndarray,
        r_in: float,
        z_low: float,
        pitch_deg: float,
        stroke_deg: float,
    ) -> Optional[tuple[float, float, float]]:
        ctrl = self._engine
        half_ang = _math.radians(0.5 * stroke_deg)
        span_rad = _math.radians(stroke_deg)
        ql_seed = ctrl.obs.arms["left"].joints
        qr_seed = ctrl.obs.arms["right"].joints
        chosen: Optional[tuple[float, float, float]] = None
        min_cost = float("inf")

        for shift_deg in (0.0, 20.0, -20.0, 40.0, -40.0):
            shift_rad = _math.radians(shift_deg)
            tl_a = _math.pi + shift_rad - half_ang
            tr_a = shift_rad - half_ang
            for yl, yr in ((0.0, 0.0), (90.0, 90.0), (-90.0, 90.0), (90.0, -90.0)):
                pair_a = _dual_ring_poses(ctrl, center, tl_a, tr_a, r_in, z_low, yl, yr, pitch_deg)
                pair_b = _dual_ring_poses(ctrl, center, tl_a + span_rad, tr_a + span_rad, r_in, z_low, yl, yr, pitch_deg)
                sol_la, _, _ = ctrl.planner.solve_ik("left", pair_a["left"], seed=ql_seed)
                if sol_la is None or ctrl.planner.solve_ik("left", pair_b["left"], seed=sol_la)[0] is None:
                    continue
                sol_ra, _, _ = ctrl.planner.solve_ik("right", pair_a["right"], seed=qr_seed)
                if sol_ra is None or ctrl.planner.solve_ik("right", pair_b["right"], seed=sol_ra)[0] is None:
                    continue
                score = float(_np.linalg.norm(sol_la - ql_seed)) + float(_np.linalg.norm(sol_ra - qr_seed)) + 0.01 * abs(shift_deg)
                if score < min_cost:
                    min_cost = score
                    chosen = (shift_rad, yl, yr)
            if chosen is not None and shift_deg == 0.0:
                break
        return chosen

    def turn_flat_bimanual(
        self,
        center_m: Any,
        delta_deg: float,
        *,
        ring_radius_m: float = 0.095,
        surface_z_m: Optional[float] = None,
        clear_z_m: float = 0.08,
        arc_cap_deg: float = 30.0,
        pitch_deg: float = 90.0,
        tag: str = "turn_flat_bimanual",
    ) -> dict[str, Any]:
        """Rotate a flat item in place using opposing dual-arm sweeping arcs."""
        ctrl = self._engine
        ctr = ctrl.memory.resolve_xyz(center_m)
        goal_deg = float(delta_deg)
        if abs(goal_deg) < 1.0:
            return {"status": "completed", "angle_deg": 0.0, "strokes": []}
        rad = max(0.035, float(ring_radius_m))
        z_lo = float(ctr[2]) if surface_z_m is None else float(surface_z_m)
        z_hi = z_lo + max(0.04, float(clear_z_m))
        max_arc = max(10.0, min(45.0, float(arc_cap_deg)))
        repeats = max(1, int(_math.ceil(abs(goal_deg) / max_arc)))
        arc_deg = goal_deg / repeats
        r_in, r_out = max(0.025, rad - 0.008), rad + 0.022

        ctrl.motion.set_gripper("left", 0.0, settle_steps=3, label=f"{tag}_close_l")
        ctrl.motion.set_gripper("right", 0.0, settle_steps=3, label=f"{tag}_close_r")
        cfg = self._search_spin_couple(ctr, r_in, z_lo, pitch_deg, arc_deg)
        if cfg is None:
            return {
                "status": "path_blocked", "reason": "no reachable opposing-arc configuration around center_m",
                "requested_deg": round(goal_deg, 1), "executed_deg": 0.0, "strokes": [],
            }

        shift_sel, yl, yr = cfg
        half_ang = _math.radians(0.5 * arc_deg)
        tl0, tr0 = _math.pi + shift_sel - half_ang, shift_sel - half_ang
        done_deg = 0.0
        log: list[dict[str, Any]] = []
        line_paths = {"left": "line", "right": "line"}

        for idx in range(repeats):
            hov_pair = _dual_ring_poses(ctrl, ctr, tl0, tr0, r_out, z_hi, yl, yr, pitch_deg)
            mv_hov = ctrl.motion.move_dual_arms(hov_pair, label=f"{tag}_hov_{idx}")
            if mv_hov["status"] != "tracking_reached":
                log.append({"stroke": idx, "status": mv_hov["status"], "stage": "hover"})
                break
            dn_pair = _dual_ring_poses(ctrl, ctr, tl0, tr0, r_out, z_lo, yl, yr, pitch_deg)
            mv_dn = ctrl.motion.move_dual_arms(dn_pair, paths=line_paths, label=f"{tag}_dn_{idx}")
            if mv_dn["status"] != "tracking_reached":
                log.append({"stroke": idx, "status": mv_dn["status"], "stage": "descend"})
                break

            divs = max(2, int(_math.ceil(abs(arc_deg) / 12.0)))
            st_arc = "tracking_reached"
            last_frac = 0.0
            for seg in range(divs + 1):
                frac = seg / divs
                d_rad = _math.radians(frac * arc_deg)
                step_pair = _dual_ring_poses(ctrl, ctr, tl0 + d_rad, tr0 + d_rad, r_in, z_lo, yl, yr, pitch_deg)
                mv_s = ctrl.motion.move_dual_arms(step_pair, paths=line_paths, allow_contact=True, settle_ticks=2, label=f"{tag}_arc_{idx}_{seg}")
                st_arc = mv_s["status"]
                if st_arc == "path_blocked":
                    break
                last_frac = frac

            swept = last_frac * arc_deg
            exit_rad = _math.radians(swept)
            up_pair = _dual_ring_poses(ctrl, ctr, tl0 + exit_rad, tr0 + exit_rad, r_out, z_hi, yl, yr, pitch_deg)
            ctrl.motion.move_dual_arms(up_pair, paths=line_paths, label=f"{tag}_up_{idx}")
            done_deg += swept
            log.append({"stroke": idx, "delta_deg": round(swept, 1), "status": st_arc})
            if st_arc == "path_blocked":
                break

        outcome = "rotated" if abs(done_deg - goal_deg) <= 0.5 else ("partial" if abs(done_deg) > 0.05 else "blocked")
        return {"status": outcome, "requested_deg": round(goal_deg, 1), "executed_deg": round(done_deg, 1), "strokes": log}

    def strike_dynamic(
        self,
        side: str,
        impact_m: Any,
        *,
        windup_m: float = 0.055,
        follow_through_m: float = 0.008,
        rebound_m: float = 0.055,
        strike_dir: Sequence[float] = (0.0, 0.0, -1.0),
        stride_m: float = 0.048,
        yaw_deg: Optional[float] = None,
        pitch_deg: float = 90.0,
        roll_deg: float = 0.0,
        quat_wxyz: Optional[Sequence[float]] = None,
        ref_frame: str = "grasp",
        capture_contact_obs: bool = False,
        tag: str = "strike_dynamic",
    ) -> dict[str, Any]:
        """Deliver one rapid full-speed axial impact along ``strike_dir`` and immediately withdraw.

        Uses ``stride_m`` clipped to ``[0.032, 0.075]`` (default ``0.048``) to keep the stroke fast
        and unthrottled, then retracts by ``rebound_m``. Captures the bottom-of-stroke state at
        ``contact_tick`` immediately before withdrawal at zero extra ticks. Set
        ``capture_contact_obs=True`` to include ``contact_snapshot`` (an ``Observation`` usable with
        ``unproject_pixel_ray``, ``world_point_to_uv``, ``intersect_pixels_with_plane``,
        ``detect_scene_diff``, and pixel checks) instead of substituting slow or small-step moves to
        pause at contact.

        Returns keys: ``status``, ``arm``, ``peak_speed_mps``, ``lift_m``, ``contact_xyz``,
        ``contact_tick``, ``contact_obs_id``, ``contact_flange_pose``, ``retract_xyz``, ``hover``,
        ``hit``, ``retract``, and optionally ``contact_snapshot``.
        """
        ctrl = self._engine
        aim = ctrl.memory.resolve_xyz(impact_m)
        u_ax = _normalize_axis(strike_dir, "strike_dir")
        stride = float(_np.clip(float(stride_m), 0.032, 0.075))
        offsets = (-max(stride, float(windup_m)), max(0.0, float(follow_through_m)), -max(stride, float(rebound_m)))
        f_above, f_strike, f_exit = [
            ctrl.target_flange_pose(
                aim + u_ax * dist,
                yaw=yaw_deg,
                pitch=pitch_deg,
                roll=roll_deg,
                quaternion=quat_wxyz,
                frame=ref_frame,
                arm=side,
            )
            for dist in offsets
        ]

        mv_hov = ctrl.motion.move_to(side, f_above, path="auto", avoid_obstacles=False, allow_yaw_flip=False, settle_ticks=3, label=f"{tag}_hover")
        if mv_hov["status"] != "tracking_reached":
            return {"status": mv_hov["status"], "stage": "hover", "detail": mv_hov}

        mv_hit = ctrl.motion.move_to(
            side, f_strike, path="line", avoid_obstacles=False, allow_contact=True,
            allow_yaw_flip=False, step_m=stride, settle_ticks=1, label=f"{tag}_hit",
        )
        hit_obs = ctrl.obs
        pos_hit = ctrl.grasp_point(side).copy()
        hit_flange = hit_obs.arms[side].ee_pose.as_list()
        mv_back = ctrl.motion.move_to(
            side, f_exit, path="line", avoid_obstacles=False, allow_yaw_flip=False,
            step_m=0.034, settle_ticks=2, label=f"{tag}_retract",
        )
        pos_back = ctrl.grasp_point(side).copy()
        lift_dist = float(_np.dot(pos_back - pos_hit, -u_ax))
        hit_ok = mv_hit["status"] in ("tracking_reached", "contact_stopped")
        final_tag = ("struck" if mv_back["status"] == "tracking_reached" else "retract_failed") if hit_ok else mv_hit["status"]
        result: dict[str, Any] = {
            "status": final_tag, "arm": side,
            "peak_speed_mps": mv_hit.get("peak_speed_mps", 0.0), "lift_m": round(lift_dist, 4),
            "contact_xyz": _round_list(pos_hit),
            "contact_tick": int(hit_obs.tick),
            "contact_obs_id": str(hit_obs.obs_id),
            "contact_flange_pose": [round(float(v), 5) for v in hit_flange],
            "retract_xyz": _round_list(pos_back),
            "hover": mv_hov, "hit": mv_hit, "retract": mv_back,
        }
        if capture_contact_obs:
            result["contact_snapshot"] = hit_obs
        return result

    def sweep_on_surface(
        self,
        side: str,
        from_m: Any,
        to_m: Any,
        *,
        yaw_deg: Optional[float] = None,
        pitch_deg: float = 90.0,
        backoff_m: float = 0.04,
        clear_z_m: float = 0.06,
        slow: bool = True,
        tag: str = "sweep_on_surface",
    ) -> dict[str, Any]:
        """Sweep a closed gripper horizontally to slide a flat object along a surface."""
        ctrl = self._engine
        p0 = ctrl.memory.resolve_xyz(from_m)
        p1 = ctrl.memory.resolve_xyz(to_m)
        xy_vec = _np.array([p1[0] - p0[0], p1[1] - p0[1], 0.0], dtype=_np.float64)
        span = float(_np.linalg.norm(xy_vec))
        if span < 1e-4:
            raise ValueError("from_m and to_m must differ in XY for planar sliding")
        unit_xy = xy_vec / span
        heading = float(yaw_deg) if yaw_deg is not None else _math.degrees(_math.atan2(unit_xy[1], unit_xy[0]))

        up_vec = _np.array([0.0, 0.0, float(clear_z_m)], dtype=_np.float64)
        p_standoff = p0 - unit_xy * max(0.015, float(backoff_m))
        p_hov, p_pre, p_goal, p_exit = p_standoff + up_vec, p_standoff, p1, p1 + up_vec

        ctrl.motion.set_gripper(side, 0.0, settle_steps=3, label=f"{tag}_close")
        f_hov = ctrl.target_flange_pose(p_hov, yaw=heading, pitch=pitch_deg, frame="grasp", arm=side)
        mv_hov = ctrl.motion.move_to(side, f_hov, path="auto", guard_drop=False, label=f"{tag}_hover")
        if mv_hov["status"] != "tracking_reached":
            return {"status": mv_hov["status"], "stage": "hover", "detail": mv_hov}

        f_pre = ctrl.target_flange_pose(p_pre, yaw=heading, pitch=pitch_deg, frame="grasp", arm=side)
        mv_pre = ctrl.motion.move_to(side, f_pre, path="line", guard_drop=False, avoid_obstacles=False, label=f"{tag}_descend")
        if mv_pre["status"] not in ("tracking_reached", "blocked"):
            return {"status": mv_pre["status"], "stage": "descend", "detail": mv_pre}

        f_goal = ctrl.target_flange_pose(p_goal, yaw=heading, pitch=pitch_deg, frame="grasp", arm=side)
        mv_push = ctrl.motion.move_to(
            side, f_goal, path="line", guard_drop=False, avoid_obstacles=False,
            slow_mode=bool(slow), allow_contact=True, allow_yaw_flip=False, label=f"{tag}_sweep",
        )
        f_exit = ctrl.target_flange_pose(p_exit, yaw=heading, pitch=pitch_deg, frame="grasp", arm=side)
        mv_lift = ctrl.motion.move_to(side, f_exit, path="line", guard_drop=False, avoid_obstacles=False, label=f"{tag}_lift")
        res_tag = "pushed" if mv_push["status"] in ("tracking_reached", "contact_stopped") else mv_push["status"]
        return {"status": res_tag, "arm": side, "push_distance_m": round(span, 4), "push": mv_push, "lift": mv_lift}

    def _step_tilt_arc(
        self,
        side: str,
        anchor: _np.ndarray,
        rot0: _np.ndarray,
        mouth_local: _np.ndarray,
        tilt_ax: _np.ndarray,
        cur_deg: float,
        goal_deg: float,
        tag: str,
    ) -> tuple[float, str, int]:
        ctrl = self._engine
        n_sub = max(1, int(_math.ceil(abs(goal_deg - cur_deg) / 12.0)))
        waypoints = _np.linspace(cur_deg, goal_deg, n_sub + 1)[1:]
        tick_acc = 0
        status = "tracking_reached"
        for sub_i, angle in enumerate(waypoints):
            rot_k = axis_angle_to_rot(tilt_ax, _math.radians(float(angle))) @ rot0
            pose_k = Pose.from_rot_pos(rot_k, anchor - rot_k @ mouth_local)
            dwell = 2 if sub_i + 1 < len(waypoints) else 4
            mv = ctrl.motion.move_to(
                side, pose_k, path="line", avoid_obstacles=False, slow_mode=True,
                allow_yaw_flip=False, settle_ticks=dwell, label=f"{tag}_{sub_i}",
            )
            if mv["status"] == "path_blocked":
                mv = ctrl.motion.move_to(
                    side, pose_k, path="auto", avoid_obstacles=False, slow_mode=True,
                    allow_yaw_flip=False, settle_ticks=dwell, label=f"{tag}_{sub_i}_a",
                )
            tick_acc += int(mv.get("ticks", 0))
            status = mv["status"]
            if status not in ("tracking_reached", "blocked"):
                break
            cur_deg = float(angle)
        return cur_deg, status, tick_acc

    def pour_around_spout(
        self,
        side: str,
        spout_m: Sequence[float],
        bowl_m: Sequence[float],
        *,
        tilt_schedule_deg: Optional[Sequence[float]] = None,
        peak_tilt_deg: float = 135.0,
        stage_count: int = 4,
        hold_steps: int = 6,
        z_margin_m: float = 0.05,
        tilt_axis_world: Optional[Sequence[float]] = None,
        level_back: bool = True,
        tag: str = "pour_around_spout",
    ) -> dict[str, Any]:
        """Position a vessel spout above ``bowl_m`` and tilt gradually about that pivot."""
        ctrl = self._engine
        lip0 = finite_vector(spout_m, 3, "spout_m")
        bowl = finite_vector(bowl_m, 3, "bowl_m")
        ee_init = ctrl.obs.arms[side].ee_pose
        rot0 = ee_init.rotation()
        lip_local = rot0.T @ (lip0 - ee_init.position)

        if tilt_schedule_deg is not None:
            angles = [float(v) for v in tilt_schedule_deg]
        else:
            hi = float(peak_tilt_deg)
            angles = [round(float(v), 1) for v in _np.linspace(min(60.0, hi), hi, max(1, int(stage_count)))]
        if not angles:
            raise ValueError("tilt angle schedule cannot be empty")

        tilt_ax = _resolve_pour_axis(side, lip0, bowl, tilt_axis_world)
        pivot = _np.array([bowl[0], bowl[1], bowl[2] + float(z_margin_m)], dtype=_np.float64)
        mv_center = ctrl.motion.move_to(
            side, Pose.from_rot_pos(rot0, pivot - rot0 @ lip_local),
            path="auto", avoid_obstacles=False, slow_mode=True, allow_yaw_flip=False, label=f"{tag}_center_upright",
        )
        if mv_center["status"] not in ("tracking_reached", "blocked"):
            return {"status": mv_center["status"], "stage": "center_upright", "detail": mv_center}

        reached = 0.0
        stages_out: list[dict[str, Any]] = []
        clean = True
        for st_idx, goal_ang in enumerate(angles):
            reached, st_status, spent = self._step_tilt_arc(
                side, pivot, rot0, lip_local, tilt_ax, reached, float(goal_ang), f"{tag}_tilt_{st_idx}"
            )
            stages_out.append({"angle_deg": goal_ang, "reached_deg": round(reached, 1), "status": st_status, "ticks": spent})
            if st_status not in ("tracking_reached", "blocked"):
                clean = False
                break
            if int(hold_steps) > 0:
                ctrl.wait(ticks=int(hold_steps))

        ret_res = None
        if level_back:
            n_ret = max(1, int(_math.ceil(abs(reached) / 35.0)))
            for r_idx, ang in enumerate(_np.linspace(reached, 0.0, n_ret + 1)[1:]):
                rot_r = axis_angle_to_rot(tilt_ax, _math.radians(float(ang))) @ rot0
                ret_res = ctrl.motion.move_to(
                    side, Pose.from_rot_pos(rot_r, pivot - rot_r @ lip_local),
                    path="auto", avoid_obstacles=False, slow_mode=(r_idx == 0),
                    allow_yaw_flip=False, label=f"{tag}_upright_{r_idx}",
                )
        return {
            "status": "completed" if clean else "incomplete", "max_reached_deg": round(reached, 1),
            "arm": side, "center_upright": mv_center, "stages": stages_out, "restored": ret_res,
        }

    def ratchet_twist_axis(
        self,
        side: str,
        pivot_m: Any,
        *,
        spin_axis: Sequence[float] = (0.0, 0.0, 1.0),
        turn_deg: float = 90.0,
        cycles: int = 2,
        lift_clear_m: float = 0.03,
        pitch_deg: float = 90.0,
        start_yaw_deg: float = 0.0,
        tag: str = "ratchet_twist_axis",
    ) -> dict[str, Any]:
        """Turn a part iteratively via open, lift, descend, close, and coaxial twist strokes."""
        ctrl = self._engine
        ctr = ctrl.memory.resolve_xyz(pivot_m)
        u_ax = _normalize_axis(spin_axis, "spin_axis")
        z0 = float(ctr[2])
        n_cycles = max(1, int(cycles))
        history: list[dict[str, Any]] = []
        lift_pt = ctr + _np.array([0.0, 0.0, float(lift_clear_m)])
        f_dn = ctrl.target_flange_pose(ctr, yaw=start_yaw_deg, pitch=pitch_deg, frame="grasp", arm=side)
        f_up = ctrl.target_flange_pose(lift_pt, yaw=start_yaw_deg, pitch=pitch_deg, frame="grasp", arm=side)

        for cyc in range(n_cycles):
            ctrl.motion.set_gripper(side, 1.0, settle_steps=3, label=f"{tag}_open_{cyc}")
            mv_up = ctrl.motion.move_to(side, f_up, path="auto", guard_drop=False, label=f"{tag}_up_{cyc}")
            if mv_up["status"] != "tracking_reached":
                history.append({"stroke": cyc, "status": mv_up["status"], "stage": "up"})
                break
            mv_dn = ctrl.motion.move_to(side, f_dn, path="line", guard_drop=False, avoid_obstacles=False, label=f"{tag}_dn_{cyc}")
            if mv_dn["status"] not in ("tracking_reached", "blocked"):
                history.append({"stroke": cyc, "status": mv_dn["status"], "stage": "down"})
                break
            ctrl.motion.set_gripper(side, 0.0, settle_steps=4, label=f"{tag}_close_{cyc}")
            ee_now = ctrl.obs.arms[side].ee_pose
            rot_inc = axis_angle_to_rot(u_ax, _math.radians(float(turn_deg)))
            piv = ctrl.grasp_point(side)
            twist_pose = Pose(piv + rot_inc @ (ee_now.position - piv), quat_from_rot(rot_inc @ ee_now.rotation()))
            mv_tw = ctrl.motion.move_to(side, twist_pose, path="auto", avoid_obstacles=False, label=f"{tag}_turn_{cyc}")
            history.append({
                "stroke": cyc, "status": mv_tw["status"], "stage": "turn",
                "delta_z_m": round(float(ctrl.grasp_point(side)[2]) - z0, 4),
            })
            if mv_tw["status"] not in ("tracking_reached", "blocked"):
                break

        ctrl.motion.set_gripper(side, 1.0, settle_steps=3, label=f"{tag}_final_open")
        done = sum(1 for item in history if item.get("stage") == "turn" and item["status"] == "tracking_reached")
        res_tag = "completed" if done == n_cycles else ("partial" if done else "failed")
        return {
            "status": res_tag, "strokes_completed": done, "arm": side,
            "strokes": history, "total_delta_z_m": round(float(ctrl.grasp_point(side)[2]) - z0, 4),
        }

    def compute_rod_threading_path(
        self,
        grip_m: Sequence[float],
        hole_m: Sequence[float],
        rod_tip_m: Sequence[float],
        rod_base_m: Sequence[float],
        *,
        approach_m: float = 0.025,
        insert_len_m: Optional[float] = None,
        insert_ratio: float = 0.85,
        exit_m: float = 0.04,
        tool_rot_3x3: Optional[_np.ndarray] = None,
    ) -> dict[str, Any]:
        """Compute standoff, seated, and extraction grasp coordinates for threading onto a rod."""
        grip = finite_vector(grip_m, 3, "grip_m")
        hole = finite_vector(hole_m, 3, "hole_m")
        tip = finite_vector(rod_tip_m, 3, "rod_tip_m")
        base = finite_vector(rod_base_m, 3, "rod_base_m")
        rod = base - tip
        rod_len = _math.sqrt(float(rod @ rod))
        if rod_len < 1e-5:
            return {"status": "invalid_geometry", "reason": "shaft endpoints coincide"}
        in_dir = rod / rod_len
        raw_pen = float(insert_len_m) if insert_len_m is not None else float(_np.clip(insert_ratio, 0.1, 0.95) * rod_len)
        pen = float(_np.clip(raw_pen, 0.005, max(0.005, rod_len - 0.003)))

        grip_offset = grip - hole
        tip_grip = tip + grip_offset
        pre_g = tip_grip - float(approach_m) * in_dir
        seat_g = tip_grip + pen * in_dir
        back_dir = -in_dir
        if tool_rot_3x3 is not None:
            mat = _np.asarray(tool_rot_3x3, dtype=_np.float64)
            if mat.shape == (3, 3):
                back_dir = -mat[:, 0]
        return {
            "status": "planned", "shaft_length_m": round(rod_len, 4),
            "inward_axis": _round_list(in_dir, 5), "penetration_m": round(pen, 4),
            "entry_xyz": _round_list(pre_g), "seat_xyz": _round_list(seat_g),
            "withdraw_xyz": _round_list(seat_g + float(exit_m) * back_dir),
        }

    def probe_until_contact(
        self,
        side: str,
        dir_vec: Sequence[float],
        max_travel_m: float,
        *,
        step_len_m: float = 0.006,
        ref_frame: str = "flange",
        tag: str = "probe_until_contact",
    ) -> dict[str, Any]:
        """Advance incrementally along ``dir_vec`` until stalled by contact or budget is exhausted.

        When driving a mechanical lever or slider to full travel, advance until a clear hard-stop
        resistance (``resistance_axis``) and verify full travel against the reference ending frame
        rather than stopping early on minor mid-travel drag.
        """
        del ref_frame
        ctrl = self._engine
        u_ax = _normalize_axis(dir_vec, "dir_vec")
        p0 = ctrl.obs.arms[side].ee_pose
        cap = float(max_travel_m)
        inc = max(0.002, float(step_len_m))
        chunks = max(1, int(_math.ceil(cap / inc)))
        moved = 0.0
        contacted = False
        tail: dict[str, Any] = {}
        for k in range(1, chunks + 1):
            prev_moved = moved
            target_dist = min(cap, k * inc)
            goal = Pose(p0.position + target_dist * u_ax, p0.quaternion)
            tail = ctrl.motion.move_to(side, goal, path="line", avoid_obstacles=False, settle_ticks=1, label=f"{tag}_{k}")
            moved = float(_np.dot(ctrl.obs.arms[side].ee_pose.position - p0.position, u_ax))
            chunk_gain = moved - prev_moved
            st = str(tail.get("status") or "")
            if st in ("dropped", "path_blocked"):
                break
            if st in ("blocked", "stalled", "contact_stopped"):
                contacted = True
                break
            lag_mm = float(tail.get("lag_mm") or 0.0)
            axis_label = str(tail.get("resistance_axis") or "none")
            shortfall = (target_dist - moved) > 0.002 or lag_mm >= 2.0 or axis_label != "none"
            if chunk_gain < min(0.001, 0.25 * inc) and shortfall:
                contacted = True
                break
            if st != "tracking_reached":
                break
        reach_tol = max(0.003, 0.25 * inc)
        if contacted:
            out_status = "contact"
        elif tail.get("status") == "tracking_reached" and moved >= cap - reach_tol:
            out_status = "tracking_reached"
        elif tail.get("status") in ("dropped", "path_blocked"):
            out_status = str(tail["status"])
        else:
            out_status = "blocked"
        return {
            "status": out_status,
            "arm": side, "traveled_m": round(moved, 4), "requested_m": round(cap, 4), "last": tail,
        }

    def mate_with_force_check(
        self,
        side: str,
        entry_m: Any,
        *,
        drive_dir: Sequence[float] = (0.0, 0.0, -1.0),
        travel_m: float = 0.025,
        step_len_m: float = 0.005,
        hex_radius_m: float = 0.0,
        ref_frame: str = "grasp",
        quat_wxyz: Optional[Sequence[float]] = None,
        yaw_deg: Optional[float] = None,
        pitch_deg: float = 90.0,
        roll_deg: float = 0.0,
        tag: str = "mate_with_force_check",
    ) -> dict[str, Any]:
        """Try linear insertion along ``drive_dir``, probing a hex ring around ``entry_m`` if needed."""
        ctrl = self._engine
        mouth = ctrl.memory.resolve_xyz(entry_m)
        u_ax = _normalize_axis(drive_dir, "drive_dir")
        e1, e2 = _perp_basis(u_ax)

        ring = [_np.zeros(3, dtype=_np.float64)]
        rad = float(hex_radius_m)
        if rad > 1e-4:
            ring.extend(rad * (_math.cos(_math.radians(a)) * e1 + _math.sin(_math.radians(a)) * e2) for a in range(0, 360, 60))

        goal_len = float(travel_m)
        max_prog = 0.0
        for idx, offset in enumerate(ring):
            pose_e = ctrl.target_flange_pose(mouth + offset, yaw=yaw_deg, pitch=pitch_deg, roll=roll_deg, quaternion=quat_wxyz, frame=ref_frame, arm=side)
            mv_e = ctrl.motion.move_to(side, pose_e, path="line", avoid_obstacles=False, label=f"{tag}_entry_{idx}")
            if mv_e["status"] != "tracking_reached":
                continue
            push = self.probe_until_contact(side, u_ax, goal_len, step_len_m=step_len_m, tag=f"{tag}_push_{idx}")
            dist = float(push["traveled_m"])
            max_prog = max(max_prog, dist)
            if dist >= 0.85 * goal_len:
                return {
                    "status": "seated", "arm": side, "measured_depth_m": round(dist, 4),
                    "requested_depth_m": round(goal_len, 4), "attempt": idx, "advance": push,
                }
            if idx + 1 < len(ring):
                ctrl.motion.move_to(side, pose_e, path="line", avoid_obstacles=False, label=f"{tag}_retract_{idx}")

        return {"status": "partial_or_blocked", "arm": side, "measured_depth_m": round(max_prog, 4), "requested_depth_m": round(goal_len, 4)}
