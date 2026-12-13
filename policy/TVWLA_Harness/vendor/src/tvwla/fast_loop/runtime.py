"""FastLoopRuntime: 500 Hz SE(3) Diff-IK QP + 50 Hz Mini-TWM/PPO residual + async preemption (v6.5).

v6.5 additions (pixel-free, deterministic):
* arrival checks: at waypoints flagged `check_arrival` the ACTUAL end-effector (FK of measured q) must be within
  tolerance; the nominal clock is held for a bounded settle window, otherwise IK_INFEASIBLE (no blind contact).
* confidence-gated residual: delta_a = g_phase * g_confidence * g_risk * pi(z); CAUTIOUS slows the nominal clock,
  ABORT preempts with CONTACT_ANOMALY for RSI.
* executed-dim masks + applied residuals recorded for correct PPO credit assignment.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from tvwla.config import TVWLAConfig
from tvwla.control.diff_ik import DiffIKQPSolver, ExternalCBFConstraint
from tvwla.control.safety_guard import SafetyGuard
from tvwla.fast_loop.preemption import GraspPreemptionMonitor
from tvwla.fast_loop.reflex import ReflexSnapshot, TactileReflexEngine
from tvwla.ipc.protocol import AtomicBox, IPCBus
from tvwla.math_utils.lie import exp_so3, log_so3
from tvwla.math_utils.trajectory import SE3TrajectoryInterpolator
from tvwla.schemas.ipc import ExecutionEvent, ExecutionStatus, FailureType, SkillCommand
from tvwla.sim.env import RobotInterface
from tvwla.tactile.descriptor import TactileDescriptorExtractor
from tvwla.tactile.episode_buffer import EpisodeBuffer
from tvwla.tactile.gating import GateMode
from tvwla.tactile.mini_twm import MiniTWM
from tvwla.tactile.residual_ppo import ResidualPPOPolicy
from tvwla.tactile.trainer import OnlineORLTrainer


class FastLoopRuntime:
    """Isolated fast-loop execution runtime handling tactile reflex, Diff-IK QP, and safety."""

    GRASP_SKILLS = {"top_grasp", "side_grasp", "tilted_grasp", "pinch_grasp", "grasp", "regrasp"}

    def __init__(
        self,
        cfg: TVWLAConfig,
        robot: RobotInterface,
        ipc_bus: IPCBus,
        twm: MiniTWM,
        ppo: ResidualPPOPolicy,
        episode_buffer: EpisodeBuffer,
        explore_ppo: bool = False,
        realtime_sleep: bool = False,
    ) -> None:
        self.cfg = cfg
        self.robot = robot
        self.ipc = ipc_bus
        self.twm = twm
        self.ppo = ppo
        self.episode_buffer = episode_buffer
        self.explore_ppo = explore_ppo
        self.realtime_sleep = realtime_sleep

        self.diff_ik = DiffIKQPSolver(
            harness=robot.harness,
            safety_cfg=cfg.fast_loop.safety,
            workspace=cfg.embodiment.workspace_bounds,
        )
        self.guard = SafetyGuard(harness=robot.harness, safety_cfg=cfg.fast_loop.safety)
        self.tactile_parser = TactileDescriptorExtractor()
        self.external_cbfs: List[ExternalCBFConstraint] = []

        self._weight_lock = threading.Lock()
        self._reflex_engine = TactileReflexEngine(cfg, twm, ppo, self._weight_lock)
        self._reflex_box = AtomicBox(ReflexSnapshot(0.0, 0.0, np.zeros(8, dtype=np.float32), gate_scale=0.0))
        self._stop_flag = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self.last_solve_times_ms: List[float] = []
        self._applied_dp_mm: List[float] = []
        self._arrival_waits = 0
        self._cautious_ticks = 0
        self._peak_normal_force_n = 0.0
        self._max_tilt_rad = 0.0
        self._trace_lock = threading.Lock()
        self._pending_traces: Dict[int, object] = {}

    def start_background(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._stop_flag.clear()
        self._worker_thread = threading.Thread(target=self._worker_loop, name="tvwla-fast-loop", daemon=True)
        self._worker_thread.start()

    def stop_background(self) -> None:
        self._stop_flag.set()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=2.0)
            self._worker_thread = None

    def hot_reload_weights(self, checkpoint_path: str | Path) -> int:
        if self.cfg.run_mode == "competition":
            raise RuntimeError("Weight hot-reload is forbidden in competition mode (frozen system).")
        with self._weight_lock:
            return OnlineORLTrainer.load_checkpoint(checkpoint_path, self.twm, self.ppo)

    def _worker_loop(self) -> None:
        while not self._stop_flag.is_set():
            cmd = self.ipc.poll_command(timeout_s=0.01)
            if cmd is None:
                continue
            self.ipc.publish_event(self.execute_command(cmd))

    def execute_command(self, cmd: SkillCommand) -> ExecutionEvent:
        """Execute a SkillCommand at servo_hz with 50 Hz Mini-TWM/PPO and preemption checks."""
        servo_hz = max(int(self.cfg.fast_loop.servo_hz), 50)
        reflex_hz = max(int(self.cfg.fast_loop.reflex_ppo_hz), 10)
        dt_rt = 1.0 / float(servo_hz)
        reflex_stride = max(1, servo_hz // reflex_hz)
        safety = self.cfg.fast_loop.safety
        ik_cfg = self.cfg.ik

        interpolator = SE3TrajectoryInterpolator(cmd.waypoints)
        preempt = GraspPreemptionMonitor(servo_hz=servo_hz)
        self.diff_ik.reset()
        self.tactile_parser.reset()
        self._reflex_engine.reset()
        self.last_solve_times_ms = []
        self._applied_dp_mm = []
        self._arrival_waits = 0
        self._cautious_ticks = 0
        self._peak_normal_force_n = 0.0
        self._max_tilt_rad = 0.0
        self._reflex_box.write(ReflexSnapshot(0.0, 0.0, np.zeros(8, dtype=np.float32), gate_scale=0.0))
        _, R_start = self.robot.harness.fk(self.robot.get_feedback().q)

        dw_prev = np.zeros(8, dtype=np.float64)
        slew_max = np.array([0.15, 0.15, 0.15, 1.5, 1.5, 1.5, 1.5, 2.0], dtype=np.float64)
        max_disp = np.array(
            [
                safety.d_max_dp_m, safety.d_max_dp_m, safety.d_max_dp_m,
                safety.d_max_domega_rad, safety.d_max_domega_rad, safety.d_max_domega_rad,
                safety.d_max_dgrip, safety.d_max_dforce,
            ],
            dtype=np.float64,
        )

        # Arrival checkpoints (robust-IK ablation keeps the legacy open-loop timing)
        arrivals = (
            sorted([w for w in cmd.waypoints if w.check_arrival], key=lambda w: w.t_sec)
            if self.cfg.ablation.robust_ik
            else []
        )
        arr_idx = 0
        settle_ticks_max = max(1, int(ik_cfg.arrival_settle_s * servo_hz))
        settle_ticks = 0

        wall_start = time.perf_counter()
        max_ticks = int(cmd.timeout_s * servo_hz)
        p_nom_prev: Optional[np.ndarray] = None
        R_nom_prev: Optional[np.ndarray] = None
        verify_lift = bool(cmd.termination.get("verify_lift", cmd.skill_name in self.GRASP_SKILLS))
        is_grasp = cmd.skill_name in self.GRASP_SKILLS
        t_nom = 0.0
        phase_now = cmd.waypoints[0].phase if cmd.waypoints else "move"
        finished = False

        for tick in range(max_ticks):
            fb = self.robot.get_feedback()
            desc = self.tactile_parser.extract(fb.tactile)
            now_s = float(fb.extra.get("sim_time_s", fb.timestamp_s))
            self._peak_normal_force_n = max(self._peak_normal_force_n, float(desc.normal_force_total))

            # 1. Hard feedback guard
            fb_ok, fb_reason = self.guard.accepts_feedback(fb, now_s, desc.normal_force_total)
            if not fb_ok:
                self.robot.apply_control(self.guard.safe_stop(fb), dt_rt)
                ft = (
                    FailureType.HARDWARE_TIMEOUT if fb_reason == "HARDWARE_TIMEOUT"
                    else FailureType.OVERLOAD if "OVERLOAD" in fb_reason else FailureType.COLLISION
                )
                return self._build_event(cmd, ExecutionStatus.HARD_STOP, ft, wall_start, fb_reason, phase_now)

            # 2. Nominal SE(3) waypoint interpolation on the (possibly dilated / held) nominal clock
            target = interpolator.sample(t_nom)
            phase_now = target.phase
            if p_nom_prev is None or R_nom_prev is None:
                nom_delta = np.zeros(6, dtype=np.float32)
            else:
                nom_delta = np.concatenate(
                    [target.position - p_nom_prev, log_so3(target.rotation @ R_nom_prev.T)]
                ).astype(np.float32)
            p_nom_prev, R_nom_prev = target.position.copy(), target.rotation.copy()

            # 3. 50 Hz Mini-TWM + gate + ORL/PPO tactile reflex tick
            did_reflex = (tick % reflex_stride == 0)
            if did_reflex:
                p_tcp, R_tcp = self.robot.harness.fk(fb.q)
                tilt_rad = float(np.linalg.norm(log_so3(R_tcp @ R_start.T)))
                self._max_tilt_rad = max(self._max_tilt_rad, tilt_rad)
                snap = self._reflex_engine.step(
                    cmd, p_tcp, R_tcp, fb, desc, nom_delta, target.phase_encoding, self.explore_ppo, phase=target.phase
                )
                self._reflex_box.write(snap)
                if snap.gate_mode == GateMode.ABORT.value:
                    self._reflex_engine.confirm_last_execution(False)
                    self.robot.apply_control(self.guard.safe_stop(fb), dt_rt)
                    return self._build_event(
                        cmd, ExecutionStatus.SOFT_FAIL, FailureType.CONTACT_ANOMALY, wall_start,
                        f"Contact anomaly (surprise={snap.surprise:.1f}, Fn={desc.normal_force_total:.1f}N) -> RSI",
                        phase_now,
                    )

            # 4. Millisecond-level grasp preemption check
            preempt_hit = preempt.check(target.phase, target.check_contact, is_grasp and verify_lift, desc, fb)
            if preempt_hit is not None:
                if did_reflex:
                    self._reflex_engine.confirm_last_execution(False)
                ft, msg = preempt_hit
                self.robot.apply_control(self.guard.safe_stop(fb), dt_rt)
                return self._build_event(cmd, ExecutionStatus.SOFT_FAIL, ft, wall_start, msg, phase_now)

            # 5. SE(3) manifold residual superposition: confidence gate x executed mask x slew-rate limit
            snap = self._reflex_box.read()
            mask = snap.action_mask if snap.action_mask is not None else np.ones(8, dtype=np.float32)
            dw_raw = safety.beta * snap.gate_scale * max_disp * mask.astype(np.float64) * snap.delta_a.astype(np.float64)
            dw = dw_prev + np.clip(dw_raw - dw_prev, -slew_max * dt_rt, slew_max * dt_rt)
            dw_prev = dw

            p_des = target.position + dw[0:3]
            R_des = exp_so3(dw[3:6]) @ target.rotation
            grip_des = float(np.clip(target.grip_width + dw[6], 0.0, 1.0))
            force_des = float(np.clip(target.nominal_force + dw[7], 0.0, 1.0))

            # 6. Embodiment-specific Diff-IK QP + Hard SafetyGuard
            ctrl = self.diff_ik.solve(
                p_des, R_des, grip_des, force_des, fb, dt_rt, desc.normal_force_total, self.external_cbfs
            )
            self.last_solve_times_ms.append(ctrl.solve_time_ms)
            cmd_ok, cmd_reason = self.guard.accepts_command(ctrl, fb)
            if not cmd_ok:
                # P1-11: Rejected command MUST NOT receive PPO credit!
                if did_reflex:
                    self._reflex_engine.confirm_last_execution(False)
                self.robot.apply_control(self.guard.safe_stop(fb), dt_rt)
                ft = FailureType.COLLISION if "COLLISION" in cmd_reason else FailureType.IK_INFEASIBLE
                return self._build_event(
                    cmd, ExecutionStatus.HARD_STOP, ft, wall_start, f"SafetyGuard rejected command: {cmd_reason}", phase_now
                )

            self.robot.apply_control(ctrl, dt_rt)
            # P1-11: Confirm PPO execution ONLY AFTER QP + SafetyGuard accepted and robot applied control!
            if did_reflex:
                eff_norm = np.where(max_disp > 1e-9, dw / np.maximum(max_disp, 1e-9), 0.0).astype(np.float32)
                self._reflex_engine.confirm_last_execution(True, applied_residual=eff_norm)
            if snap.gate_scale > 0.0:
                self._applied_dp_mm.append(float(np.linalg.norm(dw[0:3])) * 1000.0)
            if self.realtime_sleep:
                time.sleep(dt_rt)

            # 7. Advance the nominal clock (CAUTIOUS mode slows it) unless held at an arrival checkpoint
            step = dt_rt * (snap.time_scale if snap.gate_mode == GateMode.CAUTIOUS.value else 1.0)
            if snap.gate_mode == GateMode.CAUTIOUS.value:
                self._cautious_ticks += 1
            if arr_idx < len(arrivals) and t_nom + step >= arrivals[arr_idx].t_sec:
                wp = arrivals[arr_idx]
                fb_now = self.robot.get_feedback()
                p_act, _ = self.robot.harness.fk(fb_now.q)
                err = float(np.linalg.norm(p_act - (wp.position + dw[0:3])))
                tol = ik_cfg.arrival_tol_m if wp.phase in ("grasp", "push") else ik_cfg.arrival_tol_coarse_m
                if err <= tol:
                    arr_idx += 1
                    settle_ticks = 0
                    t_nom += step
                else:
                    t_nom = wp.t_sec  # hold the nominal target at the checkpoint while the servo converges
                    settle_ticks += 1
                    self._arrival_waits += 1
                    if settle_ticks > settle_ticks_max:
                        self.robot.apply_control(self.guard.safe_stop(fb_now), dt_rt)
                        return self._build_event(
                            cmd, ExecutionStatus.SOFT_FAIL, FailureType.IK_INFEASIBLE, wall_start,
                            f"Arrival check failed at '{wp.phase}' waypoint: actual TCP error {err * 1000:.1f} mm "
                            f"> {tol * 1000:.1f} mm",
                            wp.phase,
                        )
            else:
                t_nom += step
            # P1-06: NEVER exit early while any check_arrival waypoint (including the last one!) is still pending!
            if target.finished and arr_idx >= len(arrivals):
                finished = True
                break

        if not finished:
            return self._build_event(cmd, ExecutionStatus.SOFT_FAIL, FailureType.TIMEOUT, wall_start, "Skill timeout", phase_now)

        fb_end = self.robot.get_feedback()
        desc_end = self.tactile_parser.extract(fb_end.tactile)
        self._end_force = float(desc_end.normal_force_total)
        if is_grasp and verify_lift and (not fb_end.object_lifted or desc_end.normal_force_total < 0.6):
            ft = (
                FailureType.SLIP_DROP
                if (self._reflex_engine.max_slip_prob > 0.5 or desc_end.hf_energy_total > 0.35)
                else FailureType.MISS_GRASP
            )
            msg = f"Lift verification failed (lifted={fb_end.object_lifted}, Fn={desc_end.normal_force_total:.2f}N)"
            return self._build_event(cmd, ExecutionStatus.SOFT_FAIL, ft, wall_start, msg, "lift")

        return self._build_event(
            cmd, ExecutionStatus.SUCCESS, FailureType.NONE, wall_start, f"Skill '{cmd.skill_name}' completed cleanly", phase_now
        )

    def commit_pending_trace(self, cmd_id: int, verified_outcome: str) -> Optional[str]:
        """P1-12: Commit a deferred RL trace ONLY AFTER VerifyEffect produces the physical outcome."""
        if not self.cfg.online_learning_allowed:
            with self._trace_lock:
                self._pending_traces.pop(cmd_id, None)
            return None
        with self._trace_lock:
            trace = self._pending_traces.pop(cmd_id, None)
        if trace is None:
            return None
        # Assign true verified terminal reward and outcome label
        outcome_u = str(verified_outcome).upper()
        if outcome_u == "SUCCESS":
            trace.rewards[-1] = float(trace.rewards[-1]) + 2.5
            trace.success = True
            trace.outcome = "VERIFIED_SUCCESS"
        elif outcome_u == "PARTIAL":
            trace.rewards[-1] = float(trace.rewards[-1]) - 0.5
            trace.success = False
            trace.outcome = "VERIFIED_PARTIAL"
        else:
            trace.rewards[-1] = float(trace.rewards[-1]) - 1.5
            trace.success = False
            trace.outcome = "VERIFIED_FAILURE"
        saved = self.episode_buffer.add(trace, persist=True)
        return str(saved) if saved else None

    def _build_event(
        self,
        cmd: SkillCommand,
        status: ExecutionStatus,
        failure_type: FailureType,
        wall_start: float,
        message: str,
        phase: str = "unknown",
    ) -> ExecutionEvent:
        # Competition mode: no cross-episode experience is accumulated (traces are not even buffered)
        record = self.cfg.online_learning_allowed
        trace_path: Optional[str] = None
        if record:
            if cmd.defer_trace_commit and status != ExecutionStatus.HARD_STOP:
                # Stage trace without terminal bonus; VerifyEffect will commit with true physical outcome!
                staged = self._reflex_engine.build_trace(cmd, status, apply_terminal_bonus=False)
                if staged is not None:
                    with self._trace_lock:
                        self._pending_traces[cmd.cmd_id] = staged
            else:
                trace_path = self._reflex_engine.flush_to_buffer(cmd, status, self.episode_buffer, persist=True)
        p99_ms = float(np.percentile(self.last_solve_times_ms, 99)) if self.last_solve_times_ms else 0.0
        fb = self.robot.get_feedback()
        end_force = float(self.tactile_parser.extract(fb.tactile).normal_force_total)
        applied = np.asarray(self._applied_dp_mm, dtype=np.float64)
        metrics: Dict[str, object] = {
            "ik_p99_ms": p99_ms,
            "servo_ticks": len(self.last_solve_times_ms),
            "failed_phase": phase if status != ExecutionStatus.SUCCESS else "",
            "end_normal_force_n": round(end_force, 3),
            "peak_normal_force_n": round(float(max(self._peak_normal_force_n, end_force)), 3),
            "max_tilt_rad": round(float(self._max_tilt_rad), 4),
            "end_grip_pos": round(float(fb.grip_pos), 4),
            "gate_modes": dict(self._reflex_engine.mode_counts),
            "cautious_ticks": int(self._cautious_ticks),
            "needs_verification": bool(self._cautious_ticks > 0),
            "arrival_wait_ticks": int(self._arrival_waits),
            "residual_dp_mm_median": float(np.median(applied)) if applied.size else 0.0,
            "residual_dp_mm_max": float(np.max(applied)) if applied.size else 0.0,
        }
        return ExecutionEvent(
            cmd_id=cmd.cmd_id,
            status=status,
            failure_type=failure_type,
            episode_trace_path=trace_path,
            peak_surprise=self._reflex_engine.peak_surprise,
            max_slip_prob=self._reflex_engine.max_slip_prob,
            duration_s=time.perf_counter() - wall_start,
            message=message,
            metrics=metrics,
        )
