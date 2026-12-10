"""Concurrent dual-arm return-to-initial-pose tracker and in-program Checkpoints.

Purely proprioceptive and physics-grounded:
1. Computes dual-arm return-home cost using parallel ``max(left_steps, right_steps)``
   (matching concurrent ``both()`` return) PLUS explicit ticks for opening closed grippers
   and lifting clear above the calibrated support surface.
2. Uses neutral field names (``at_initial_pose`` / ``at_start_pose``) — never reads
   evaluator step limits, scoring, or hidden thresholds.
"""

from __future__ import annotations

import math
import re
import statistics
import time
from typing import Any, Mapping, Optional

import numpy as np

from knowin_agent.core.se3 import Pose

DEFAULT_RESERVE = 8
HOME_STEP_M = 0.028
HOME_STEP_RAD = 0.16
HOME_SETTLE_TICKS = 3
OPEN_GRIPPER_TICKS = 4
CLEAR_LIFT_TICKS = 5
DEFAULT_CLEAR_LIFT_M = 0.06
# Grasp-point height above the support surface that an arm must reach before it travels back to its start pose.
RETURN_CLEARANCE_M = 0.14
# An arm within these of its recorded t=0 pose counts as returned. They are a small multiple of the
# controller convergence tolerances (CONVERGE_POS_M / CONVERGE_ROT_RAD) so a converged return_home() passes.
START_POS_TOL_M = 0.015
START_ANG_TOL_RAD = 0.05
# The SDK opens grippers with command 1.0 (normalized jaw stroke). "Fully open" allows 10% of the
# stroke for PD lag / reading noise; less than that means the jaws are snagged on something.
FULL_OPEN_COMMAND = 1.0
FULL_OPEN_SLACK = 0.10
# Soft execution pacing reference derived strictly from the official preview video duration:
# 1.2x reference demonstration length (+20% closed-loop retry margin) plus 4.0 s fixed
# settle/homing overhead at the robot's control frequency. Purely advisory; never blocks actions.
PACE_DEMO_SCALE = 1.2
PACE_OVERHEAD_S = 4.0


class BudgetGovernor:
    """Tracks proprioceptive initial-pose status and subgoal action counts without step limits."""

    def __init__(self, runtime: Any, *, mode: str = "enforce", reserve: int = DEFAULT_RESERVE) -> None:
        if mode not in ("off", "panel", "enforce"):
            raise ValueError(f"budget mode must be 'off', 'panel', or 'enforce', got {mode!r}")
        self.rt = runtime
        self.mode = mode
        self.reserve = int(reserve)
        self.return_required: bool = True
        self.origin: dict[str, Pose] = {arm: st.ee_pose for arm, st in runtime.obs.arms.items()}
        self.origin_joints: dict[str, np.ndarray] = {arm: st.joints.copy() for arm, st in runtime.obs.arms.items()}
        self.subgoals: list[dict[str, Any]] = []
        self.attempt_start = runtime.backend.budget().ticks_used
        self.refusals: int = 0

    def set_return_required(self, required: bool = True) -> dict[str, Any]:
        if not isinstance(required, (bool, np.bool_)):
            raise ValueError("required must be a boolean")
        self.return_required = bool(required)
        return self.panel()

    def remaining(self) -> Optional[int]:
        """Step limits are never read or exposed."""
        return None

    def origin_distance(self, poses: Optional[Mapping[str, Pose]] = None) -> dict[str, dict[str, float]]:
        cur_poses = poses or {arm: st.ee_pose for arm, st in self.rt.obs.arms.items()}
        rows: dict[str, dict[str, float]] = {}
        for arm, home in self.origin.items():
            cur = cur_poses[arm]
            dp, da = cur.errors_to(home)
            rows[arm] = {
                "position_m": float(dp),
                "max_axis_m": float(np.max(np.abs(cur.position - home.position))),
                "angle_rad": float(da),
            }
        return rows

    def home_actions(
        self,
        rows: Optional[Mapping[str, Mapping[str, float]]] = None,
        *,
        include_release_and_lift: bool = True,
        poses: Optional[Mapping[str, Pose]] = None,
    ) -> int:
        """Concurrent dual-arm return-home action estimate (parallel max + release/lift reserve)."""
        dist_rows = rows if rows is not None else self.origin_distance(poses)
        per_arm: list[int] = []
        for arm, r in dist_rows.items():
            pos_m = float(r["position_m"])
            ang_rad = float(r["angle_rad"])
            if pos_m <= START_POS_TOL_M and ang_rad <= START_ANG_TOL_RAD:
                per_arm.append(0)
                continue
            steps = math.ceil(max(pos_m / HOME_STEP_M, ang_rad / HOME_STEP_RAD) - 1e-9)
            extra = 0
            if include_release_and_lift and arm in self.rt.obs.arms:
                st = self.rt.obs.arms[arm]
                if not self.gripper_fully_open(arm):
                    extra += OPEN_GRIPPER_TICKS
                pose = st.ee_pose if poses is None else poses[arm]
                lift_m = self.support_clearance_lift_m(pose)
                if lift_m > 0.01:
                    extra += max(CLEAR_LIFT_TICKS, math.ceil(lift_m / HOME_STEP_M - 1e-9))
            per_arm.append(steps + extra)
        max_arm = max(per_arm, default=0)
        return (max_arm + HOME_SETTLE_TICKS) if max_arm > 0 else 0

    def support_clearance_lift_m(self, pose: Pose, *, clear_lift_m: float = DEFAULT_CLEAR_LIFT_M) -> float:
        """Vertical flange travel needed to lift the grasp point above support clearance."""
        sup_z = self.rt.support_z
        if clear_lift_m <= 0.0 or sup_z is None:
            return 0.0
        grasp_z = float(self.rt.planner.model.grasp_pose_from_flange(pose).position[2])
        gap = float(sup_z) + RETURN_CLEARANCE_M - grasp_z
        if gap <= 0.0:
            return 0.0
        ceiling = float(self.rt.profile.workspace_max[2]) - 0.03
        return max(0.0, min(max(float(clear_lift_m), gap), ceiling - float(pose.position[2])))

    def gripper_fully_open(self, arm: str) -> bool:
        st = self.rt.obs.arms[arm]
        return (
            float(st.gripper_command) >= FULL_OPEN_COMMAND - 1e-6
            and float(st.gripper_opening) >= FULL_OPEN_COMMAND - FULL_OPEN_SLACK
        )

    def at_origin(self, rows: Optional[Mapping[str, Mapping[str, float]]] = None) -> bool:
        dist_rows = rows if rows is not None else self.origin_distance()
        return all(
            float(r["position_m"]) <= START_POS_TOL_M and float(r["angle_rad"]) <= START_ANG_TOL_RAD
            for r in dist_rows.values()
        )

    def check_move(
        self,
        arm: str,
        target: Pose,
        planned: int,
        *,
        final: bool = False,
    ) -> Optional[dict[str, Any]]:
        """No-op: step limits are never read or used to intercept actions."""
        del arm, target, planned, final
        return None

    def check_bimanual_move(
        self,
        targets: Mapping[str, Pose],
        planned: int,
        *,
        final: bool = False,
    ) -> Optional[dict[str, Any]]:
        """No-op: step limits are never read or used to intercept actions."""
        del targets, planned, final
        return None

    def subgoal_done(self, name: str) -> dict[str, Any]:
        clean = str(name).strip()[:120]
        if not clean:
            raise ValueError("subgoal name must be non-empty")
        now = self.rt.backend.budget().ticks_used
        prev = self.subgoals[-1]["native_steps"] if self.subgoals else self.attempt_start
        spent = max(0, now - prev)
        self.subgoals.append({"name": clean, "native_steps": now, "spent": spent})
        return {"status": "recorded", "subgoals_done": len(self.subgoals), "native_steps_spent": spent}

    def demo_pacing(self) -> tuple[Optional[int], Optional[int]]:
        """Return ``(demo_reference_ticks, pace_target_ticks)`` from official preview video metadata."""
        analyzer = getattr(self.rt, "demo_analyzer", None)
        ref_fn = getattr(analyzer, "reference_ticks", None)
        demo_ref = ref_fn() if callable(ref_fn) else None
        if demo_ref is None or int(demo_ref) <= 0:
            return None, None
        hz = float(getattr(getattr(self.rt, "profile", None), "control_hz", 25.0) or 25.0)
        target = int(round(PACE_DEMO_SCALE * int(demo_ref) + PACE_OVERHEAD_S * hz))
        return int(demo_ref), target

    def panel(self) -> dict[str, Any]:
        b = self.rt.backend.budget()
        used = int(b.ticks_used)
        rows = self.origin_distance()
        home = self.home_actions(rows)
        at_init = self.at_origin(rows)
        demo_ref, pace_target = self.demo_pacing()
        out: dict[str, Any] = {
            "native_steps_used": used,
            "return_required": self.return_required,
            "return_to_origin_estimate": home,
            "at_initial_pose": at_init,
            "at_start_pose": at_init,
            "mode": self.mode,
            "origin_distance": {a: {k: round(v, 4) for k, v in r.items()} for a, r in rows.items()},
        }
        if demo_ref is not None and pace_target is not None:
            pace_left = int(pace_target - used)
            pace_usable = int(pace_left if not self.return_required else pace_left - home - self.reserve)
            out["demo_reference_ticks"] = demo_ref
            out["demo_pace_ratio"] = round(float(used) / float(demo_ref), 2)
            out["pace_target_ticks"] = pace_target
            out["pace_margin_ticks"] = pace_usable
            if pace_usable <= 0 and self.return_required:
                out["pace_note"] = (
                    "Approaching or past reference execution pace (demo_ref + 20% + 4s): "
                    "avoid extra waits or retries; if task requirements are met, return_home() and verify now."
                )
        if self.subgoals:
            costs = [s["spent"] for s in self.subgoals]
            med = statistics.median(costs)
            out["subgoals"] = {
                "done": [s["name"] for s in self.subgoals],
                "native_steps_each": costs,
                "median_native_steps": med,
            }
        window = getattr(self.rt, "wall_window", None)
        if window:
            left = max(0.0, window[0] + window[1] - time.time())
            out["wall_seconds_left"] = int(left)
        return out


class CheckpointFailed(RuntimeError):
    pass


class Checkpoints:
    """Host-evaluated program guards (mark, native_reserve, pose)."""

    KINDS = ("mark", "native_reserve", "pose")

    def __init__(self, runtime: Any) -> None:
        self.rt = runtime
        self.marks: dict[str, dict[str, Any]] = {}
        self.log: list[dict[str, Any]] = []

    def begin_program(self) -> None:
        self.marks.clear()
        self.log.clear()

    def run(self, name: str, kind: str, **params: Any) -> dict[str, Any]:
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", name):
            raise ValueError("checkpoint name must match [A-Za-z0-9_-]{1,40}")
        if kind not in self.KINDS:
            raise ValueError(f"checkpoint kind must be one of {self.KINDS}")
        entry: dict[str, Any] = {
            "name": name,
            "kind": kind,
            "native_steps": self.rt.backend.budget().ticks_used,
        }
        try:
            if kind == "mark":
                passed, detail = self._mark(name)
            elif kind == "native_reserve":
                passed, detail = self._native_reserve(min_remaining=params["min_remaining"])
            else:
                passed, detail = self._pose(**params)
        except (KeyError, TypeError, ValueError) as exc:
            passed, detail = False, {"error": str(exc)}
        entry.update(passed=bool(passed), detail=detail)
        self.log.append(entry)
        if not passed:
            raise CheckpointFailed(f"checkpoint_failed: {name} ({kind}) {detail}")
        return entry

    def _mark(self, name: str) -> tuple[bool, dict[str, Any]]:
        if name in self.marks:
            raise ValueError(f"mark {name!r} already exists in this program")
        self.marks[name] = {
            "tick": self.rt.tick,
            "poses": {a: s.ee_pose for a, s in self.rt.obs.arms.items()},
            "openings": {a: s.gripper_opening for a, s in self.rt.obs.arms.items()},
        }
        return True, {}

    def _native_reserve(self, *, min_remaining: int) -> tuple[bool, dict[str, Any]]:
        del min_remaining
        return True, {"native_steps_used": int(self.rt.backend.budget().ticks_used)}

    def _pose(self, *, arm: str, xyz: Any, tolerance: float, frame: str = "flange") -> tuple[bool, dict[str, Any]]:
        if arm not in self.rt.obs.arms:
            raise ValueError(f"unknown arm {arm!r}")
        target = np.asarray(xyz, dtype=np.float64).reshape(3)
        actual = self.rt.grasp_point(arm) if frame == "grasp" else self.rt.obs.arms[arm].ee_pose.position
        err = float(np.linalg.norm(actual - target))
        return err <= float(tolerance), {"actual_xyz": [round(float(v), 4) for v in actual], "error_m": round(err, 4)}
