"""Model-level gripper programs built from primitive environment steps.

The program is intentionally client-side; each individual command is sent through
``EnvironmentClient.step`` by the small backend adapter used by the caller. The
environment's ``motion_execution`` metadata selects one of two modes:

- ``stepwise`` (default): the program plans waypoints, checks tracking progress
  after every step and chooses when to stop.
- ``wholepath``: one move is one ``PathCommand`` that the environment preflights
  and runs without intermediate stops; arrival is checked once. Gripper-only
  actions hold every joint at its measured angle in one command.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
import math
from typing import Any

import numpy as np

from twin_rua.services.environment.client import EnvironmentRequestError
from twin_rua.services.environment.contracts import (
    GoalRegionRequest, ArmCommand, EnvironmentState, JointCommand, JointTarget, NativeCommand,
    PathCommand, Pose, PoseCommand, PreviewRequest, RequestRejected, StepReceipt, StepRequest,
)
from twin_rua.tools.gripper.contracts import (
    GripperRequest, HoldRequest, MotionParameters, MoveRequest, MoveTarget, PressRequest, motion_profiles,
)
from twin_rua.tools.gripper.pose import (
    pose_waypoint, quaternion, quaternion_distance, rotate_vector, rpy_to_quaternion, quaternion_to_rpy, vector,
)
from twin_rua.tools.gripper.opening import (
    JawStop, OpeningTracker, THIN_GAP_MARGIN_M, TRUE_EMPTY_MARGIN_M, _gap,
    closure_report, grip_report_enabled, opening_tracker, thin_grip_fix_enabled,
)

MOTION_EXECUTIONS = ("stepwise", "wholepath")
_EPS_M = 1e-6  # One micrometre for measured distance comparisons.
# Native reasons a refused whole path keeps as its stop reason; any other refusal is planning_rejected.
PATH_FAILURES = frozenset({"tracking_interrupted", "native_end"})


def _refusal_reason(receipt: StepReceipt) -> str:
    """A refused step that an operator must recover is not a planning rejection."""
    return "operator_recovery_required" if receipt.requires_operator_recovery else "planning_rejected"


def motion_execution(metadata) -> str:
    """The environment's declared motion mode; environments that declare none run stepwise."""
    mode = metadata.get("motion_execution", "stepwise")
    if mode not in MOTION_EXECUTIONS:
        raise ValueError(f"motion_execution must be one of {MOTION_EXECUTIONS}")
    return mode


def _report_closures(arms: dict, start: EnvironmentState, end: EnvironmentState, openings: dict, metadata,
                     *, use_jaw_settled: bool = True) -> None:
    """With RD_GRIP_REPORT on, add the measured closure outcome to each closing arm's feedback."""
    if not grip_report_enabled():
        return
    models = metadata.get("gripper_opening_models", {})
    for name, tracker in openings.items():
        if name in arms and (report := closure_report(
            start.arms[name], end.arms[name], tracker, models.get(name),
            jaw_velocity_settled=arms[name].get("jaw_velocity_settled") if use_jaw_settled else None,
        )):
            arms[name]["closure"] = report


def _update_hold_armed(hold_armed: dict[str, str] | None, end: EnvironmentState, grippers: dict[str, float | None], metadata, arms_fb: dict | None = None, native_steps: int = 0) -> None:
    if hold_armed is None or native_steps <= 0:
        return
    models = metadata.get("gripper_opening_models", {})
    for name, e_arm in end.arms.items():
        model = models.get(name)
        if not model:
            continue
        cmd_val, afb = grippers.get(name), (arms_fb or {}).get(name, {})
        closed, min_gap, g1 = float(model.get("closed_command", 0.0)), float(model.get("min_opening_m", 0.0008)), e_arm.metadata.get("gripper_opening_m")
        empty_margin = TRUE_EMPTY_MARGIN_M if thin_grip_fix_enabled() else 0.0012
        if (afb.get("wedged_zero_travel") or (cmd_val is not None and float(cmd_val) > closed + 0.01)
                or e_arm.gripper_command > closed + 0.01 or (g1 is not None and float(g1) <= min_gap + empty_margin)):
            hold_armed.pop(name, None)
        elif g1 is not None and float(g1) >= min_gap + 0.0032 and (cmd_val is not None or hold_armed.get(name) == "pending"):
            cout = (afb.get("closure") or {}).get("outcome")
            raw_app = e_arm.metadata.get("gripper_applied_target_opening_m")
            app = float(raw_app) if isinstance(raw_app, (int, float)) and not isinstance(raw_app, bool) else None
            settled = native_steps >= 5 or (app is not None and app <= min_gap + 0.002) or afb.get("jaw_velocity_settled")
            hold_armed[name] = "armed" if (cout != "still_closing" and settled) else hold_armed.get(name, "pending")


def _report_passive_slips(feedback: dict, start: EnvironmentState, end: EnvironmentState, targets: dict, metadata, hold_armed: dict[str, str] | None = None) -> None:
    """Flag arms whose closed jaws collapsed empty (passive object slip)."""
    models, slipped, arms_fb = metadata.get("gripper_opening_models", {}), [], (feedback.get("arms") or {})
    names = arms_fb if hold_armed is None else (k for k, v in hold_armed.items() if v == "armed")
    for name in sorted(names):
        model = models.get(name)
        if not model or name not in start.arms or name not in end.arms:
            continue
        t_grip = targets.get(name)
        closed_cmd, min_gap, s_arm, e_arm = float(model.get("closed_command", 0.0)), float(model.get("min_opening_m", 0.0008)), start.arms[name], end.arms[name]
        if (t_grip is not None and float(t_grip) > closed_cmd + 0.01) or s_arm.gripper_command > closed_cmd + 0.01 or e_arm.gripper_command > closed_cmd + 0.01:
            continue
        g0, g1 = s_arm.metadata.get("gripper_opening_m"), e_arm.metadata.get("gripper_opening_m")
        empty_margin = TRUE_EMPTY_MARGIN_M if thin_grip_fix_enabled() else 0.0012
        if g0 is not None and float(g0) <= min_gap + empty_margin:
            if hold_armed is not None: hold_armed.pop(name, None)
            continue
        if (hold_armed is not None or (g0 is not None and float(g0) >= min_gap + 0.0032)) and g1 is not None and float(g1) <= min_gap + empty_margin:
            if isinstance(arms_fb.get(name), dict): arms_fb[name]["slip_detected"] = True
            slipped.append(name)
            if hold_armed is not None: hold_armed.pop(name, None)
    if slipped:
        feedback["slip_detected_arms"] = slipped


def _report_move_grips(feedback: dict, start: EnvironmentState, end: EnvironmentState, targets, metadata, hold_armed, held_by=()) -> None:
    commands = {name: target.gripper for name, target in targets.items()}
    steps = feedback.get("executed_native_steps", 0)
    for name, before in start.arms.items():
        after, cmd = end.arms[name], before.gripper_command
        g0, g1 = _gap(before), _gap(after)
        t_gap = _gap(after, "gripper_target_opening_m")
        model = (metadata.get("gripper_opening_models") or {}).get(name) or {}
        min_gap = float(model.get("min_opening_m", .0008))
        if (steps > 0 and name not in held_by and name not in (hold_armed or {})
                and after.gripper_command >= max(.40, cmd)
                and g1 is not None and t_gap is not None and t_gap >= min_gap + .025):
            app_gap = _gap(after, "gripper_applied_target_opening_m")
            # A slew-limited drive target can follow a jaw forced shut under an open command.
            compressed = (g0 is not None and g0 - g1 >= .005 - _EPS_M
                          and t_gap - g1 >= .005 - _EPS_M)
            stalled_narrow = (
                t_gap - g1 >= .010 - 1e-12 and (cmd >= .40 or steps >= 2)
                and (g0 is None or (g1 - g0 < .001 - _EPS_M if cmd >= .40 else g1 <= g0))
                and (app_gap is None or app_gap >= t_gap - .004 or app_gap - g1 >= .008 - 1e-12)
            )
            if compressed or stalled_narrow:
                feedback.setdefault("jaw_obstruction_warnings", {})[name] = dict(
                    measured_opening_m=round(g1, 4),
                    target_opening_m=round(t_gap, 4),
                    compression_mm=round((t_gap - g1) * 1000.0, 1),
                    advice="Open jaws appear physically obstructed. Lift, back out, or rotate wrist yaw before opening further.",
                )
        if cmd >= .15 or after.gripper_command != cmd or commands.get(name) not in (None, cmd):
            continue
        if g0 is None or g1 is None or (g0 < .004 and name not in held_by):
            continue
        if abs(g1 - g0) + 1e-12 >= .0019:
            feedback.setdefault("grip_gap_drift_warnings", {})[name] = dict(
                before_mm=round(g0 * 1000, 2), after_mm=round(g1 * 1000, 2),
                advice="Verify hold before carry. If slipping, regrasp at a more stable point or angle.")
    _report_passive_slips(feedback, start, end, commands, metadata, hold_armed)
    _update_hold_armed(hold_armed, end, commands, metadata, feedback["arms"], feedback["executed_native_steps"])


def _settled(opening) -> dict:
    """One whole-path command is over when its receipt returns, so an opening short of its target missed it."""
    feedback = opening.feedback()
    if feedback["opening_status"] == "pending":
        feedback["opening_status"] = "not_reached"
    return feedback


class PoseTracker:
    """Per-arm tracking; the executor alone advances the complete world."""

    def __init__(
        self, *, initial_pose, target_xyz, target_quaternion, gripper: float,
        rotation_radius_m: float, profile: MotionParameters,
    ) -> None:
        self.previous = vector(initial_pose, 7, "initial_pose")
        self.target_xyz = vector(target_xyz, 3, "xyz")
        self.target_quaternion = quaternion(target_quaternion)
        self.execution_xyz = self.target_xyz.copy()
        self.execution_quaternion = self.target_quaternion.copy()
        self.gripper = gripper
        self.rotation_radius_m = rotation_radius_m
        self.profile = profile
        self.position_errors: list[float] = []
        self.orientation_errors: list[float] = []
        self.prior_score = self.position_error + .1 * self.orientation_error
        self.worsening = 0
        self.hold_pose: np.ndarray | None = None

    def position(self, pose) -> np.ndarray:
        return np.asarray(pose[:3], dtype=float)

    @property
    def position_error(self) -> float:
        return float(np.linalg.norm(self.position(self.previous) - self.target_xyz))

    @property
    def orientation_error(self) -> float:
        return quaternion_distance(self.previous[3:], self.target_quaternion)

    @property
    def reached(self) -> bool:
        return (self.position_error <= self.profile.position_tolerance_m
                and self.orientation_error <= self.profile.orientation_tolerance_rad)

    def set_execution_goal(self, pose: Pose) -> None:
        xyz, orientation = vector(pose.position, 3, "execution_goal"), quaternion(pose.quaternion)
        if (np.linalg.norm(xyz - self.target_xyz) > self.profile.position_tolerance_m
                or quaternion_distance(orientation, self.target_quaternion) > self.profile.orientation_tolerance_rad):
            raise RequestRejected("Recovered goal exceeds the original target tolerance")
        self.execution_xyz, self.execution_quaternion = xyz, orientation
        self.position_errors.clear()
        self.orientation_errors.clear()
        self.prior_score = (np.linalg.norm(self.previous[:3] - xyz)
                            + .1 * quaternion_distance(self.previous[3:], orientation))
        self.worsening = 0
        self.hold_pose = None

    def waypoint(self) -> np.ndarray:
        xyz = self.execution_xyz if self.hold_pose is None else self.position(self.hold_pose)
        orientation = self.execution_quaternion if self.hold_pose is None else self.hold_pose[3:]
        return pose_waypoint(
            self.previous, xyz, orientation, max_step_m=self.profile.max_step_m,
            rotation_radius_m=self.rotation_radius_m,
        )

    def update(self, actual) -> tuple[str, dict] | None:
        self.previous = vector(actual, 7, "actual_pose")
        # Progress follows the execution goal; acceptance always uses the original goal.
        position_error = float(np.linalg.norm(self.previous[:3] - self.execution_xyz))
        orientation_error = quaternion_distance(self.previous[3:], self.execution_quaternion)
        self.position_errors.append(position_error)
        self.orientation_errors.append(orientation_error)
        score = position_error + .1 * orientation_error
        if self.reached:
            self.prior_score, self.worsening = score, 0
            if self.hold_pose is None:
                self.hold_pose = self.previous.copy()
            return None
        self.worsening = self.worsening + 1 if score > self.prior_score + .01 else 0
        if self.worsening >= 2:
            return "diverging", {
                "previous_score": self.prior_score, "current_score": score,
                "orientation_weight": .1, "score_increase_threshold": .01,
                "consecutive_increases": self.worsening,
            }
        self.prior_score = score
        position_threshold = self.profile.position_tolerance_m * .1
        orientation_threshold = self.profile.orientation_tolerance_rad * .1
        if (len(self.position_errors) >= 4
                and self.position_errors[-4] - min(self.position_errors[-3:]) <= position_threshold
                and self.orientation_errors[-4] - min(self.orientation_errors[-3:]) <= orientation_threshold):
            return "stalled", {
                "window_steps": 4,
                "position_improvement_m": self.position_errors[-4] - min(self.position_errors[-3:]),
                "orientation_improvement_rad": self.orientation_errors[-4] - min(self.orientation_errors[-3:]),
                "position_improvement_threshold_m": position_threshold,
                "orientation_improvement_threshold_rad": orientation_threshold,
            }
        return None

    def feedback(self) -> dict:
        return {
            "target_pose": [*self.target_xyz.tolist(), *quaternion_to_rpy(self.target_quaternion).tolist()],
            "actual_pose": [*self.position(self.previous).tolist(), *quaternion_to_rpy(self.previous[3:]).tolist()],
            "target_position": self.target_xyz.tolist(), "target_quaternion": self.target_quaternion.tolist(),
            "actual_position": self.position(self.previous).tolist(), "actual_quaternion": self.previous[3:].tolist(),
            "position_error_m": self.position_error, "orientation_error_rad": self.orientation_error,
            "position_tolerance_m": self.profile.position_tolerance_m,
            "orientation_tolerance_rad": self.profile.orientation_tolerance_rad,
            "pose_reached": self.reached,
            "execution_target_position": self.execution_xyz.tolist(),
            "execution_target_quaternion": self.execution_quaternion.tolist(),
        }


def _pose_values(pose: Pose) -> np.ndarray:
    return np.array([*pose.position, *pose.quaternion], dtype=float)


def _pose(values) -> Pose:
    return Pose(position=tuple(values[:3]), quaternion=tuple(values[3:]))


def _rejection_evidence(diagnostics: dict) -> dict:
    """Keep the failed planning evidence; full diagnostics live in primitive receipts."""
    evidence = {key: diagnostics[key] for key in ("reason", "arm", "solver", "message", "inter_arm", "self_collision") if key in diagnostics}
    # Primitive joint guards wrap all clearance failures in the inter-arm envelope.
    if evidence.get("reason") == "inter_arm_collision" and (hit := (evidence.get("inter_arm") or {}).get("self_collision")):
        evidence.pop("inter_arm")
        evidence.update(reason="self_collision", self_collision=hit)
    arms = {
        name: {key: item[key] for key in (
            "ik_status", "max_joint_delta_rad", "joint_delta_limit_rad", "exceeded_joint_indices", "recovery",
        ) if key in item}
        for name, item in diagnostics.get("arms", {}).items()
        if "arm" not in diagnostics or name == diagnostics["arm"]
    }
    if arms:
        evidence["arms"] = arms
    return evidence


def _classify_resistance_axis(vec: np.ndarray) -> tuple[str, list[float]]:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-9 or not np.isfinite(vec).all():
        return "none", [0.0, 0.0, 0.0]
    u = vec / norm
    idx = int(np.argmax(np.abs(u)))
    labels = ("x", "y", "z")
    if abs(float(u[idx])) >= 0.70:
        sign = "+" if u[idx] >= 0.0 else "-"
        return f"{sign}{labels[idx]}", [round(float(v), 3) for v in u]
    order = np.argsort(np.abs(u))[::-1]
    parts = [f"{'+' if u[i] >= 0.0 else '-'}{labels[i]}" for i in order[:2] if abs(float(u[i])) >= 0.25]
    return ("/".join(parts) if parts else "diagonal"), [round(float(v), 3) for v in u]


def _annotate_motion_residuals(feedback: dict, targets: dict, state: EnvironmentState,
                               receipt: StepReceipt | None = None) -> None:
    """Attach structured per-arm execution residuals, confirmed contact resistance axis, and motion_outcome."""
    arms_fb = feedback.get("arms")
    if not isinstance(arms_fb, dict):
        return
    plan = feedback.get("plan") if isinstance(feedback.get("plan"), dict) else {}
    diag = (
        receipt.diagnostics
        if receipt is not None and isinstance(getattr(receipt, "diagnostics", None), dict)
        else {}
    )
    sat = plan.get("saturated_joints") or diag.get("saturated_joints")
    sat_arms = {k for k, v in sat.items() if v} if isinstance(sat, dict) else set()
    has_sat = bool(sat_arms)
    confirmed_stall = bool(
        feedback.get("stop_reason") == "contact_stall"
        or plan.get("endpoint_tracking") == "stalled"
        or diag.get("endpoint_tracking") == "stalled"
    )
    not_reached = feedback.get("pose_reached") is False or feedback.get("stop_reason") in (
        "contact_stall", "target_not_reached", "max_steps",
    )
    nonsat_stalled_arm = False
    for name, report in arms_fb.items():
        if not isinstance(report, dict) or name not in targets or name not in state.arms:
            continue
        try:
            tgt_xyz = np.asarray(targets[name].pose[:3], dtype=float)
            act_xyz = np.asarray(state.arms[name].control_pose.position, dtype=float)
            lag_vec = tgt_xyz - act_xyz
            off_m = float(np.linalg.norm(lag_vec)) if np.isfinite(lag_vec).all() else None
        except (TypeError, ValueError):
            lag_vec = np.zeros(3, dtype=float)
            off_m = None
        if off_m is not None:
            report["off_target_m"] = round(off_m, 4)
        ori_err = report.get("orientation_error_rad")
        if isinstance(ori_err, (int, float)) and not isinstance(ori_err, bool) and math.isfinite(float(ori_err)):
            report["off_target_deg"] = round(math.degrees(float(ori_err)), 2)
        arm_sat = name in sat_arms
        arm_stalled = bool(
            confirmed_stall
            and not arm_sat
            and (len(targets) == 1 or report.get("endpoint_tracking") == "stalled")
        )
        if not_reached and off_m is not None and off_m >= 0.004:
            axis_label, axis_vec = _classify_resistance_axis(lag_vec)
            report["residual_axis"] = axis_label
            report["residual_vector_world"] = axis_vec
            report["off_target_vector_m"] = [round(float(v), 4) for v in lag_vec]
            if arm_stalled:
                report["resistance_axis"] = axis_label
                report["resistance_vector_world"] = axis_vec
                nonsat_stalled_arm = True

    stop_reason = str(feedback.get("stop_reason") or "")
    if feedback.get("slip_detected_arms"):
        outcome = "grip_dropped"
    elif feedback.get("grip_gap_drift_warnings") or feedback.get("grasp_slip_warning"):
        outcome = "grip_shifted"
    elif (stop_reason == "planning_rejected"
          and feedback.get("no_execution", True)
          and not feedback.get("executed_native_steps")):
        outcome = "planning_rejected"
    elif has_sat and not_reached and not nonsat_stalled_arm:
        outcome = "joint_saturated"
    elif confirmed_stall and not_reached:
        outcome = "contact_blocked"
    elif feedback.get("targets_reached") is True or (
        feedback.get("pose_reached") is True and stop_reason in ("pose_reached", "targets_reached")
    ):
        outcome = "reached"
    elif stop_reason == "max_steps":
        outcome = "step_budget_partial"
    else:
        outcome = "partial"
    feedback["motion_outcome"] = outcome


class MotionExecutor:
    """Run one bounded model action against a primitive-step backend."""

    def __init__(self, backend: Any, on_step: Callable[[EnvironmentState], None] | None = None, *,
                 hold_armed: dict[str, str] | None = None, twin=None) -> None:
        self.backend = backend
        self.on_step = on_step
        self.arms = {arm.name: arm for arm in backend.description.arms}
        self._hold_armed = hold_armed
        self._rows = dict(getattr(twin, 'rows', {}))
        self._held_by = {row.get('held_by') for row in self._rows.values() if not row.get('merged_into')}
        self._robot = getattr(twin, 'robot', None)

    def _grasp_feedback(self, feedback, start, targets=None):
        if not self._rows:
            return
        from twin_rua.services.twin.grasp import grasp_advice
        for name, report in feedback['arms'].items():
            arm = start.arms[name]
            if targets is None:
                cp = arm.control_pose
                pose = [*cp.position, *quaternion_to_rpy(cp.quaternion)]
            else:
                target = targets[name]
                if (arm.gripper_command if target.gripper is None else target.gripper) < .15:
                    continue
                pose = target.pose
            if warning := grasp_advice(self._rows, pose, name, self._robot):
                report['grasp_stability_warning'] = warning

    def _participants(self, names: list[str]) -> list[str]:
        if not names or len(names) != len(set(names)) or not set(names) <= self.arms.keys():
            raise RequestRejected("arms must name distinct supported arms")
        return [name for name in self.arms if name in names]

    def _state(self) -> EnvironmentState:
        state = self.backend.read_state()
        if set(state.arms) != set(self.arms):
            raise RuntimeError("Environment state does not match its arm description")
        return state

    def _held(self, state: EnvironmentState) -> dict[str, ArmCommand]:
        return {
            name: ArmCommand(pose=arm.control_pose, gripper=arm.gripper_command)
            for name, arm in state.arms.items()
        }

    @staticmethod
    def _held_joints(state: EnvironmentState, grippers: dict[str, float] | None = None) -> dict[str, JointTarget]:
        """Every arm at its measured joints; only the named grippers change."""
        grippers = grippers or {}
        return {name: JointTarget(joints=list(arm.joints), gripper=grippers.get(name, arm.gripper_command))
                for name, arm in state.arms.items()}

    @property
    def wholepath(self) -> bool:
        return motion_execution(self.backend.description.metadata) == "wholepath"

    def _path_outcome(self, receipt: StepReceipt) -> tuple[str | None, dict | None]:
        """The stop reason and evidence of a refused or truncated whole path, or (None, None)."""
        native = receipt.diagnostics.get("reason")
        if receipt.state.ended:
            return "native_end", _rejection_evidence(receipt.diagnostics)
        if not receipt.accepted:
            reason = native if native in PATH_FAILURES and not receipt.requires_operator_recovery else _refusal_reason(receipt)
            return reason, _rejection_evidence(receipt.diagnostics)
        if native == "reachable_prefix":
            return "reachable_prefix", _rejection_evidence(receipt.diagnostics)
        return None, None

    def _advance(self, command) -> StepReceipt:
        if isinstance(command, PathCommand):
            receipt = self.backend.step_path(command)
        elif isinstance(command, PoseCommand):
            receipt = self.backend.step_pose(command)
        elif isinstance(command, JointCommand):
            receipt = self.backend.step_joints(command)
        elif isinstance(command, NativeCommand):
            receipt = self.backend.step_native(command)
        else:
            raise TypeError("Unsupported control command")
        if receipt.accepted and self.on_step is not None:
            self.on_step(receipt.state)
        return receipt

    def _motion(self, before: EnvironmentState, after: EnvironmentState, active: set[str]) -> tuple[dict, list[str]]:
        motions, unsafe = {}, []
        for name in self.arms:
            old = _pose_values(before.arms[name].control_pose)
            new = _pose_values(after.arms[name].control_pose)
            moved = float(np.linalg.norm(new[:3] - old[:3]))
            rotated = quaternion_distance(new[3:], old[3:])
            motions[name] = {"translation_m": moved, "rotation_rad": rotated}
            translation_limit, rotation_limit = (.2, .8) if name in active else (.05, .25)
            if moved > translation_limit or rotated > rotation_limit:
                unsafe.append(name)
        return motions, unsafe

    def move(self, request: MoveRequest) -> dict:
        if self.wholepath or self.backend.description.metadata.get("safe_path_preview"):
            return self._move_wholepath(request)
        targets = {target.arm: target for target in request.targets}
        participants = self._participants([target.arm for target in request.targets])
        start = state = self._state()
        metadata = self.backend.description.metadata
        profile = request.parameters(motion_profiles(metadata.get("motion_profiles")))
        trackers, openings = {}, {}
        for name in participants:
            target, arm = targets[name], state.arms[name]
            trackers[name] = PoseTracker(
                initial_pose=_pose_values(arm.control_pose), target_xyz=target.pose[:3],
                target_quaternion=rpy_to_quaternion(target.pose[3:]),
                gripper=arm.gripper_command if target.gripper is None else target.gripper,
                rotation_radius_m=self.arms[name].rotation_radius_m, profile=profile,
            )
            if target.gripper is not None and (tracker := opening_tracker(target.gripper, name, metadata)):
                openings[name] = tracker
                openings[name].update(arm)
        models = metadata.get("gripper_opening_models", {})
        jaw_stops = {
            name: JawStop(models[name], target_command=targets[name].gripper, target_opening_m=openings[name].target_m)
            for name in openings
            if name in models and isinstance(openings[name], OpeningTracker)
        }
        executed = 0
        no_execution = True
        reason, evidence = "max_steps", None
        recovery_attempted, goal_recovery = False, None
        ik_statistics = Counter()
        step_jaw_warnings: dict[str, dict] = {}
        while executed < request.max_steps:
            if state.ended:
                reason = "native_end"
                break
            command_arms = self._held(start)
            waypoints = {name: tracker.waypoint() for name, tracker in trackers.items()}
            command_arms.update({
                name: ArmCommand(pose=_pose(waypoint), gripper=trackers[name].gripper)
                for name, waypoint in waypoints.items()
            })
            receipt = self._advance(PoseCommand(arms=command_arms))
            if (receipt.accepted or receipt.execution_outcome in {"partial", "unknown"}
                    or getattr(receipt.state, "native_steps", 0) > getattr(state, "native_steps", 0)):
                no_execution = False
            for arm in receipt.diagnostics.get("arms", {}).values():
                ik_statistics.update(arm.get("recovery", {}).get("stats", {}))
            if not receipt.accepted:
                reason, evidence = _refusal_reason(receipt), _rejection_evidence(receipt.diagnostics)
                prev_refusal_state = state
                motion, unsafe = self._motion(state, receipt.state, set(participants))
                state = receipt.state
                refusal_ticks = getattr(state, "native_steps", 0) - getattr(prev_refusal_state, "native_steps", 0)
                if refusal_ticks > 0:
                    step_fb = {"arms": {}, "executed_native_steps": refusal_ticks}
                    _report_move_grips(step_fb, prev_refusal_state, state, targets, metadata, None, self._held_by)
                    for w_arm, w_info in (step_fb.get("jaw_obstruction_warnings") or {}).items():
                        step_jaw_warnings[w_arm] = w_info
                # Rejection advances no command, but pooled physics may change observations.
                # Refresh measurements without counting an attempt as tracking progress.
                for name, tracker in trackers.items():
                    tracker.previous = _pose_values(state.arms[name].control_pose)
                for name, opening in openings.items():
                    opening.update(state.arms[name], advanced=False)
                if state.ended:
                    reason = "native_end"
                    break
                if unsafe:
                    reason, evidence = "unsafe_motion", {"arms": motion, "unsafe_arms": unsafe,
                                                        "rejection": evidence}
                    break
                failed_arm = receipt.diagnostics.get("arm")
                if (not recovery_attempted and failed_arm in trackers
                        and not receipt.requires_operator_recovery
                        and receipt.execution_outcome in (None, "none")
                        and refusal_ticks == 0
                        and receipt.diagnostics.get("reason") in {"ik_failed", "joint_jump_rejected", "ik_candidate_rejected"}
                        and self.backend.description.metadata.get("goal_region_search")):
                    recovery_attempted = True
                    tracker = trackers[failed_arm]
                    recovered = self.backend.solve_goal_region(GoalRegionRequest(
                        arm=failed_arm, goal=_pose(np.r_[tracker.target_xyz, tracker.target_quaternion]),
                        position_tolerance_m=profile.position_tolerance_m,
                        orientation_tolerance_rad=profile.orientation_tolerance_rad,
                        expected_state_version=state.state_version,
                    ))
                    goal_recovery = {"arm": failed_arm, "trigger": evidence,
                                     **recovered.model_dump(mode="json")}
                    if recovered.state_version != state.state_version:
                        raise RequestRejected("Recovered goal is based on a stale state")
                    if recovered.found:
                        tracker.set_execution_goal(recovered.pose)
                        reason, evidence = "max_steps", None
                        continue
                break
            prev_state = state
            motion, unsafe = self._motion(state, receipt.state, set(participants))
            state = receipt.state
            executed += 1
            step_ticks = getattr(state, "native_steps", executed) - getattr(prev_state, "native_steps", max(0, executed - 1))
            if step_ticks > 0:
                step_fb = {"arms": {}, "executed_native_steps": step_ticks}
                _report_move_grips(step_fb, prev_state, state, targets, metadata, None, self._held_by)
                for w_arm, w_info in (step_fb.get("jaw_obstruction_warnings") or {}).items():
                    step_jaw_warnings[w_arm] = w_info
            for name, js in jaw_stops.items():
                if name in prev_state.arms and name in state.arms:
                    js.observe(prev_state.arms[name], state.arms[name],
                               ticks=max(1, state.native_steps - prev_state.native_steps))
            failures = {}
            for name, tracker in trackers.items():
                failure = tracker.update(_pose_values(state.arms[name].control_pose))
                if failure is not None:
                    failures[name] = {"stop_reason": failure[0], **failure[1]}
            for name, opening in openings.items():
                opening.update(state.arms[name])
            if state.ended:
                reason = "native_end"
                break
            if unsafe:
                reason, evidence = "unsafe_motion", {"arms": motion, "unsafe_arms": unsafe}
                break
            if all(tracker.reached for tracker in trackers.values()):
                thin_pending = (
                    thin_grip_fix_enabled()
                    and any(
                        name in jaw_stops
                        and ((sg := _gap(start.arms[name])) is None or openings[name].target_m < sg - openings[name].tolerance_m)
                        and openings[name].target_m <= float(models[name]["min_opening_m"]) + THIN_GAP_MARGIN_M
                        and openings[name].actual_m is not None
                        and openings[name].actual_m > float(models[name]["min_opening_m"]) + TRUE_EMPTY_MARGIN_M
                        and not jaw_stops[name].settled
                        for name in openings
                        if isinstance(openings[name], OpeningTracker)
                    )
                )
                if not thin_pending and all(opening.reached is True for opening in openings.values()):
                    reason = "targets_reached" if openings else "pose_reached"
                    break
                if any(opening.reached is None for opening in openings.values()):
                    reason = "opening_unavailable"
                    break
                if not thin_pending and any(opening.stalled for opening in openings.values()):
                    reason = "opening_stalled"
                    evidence = {"arms": {name: opening.feedback() for name, opening in openings.items()}}
                    break
            if failures:
                name = next(iter(failures))
                reason = failures[name]["stop_reason"]
                evidence = {"arm": name, **failures[name], "failures": failures}
                break
        pose_reached = all(tracker.reached for tracker in trackers.values())
        opening_results = [opening.reached for opening in openings.values()]
        unmeasured = any(target.gripper is not None and name not in openings for name, target in targets.items())
        targets_reached = (False if not pose_reached or False in opening_results else
                           None if unmeasured or None in opening_results else True)
        native_steps = getattr(state, "native_steps", executed) - getattr(start, "native_steps", 0)
        feedback = {
            "targets_reached": targets_reached, "goal_recovery": goal_recovery,
            "ik_statistics": dict(ik_statistics) if ik_statistics else None,
            "control_frames": {name: self.arms[name].control_frame for name in participants},
            "profile": request.profile,
            "arms": {name: {**tracker.feedback(), "target_gripper": tracker.gripper,
                            "actual_gripper": state.arms[name].gripper,
                            "gripper_command_submitted": executed > 0 or native_steps > 0,
                            **(openings[name].feedback() if name in openings else
                               {"opening_reached": None, "opening_status": "not_requested" if targets[name].gripper is None else "unavailable"})}
                     for name, tracker in trackers.items()},
            "steps_executed": executed, "requested_max_steps": request.max_steps,
            "executed_native_steps": native_steps,
            "pose_reached": all(tracker.reached for tracker in trackers.values()),
            "stop_reason": reason, "stop_evidence": evidence, "no_execution": no_execution,
        }
        if executed > 0:
            thin_fix = thin_grip_fix_enabled()
            for name, js in jaw_stops.items():
                tracker = openings[name]
                if name in feedback["arms"] and tracker.actual_m is not None:
                    min_m = float(models[name]["min_opening_m"])
                    s_gap = _gap(start.arms[name])
                    closing = s_gap is None or tracker.target_m < s_gap - tracker.tolerance_m
                    thin_unsettled = (
                        thin_fix
                        and closing
                        and tracker.target_m <= min_m + THIN_GAP_MARGIN_M
                        and tracker.actual_m > min_m + TRUE_EMPTY_MARGIN_M
                        and not js.settled
                    )
                    if js.settled or tracker.reached is False or thin_unsettled:
                        feedback["arms"][name]["jaw_velocity_settled"] = js.settled
                    if thin_unsettled:
                        feedback["arms"][name]["opening_reached"] = False
                        feedback["arms"][name]["opening_status"] = "pending"
                        feedback["targets_reached"] = False
        _report_closures(feedback["arms"], start, state, openings, metadata)
        if native_steps > 0:
            _report_move_grips(feedback, start, state, targets, metadata, self._hold_armed, self._held_by)
            if step_jaw_warnings:
                merged = feedback.setdefault("jaw_obstruction_warnings", {})
                for w_arm, w_info in step_jaw_warnings.items():
                    merged.setdefault(w_arm, w_info)
            self._grasp_feedback(feedback, start, targets)
            _annotate_motion_residuals(feedback, targets, state)
        else:
            feedback["motion_outcome"] = "planning_rejected" if reason == "planning_rejected" and no_execution else "partial"
        return feedback

    @classmethod
    def home_command(cls, state: EnvironmentState, max_steps: int, *, arm: str | None = None,
                     initial_arms=None) -> PathCommand:
        targets = cls._held_joints(state)
        if initial_arms is not None:
            for name in targets if arm is None else [arm]:
                targets[name].joints = list(initial_arms[name].joints)
        return PathCommand(arms=targets, return_to_initial=True, max_segments=min(max_steps, 64), segment_m=.03)

    def return_to_initial(self, max_steps: int, *, stage: PathCommand | None = None, initial_arms=None) -> dict:
        start = self._state()
        result = self._advance(stage or self.home_command(start, max_steps, initial_arms=initial_arms))
        mid_state = result.state
        steps_first = mid_state.native_steps - start.native_steps
        remaining = max_steps - steps_first
        uncertain_exec = result.execution_outcome in {"partial", "unknown"}
        followed_up = False
        if (stage is None and steps_first > 0 and remaining > 0 and result.accepted and not mid_state.ended
                and not result.diagnostics.get("home_reached", False)):
            prev_reply = getattr(self.backend, "last_reply", None)
            follow_up = self._advance(self.home_command(mid_state, remaining, initial_arms=initial_arms))
            if (not follow_up.accepted
                    and not follow_up.requires_operator_recovery
                    and follow_up.execution_outcome in (None, "none")
                    and follow_up.state.native_steps == mid_state.native_steps
                    and follow_up.diagnostics.get("reason") == "step_limit"):
                if prev_reply is not None and hasattr(self.backend, "last_reply"):
                    self.backend.last_reply = prev_reply
            else:
                result = follow_up
                followed_up = True
                if follow_up.execution_outcome in {"partial", "unknown"}:
                    uncertain_exec = True
        reason, evidence = self._path_outcome(result)
        steps = result.state.native_steps - start.native_steps
        reached = result.accepted and result.diagnostics.get("home_reached", False)
        if stage is not None:
            from twin_rua.tools.gripper.homing import away_from_home
            reached = result.accepted and not away_from_home(result.state.arms, initial_arms)
        feedback = {"execution": "joint_home", "home_reached": reached, "targets_reached": reached,
                    "executed_native_steps": steps, "requested_max_steps": max_steps,
                    "stop_reason": reason or ("initial_joints_reached" if reached else "initial_joints_not_reached"),
                    "stop_evidence": evidence, "plan": result.diagnostics,
                    "no_execution": steps == 0 and not uncertain_exec}
        if steps > 0:
            feedback["arms"] = {}
            mid_warnings = {}
            if followed_up and steps_first > 0:
                stage1_fb = {"arms": {}, "executed_native_steps": steps_first}
                _report_move_grips(stage1_fb, start, mid_state, {}, self.backend.description.metadata,
                                   None, self._held_by)
                mid_warnings = stage1_fb.get("jaw_obstruction_warnings") or {}
            _report_move_grips(feedback, start, result.state, {}, self.backend.description.metadata,
                               self._hold_armed, self._held_by)
            if mid_warnings:
                merged = feedback.setdefault("jaw_obstruction_warnings", {})
                for arm_name, warn in mid_warnings.items():
                    merged.setdefault(arm_name, warn)
        return feedback

    def path_command(self, request: MoveRequest, state: EnvironmentState, *, arms=None) -> PathCommand:
        profile = request.parameters(motion_profiles(self.backend.description.metadata.get("motion_profiles")))
        if arms is None:
            self._participants([target.arm for target in request.targets])
            arms = self._held_joints(state)
            for target in request.targets:
                gripper = state.arms[target.arm].gripper_command if target.gripper is None else target.gripper
                arms[target.arm] = ArmCommand(pose=_pose(np.r_[target.pose[:3], rpy_to_quaternion(target.pose[3:])]),
                                              gripper=gripper)
        return PathCommand(arms=arms, max_segments=request.max_steps, segment_m=profile.max_step_m,
                           position_tolerance_m=profile.position_tolerance_m,
                           orientation_tolerance_rad=profile.orientation_tolerance_rad)

    def _move_wholepath(self, request: MoveRequest) -> dict:
        """One preflighted path for every arm; the environment monitors it, the program checks arrival once."""
        metadata = self.backend.description.metadata
        targets = {target.arm: target for target in request.targets}
        participants = self._participants([target.arm for target in request.targets])
        start = self._state()
        profile = request.parameters(motion_profiles(metadata.get("motion_profiles")))
        trackers, openings = {}, {}
        for name in participants:
            target, arm = targets[name], start.arms[name]
            trackers[name] = PoseTracker(
                initial_pose=_pose_values(arm.control_pose), target_xyz=target.pose[:3],
                target_quaternion=rpy_to_quaternion(target.pose[3:]),
                gripper=arm.gripper_command if target.gripper is None else target.gripper,
                rotation_radius_m=self.arms[name].rotation_radius_m, profile=profile)
            if target.gripper is not None and (opening := opening_tracker(target.gripper, name, metadata)):
                openings[name] = opening
                opening.update(arm)
        # Only retry a preflight step limit when no native period was dispatched.
        arms: dict[str, ArmCommand | JointTarget] = dict(self._held_joints(start))
        arms.update({name: ArmCommand(pose=_pose(np.r_[tracker.target_xyz, tracker.target_quaternion]),
                                      gripper=tracker.gripper) for name, tracker in trackers.items()})
        cmd = self.path_command(request, start, arms=arms)
        receipt = self._advance(cmd)
        if (not receipt.accepted and 24 <= request.max_steps < 36
                and receipt.diagnostics.get("reason") == "step_limit"
                and receipt.state.native_steps == start.native_steps):
            receipt = self._advance(cmd.model_copy(update={"max_segments": 36}))
        state = receipt.state
        for name, tracker in trackers.items():
            tracker.update(_pose_values(state.arms[name].control_pose))
        for name, opening in openings.items():
            opening.update(state.arms[name], advanced=receipt.accepted)
        reason, evidence = self._path_outcome(receipt)
        pose_reached = reason is None and all(tracker.reached for tracker in trackers.values())
        opening_results = [opening.reached for opening in openings.values()]
        unmeasured = any(target.gripper is not None and name not in openings for name, target in targets.items())
        targets_reached = (False if not pose_reached or False in opening_results else
                           None if unmeasured or None in opening_results else True)
        if reason is None:
            reason = ("targets_reached" if openings and targets_reached else
                      "pose_reached" if pose_reached else "target_not_reached")
        steps = getattr(state, "native_steps", int(receipt.accepted)) - getattr(start, "native_steps", 0)
        no_execution = steps == 0 and receipt.execution_outcome not in {"partial", "unknown"}
        feedback = {
            "execution": "wholepath", "targets_reached": targets_reached,
            **({"plan": {key: value for key, value in receipt.diagnostics.items()
                         if key not in ("endpoint_settling_audit", "gripper_settle")}} if metadata.get("safe_path_preview") else {}),
            "hold_reports": receipt.diagnostics.get("hold_reports", {}),
            "control_frames": {name: self.arms[name].control_frame for name in participants},
            "profile": request.profile,
            "arms": {name: {**tracker.feedback(), "target_gripper": tracker.gripper,
                            "actual_gripper": state.arms[name].gripper, "gripper_command_submitted": steps > 0,
                            **(_settled(openings[name]) if name in openings else
                               {"opening_reached": None, "opening_status":
                                "not_requested" if targets[name].gripper is None else "unavailable"})}
                     for name, tracker in trackers.items()},
            "steps_executed": int(receipt.accepted), "requested_max_steps": request.max_steps,
            "executed_native_steps": steps, "pose_reached": pose_reached,
            "stop_reason": reason, "stop_evidence": evidence, "no_execution": no_execution,
        }
        models = metadata.get("gripper_opening_models", {})
        thin_fix = thin_grip_fix_enabled()
        for name, tracker in openings.items():
            if (name not in feedback["arms"] or not isinstance(tracker, OpeningTracker)
                    or tracker.actual_m is None or steps <= 0):
                continue
            ginfo = (receipt.diagnostics.get("gripper_settle") or {}).get(name)
            model = models.get(name)
            min_m = float(model["min_opening_m"]) if model else 0.0
            if isinstance(ginfo, dict) and ginfo.get("jaw_velocity_settled") is not None:
                settled_val = bool(ginfo["jaw_velocity_settled"])
                s_gap = _gap(start.arms[name])
                closing = s_gap is None or tracker.target_m < s_gap - tracker.tolerance_m
                thin_unsettled = (
                    thin_fix
                    and closing
                    and tracker.target_m <= min_m + THIN_GAP_MARGIN_M
                    and tracker.actual_m > min_m + TRUE_EMPTY_MARGIN_M
                    and not settled_val
                )
                if settled_val or tracker.reached is False or thin_unsettled:
                    feedback["arms"][name]["jaw_velocity_settled"] = settled_val
                if thin_unsettled:
                    feedback["arms"][name]["opening_reached"] = False
                    feedback["arms"][name]["opening_status"] = "not_reached"
                    feedback["targets_reached"] = False
                    if feedback["stop_reason"] == "targets_reached":
                        feedback["stop_reason"] = "pose_reached" if pose_reached else "target_not_reached"
            elif tracker.reached is False:
                s_gap, e_gap = _gap(start.arms[name]), _gap(state.arms[name])
                if (s_gap is not None and e_gap is not None
                        and tracker.target_m < s_gap - tracker.tolerance_m
                        and steps <= 4 and (s_gap - e_gap) > 0.001 * steps):
                    feedback["arms"][name]["jaw_velocity_settled"] = False
        _report_closures(feedback["arms"], start, state, openings, metadata)
        if stagnation := receipt.diagnostics.get("phase_stagnation"):
            feedback["phase_stagnation"] = stagnation
        if steps > 0:
            _report_move_grips(feedback, start, state, targets, metadata, self._hold_armed, self._held_by)
            self._grasp_feedback(feedback, start, targets)
            _annotate_motion_residuals(feedback, targets, state, receipt=receipt)
        else:
            feedback["motion_outcome"] = "planning_rejected" if reason == "planning_rejected" and no_execution else "partial"
        return feedback

    def _stationary(self, steps: int, grippers: dict[str, float], *, is_grasp: bool = False,
                    suppress_obstruction_warning: bool = False) -> dict:
        metadata = self.backend.description.metadata
        start = self._state()
        openings = {name: tracker for name, value in grippers.items()
                    if (tracker := opening_tracker(value, name, metadata)) is not None}
        for name, opening in openings.items():
            opening.update(start.arms[name])
        wholepath = self.wholepath
        is_release = bool(grippers) and not is_grasp
        if wholepath:
            state, feedback = self._stationary_wholepath(steps, grippers, start, openings)
        else:
            state, feedback = self._stationary_stepwise(steps, grippers, start, openings)
        arms, ns = feedback["arms"], feedback["executed_native_steps"]
        _report_closures(arms, start, state, openings, metadata, use_jaw_settled=is_grasp)
        if is_release and not suppress_obstruction_warning:
            for name, report in arms.items():
                g0, g1 = _gap(start.arms[name]), _gap(state.arms[name])
                app_gap = _gap(state.arms[name], "gripper_applied_target_opening_m")
                target_gap = report.get("target_opening_m", app_gap)
                if report.get("opening_reached") is not False or g0 is None or g1 is None:
                    continue
                rate = (g1 - g0) / ns if ns > 0 else float("inf")
                app_lag = app_gap is not None and app_gap - g1 >= .008 - _EPS_M
                slow_lag = (ns >= 3 and rate < .003 - 1e-12 and target_gap is not None
                            and target_gap - g1 >= .006 - _EPS_M)
                translation = float(np.linalg.norm(
                    np.asarray(state.arms[name].control_pose.position, float)
                    - np.asarray(start.arms[name].control_pose.position, float)
                ))
                if ((ns >= 3 and (app_lag or slow_lag)) or translation >= .006 - _EPS_M):
                    feedback.setdefault("jaw_obstruction_warnings", {})[name] = dict(
                        measured_opening_m=round(g1, 4), target_opening_m=report.get("target_opening_m"),
                        opening_mm_per_step=round(1000 * rate, 2),
                        advice="Jaw appears wedged during release and is lagging the target. "
                               "Withdraw or lift clear, or rotate wrist yaw before re-opening. Do not repeat release in place.",
                    )
        executed = ns > 0
        if is_grasp:
            unsettled = []
            for name, report in arms.items():
                tracker = openings.get(name)
                established = name in self._held_by or (self._hold_armed or {}).get(name) == "armed"
                if executed and isinstance(tracker, OpeningTracker) and tracker.wedged_open(start.arms[name], established=established):
                    report.update(grasp_clamped=False, wedged_zero_travel=True,
                                  advice="Do not lift. Retract along the entry path and realign.")
                elif feedback["stop_reason"] == "requested_step_budget" and report.get("grasp_clamped") is False:
                    unsettled.append(name)
            if unsettled:
                feedback["grasp_warning"] = f"Grasp on {', '.join(unsettled)} reached the step limit without a confirmed clamp. Do not lift while jaws are still moving. Confirm settlement and contact before lifting."
        ev = feedback.get("stop_evidence")
        if feedback.get("stop_reason") != "requested_step_budget" and isinstance(ev, dict) and ev.get("reason") == "inter_arm_collision":
            openings = {n: {"current_opening_m": a.get("actual_opening_m"), "target_opening_m": a.get("target_opening_m"), "current_gripper": round(start.arms[n].gripper, 5), "target_gripper": a.get("target_gripper")} for n, a in arms.items()}
            extra = {"partial_execution": bool(not feedback["no_execution"] and (feedback["steps_executed"] > 0 or ns > 0)), "openings": openings}
            feedback.update(extra); ev.update(extra)
        if executed:
            if is_grasp:
                self._grasp_feedback(feedback, start)
            _report_passive_slips(feedback, start, state, grippers, metadata, self._hold_armed)
            _update_hold_armed(self._hold_armed, state, grippers, metadata, arms, ns)
        return feedback

    def _stationary_wholepath(self, steps, grippers, start, openings):
        """Hold measured joints for the requested control periods in one command."""
        metadata = self.backend.description.metadata
        models = metadata.get("gripper_opening_models", {})
        closing = {
            name for name, val in grippers.items()
            if name in models and val <= float(models[name]["closed_command"]) + 0.01
        }
        pending_release = {
            name: gap for name, tracker in openings.items()
            if name not in closing and isinstance(tracker, OpeningTracker)
            and (gap := _gap(start.arms[name])) is not None
            and 0 < tracker.target_m - gap <= .004 + 1e-12
        }
        duration = steps / self.backend.description.control_frequency_hz
        receipt = self._advance(PathCommand(
            arms=self._held_joints(start, grippers), max_segments=1,
            segment_m=motion_profiles(metadata.get("motion_profiles"))["standard"].max_step_m,
            min_duration_s=duration))
        state = receipt.state
        for name, opening in openings.items():
            opening.update(state.arms[name], advanced=receipt.accepted)
        for name, start_gap in list(pending_release.items()):
            tracker = openings[name]
            gap = tracker.actual_m
            if gap is not None and gap >= start_gap + min(.0008, .4 * (tracker.target_m - start_gap)):
                del pending_release[name]
        reason, evidence = self._path_outcome(receipt)
        executed = state.native_steps - start.native_steps
        no_execution = executed == 0 and receipt.execution_outcome not in {"partial", "unknown"}
        arm_feedback = {
            name: {"target_gripper": value, "actual_gripper": state.arms[name].gripper,
                   **(_settled(openings[name]) if name in openings else
                      {"opening_reached": None, "opening_status": "unavailable"})}
            for name, value in grippers.items()
        }
        for name in pending_release:
            arm_feedback[name].update(opening_reached=False, opening_status="pending")
        return state, {
            "execution": "wholepath_joint_hold",
            "arms": arm_feedback,
            "hold_reports": receipt.diagnostics.get("hold_reports", {}),
            "requested_steps": steps, "requested_duration_s": duration, "steps_executed": int(receipt.accepted),
            "executed_native_steps": executed, "stop_reason": reason or "requested_step_budget",
            "stop_evidence": evidence, "no_execution": no_execution,
        }

    def _stationary_stepwise(self, steps, grippers, start, openings):
        state = start
        executed = 0
        no_execution = True
        reason, evidence = "requested_step_budget", None
        import os
        early_stop = (
            bool(grippers)
            and len(openings) == len(grippers)
            and os.environ.get("RD_GRIPPER_EARLY_STOP", "0").strip().casefold() in ("1", "true", "on")
        )
        models = self.backend.description.metadata.get("gripper_opening_models", {})
        jaw_stops = {
            name: JawStop(models[name])
            for name, val in grippers.items()
            if name in models and val <= float(models[name]["closed_command"]) + 0.01
            and _gap(start.arms[name]) is not None
        }
        # A small release can start within the normal 2 mm arrival tolerance.
        pending_release = {
            name: gap for name, tracker in openings.items()
            if name not in jaw_stops and isinstance(tracker, OpeningTracker)
            and (gap := _gap(start.arms[name])) is not None
            and 0 < tracker.target_m - gap <= .004 + 1e-12
        }
        settled_streak = 0
        interrupted = False
        for _ in range(steps):
            if state.ended:
                reason = "native_end"
                break
            prev_state = state
            if hasattr(self.backend, "step_joints") and all(a.joints for a in state.arms.values()):
                receipt = self._advance(JointCommand(arms=self._held_joints(state, grippers)))
            else:
                arms = self._held(state)
                for name, opening in grippers.items():
                    arms[name] = ArmCommand(pose=arms[name].pose, gripper=opening)
                receipt = self._advance(PoseCommand(arms=arms))
            if (receipt.accepted or receipt.execution_outcome in {"partial", "unknown"}
                    or receipt.state.native_steps > prev_state.native_steps):
                no_execution = False
            state = receipt.state
            motion, unsafe = self._motion(prev_state, state, set())
            for name, opening in openings.items():
                opening.update(state.arms[name], advanced=receipt.accepted)
            if not receipt.accepted:
                interrupted = True
                reason, evidence = _refusal_reason(receipt), _rejection_evidence(receipt.diagnostics)
                if state.ended:
                    reason = "native_end"
                elif unsafe:
                    reason, evidence = "unsafe_motion", {"arms": motion, "unsafe_arms": unsafe,
                                                        "rejection": evidence}
                break
            executed += 1
            ticks = max(1, state.native_steps - prev_state.native_steps)
            for name, jstop in jaw_stops.items():
                jstop.observe(prev_state.arms[name], state.arms[name], ticks=ticks)
            for name, start_gap in list(pending_release.items()):
                tracker = openings[name]
                gap = tracker.actual_m
                if gap is not None and gap >= start_gap + min(.0008, .4 * (tracker.target_m - start_gap)):
                    del pending_release[name]
            if state.ended:
                reason = "native_end"
                break
            if unsafe:
                interrupted = True
                reason, evidence = "unsafe_motion", {"arms": motion, "unsafe_arms": unsafe}
                break
            if early_stop:
                settled = not pending_release and all(
                    jaw_stops[name].settled if name in jaw_stops else tr.reached is True or tr.stalled
                    for name, tr in openings.items()
                )
                settled_streak = settled_streak + 1 if settled else 0
                if executed >= 3 and settled_streak >= (1 if jaw_stops else 2):
                    reason = ("opening_stalled" if any(tr.stalled for n, tr in openings.items() if n not in jaw_stops)
                              else "gripper_settled")
                    break
        arm_feedback = {
            name: {"target_gripper": value,
                   **(openings[name].feedback() if name in openings else
                      {"opening_reached": None, "opening_status": "unavailable"})}
            for name, value in grippers.items()
        }
        for name in pending_release:
            arm_feedback[name].update(opening_reached=False, opening_status="pending")
        for name, jstop in jaw_stops.items():
            jstop.annotate(arm_feedback[name], interrupted=interrupted)
        feedback = {
            "arms": arm_feedback,
            "requested_steps": steps, "steps_executed": executed,
            "executed_native_steps": state.native_steps - start.native_steps,
            "stop_reason": reason, "stop_evidence": evidence, "no_execution": no_execution,
        }
        return state, feedback

    def _safe_release(self, targets, start):
        models, cur = self.backend.description.metadata.get("gripper_opening_models", {}), {}
        for n, tgt in targets.items():
            arm, m, g = start.arms[n], models.get(n), _gap(start.arms[n])
            c = float(np.clip((g - m["command_offset_m"]) / m["command_scale_m"] if m and g is not None else arm.gripper, 0., 1.))
            if tgt < c + .14 - 1e-6: return None
            cur[n] = c
        if not all(a.joints for a in start.arms.values()) or not hasattr(self.backend, "preview_joints"): return None
        c0 = JointCommand(arms=self._held_joints(start, cur))
        grid = [{n: round(cur[n] + .14 + (tgt - cur[n] - .14) * k / 6, 5) for n, tgt in targets.items()} for k in range(7)]
        try:
            trans = self.backend.preview_joints([c for g in grid for c in (c0, JointCommand(arms=self._held_joints(start, g)))]).get("transitions", [])
        except EnvironmentRequestError as exc:
            if exc.error.code != "request_rejected" or exc.execution_uncertain:
                raise
            return None
        except RequestRejected:
            return None
        return next((g for g, t in reversed(list(zip(grid, trans[::2]))) if t.get("feasible")), None)

    def gripper(self, request: GripperRequest) -> dict:
        participants = self._participants(request.arms)
        target = 0.0 if request.action == "grasp" else 1.0
        if not set(request.openings) <= set(participants) or any(not 0 <= value <= 1 for value in request.openings.values()):
            raise RequestRejected("Invalid gripper targets")
        if request.action == "grasp" and request.openings:
            raise RequestRejected("grasp preserves the native closing preload")
        targets = {name: request.openings.get(name, target) for name in participants}
        feedback = self._stationary(request.steps, targets, is_grasp=request.action == "grasp")
        if (request.action == "release"
                and feedback.get("no_execution") is True
                and feedback.get("executed_native_steps", 0) == 0
                and feedback.get("stop_reason") == "planning_rejected"
                and (feedback.get("stop_evidence") or {}).get("reason") == "inter_arm_collision"):
            if (safe := self._safe_release(targets, self._state())) is not None:
                fb = self._stationary(request.steps, safe, is_grasp=False,
                                      suppress_obstruction_warning=True)
                if fb["steps_executed"] > 0 or fb.get("executed_native_steps", 0) > 0 or not fb.get("no_execution", True):
                    feedback = {**fb, "bounded_release": True, "safe_target_gripper": safe, "requested_target_gripper": targets}
            if "safe_target_gripper" not in feedback:
                feedback["safe_target_gripper"] = feedback["stop_evidence"]["safe_target_gripper"] = None
        feedback["action"] = request.action
        return feedback

    def hold(self, request: HoldRequest) -> dict:
        feedback = self._stationary(request.steps, {})
        feedback["action"] = "hold"
        return feedback

    def _is_arm_holding(self, arm: str, state: EnvironmentState) -> bool:
        if arm in self._held_by:
            return True
        if self._hold_armed is not None and self._hold_armed.get(arm) in ("armed", "pending"):
            return True
        model = self.backend.description.metadata.get("gripper_opening_models", {}).get(arm)
        arm_st = state.arms.get(arm)
        if arm_st is None:
            return False
        if not model:
            return bool(arm_st.gripper_command <= 0.05 and arm_st.gripper >= 0.05)
        closed_cmd = float(model.get("closed_command", 0.0))
        min_gap = float(model.get("min_opening_m", 0.0008))
        gap = _gap(arm_st)
        applied = _gap(arm_st, "gripper_applied_target_opening_m")
        if gap is None:
            return False
        obstructed = applied is not None and gap - applied >= 0.0025 - _EPS_M
        if obstructed and arm_st.gripper_command <= closed_cmd + 0.35:
            return True
        return bool(
            arm_st.gripper_command <= closed_cmd + 0.01
            and gap >= min_gap + 0.0025 - _EPS_M
            and (applied is None or applied <= min_gap + 0.002 + _EPS_M)
        )

    def _hold_other_arms(self, state: EnvironmentState, active_arm: str) -> dict[str, ArmCommand | JointTarget]:
        others: dict[str, ArmCommand | JointTarget] = {}
        for name, arm_st in state.arms.items():
            if name == active_arm:
                continue
            if arm_st.joints:
                others[name] = JointTarget(joints=list(arm_st.joints), gripper=arm_st.gripper_command)
            else:
                others[name] = ArmCommand(pose=arm_st.control_pose, gripper=arm_st.gripper_command)
        return others

    def _within_workspace(self, xyz: np.ndarray) -> bool:
        bounds = self.backend.description.metadata.get("workspace_bounds")
        if not (isinstance(bounds, (list, tuple)) and len(bounds) == 2):
            return True
        lo, hi = bounds
        if len(lo) != 3 or len(hi) != 3:
            return True
        return all(float(lo[i]) <= float(xyz[i]) <= float(hi[i]) for i in range(3))

    def _insert(self, request: PressRequest, *, on_bottom: Callable[[EnvironmentState], None] | None = None) -> dict:
        """Guarded insertion with optional radial search only on shallow axial resistance."""
        arm = self._participants([request.arm])[0]
        state = self._state()
        start_native_steps = int(getattr(state, "native_steps", 0) or 0)
        metadata = self.backend.description.metadata
        arm_st = state.arms[arm]
        is_holding = self._is_arm_holding(arm, state)
        model = metadata.get("gripper_opening_models", {}).get(arm)
        min_gap = float(model["min_opening_m"]) if model and "min_opening_m" in model else None
        gap_start = _gap(arm_st)

        axis_explicit = "axis" in request.model_fields_set
        raw_axis = np.asarray(request.axis, dtype=float)
        raw_norm = float(np.linalg.norm(raw_axis))
        if raw_norm <= 1e-6:
            raise RequestRejected("insert axis must be a non-zero 3D vector")
        u_axis = raw_axis / raw_norm

        cur_xyz0 = np.asarray(arm_st.control_pose.position, dtype=float)
        cur_q0 = quaternion(arm_st.control_pose.quaternion)
        cur_rpy0 = quaternion_to_rpy(cur_q0)

        # Validate entry_pose, target_pose, axis, and travel consistency strictly BEFORE executing any motion.
        if request.target_pose is not None:
            tgt_xyz = np.asarray(request.target_pose[:3], dtype=float)
            q_tgt = rpy_to_quaternion(request.target_pose[3:])
            if request.entry_pose is not None:
                entry_xyz = np.asarray(request.entry_pose[:3], dtype=float)
                entry_rpy = np.asarray(request.entry_pose[3:], dtype=float)
                q_ent_check = rpy_to_quaternion(entry_rpy)
                if quaternion_distance(q_tgt, q_ent_check) > 0.060:
                    raise RequestRejected(
                        "insert target_pose orientation must match entry_pose orientation within 0.060 rad; "
                        "pre-orient at entry_pose instead of tilting mid-insertion."
                    )
                delta0 = tgt_xyz - entry_xyz
                dist0 = float(np.linalg.norm(delta0))
                if dist0 < 0.002:
                    raise RequestRejected("insert target_pose must be at least 2 mm away from entry_pose.")
                u_tgt = delta0 / dist0
                if axis_explicit:
                    ang_deg = math.degrees(math.acos(float(np.clip(np.dot(u_tgt, u_axis), -1.0, 1.0))))
                    proj_signed = float(np.dot(delta0, u_axis))
                    perp_m = float(np.linalg.norm(delta0 - proj_signed * u_axis))
                    if ang_deg > 15.0 or perp_m > 0.005 + _EPS_M or proj_signed < 0.005 - _EPS_M:
                        raise RequestRejected(
                            f"insert target_pose conflicts with explicit axis "
                            f"(angle={ang_deg:.1f} deg, lateral_offset={perp_m * 1e3:.1f} mm, projected={proj_signed * 1e3:.1f} mm)."
                        )
                else:
                    u_axis = u_tgt
            else:
                entry_rpy = np.asarray(request.target_pose[3:], dtype=float)
                delta0 = tgt_xyz - cur_xyz0
                dist0 = float(np.linalg.norm(delta0))
                proj0 = float(np.dot(delta0, u_axis)) if dist0 > 1e-6 else -1.0
                perp0 = float(np.linalg.norm(delta0 - proj0 * u_axis)) if dist0 > 1e-6 else math.inf
                aligned_now = (
                    0.005 - _EPS_M <= proj0 <= 0.12 + _EPS_M
                    and perp0 <= 0.005 + _EPS_M
                    and quaternion_distance(q_tgt, cur_q0) <= 0.060
                    and math.degrees(math.acos(float(np.clip(np.dot(delta0 / dist0, u_axis), -1.0, 1.0)))) <= 15.0
                )
                if aligned_now:
                    entry_xyz = cur_xyz0.copy()
                else:
                    cand = tgt_xyz - 0.030 * u_axis
                    if not self._within_workspace(cand):
                        cand = tgt_xyz - 0.015 * u_axis
                    entry_xyz = cand
        elif request.entry_pose is not None:
            entry_xyz = np.asarray(request.entry_pose[:3], dtype=float)
            entry_rpy = np.asarray(request.entry_pose[3:], dtype=float)
        else:
            entry_xyz = cur_xyz0.copy()
            entry_rpy = cur_rpy0.copy()

        if request.target_pose is not None:
            d_proj = float(np.dot(np.asarray(request.target_pose[:3], dtype=float) - entry_xyz, u_axis))
            if d_proj < 0.005 - _EPS_M:
                raise RequestRejected(
                    f"insert projected travel along axis is {d_proj:.4f} m (< 0.005 m); "
                    "ensure target_pose lies forward along axis from entry_pose."
                )
            if d_proj > 0.15:
                raise RequestRejected(
                    f"insert projected travel {d_proj:.4f} m exceeds 0.15 m limit; stage entry_pose closer."
                )
            if request.max_travel_m is not None:
                req_depth = float(request.max_travel_m)
                if abs(req_depth - d_proj) > 0.002:
                    raise RequestRejected(
                        f"insert max_travel_m ({req_depth:.4f} m) contradicts target_pose projected depth ({d_proj:.4f} m); "
                        "omit max_travel_m when passing target_pose or make them match within 2 mm."
                    )
            target_depth_m = float(d_proj)
        elif request.max_travel_m is not None:
            target_depth_m = float(request.max_travel_m)
        else:
            target_depth_m = 0.05

        def _classify_grip_loss(gap_now: float | None) -> str | None:
            if is_holding and gap_start is not None and gap_now is not None:
                drop = gap_start - gap_now
                if drop >= 0.0025 - _EPS_M:
                    # Reaching a partial opening target does not establish empty, closed jaws.
                    if (min_gap is not None and gap_now <= min_gap + 0.001 + _EPS_M
                            and arm_st.gripper_command <= float(model.get("closed_command", 0.0)) + 0.01):
                        return "grip_dropped"
                    return "in_hand_slip"
            return None

        def _arm_slipped(move_fb: dict) -> bool:
            slipped = move_fb.get("slip_detected_arms")
            if isinstance(slipped, (list, tuple, set)):
                return arm in slipped
            return move_fb.get("motion_outcome") == "grip_dropped"

        ref_v = np.array([1.0, 0.0, 0.0]) if abs(float(u_axis[0])) < 0.8 else np.array([0.0, 1.0, 0.0])
        u1 = np.cross(u_axis, ref_v)
        u1 /= float(np.linalg.norm(u1))
        u2 = np.cross(u_axis, u1)

        offsets = [np.zeros(3, dtype=float)]
        sr = float(request.search_radius_m or 0.0)
        if sr > 1e-6:
            for ang in (0.0, 60.0, 120.0, 180.0, 240.0, 300.0):
                rad = math.radians(ang)
                offsets.append(sr * (math.cos(rad) * u1 + math.sin(rad) * u2))

        q_entry = rpy_to_quaternion(entry_rpy)
        preserved_gripper = arm_st.gripper_command
        total_cmd_steps = 0
        tick_stride_est = max(1, int(metadata.get("ticks_per_step", 1)))

        def _elapsed_native() -> int:
            native = getattr(state, "native_steps", None)
            return total_cmd_steps * tick_stride_est if native is None else int(native) - start_native_steps

        best_depth = 0.0
        best_attempt = 0
        best_offset = np.zeros(3, dtype=float)
        terminal_depth = 0.0
        attempts_summary: list[dict] = []
        no_progress_radial_attempts = 0
        axial_slip_suspected = False
        previous_resistance_depth = 0.
        resistance_gains = 0
        dither_stopped_reason = None
        bottom_observation_attempt = None
        recovery_allowed = True
        seated = False
        insertion_depth_achieved = False
        stop_reason = "partial_or_blocked"
        stop_evidence: dict | None = None
        last_lag_vec = np.zeros(3, dtype=float)
        min_seat_depth = max(target_depth_m - 0.004, 0.90 * target_depth_m)
        seat_threshold = max(min_seat_depth, target_depth_m - 0.002)
        # On short strokes, free-air approach alone can consume most of the travel.
        deep_limit = (max(.038, .50 * target_depth_m) if target_depth_m >= .045
                      else min(min_seat_depth, .75 * target_depth_m))
        dither_step_limit = 60
        native_step_limit = 80

        def _can_step(*, reserve: int = 0) -> bool:
            return _elapsed_native() + tick_stride_est + reserve <= native_step_limit

        def _guarded_move(goal: np.ndarray, stage: str, limit: int, pos_tol: float,
                          ori_tol: float) -> tuple[str, dict | None]:
            """Check the measured grip and remaining native budget between precision waypoints."""
            nonlocal state, total_cmd_steps, tick_stride_est
            pos_tol = max(.001, float(pos_tol))
            planned = self.wholepath or metadata.get("safe_path_preview")
            stride = motion_profiles(metadata.get("motion_profiles"))["precision"].max_step_m
            # Stage at precision speed, but withdraw in shorter, guarded segments.
            if planned:
                stride = min(stride, .012 if stage == "entry" else .006)
                if stage == "entry" and is_holding:
                    # A checked single period starts from rest. At 25 Hz, 10 mm
                    # would require 6.25 m/s², above the loaded acceleration limit.
                    stride = min(stride, 4.8 / self.backend.description.control_frequency_hz**2)
            profile = MotionParameters(max_step_m=stride,
                                       position_tolerance_m=pos_tol, orientation_tolerance_rad=ori_tol)
            tracker = PoseTracker(
                initial_pose=_pose_values(state.arms[arm].control_pose), target_xyz=goal,
                target_quaternion=q_entry, gripper=preserved_gripper,
                rotation_radius_m=self.arms[arm].rotation_radius_m, profile=profile,
            )
            if planned:
                combined_err = tracker.position_error + tracker.orientation_error * self.arms[arm].rotation_radius_m
                # Account for rotation-coupled stride plus tracking lag; tracker stalls and native_step_limit still guard exit.
                limit = max(limit, math.ceil(combined_err / max(1e-4, profile.max_step_m * 0.75)) + 4)
            # A first reverse command can cost more than a feed. Leave one multi-tick
            # command in reserve until its first receipt establishes the retract cost.
            reserve = tick_stride_est if stage != "entry" and tick_stride_est > 1 else 0
            for _ in range(limit):
                if not _can_step(reserve=reserve):
                    return "step_budget_cap", {"stage": stage, "attempt": idx}
                reserve = 0
                before = _elapsed_native()
                # A whole path has no intermediate receipts. Submit just its next waypoint.
                if planned:
                    waypoint = tracker.waypoint()
                    pose = [*waypoint[:3], *quaternion_to_rpy(waypoint[3:])]
                else:
                    pose = [*goal, *entry_rpy]
                move = self.move(MoveRequest(
                    profile="precision", targets=[MoveTarget(arm=arm, pose=pose)], max_steps=1,
                    position_tolerance_m=max(0.001, pos_tol), orientation_tolerance_rad=ori_tol,
                ))
                state = self._state()
                total_cmd_steps += int(move.get("steps_executed", 0) or 0)
                tick_stride_est = max(tick_stride_est, _elapsed_native() - before)
                reason = move["stop_reason"]
                if reason == "unsafe_motion":
                    return reason, move.get("stop_evidence")
                loss = _classify_grip_loss(_gap(state.arms[arm]))
                if loss or _arm_slipped(move):
                    return loss or "grip_dropped", {"arm": arm, "stage": stage, "attempt": idx}
                if state.ended:
                    return "native_end", None
                if _elapsed_native() > native_step_limit:
                    return "step_budget_cap", {"stage": stage, "attempt": idx}
                if reason not in {"max_steps", "target_not_reached", "pose_reached", "targets_reached"}:
                    return reason, move.get("stop_evidence")
                failure = tracker.update(_pose_values(state.arms[arm].control_pose))
                if tracker.reached:
                    return "pose_reached", None
                if failure:
                    return failure
            return "max_steps", tracker.feedback()

        terminal_stops = {"unsafe_motion", "native_end", "in_hand_slip", "grip_dropped", "step_budget_cap"}

        for idx, off in enumerate(offsets):
            attempt_started = False
            # A withdrawal can consume the remaining search budget.
            if idx and (_elapsed_native() >= dither_step_limit or not _can_step()):
                dither_stopped_reason = "step_budget_cap"
                break
            if state.ended:
                stop_reason = "native_end"
                stop_evidence = None
                recovery_allowed = False
                break
            p_entry_i = entry_xyz + off
            if not self._within_workspace(p_entry_i):
                stop_reason = "workspace_boundary"
                stop_evidence = {"reason": "workspace_boundary", "stage": "entry", "attempt": idx}
                recovery_allowed = False
                break
            p_ref_depth = p_entry_i
            cur_xyz = np.asarray(state.arms[arm].control_pose.position, dtype=float)
            cur_q = quaternion(state.arms[arm].control_pose.quaternion)
            entry_distance = float(np.linalg.norm(p_entry_i - cur_xyz))
            entry_tol = .001 if idx else .0025
            if (entry_distance > entry_tol or quaternion_distance(q_entry, cur_q) > 0.025
                    or (entry_distance > 1e-9 and (idx or request.entry_pose is not None))):
                reason, evidence = _guarded_move(p_entry_i, "entry", 18, entry_tol, 0.03)
                if reason != "pose_reached":
                    stop_reason = "entry_not_reached" if reason == "max_steps" else reason
                    stop_evidence = evidence
                    terminal_depth = 0.0
                    recovery_allowed = False
                    break
                if idx and entry_distance > 1e-9:
                    entered = np.asarray(state.arms[arm].control_pose.position, dtype=float)
                    entry_residual = float(np.linalg.norm(p_entry_i - entered))
                    if entry_residual > max(.0001, .25 * entry_distance):
                        stop_reason = "entry_not_reached"
                        stop_evidence = {
                            "arm": arm, "stage": "entry", "entry_error_m": round(entry_residual, 6),
                            "entry_target_m": round(entry_distance, 6),
                        }
                        terminal_depth = 0.0
                        recovery_allowed = False
                        break
                if idx and _elapsed_native() >= dither_step_limit:
                    dither_stopped_reason = "step_budget_cap"
                    break

            if not _can_step():
                stop_reason = "step_budget_cap"
                stop_evidence = {"stage": "entry", "attempt": idx}
                break

            attempt_stop_reason: str
            attempt_stop_evidence: dict | None = None
            last_lag_vec = np.zeros(3, dtype=float)
            p_start_i = np.asarray(state.arms[arm].control_pose.position, dtype=float)
            # Anchor explicit targets and radial offsets to the requested entry.
            p_ref_depth = p_entry_i if idx or request.target_pose is not None else p_start_i
            step_m = 0.004
            max_ticks = min(45, int(math.ceil(target_depth_m / step_m)) + 8)
            s_prev = float(np.dot(p_start_i - p_ref_depth, u_axis))
            s_prev2 = s_prev
            stall_ticks = 0
            creep_ticks = 0
            clear_air = idx == 0
            for _ in range(max_ticks):
                elapsed_native = _elapsed_native()
                if not _can_step():
                    attempt_stop_reason = "step_budget_cap"
                    recovery_allowed = False
                    break
                remaining = target_depth_m - max(s_prev, 0.)
                # Taper the initial feed from 10 to 4 mm over the last 40–25 mm.
                stride = step_m
                if clear_air and remaining > .025:
                    stride += min(.006 if attempt_started else .004, .4 * (remaining - .025))
                s_cmd = min(target_depth_m, max(s_prev, 0.0) + stride)
                p_cmd = p_ref_depth + s_cmd * u_axis
                if not self._within_workspace(p_cmd):
                    attempt_stop_reason = "workspace_boundary"
                    attempt_stop_evidence = {"reason": "workspace_boundary", "attempt": idx}
                    recovery_allowed = False
                    break
                prev_state = state
                cmd_arms = self._hold_other_arms(state, arm)
                cmd_arms[arm] = ArmCommand(pose=_pose(np.r_[p_cmd, q_entry]), gripper=preserved_gripper)
                receipt = self._advance(PoseCommand(arms=cmd_arms, solver="native"))
                state = receipt.state
                if receipt.accepted:
                    total_cmd_steps += 1
                    tick_stride_est = max(tick_stride_est, _elapsed_native() - elapsed_native)
                    attempt_started = True
                motion_m, unsafe_m = self._motion(prev_state, state, {arm})
                if unsafe_m:
                    attempt_stop_reason = "unsafe_motion"
                    attempt_stop_evidence = {"arm": arm, "attempt": idx, "arms": motion_m, "unsafe_arms": unsafe_m}
                    recovery_allowed = False
                    break
                if not receipt.accepted:
                    attempt_stop_reason = _refusal_reason(receipt)
                    attempt_stop_evidence = _rejection_evidence(receipt.diagnostics)
                    recovery_allowed = False
                    break
                # Always check grip loss BEFORE joint saturation / deflection so dropped objects never trigger final retract.
                p_meas = np.asarray(state.arms[arm].control_pose.position, dtype=float)
                s_meas = float(np.dot(p_meas - p_ref_depth, u_axis))
                gap_now = _gap(state.arms[arm])
                grip_loss = _classify_grip_loss(gap_now)
                if grip_loss:
                    attempt_stop_reason = grip_loss
                    attempt_stop_evidence = {
                        "arm": arm, "attempt": idx,
                        "gap_start_m": round(gap_start, 5), "gap_now_m": round(gap_now, 5),
                    }
                    recovery_allowed = False
                    break
                if state.ended:
                    attempt_stop_reason = "native_end"
                    recovery_allowed = False
                    break
                if _elapsed_native() > native_step_limit:
                    attempt_stop_reason = "step_budget_cap"
                    recovery_allowed = False
                    break
                diag = receipt.diagnostics if isinstance(getattr(receipt, "diagnostics", None), dict) else {}
                sat_d = diag.get("saturated_joints")
                if isinstance(sat_d, dict) and sat_d.get(arm):
                    attempt_stop_reason = "joint_saturated"
                    attempt_stop_evidence = {"arm": arm, "attempt": idx, "saturated_joints": sat_d}
                    break
                perp_vec = (p_meas - p_start_i) - float(np.dot(p_meas - p_start_i, u_axis)) * u_axis
                g_perp = float(np.linalg.norm(perp_vec))
                lag_vec = p_cmd - p_meas
                last_lag_vec = lag_vec
                lag_axial = float(np.dot(lag_vec, u_axis))
                s_before_tick = s_prev
                cmd_step = max(0.0, s_cmd - s_before_tick)
                ds_tick = s_meas - s_before_tick
                two_tick_disp = abs(s_meas - s_prev2)
                s_prev2 = s_before_tick
                s_prev = s_meas

                # Check lateral deflection BEFORE accepting terminal depth.
                if g_perp > 0.014:
                    attempt_stop_reason = "deflected"
                    attempt_stop_evidence = {"reason": "lateral_deflection", "attempt": idx, "g_perp_m": round(g_perp, 4), "at_depth_m": round(s_meas, 4)}
                    break
                if s_meas >= seat_threshold - _EPS_M:
                    insertion_depth_achieved = True
                    seated = not axial_slip_suspected
                    attempt_stop_reason = "seated" if seated else "depth_reached_after_resistance"
                    break
                # The commanded step shortens near the target. Scale both lag tests with it.
                stall_lag_floor = min(0.0035, max(0.0005, 0.70 * cmd_step))
                creep_lag_floor = min(0.0020, max(0.0005, 0.55 * cmd_step))
                stall_ticks = stall_ticks + 1 if (
                    lag_axial >= stall_lag_floor - _EPS_M and abs(ds_tick) < 0.0003 - _EPS_M
                ) else 0
                creep_ticks = creep_ticks + 1 if (
                    cmd_step >= 0.0008 - _EPS_M and lag_axial >= creep_lag_floor - _EPS_M
                    and ds_tick < 0.35 * cmd_step - _EPS_M
                ) else 0
                if stall_ticks or creep_ticks or g_perp >= .004 or lag_axial >= .002:
                    clear_air = False
                stalled = stall_ticks >= 2 and two_tick_disp < 0.0005 - _EPS_M
                if stalled or creep_ticks >= 4:
                    attempt_stop_reason = "axial_resistance"
                    attempt_stop_evidence = {
                        "reason": attempt_stop_reason, "attempt": idx,
                        "lag_axial_m": round(lag_axial, 4), "at_depth_m": round(s_meas, 4),
                    }
                    if not stalled:
                        attempt_stop_evidence.update(slip_creep=True, ds_tick_m=round(ds_tick, 4))
                    if s_meas >= deep_limit - 1e-12 and g_perp <= 0.008 + 1e-12:
                        attempt_stop_reason = "axial_resistance_deep"
                        attempt_stop_evidence.update(
                            reason=attempt_stop_reason, shallow_dither_limit_m=round(deep_limit, 4),
                        )
                        recovery_allowed = False
                    break
            else:
                attempt_stop_reason = "step_budget_cap" if _elapsed_native() >= native_step_limit else "max_ticks"

            traveled = float(np.dot(np.asarray(state.arms[arm].control_pose.position, dtype=float) - p_ref_depth, u_axis))
            terminal_depth = traveled
            if attempt_stop_reason in {"max_ticks", "step_budget_cap"}:
                attempt_stop_evidence = {"reason": attempt_stop_reason, "attempt": idx, "at_depth_m": round(traveled, 4)}
            stop_reason, stop_evidence = attempt_stop_reason, attempt_stop_evidence
            attempts_summary.append({
                "attempt": idx, "offset_world_m": [round(float(v), 5) for v in off],
                "depth_m": round(traveled, 4), "stop_reason": stop_reason,
            })
            # Each retry uses a different offset. Increasing stop depth can be
            # the object sliding axially through a constant-width grip.
            if stop_reason in {"axial_resistance", "axial_resistance_deep"}:
                gained = traveled - previous_resistance_depth >= .003 - _EPS_M
                resistance_gains = resistance_gains + 1 if gained else 0
                axial_slip_suspected |= resistance_gains >= 2
                previous_resistance_depth = traveled
            if idx:
                improved = not axial_slip_suspected and traveled - best_depth > 0.003 + 1e-12
                no_progress_radial_attempts = 0 if improved else no_progress_radial_attempts + 1
            if traveled > best_depth:
                best_depth = traveled
                best_attempt = idx
                best_offset = off.copy()

            # The camera observes the live pose. A withdrawal or entry may end the search.
            if attempt_started and stop_reason != "unsafe_motion":
                bottom_observation_attempt = idx
                if on_bottom is not None:
                    on_bottom(state)

            # Only retry radial search offsets on verified premature axial resistance after pure-axial withdrawal.
            if stop_reason != "axial_resistance" or traveled >= deep_limit - 1e-12 or idx + 1 >= len(offsets):
                break
            if _elapsed_native() >= dither_step_limit or not _can_step():
                dither_stopped_reason = "step_budget_cap"
                break
            if no_progress_radial_attempts >= 2:
                dither_stopped_reason = "no_progress"
                break
            p_stuck = np.asarray(state.arms[arm].control_pose.position, dtype=float)
            # Withdraw strictly along -u_axis from measured XY first (never correct lateral deflection while engaged).
            withdraw_dist = max(0.004, float(np.dot(p_stuck - p_entry_i, u_axis)))
            p_clear = p_stuck - withdraw_dist * u_axis
            if not self._within_workspace(p_clear):
                stop_reason = "retract_blocked"
                stop_evidence = {"arm": arm, "attempt": idx, "reason": "workspace_boundary"}
                recovery_allowed = False
                break
            withdraw_tol = .001
            reason, evidence = _guarded_move(p_clear, "inter_attempt_retract", 16, withdraw_tol, 0.04)
            if reason in terminal_stops:
                stop_reason, stop_evidence = reason, evidence
                recovery_allowed = False
                break
            p_after_ret = np.asarray(state.arms[arm].control_pose.position, dtype=float)
            ret_err = float(np.linalg.norm(p_clear - p_after_ret))
            if reason != "pose_reached" or ret_err > withdraw_tol:
                stop_reason = "retract_blocked"
                stop_evidence = {
                    "arm": arm, "attempt": idx,
                    "retract_error_m": round(ret_err, 4),
                    "retract_stop_reason": reason,
                }
                recovery_allowed = False
                break

        retract_completed = False
        retract_m = float(request.retract_m or 0.0)
        # Only execute powered final retract if insertion actually started and no terminal failure occurred.
        if (retract_m > 1e-6 and attempt_started and recovery_allowed
                and not state.ended
                and stop_reason not in {"unsafe_motion", "retract_blocked", "entry_not_reached", "workspace_boundary", "planning_rejected"}):
            p_now = np.asarray(state.arms[arm].control_pose.position, dtype=float)
            p_ret = p_now - retract_m * u_axis
            if not self._within_workspace(p_ret):
                stop_reason = "retract_blocked"
                stop_evidence = {"arm": arm, "stage": "final_retract", "reason": "workspace_boundary"}
            else:
                pos_tol = min(0.003, max(0.001, 0.25 * retract_m))
                reason, evidence = _guarded_move(p_ret, "final_retract", 16, pos_tol, 0.04)
                if reason in terminal_stops:
                    seated = False
                    stop_reason, stop_evidence = reason, evidence
                else:
                    p_ret_actual = np.asarray(state.arms[arm].control_pose.position, dtype=float)
                    reverse_m = float(np.dot(p_now - p_ret_actual, u_axis))
                    required_m = max(0.0001, min(0.001, 0.5 * retract_m), retract_m - 0.003)
                    retract_completed = reason == "pose_reached" and reverse_m >= required_m - _EPS_M
                    if not retract_completed and seated:
                        stop_reason = "retract_failed"
                        stop_evidence = {"arm": arm, "stage": "final_retract", "retract_stop_reason": reason}

        exec_native = _elapsed_native()
        cur = state.arms[arm]
        cp = cur.control_pose
        if stop_reason == "in_hand_slip":
            # Signed depth is negative upstream of entry. Keep the bottom capture's depth in its attempt.
            terminal_depth = float(np.dot(np.asarray(cp.position) - p_ref_depth, u_axis))
            stop_evidence.update(at_depth_m=round(terminal_depth, 4), gap_start_m=round(gap_start, 5),
                                 gap_now_m=round(_gap(cur), 5))
        res_axis, res_vec = _classify_resistance_axis(last_lag_vec)
        grip_dropped = stop_reason == "grip_dropped"
        targets_ok = bool(seated and (retract_m <= 1e-6 or retract_completed) and not grip_dropped and stop_reason != "unsafe_motion")
        if grip_dropped:
            outcome = "grip_dropped"
        elif stop_reason == "unsafe_motion":
            outcome = "unsafe_motion"
        elif stop_reason == "native_end":
            outcome = "native_end"
        elif stop_reason in {"planning_rejected", "entry_not_reached", "workspace_boundary"}:
            outcome = "planning_rejected"
        elif stop_reason == "joint_saturated":
            outcome = "joint_saturated"
        elif stop_reason in {"retract_blocked", "retract_failed"}:
            outcome = "retract_blocked"
        elif targets_ok:
            outcome = "reached"
        elif stop_reason in {"axial_resistance", "axial_resistance_deep", "deflected"}:
            outcome = "contact_blocked"
        else:
            outcome = "partial"

        fb = {
            "action": "press",
            "mode": "insert",
            "arm": arm,
            "holding_at_entry": is_holding,
            "control_frames": {arm: self.arms[arm].control_frame},
            "arms": {arm: {
                "actual_pose": [*cp.position, *quaternion_to_rpy(cp.quaternion).tolist()],
                "actual_position": list(cp.position),
                "actual_quaternion": list(cp.quaternion),
                "actual_gripper": cur.gripper,
                "actual_opening_m": _gap(cur),
                "opening_reached": None,
                "opening_status": "preserved",
                **(
                    {"resistance_axis": res_axis, "resistance_vector_world": res_vec}
                    if not seated and outcome == "contact_blocked" and float(np.linalg.norm(last_lag_vec)) >= 0.002 else {}
                ),
            }},
            "seated": seated,
            "insertion_depth_achieved": insertion_depth_achieved,
            "measured_depth_m": round(terminal_depth, 4),
            "best_attempt_depth_m": round(best_depth, 4),
            "requested_depth_m": round(target_depth_m, 4),
            "attempt": best_attempt,
            "attempts_tried": len(attempts_summary),
            "attempts_summary": attempts_summary,
            "bottom_observation_attempt": bottom_observation_attempt,
            "offset_world_m": [round(float(v), 5) for v in best_offset],
            "retract_completed": retract_completed,
            "targets_reached": targets_ok,
            "pose_reached": targets_ok,
            "steps_executed": total_cmd_steps,
            "executed_native_steps": exec_native,
            "total_executed_native_steps": exec_native,
            "stop_reason": stop_reason,
            "stop_evidence": stop_evidence,
            "motion_outcome": outcome,
            "no_execution": exec_native == 0,
        }
        if dither_stopped_reason:
            fb["dither_stopped_reason"] = dither_stopped_reason
        if axial_slip_suspected:
            fb["axial_slip_suspected"] = True
        if outcome in {"planning_rejected", "joint_saturated"}:
            fb["visual_confirmation_note"] = (
                "Check workspace reachability and joint limits. Preview a reachable entry and stroke "
                "with a different wrist pitch or arm before retrying."
            )
        elif stop_reason == "axial_resistance_deep":
            fb["visual_confirmation_note"] = (
                f"Possible deep coaxial bottom-out at {terminal_depth * 1000:.1f} mm. Stopped in place. "
                "Inspect wrist/head RGB to distinguish seating from a larger obstruction before retrying."
            )
        elif not seated and not grip_dropped and not axial_slip_suspected and stop_reason not in {"unsafe_motion", "native_end", "in_hand_slip"}:
            fb["visual_confirmation_note"] = (
                f"Insertion reached {best_depth * 1000:.1f} / {target_depth_m * 1000:.1f} mm across {len(attempts_summary)} attempt(s) "
                f"(stop_reason={stop_reason!r}, resistance_axis={res_axis!r}). "
                "Inspect wrist/head RGB and refine lateral XY/yaw (e.g., via wrist_align) before retrying."
            )
        elif grip_dropped:
            fb["visual_confirmation_note"] = (
                "Held object slipped out of the jaws during guarded insertion. Inspect RGB and recover before retrying."
            )
        if axial_slip_suspected and not grip_dropped:
            fb["visual_confirmation_note"] = (
                "Rising resistance depths suggest axial slip through the jaws. TCP depth cannot certify seating. "
                "Verify the object and seating depth in wrist/head RGB. "
                + fb.get("visual_confirmation_note", "")
            )
        return fb

    def press(self, request: PressRequest, *, on_bottom: Callable[[EnvironmentState], None] | None = None) -> dict:
        """Execute one force/feed-lag-monitored axial press, strike, or guarded insertion."""
        if request.mode == "insert":
            return self._insert(request, on_bottom=on_bottom)
        arm = self._participants([request.arm])[0]
        start = state = self._state()
        metadata = self.backend.description.metadata
        arm_st = state.arms[arm]
        is_holding = self._is_arm_holding(arm, state)

        # Validate target_pose vs entry geometry BEFORE executing any physical step.
        axis_explicit = "axis" in request.model_fields_set
        raw_axis = np.asarray(request.axis, dtype=float)
        raw_axis_norm = float(np.linalg.norm(raw_axis))
        if raw_axis_norm <= 1e-6:
            raise RequestRejected("press axis must be a non-zero 3D vector")
        u_req_axis = raw_axis / raw_axis_norm

        cur_xyz0 = np.asarray(arm_st.control_pose.position, dtype=float)
        cur_q0 = quaternion(arm_st.control_pose.quaternion)
        entry_pose_eff: list[float] | None = list(request.entry_pose) if request.entry_pose is not None else None
        auto_entry = False

        planned_u_target: np.ndarray | None = None
        if request.target_pose is not None:
            target_xyz = np.asarray(request.target_pose[:3], dtype=float)
            q_target = rpy_to_quaternion(request.target_pose[3:])
            if entry_pose_eff is not None:
                planned_entry_xyz = np.asarray(entry_pose_eff[:3], dtype=float)
                planned_entry_q = rpy_to_quaternion(entry_pose_eff[3:])
                if quaternion_distance(q_target, planned_entry_q) > 0.060:
                    raise RequestRejected(
                        "press target_pose orientation must match entry orientation within 0.060 rad; "
                        "pre-orient at entry_pose instead of tilting mid-press."
                    )
                delta0 = target_xyz - planned_entry_xyz
                dist0 = float(np.linalg.norm(delta0))
                if dist0 < 0.002:
                    raise RequestRejected("press target_pose must be at least 2 mm away from entry_pose/current pose.")
                u_target = delta0 / dist0
                planned_u_target = u_target
                if axis_explicit:
                    cos_ang = float(np.clip(np.dot(u_target, u_req_axis), -1.0, 1.0))
                    if math.degrees(math.acos(cos_ang)) > 15.0:
                        raise RequestRejected(
                            "press target_pose direction conflicts with explicit axis by more than 15 deg."
                        )
            else:
                # Without entry_pose, check if current pose is already aligned upstream along u_req_axis;
                # otherwise auto-synthesize a clear entry_pose 3 cm upstream along -u_req_axis to avoid diagonal dives.
                delta0 = target_xyz - cur_xyz0
                dist0 = float(np.linalg.norm(delta0))
                aligned_now = False
                if 0.004 <= dist0 <= 0.080 and quaternion_distance(q_target, cur_q0) <= 0.060:
                    cos_ang = float(np.clip(np.dot(delta0 / dist0, u_req_axis), -1.0, 1.0))
                    if math.degrees(math.acos(cos_ang)) <= 15.0:
                        aligned_now = True
                if aligned_now:
                    planned_entry_xyz = cur_xyz0
                    planned_entry_q = cur_q0
                else:
                    synth_offset = 0.030
                    cand_xyz = target_xyz - synth_offset * u_req_axis
                    if not self._within_workspace(cand_xyz):
                        cand_xyz = target_xyz - 0.015 * u_req_axis
                    entry_pose_eff = [*cand_xyz.tolist(), *request.target_pose[3:]]
                    planned_entry_xyz = cand_xyz
                    planned_entry_q = q_target
                    auto_entry = True
        else:
            planned_entry_xyz = np.asarray(entry_pose_eff[:3], dtype=float) if entry_pose_eff is not None else cur_xyz0
            planned_entry_q = rpy_to_quaternion(entry_pose_eff[3:]) if entry_pose_eff is not None else cur_q0

        total_cmd_steps = 0
        entry_steps = 0
        close_steps = 0
        descent_steps = 0
        retract_steps = 0
        no_execution = True
        entry_fb: dict | None = None

        def _arm_summary(cur_state: EnvironmentState) -> dict:
            cur = cur_state.arms[arm]
            cp = cur.control_pose
            return {
                "actual_pose": [*cp.position, *quaternion_to_rpy(cp.quaternion).tolist()],
                "actual_position": list(cp.position),
                "actual_quaternion": list(cp.quaternion),
                "actual_gripper": cur.gripper,
                "actual_opening_m": _gap(cur),
                "opening_reached": None,
                "opening_status": "closed_for_press" if close_steps > 0 else "preserved",
            }

        retract_blocked_detail: dict | None = None

        def _build_feedback(
            cur_state: EnvironmentState,
            *,
            stop_reason: str,
            stop_evidence: dict | None = None,
            contact_detected: bool = False,
            surface_crossed: bool = False,
            bottom_confirmed: bool = False,
            retract_completed: bool = False,
            metrics: dict | None = None,
            deflection: dict | None = None,
            targets_reached: bool | None = None,
        ) -> dict:
            exec_native = cur_state.native_steps - start.native_steps
            _success_stops = {"deep_stable_resistance", "stable_contact_stop", "strike_contact"}
            reached = (
                targets_reached
                if targets_reached is not None
                else bool(
                    retract_completed
                    and (
                        stop_reason in _success_stops
                        or (request.mode == "press" and stop_reason == "travel_complete" and surface_crossed)
                    )
                )
            )
            fb = {
                "action": "press",
                "mode": request.mode,
                "arm": arm,
                "holding_at_entry": is_holding,
                "control_frames": {arm: self.arms[arm].control_frame},
                "arms": {arm: _arm_summary(cur_state)},
                "contact_detected": contact_detected,
                "surface_crossed": surface_crossed,
                "bottom_confirmed": bottom_confirmed,
                "retract_completed": retract_completed,
                "targets_reached": reached,
                "pose_reached": reached,
                "steps_executed": total_cmd_steps,
                "executed_native_steps": exec_native,
                "total_executed_native_steps": exec_native,
                "entry_steps": entry_steps,
                "close_steps": close_steps,
                "descent_steps": descent_steps,
                "retract_steps": retract_steps,
                "stop_reason": stop_reason,
                "stop_evidence": stop_evidence,
                "no_execution": no_execution and exec_native == 0,
            }
            if metrics:
                fb["metrics"] = metrics
            if deflection:
                fb["deflection"] = deflection
            if retract_blocked_detail is not None:
                fb["retract_blocked"] = True
                fb["retract_error"] = retract_blocked_detail
            if entry_fb is not None:
                fb["entry_transit"] = {
                    "stop_reason": entry_fb.get("stop_reason"),
                    "pose_reached": entry_fb.get("pose_reached"),
                    "executed_native_steps": entry_fb.get("executed_native_steps"),
                }
            if descent_steps > 0:
                if stop_reason == "stable_contact_stop":
                    fb["visual_confirmation_note"] = (
                        f"Firm aligned hard stop reached (surface_crossed=false). Low-stiffness compliant actuators can depress smoothly "
                        f"to their mechanical stop before axial lag triggers, so bottom_confirmed=false is normal—inspect "
                        f"attached press_bottom_head / press_bottom_{arm}_wrist vs post-lift head / {arm}_wrist to confirm "
                        f"visible downward actuator excursion and clean rebound (avoid redundant re-actuation when discrete cycle counts matter)."
                    )
                elif stop_reason == "travel_complete" and request.mode == "strike" and not contact_detected:
                    final_gap_strike = _gap(cur_state.arms[arm])
                    grip_collapsed = bool(
                        is_holding
                        and gap_at_descent_start is not None
                        and final_gap_strike is not None
                        and min_gap is not None
                        and final_gap_strike <= min_gap + 0.001
                        and (gap_at_descent_start - final_gap_strike) >= 0.003
                    )
                    if grip_collapsed:
                        fb["strike_grip_collapsed"] = True
                        fb["visual_confirmation_note"] = (
                            f"HELD-TOOL GRIP COLLAPSED DURING STRIKE (gap {gap_at_descent_start * 1000:.1f} -> "
                            f"{final_gap_strike * 1000:.1f} mm, min_opening_mm={min_gap * 1000:.1f} mm): "
                            f"the held tool likely slipped out of the jaws. Inspect head / {arm}_wrist RGB "
                            f"and recover the tool before continuing."
                        )
                    elif capped_strike_stalled:
                        fb["strike_contact_unconfirmed"] = True
                        fb["strike_missed_clear_air"] = False
                        fb["visual_confirmation_note"] = (
                            "The strike stopped short of the travel limit with persistent axial lag. "
                            f"Inspect press_bottom_head and press_bottom_{arm}_wrist RGB for contact before retrying."
                        )
                    elif unaligned_contact_lag_seen:
                        fb["strike_deflected_contact_unconfirmed"] = True
                        fb["visual_confirmation_note"] = (
                            f"UNCONFIRMED DEFLECTED STRIKE (stop_reason='travel_complete', contact_detected=false, "
                            f"peak_lag_axial_m={peak_lag_axial:.4f}): axial resistance occurred with lateral deflection "
                            f"rather than aligned contact. Inspect attached press_bottom_head / press_bottom_{arm}_wrist RGB "
                            f"before deciding whether to count or re-strike."
                        )
                    elif is_holding and (max_gap_delta >= 0.00015 or (peak_theta_ori >= 0.0025 and peak_lag_axial_post_startup >= 0.0022)):
                        fb["strike_held_tool_contact_unconfirmed"] = True
                        fb["visual_confirmation_note"] = (
                            f"UNCONFIRMED HELD-TOOL STRIKE (stop_reason='travel_complete', contact_detected=false, "
                            f"max_gap_delta_m={max_gap_delta:.5f}, peak_theta_ori_rad={peak_theta_ori:.4f}, "
                            f"peak_lag_axial_m={peak_lag_axial_post_startup:.4f}): subtle jaw/wrist disturbance occurred during descent "
                            f"(typical when a long held tool contacts a light or resonant target). Do NOT assume a clear-air miss; "
                            f"inspect attached press_bottom_head / press_bottom_{arm}_wrist vs post-lift RGB before deciding whether to re-strike."
                        )
                    else:
                        fb["strike_missed_clear_air"] = True
                        fb["visual_confirmation_note"] = (
                            "Possible clear-air miss. A lightweight held tool can pivot on contact without detectable "
                            f"wrist lag. Compare press_bottom_head and press_bottom_{arm}_wrist with post-lift RGB "
                            "for tool-tip contact and target motion before deciding whether to re-strike."
                        ) if is_holding else (
                            f"STRIKE MISSED IN CLEAR AIR (stop_reason='travel_complete', contact_detected=false): "
                            f"no solid target surface was contacted. Do NOT count this strike; re-check held tool tip offset "
                            f"and target XY/Z in {arm}_wrist / head RGB and strike again deeper and centered."
                        )
                elif stop_reason == "travel_complete" and request.mode == "press" and not surface_crossed:
                    if capped_press_stalled:
                        fb["press_capped_stall_contact_likely"] = True
                        fb["visual_confirmation_note"] = (
                            "Zero-velocity motion stalled at the travel cap with persistent axial lag "
                            f"{lag_axial_k * 1000.0:.2f} mm short of max_travel_m. This indicates physical resistance "
                            "near the travel cap rather than clear air. Verify press_bottom RGB before risking a duplicate press."
                        )
                    elif not contact_detected:
                        fb["ambiguous_unconfirmed_travel"] = True
                        fb["visual_confirmation_note"] = (
                            f"UNCONFIRMED TRAVEL (stop_reason='travel_complete', contact_detected=false): "
                            f"Either (A) CLEAR-AIR MISS — fingertips stopped in air above the target because entry_pose was high "
                            f"or max_travel_m was too short (0 actuation), OR (B) a low-stiffness compliant actuator depressed smoothly with "
                            f"<2.5mm wrist lag. Compare press_bottom_head / press_bottom_{arm}_wrist vs post-lift RGB right now: "
                            f"count it ONLY if the movable element visibly displaced downward in press_bottom_* and rebounded after lift with zero air gap; "
                            "if uncertain, check the contact pose and travel before attempting another cycle."
                        )
                    else:
                        fb["visual_confirmation_note"] = (
                            f"Reached max_travel_m after contact onset (contact_detected=true, surface_crossed=false). "
                            f"Compare press_bottom_head / press_bottom_{arm}_wrist vs post-lift RGB: if the movable element visibly displaced "
                            f"and rebounded, count it and do NOT re-press; retry deeper only if displacement was insufficient."
                        )
                elif stop_reason == "edge_pinched":
                    fb["visual_confirmation_note"] = (
                        f"Jaw widening detected during descent (stop_reason='edge_pinched', contact_detected={str(contact_detected).lower()}, "
                        f"surface_crossed={str(surface_crossed).lower()}). Inspect attached press_bottom_head / press_bottom_{arm}_wrist "
                        f"(captured BEFORE lifting; see image_sources) vs post-lift RGB: if the movable element visibly displaced to its stop and rebounded cleanly, "
                        f"avoid redundant re-pressing when discrete cycle counts matter; re-center XY or rotate wrist yaw before the next cycle."
                    )
                elif stop_reason == "deflected":
                    aligned_depth = (metrics or {}).get("deepest_aligned_depth_m")
                    aligned_txt = f"{aligned_depth:.4f} m" if isinstance(aligned_depth, (int, float)) else "unknown"
                    fb["visual_confirmation_note"] = (
                        f"OFF-AXIS DEFLECTION (stop_reason='deflected', deepest_aligned_depth_m={aligned_txt}): "
                        f"press_bottom_* was captured AFTER lateral slip/ejection, so an already-actuated compliant element may have ALREADY rebounded! "
                        f"Check metrics.deepest_aligned_control_pose_xyz_m and deflection.at_depth_m against expected bottom-stop Z before deciding "
                        f"whether this cycle already actuated; re-center XY / adjust yaw before pressing again."
                    )
                else:
                    fb["visual_confirmation_note"] = (
                        f"Inspect attached press_bottom_head / press_bottom_{arm}_wrist (captured at deepest/contact pose BEFORE lift; "
                        f"query via press_bottom_snapshot.snapshot_id with native camera 'head' / '{arm}_wrist', see image_sources) "
                        f"and post-lift head / {arm}_wrist images to confirm centered engagement, actuation, and clean release."
                    )
                if housing is not None or hand_env is not None:
                    axis_in_site = rotate_vector(q_deepest * [1, -1, -1, -1], u_axis)
                    if hand_env is not None and len(hand_env) > 0:
                        fb["hand_body_projection_along_axis_m"] = round(
                            max(max_hand_proj, float((hand_env @ axis_in_site).max())), 4
                        )
                    if housing is not None:
                        projection = max(max_cam_proj, float((housing @ axis_in_site).max()))
                        fb["camera_housing_projection_along_axis_m"] = round(projection, 4)
                        if projection > .035:
                            fb["non_tip_housing_prominence_warning"] = True
                            fb["visual_confirmation_note"] = (
                                f"The wrist-camera housing extends {projection * 1000:.0f} mm beyond the grasp site "
                                "along the stroke. Verify tip contact and housing clearance before counting the cycle. "
                                + fb["visual_confirmation_note"]
                            )
                if request.mode == "strike" and is_holding and contact_detected and u_axis[2] < -.5:
                    root = arm_st.metadata.get("T_world_from_root")
                    projection = fb.get("hand_body_projection_along_axis_m")
                    if root is not None and projection is not None and p_deepest_meas[2] - projection <= root[2][3] + .003:
                        fb["hand_support_collision_warning"] = True
                        fb["visual_confirmation_note"] = (
                            "Fingertips reached the estimated support surface. Contact may be fingertip-on-support "
                            "instead of held-tool tip contact. Check bottom RGB and hand clearance. "
                            + fb["visual_confirmation_note"]
                        )
                if request.mode == "strike" and contact_detected and s_max_meas <= .001:
                    fb["contact_at_entry_unconfirmed"] = True
                    fb["visual_confirmation_note"] = (
                        "Axial lag began within 1 mm of entry. Check for pre-existing contact or an obstruction. "
                        + fb["visual_confirmation_note"]
                    )
                if retract_shortfall_m > 0.004:
                    fb["retract_partial"] = True
                    drift_note = (
                        f", wrist_orientation_drift={retract_orientation_drift_rad:.3f} rad"
                        if retract_orientation_drift_rad >= 0.05 else ""
                    )
                    fb["visual_confirmation_note"] = (
                        f"Partial retract: arm finished {retract_shortfall_m * 1000:.1f} mm short of requested retract depth"
                        f"{drift_note}. Check post-lift clearance before lateral moves. "
                        + fb.get("visual_confirmation_note", "")
                    )
                if stop_reason not in {"deflected", "unsafe_motion", "operator_recovery_required"}:
                    deepest_off = (metrics or {}).get("deepest_off_axis_m")
                    final_off = (metrics or {}).get("final_descent_off_axis_m")
                    rebound = (metrics or {}).get("rebound_m", 0.0)
                    use_deepest = isinstance(deepest_off, (int, float)) and deepest_off >= 0.003
                    use_final = (
                        not use_deepest
                        and isinstance(final_off, (int, float))
                        and final_off >= 0.003
                        and isinstance(rebound, (int, float))
                        and rebound <= 0.001
                    )
                    if use_deepest or use_final:
                        off_val = deepest_off if use_deepest else final_off
                        off_dir = (metrics or {}).get(
                            "deepest_off_axis_direction_world" if use_deepest else "final_descent_off_axis_direction_world"
                        )
                        ref_fields = (
                            "metrics.deepest_control_pose_xyz_m and metrics.deepest_off_axis_vector_m"
                            if use_deepest
                            else "metrics.final_descent_control_pose_xyz_m and metrics.final_descent_off_axis_vector_m"
                        )
                        dir_txt = (
                            f" along {[round(float(v), 3) for v in off_dir]}"
                            if isinstance(off_dir, list) and len(off_dir) == 3
                            else ""
                        )
                        where_txt = "at max depth" if use_deepest else "at bottom of descent"
                        fb["visual_confirmation_note"] = (
                            f"Lateral off-axis drift of {off_val * 1000:.1f} mm{dir_txt} measured {where_txt} "
                            f"(see {ref_fields}). "
                            f"Re-center entry_pose before another {request.mode}. "
                            + fb["visual_confirmation_note"]
                        )
            return fb

        # Phase 0: Optional (or auto-synthesized) precise transit to entry_pose
        if entry_pose_eff is not None:
            cur_xyz = np.asarray(state.arms[arm].control_pose.position, dtype=float)
            cur_q = quaternion(state.arms[arm].control_pose.quaternion)
            entry_dist = float(np.linalg.norm(planned_entry_xyz - cur_xyz))
            entry_ori = quaternion_distance(planned_entry_q, cur_q)
            if entry_dist > 0.0025 or entry_ori > 0.025:
                stages = (
                    [("approach", None, None, 24), ("precision", 0.0025, 0.025, 16)]
                    if (entry_dist > 0.04 or entry_ori > 0.20)
                    else [("precision", 0.0025, 0.025, 20)]
                )
                for prof, ptol, otol, msteps in stages:
                    cur_xyz = np.asarray(state.arms[arm].control_pose.position, dtype=float)
                    cur_q = quaternion(state.arms[arm].control_pose.quaternion)
                    if float(np.linalg.norm(planned_entry_xyz - cur_xyz)) <= 0.0025 and quaternion_distance(planned_entry_q, cur_q) <= 0.025:
                        break
                    move_req = MoveRequest(
                        profile=prof,
                        targets=[MoveTarget(arm=arm, pose=entry_pose_eff, gripper=None)],
                        max_steps=msteps,
                        position_tolerance_m=ptol,
                        orientation_tolerance_rad=otol,
                    )
                    entry_fb = self.move(move_req)
                    state = self._state()
                    step_inc = int(entry_fb.get("executed_native_steps", 0) or 0)
                    entry_steps += step_inc
                    total_cmd_steps += int(entry_fb.get("steps_executed", 0) or 0)
                    if step_inc > 0 or not entry_fb.get("no_execution", True):
                        no_execution = False
                    if state.ended:
                        return _build_feedback(state, stop_reason="native_end", stop_evidence=entry_fb.get("stop_evidence"), targets_reached=False)
                    if not entry_fb.get("pose_reached"):
                        sr = str(entry_fb.get("stop_reason") or "entry_not_reached")
                        cur_xyz_after = np.asarray(state.arms[arm].control_pose.position, dtype=float)
                        cur_q_after = quaternion(state.arms[arm].control_pose.quaternion)
                        within_fallback = (
                            sr in {"max_steps", "target_not_reached"}
                            and float(np.linalg.norm(planned_entry_xyz - cur_xyz_after)) <= 0.006
                            and quaternion_distance(planned_entry_q, cur_q_after) <= 0.04
                        )
                        if not within_fallback:
                            if sr in {"max_steps", "target_not_reached"}:
                                sr = "entry_not_reached"
                            return _build_feedback(state, stop_reason=sr, stop_evidence=entry_fb.get("stop_evidence"), targets_reached=False)
                cur_xyz = np.asarray(state.arms[arm].control_pose.position, dtype=float)
                cur_q = quaternion(state.arms[arm].control_pose.quaternion)
                if float(np.linalg.norm(planned_entry_xyz - cur_xyz)) > 0.008 or quaternion_distance(planned_entry_q, cur_q) > 0.045:
                    return _build_feedback(
                        state,
                        stop_reason="entry_not_reached",
                        stop_evidence={
                            "arm": arm,
                            "position_error_m": float(np.linalg.norm(planned_entry_xyz - cur_xyz)),
                            "orientation_error_rad": quaternion_distance(planned_entry_q, cur_q),
                        },
                        targets_reached=False,
                    )

        # Phase 1: Bare-hand clear-air closure before descending (skipped if holding, strike mode, or jaws already commanded closed)
        model = metadata.get("gripper_opening_models", {}).get(arm)
        closed_cmd = float(model.get("closed_command", 0.0)) if model else 0.0
        min_gap = float(model["min_opening_m"]) if model and "min_opening_m" in model else None
        arm_st = state.arms[arm]
        if not is_holding and request.mode != "strike" and arm_st.gripper_command > closed_cmd + 0.01:
            needs_close = True
            if needs_close:
                jstop = JawStop(model) if model else None
                for _ in range(12):
                    if state.ended:
                        return _build_feedback(state, stop_reason="native_end", targets_reached=False)
                    prev_state = state
                    if hasattr(self.backend, "step_joints") and all(a.joints for a in state.arms.values()):
                        receipt = self._advance(JointCommand(arms=self._held_joints(state, {arm: closed_cmd})))
                    else:
                        cmd_arms = self._held(state)
                        cmd_arms[arm] = ArmCommand(pose=cmd_arms[arm].pose, gripper=closed_cmd)
                        receipt = self._advance(PoseCommand(arms=cmd_arms))
                    if receipt.accepted or receipt.execution_outcome in {"partial", "unknown"}:
                        no_execution = False
                    state = receipt.state
                    motion, unsafe = self._motion(prev_state, state, set())
                    if not receipt.accepted:
                        sr, ev = _refusal_reason(receipt), _rejection_evidence(receipt.diagnostics)
                        if state.ended:
                            sr = "native_end"
                        elif unsafe:
                            sr, ev = "unsafe_motion", {"arms": motion, "unsafe_arms": unsafe, "rejection": ev}
                        return _build_feedback(state, stop_reason=sr, stop_evidence=ev, targets_reached=False)
                    total_cmd_steps += 1
                    close_steps += max(1, state.native_steps - prev_state.native_steps)
                    if state.ended:
                        return _build_feedback(state, stop_reason="native_end", targets_reached=False)
                    if unsafe:
                        return _build_feedback(
                            state,
                            stop_reason="unsafe_motion",
                            stop_evidence={"arms": motion, "unsafe_arms": unsafe},
                            targets_reached=False,
                        )
                    cur_gap = _gap(state.arms[arm])
                    if jstop is not None:
                        jstop.observe(prev_state.arms[arm], state.arms[arm], ticks=max(1, state.native_steps - prev_state.native_steps))
                        if close_steps >= 2 and jstop.settled and (cur_gap is None or min_gap is None or cur_gap <= min_gap + 0.002):
                            break
                    elif cur_gap is not None and min_gap is not None and cur_gap <= min_gap + 0.002 and close_steps >= 2:
                        break
                    elif cur_gap is None and state.arms[arm].gripper <= closed_cmd + 0.02 and close_steps >= 2:
                        break
                gap_after_close = _gap(state.arms[arm])
                if gap_after_close is not None and min_gap is not None and gap_after_close > min_gap + 0.003:
                    return _build_feedback(
                        state,
                        stop_reason="pre_close_obstructed",
                        stop_evidence={
                            "arm": arm,
                            "measured_opening_m": gap_after_close,
                            "min_opening_m": min_gap,
                            "advice": "Fingers were obstructed while closing at entry_pose (possible rim straddle). Lift or offset clear before retrying press.",
                        },
                        targets_reached=False,
                    )
            preserved_gripper = closed_cmd
        else:
            preserved_gripper = state.arms[arm].gripper_command

        # Phase 2: Per-tick force/feed-lag guarded descent along straight pressing line
        e = np.asarray(state.arms[arm].control_pose.position, dtype=float)
        q_entry = planned_entry_q if entry_pose_eff is not None else quaternion(state.arms[arm].control_pose.quaternion)
        entry_joints = list(state.arms[arm].joints)
        descent_joints: list[list[float]] = [entry_joints] if entry_joints else []
        gap_at_descent_start = _gap(state.arms[arm])

        if request.target_pose is not None:
            delta = np.asarray(request.target_pose[:3], dtype=float) - e
            dist = float(np.linalg.norm(delta))
            if dist < 0.002:
                return _build_feedback(
                    state,
                    stop_reason="entry_not_reached",
                    stop_evidence={"arm": arm, "reason": "entry_overlapped_target_pose", "distance_m": dist},
                    targets_reached=False,
                )
            u_axis = delta / dist
            ref_axis = u_req_axis if (axis_explicit or auto_entry) else planned_u_target
            if ref_axis is not None:
                cos_ang = float(np.clip(np.dot(u_axis, ref_axis), -1.0, 1.0))
                if math.degrees(math.acos(cos_ang)) > 15.0:
                    return _build_feedback(
                        state,
                        stop_reason="entry_not_reached",
                        stop_evidence={
                            "arm": arm,
                            "reason": "entry_axis_misaligned_after_transit",
                            "axis_angle_deg": float(math.degrees(math.acos(cos_ang))),
                        },
                        targets_reached=False,
                    )
            overtravel = 0.022 if request.mode == "press" else 0.016
            effective_max_travel_m = (
                min(0.15, dist + overtravel) if request.max_travel_m is None else float(request.max_travel_m)
            )
        else:
            u_axis = u_req_axis
            effective_max_travel_m = 0.050 if request.max_travel_m is None else float(request.max_travel_m)

        dt = 1.0 / float(self.backend.description.control_frequency_hz or 25.0)
        nom_step_m = 0.005 if request.mode == "press" else 0.016
        high_air_step_m = 0.015
        free_air_step_m = 0.008
        lead_levels = (0.005, 0.008, 0.012, 0.016) if request.mode == "press" else (0.018,)
        max_descent_ticks = min(48, math.ceil(effective_max_travel_m / nom_step_m) + 18)

        lead_idx = 0
        s_prev_meas = 0.0
        s_cmd_prev = 0.0
        prev_lag_axial = 0.0
        s_max_meas = 0.0
        p_deepest_meas = e.copy()
        q_deepest = quaternion(state.arms[arm].control_pose.quaternion)
        hand_env = None
        housing = None
        max_hand_proj = -math.inf
        max_cam_proj = -math.inf
        if (request.mode == "strike" or is_holding) and self.arms[arm].control_frame == "x5_grasp_site":
            from twin_rua.services.twin.grasp import distal_hand_envelope_in_site
            from twin_rua.tools.scene.wrist_orientation import R_X5_TCP_FROM_OPTICAL

            hand_env, housing = distal_hand_envelope_in_site(self._robot, arm, gap_at_descent_start, fallback_x5=True)
        s_max_aligned_meas = 0.0
        p_deepest_aligned_meas = e.copy()
        s_onset: float | None = None
        s_stall_anchor: float | None = None
        contact_detected = False
        surface_crossed = False
        bottom_confirmed = False
        cross_ticks = 0
        stall_ticks = 0
        escalate_ticks = 0
        deflect_ticks = 0
        pinch_ticks = 0
        travel_cap_ticks = 0
        free_air_ticks = 0
        capped_strike_lag_ticks = 0
        capped_strike_stalled = False
        capped_press_stalled = False
        unaligned_contact_lag_seen = False
        descent_iter = 0
        peak_lag_axial = 0.0
        peak_lag_axial_post_startup = 0.0
        peak_g_perp = 0.0
        peak_d_perp = 0.0
        peak_theta_lag_deg = 0.0
        peak_theta_ori = 0.0
        max_gap_delta = 0.0
        retract_shortfall_m = 0.0
        retract_orientation_drift_rad = 0.0
        s_retract_eff: float | None = None
        max_lead_used = lead_levels[0]
        deflection_info: dict | None = None
        stop_reason = "travel_complete"
        stop_evidence: dict | None = None

        for _ in range(max_descent_ticks):
            if state.ended:
                stop_reason = "native_end"
                break
            lead_m = lead_levels[lead_idx]
            max_lead_used = max(max_lead_used, lead_m)
            rem_ref = (dist - s_prev_meas) if request.target_pose is not None else (effective_max_travel_m - s_prev_meas - 0.005)
            if request.mode == "press" and not contact_detected and prev_lag_axial < 0.002 and rem_ref > 0.040:
                cur_step_m = high_air_step_m
                cur_lead_m = max(lead_m, high_air_step_m)
            elif request.mode == "press" and not contact_detected and prev_lag_axial < 0.002 and rem_ref > 0.025:
                cur_step_m = free_air_step_m
                cur_lead_m = max(lead_m, free_air_step_m)
            else:
                cur_step_m = nom_step_m
                cur_lead_m = lead_m
            nom_vel_mps = cur_step_m / dt
            s_cmd_k = max(
                s_cmd_prev,
                min(effective_max_travel_m, s_cmd_prev + cur_step_m, s_prev_meas + cur_lead_m),
            )
            p_cmd_k = e + s_cmd_k * u_axis
            if not self._within_workspace(p_cmd_k):
                stop_reason = "workspace_limit"
                stop_evidence = {"arm": arm, "target_position": p_cmd_k.tolist()}
                break

            prev_state = state
            prev_joints = list(prev_state.arms[arm].joints)
            cmd_arms = self._hold_other_arms(state, arm)
            cmd_arms[arm] = ArmCommand(pose=_pose(np.r_[p_cmd_k, q_entry]), gripper=preserved_gripper)
            receipt = self._advance(PoseCommand(arms=cmd_arms, solver="native"))
            if (receipt.accepted or receipt.execution_outcome in {"partial", "unknown"}
                    or receipt.state.native_steps > prev_state.native_steps):
                no_execution = False
            state = receipt.state
            motion, unsafe = self._motion(prev_state, state, {arm})
            if not receipt.accepted:
                stop_reason, stop_evidence = _refusal_reason(receipt), _rejection_evidence(receipt.diagnostics)
                if state.ended:
                    stop_reason = "native_end"
                elif unsafe:
                    stop_reason, stop_evidence = "unsafe_motion", {
                        "arms": motion, "unsafe_arms": unsafe, "rejection": stop_evidence,
                    }
                break

            total_cmd_steps += 1
            ticks = max(1, state.native_steps - prev_state.native_steps)
            descent_steps += ticks
            cur_joints = list(state.arms[arm].joints)
            if cur_joints:
                descent_joints.append(cur_joints)
                if prev_joints and len(prev_joints) == len(cur_joints):
                    j_diff = np.abs(np.subtract(cur_joints, prev_joints))
                    if not np.isfinite(j_diff).all() or float(np.max(j_diff)) > 0.35:
                        stop_reason = "unsafe_motion"
                        stop_evidence = {
                            "arm": arm,
                            "reason": "joint_jump_detected",
                            "max_joint_delta_rad": float(np.max(j_diff)) if np.isfinite(j_diff).all() else None,
                        }
                        break

            if unsafe:
                stop_reason = "unsafe_motion"
                stop_evidence = {"arms": motion, "unsafe_arms": unsafe}
                break

            p_meas_k = np.asarray(state.arms[arm].control_pose.position, dtype=float)
            q_meas_k = quaternion(state.arms[arm].control_pose.quaternion)
            s_meas_k = float(np.dot(p_meas_k - e, u_axis))
            if s_meas_k >= s_max_meas:
                s_max_meas, p_deepest_meas, q_deepest = s_meas_k, p_meas_k.copy(), q_meas_k
            if housing is not None or hand_env is not None:
                axis_in_site = rotate_vector(q_meas_k * [1, -1, -1, -1], u_axis)
                if hand_env is not None and len(hand_env) > 0:
                    max_hand_proj = max(max_hand_proj, float((hand_env @ axis_in_site).max()))
                if housing is not None:
                    opt_dot_axis = R_X5_TCP_FROM_OPTICAL[:, 2] @ axis_in_site
                    if opt_dot_axis < -.10:
                        max_cam_proj = max(max_cam_proj, float((housing @ axis_in_site).max()))

            dt_step = ticks * dt
            ds_k = s_meas_k - s_prev_meas
            v_axial_k = ds_k / dt_step
            g_vec = p_cmd_k - p_meas_k
            lag_axial_k = float(np.dot(g_vec, u_axis))
            g_perp_vec = g_vec - lag_axial_k * u_axis
            g_perp_k = float(np.linalg.norm(g_perp_vec))
            d_perp_vec = (p_meas_k - e) - s_meas_k * u_axis
            d_perp_k = float(np.linalg.norm(d_perp_vec))
            if g_perp_k <= 0.0030:
                theta_lag_deg = 0.0
            elif lag_axial_k > 0.002:
                theta_lag_deg = float(math.degrees(math.atan2(g_perp_k, lag_axial_k)))
            elif g_perp_k > 0.0045:
                theta_lag_deg = 90.0
            else:
                theta_lag_deg = 0.0
            theta_ori_k = quaternion_distance(q_meas_k, q_entry)

            peak_lag_axial = max(peak_lag_axial, lag_axial_k)
            peak_g_perp = max(peak_g_perp, g_perp_k)
            peak_d_perp = max(peak_d_perp, d_perp_k)
            peak_theta_lag_deg = max(peak_theta_lag_deg, theta_lag_deg)
            peak_theta_ori = max(peak_theta_ori, theta_ori_k)
            gap_k_obs = _gap(state.arms[arm])
            if gap_k_obs is not None and gap_at_descent_start is not None:
                max_gap_delta = max(max_gap_delta, abs(gap_k_obs - gap_at_descent_start))

            if state.ended:
                stop_reason = "native_end"
                break

            # Bare-hand rim pinch guard during descent (relative widening above entry gap).
            # 7 mm non-gross threshold leaves margin above 3.5-4.4 mm rigid-stop arm-bow jaw flex
            # while still catching real rim/edge prying (>=7 mm over 2 ticks or >=12 mm in 1 tick).
            if not is_holding and request.mode != "strike" and min_gap is not None:
                gap_k = _gap(state.arms[arm])
                widened = gap_at_descent_start is None or (gap_k is not None and gap_k - gap_at_descent_start > 0.0025)
                gross_widened = gap_at_descent_start is None or (gap_k is not None and gap_k - gap_at_descent_start > 0.010)
                if gap_k is not None and gap_k > min_gap + 0.007 and widened:
                    pinch_ticks += 1
                    gross_pinch = gap_k > min_gap + 0.012 and gross_widened
                    if pinch_ticks >= (1 if gross_pinch else 2):
                        stop_reason = "edge_pinched"
                        stop_evidence = {
                            "arm": arm,
                            "measured_opening_m": gap_k,
                            "entry_opening_m": gap_at_descent_start,
                            "min_opening_m": min_gap,
                            "at_depth_m": s_meas_k,
                            "gross_pinch": gross_pinch,
                        }
                        break
                else:
                    pinch_ticks = 0

            aligned = (
                g_perp_k <= 0.008
                and theta_lag_deg <= 28.0
                and theta_ori_k <= 0.060
            )
            if not aligned:
                deflect_ticks += 1
                gross_deflection = g_perp_k > 0.020 or d_perp_k > 0.020 or theta_ori_k > 0.12
                if deflect_ticks >= (1 if gross_deflection else 3):
                    deflection_info = {
                        "direction_world": (d_perp_vec / d_perp_k).tolist() if d_perp_k >= 1e-4 else [0.0, 0.0, 0.0],
                        "d_perp_m": d_perp_k,
                        "g_perp_m": g_perp_k,
                        "lag_angle_deg": theta_lag_deg,
                        "orientation_error_rad": theta_ori_k,
                        "at_depth_m": s_meas_k,
                        "deepest_aligned_depth_m": s_max_aligned_meas,
                        "gross_deflection": gross_deflection,
                    }
                    stop_reason = "deflected"
                    stop_evidence = deflection_info
                    break
            else:
                deflect_ticks = 0
                if s_meas_k >= s_max_aligned_meas:
                    s_max_aligned_meas = s_meas_k
                    p_deepest_aligned_meas = p_meas_k.copy()

            # Rebound after surface crossing
            if request.mode == "press" and surface_crossed and s_max_meas - s_meas_k > 0.002:
                stop_reason = "rebounded_after_crossing"
                break

            # A first fast step can hit a stop during startup. Sustained lag at
            # zero velocity is evidence even if the next lead is unchanged.
            strike_dwell = request.mode == "strike" and s_cmd_prev >= effective_max_travel_m - _EPS_M
            if strike_dwell and lag_axial_k > 0.0045 + _EPS_M and v_axial_k < 0.35 * nom_vel_mps:
                capped_strike_lag_ticks += 1
            else:
                capped_strike_lag_ticks = 0
            inward_commanded = s_cmd_k > s_prev_meas and (
                s_cmd_k - s_cmd_prev > 0.0005 or s_onset is not None
                or (prev_lag_axial > 0.002 and abs(v_axial_k) < 0.002)
                or capped_strike_lag_ticks >= 2
            )
            cmd_step_k = max(0.0, s_cmd_k - s_prev_meas)
            cmd_vel_mps = cmd_step_k / dt_step if request.mode == "strike" else nom_vel_mps
            startup_accel = descent_iter == 0 and v_axial_k >= 0.30 * cmd_vel_mps
            if not startup_accel:
                peak_lag_axial_post_startup = max(peak_lag_axial_post_startup, lag_axial_k)
            if request.mode == "strike":
                contact_lag_now = (not startup_accel) and (
                    (lag_axial_k > 0.006 + _EPS_M and v_axial_k < 0.55 * nom_vel_mps)
                    or lag_axial_k > 0.010 + _EPS_M
                    or capped_strike_lag_ticks >= 2
                )
            else:
                contact_lag_now = (not startup_accel) and (
                    (lag_axial_k > 0.0025 and v_axial_k < 0.55 * nom_vel_mps)
                    or lag_axial_k > 0.0040
                )
            descent_iter += 1
            strike_compliant_aligned = (
                request.mode == "strike"
                and lag_axial_k > 0.008
                and g_perp_k <= 0.015
                and theta_lag_deg <= 36.0
                and theta_ori_k <= 0.060
            )
            # Substantial lateral bow with lag still rules out a clear-air miss during startup.
            if not aligned and inward_commanded and (contact_lag_now or (request.mode == "strike" and lag_axial_k > 0.008)):
                unaligned_contact_lag_seen = True
            if (aligned or strike_compliant_aligned) and inward_commanded and contact_lag_now:
                free_air_ticks = 0
                if s_onset is None:
                    s_onset = s_meas_k
                    contact_detected = True
                if s_meas_k - s_onset >= 0.004:
                    cross_ticks += 1
                    if cross_ticks >= 2:
                        surface_crossed = True
                else:
                    cross_ticks = 0
                if request.mode == "strike":
                    stop_reason = "strike_contact"
                    break
                if abs(v_axial_k) < 0.002:
                    if s_stall_anchor is None:
                        s_stall_anchor = s_meas_k
                    stall_ticks += 1
                    escalate_ticks += 1
                    # Cap at 12 mm on a dead rigid stop (<0.5 mm yield across 5->12 mm) — and at 8 mm when
                    # bare-hand jaws are already flexing >2.5 mm — to avoid excess lateral arm bow;
                    # allow full 16 mm escalation whenever the mechanism has yielded (surface_crossed or >=0.5 mm).
                    zero_yield_rigid = not surface_crossed and (s_meas_k - s_stall_anchor) < 0.0005
                    bare_jaw_flexing = (
                        not is_holding and gap_k_obs is not None and gap_at_descent_start is not None
                        and (gap_k_obs - gap_at_descent_start) > 0.0025
                    )
                    rigid_stop_capped = zero_yield_rigid and (
                        lead_levels[lead_idx] >= 0.012 or (bare_jaw_flexing and lead_levels[lead_idx] >= 0.008)
                    )
                    can_escalate = (
                        lead_idx < len(lead_levels) - 1
                        and not rigid_stop_capped
                        and (s_prev_meas + lead_levels[lead_idx + 1]) < effective_max_travel_m - 0.0005
                    )
                    esc_need = 1 if zero_yield_rigid else 2
                    stop_esc_need = 2 if zero_yield_rigid else 3
                    stop_stall_need = 4 if zero_yield_rigid else 5
                    if can_escalate and escalate_ticks >= esc_need:
                        lead_idx += 1
                        escalate_ticks = 0
                    elif not can_escalate and escalate_ticks >= stop_esc_need and stall_ticks >= stop_stall_need:
                        if surface_crossed:
                            bottom_confirmed = True
                            stop_reason = "deep_stable_resistance"
                        else:
                            stop_reason = "stable_contact_stop"
                        break
                else:
                    stall_ticks = 0
                    escalate_ticks = 0
                    s_stall_anchor = None
            else:
                if s_onset is not None and not surface_crossed and lag_axial_k <= 0.0022 and v_axial_k >= 0.80 * nom_vel_mps:
                    free_air_ticks += 1
                    if free_air_ticks >= 2:
                        # Clear transient startup/free-air false onset latch
                        s_onset = None
                        contact_detected = False
                        cross_ticks = 0
                else:
                    free_air_ticks = 0
                if s_onset is not None and aligned and s_meas_k - s_onset >= 0.004:
                    cross_ticks += 1
                    if cross_ticks >= 2:
                        surface_crossed = True
                stall_ticks = 0
                escalate_ticks = 0
                s_stall_anchor = None

            if s_meas_k >= effective_max_travel_m - 0.001 - _EPS_M:
                stop_reason = "travel_complete"
                break
            # Give a capped strike at most two settling samples, even if the servo is still creeping.
            if strike_dwell or (request.mode == "press" and s_cmd_k >= effective_max_travel_m - 1e-6
                                and abs(v_axial_k) < 0.002 and not contact_lag_now):
                travel_cap_ticks += 1
                if travel_cap_ticks >= 2:
                    capped_strike_stalled = (
                        strike_dwell and lag_axial_k >= 0.003 - _EPS_M and abs(ds_k) < 0.0005 - _EPS_M
                    )
                    capped_press_stalled = (
                        request.mode == "press"
                        and s_cmd_k >= effective_max_travel_m - 1e-6
                        and lag_axial_k >= 0.0015 - _EPS_M
                        and abs(ds_k) < 0.0005 - _EPS_M
                    )
                    stop_reason = "travel_complete"
                    break
            else:
                travel_cap_ticks = 0

            s_prev_meas = s_meas_k
            s_cmd_prev = s_cmd_k
            prev_lag_axial = lag_axial_k

        p_bottom = np.asarray(state.arms[arm].control_pose.position, dtype=float)
        s_final_descent = float(np.dot(p_bottom - e, u_axis))

        # Phase 3: Capture bottom-of-press RGB snapshot BEFORE any lift command
        _no_retract_stops = {"unsafe_motion", "operator_recovery_required"}
        if descent_steps > 0 and stop_reason not in _no_retract_stops and on_bottom is not None:
            on_bottom(state)

        # Phase 4: Clean upward retraction along -u_axis starting from measured p_bottom
        retract_completed = False
        retract_error: dict | None = None
        retract_blocked_detail: dict | None = None
        if descent_steps > 0 and not state.ended and stop_reason not in _no_retract_stops:
            s_anchor = s_onset if s_onset is not None else s_final_descent
            s_retract = min(0.0, s_final_descent, s_anchor - request.retract_m)
            s_retract_eff = s_retract
            if not self._within_workspace(p_bottom + (s_retract_eff - s_final_descent) * u_axis) and self._within_workspace(p_bottom):
                lo_s, hi_s = s_retract, s_final_descent
                for _ in range(12):
                    mid_s = 0.5 * (lo_s + hi_s)
                    if self._within_workspace(p_bottom + (mid_s - s_final_descent) * u_axis):
                        hi_s = mid_s
                    else:
                        lo_s = mid_s
                s_retract_eff = hi_s
            retract_dist = max(0.0, s_final_descent - s_retract_eff)
            gross_contact_fault = bool(
                stop_reason in {"edge_pinched", "deflected"}
                and isinstance(stop_evidence, dict)
                and (stop_evidence.get("gross_pinch") or stop_evidence.get("gross_deflection"))
            )
            retract_step_m = 0.005 if gross_contact_fault else 0.025
            max_retract_ticks = min(36, math.ceil(retract_dist / 0.005) + 10)
            s_cur = s_final_descent
            step_size = retract_step_m
            goal_region_tried = False
            rewind_needed = False

            def _check_retract_safety(prev_st, cur_st, *, max_delta_rad: float = 0.55):
                nonlocal stop_reason, stop_evidence, rewind_needed
                motion_r, unsafe_r = self._motion(prev_st, cur_st, {arm})
                prev_j = list(prev_st.arms[arm].joints) if arm in prev_st.arms else []
                cur_j = list(cur_st.arms[arm].joints) if arm in cur_st.arms else []
                if prev_j and len(prev_j) == len(cur_j):
                    jd = np.abs(np.subtract(cur_j, prev_j))
                    if not np.isfinite(jd).all() or float(np.max(jd)) > max_delta_rad:
                        prior = {"prior_stop_reason": stop_reason, "prior_stop_evidence": stop_evidence}
                        stop_reason = "unsafe_motion"
                        stop_evidence = {
                            "arm": arm,
                            "stage": "retract",
                            "reason": "joint_jump_detected",
                            "max_joint_delta_rad": float(np.max(jd)) if np.isfinite(jd).all() else None,
                            **prior,
                        }
                        rewind_needed = False
                        return False
                if unsafe_r:
                    prior = {"prior_stop_reason": stop_reason, "prior_stop_evidence": stop_evidence}
                    stop_reason = "unsafe_motion"
                    stop_evidence = {"arm": arm, "stage": "retract", "arms": motion_r, "unsafe_arms": unsafe_r, **prior}
                    rewind_needed = False
                    return False
                return True

            for _ in range(max_retract_ticks):
                if state.ended:
                    break
                s_meas_now = float(np.dot(np.asarray(state.arms[arm].control_pose.position, dtype=float) - e, u_axis))
                if s_meas_now <= s_retract_eff + 0.003:
                    retract_completed = True
                    break
                s_next = max(s_retract_eff, s_cur - step_size)
                p_next = p_bottom + (s_next - s_final_descent) * u_axis
                if not self._within_workspace(p_next):
                    rewind_needed = True
                    break
                prev_state = state
                cmd_arms = self._hold_other_arms(state, arm)
                cmd_arms[arm] = ArmCommand(pose=_pose(np.r_[p_next, q_entry]), gripper=preserved_gripper)
                receipt = self._advance(PoseCommand(arms=cmd_arms, solver="native"))
                state = receipt.state
                if not receipt.accepted:
                    retract_error = _rejection_evidence(receipt.diagnostics)
                    if state.ended:
                        break
                    if step_size > 0.0055:
                        step_size = max(0.005, step_size * 0.5)
                        continue
                    if not goal_region_tried and metadata.get("goal_region_search"):
                        goal_region_tried = True
                        p_goal = p_bottom + (s_retract_eff - s_final_descent) * u_axis
                        try:
                            recovered = self.backend.solve_goal_region(GoalRegionRequest(
                                arm=arm,
                                goal=_pose(np.r_[p_goal, q_entry]),
                                position_tolerance_m=0.015,
                                orientation_tolerance_rad=0.06,
                                expected_state_version=state.state_version,
                            ))
                        except (EnvironmentRequestError, RequestRejected):
                            recovered = None
                        if (recovered is not None and recovered.found
                                and getattr(recovered, "state_version", state.state_version) == state.state_version):
                            alt_arms = self._hold_other_arms(state, arm)
                            alt_arms[arm] = ArmCommand(pose=recovered.pose, gripper=preserved_gripper)
                            alt_receipt = self._advance(PoseCommand(arms=alt_arms, solver="native"))
                            state = alt_receipt.state
                            if alt_receipt.accepted:
                                total_cmd_steps += 1
                                retract_steps += max(1, state.native_steps - prev_state.native_steps)
                                if not _check_retract_safety(prev_state, state, max_delta_rad=1.0):
                                    break
                                s_cur = float(np.dot(np.asarray(state.arms[arm].control_pose.position, dtype=float) - e, u_axis))
                                continue
                    rewind_needed = True
                    break
                total_cmd_steps += 1
                retract_steps += max(1, state.native_steps - prev_state.native_steps)
                if not _check_retract_safety(prev_state, state, max_delta_rad=0.35 if step_size <= 0.008 else 0.55):
                    break
                s_cur = float(np.dot(np.asarray(state.arms[arm].control_pose.position, dtype=float) - e, u_axis))
                if s_cur <= s_retract_eff + 0.003:
                    retract_completed = True
                    break

            if (not retract_completed and rewind_needed and not state.ended
                    and stop_reason != "unsafe_motion"
                    and len(descent_joints) >= 2 and hasattr(self.backend, "step_joints")):
                for target_j in reversed(descent_joints[:-1]):
                    if state.ended:
                        break
                    cur_j_arr = np.asarray(state.arms[arm].joints, dtype=float)
                    tgt_j_arr = np.asarray(target_j, dtype=float)
                    if (cur_j_arr.shape != tgt_j_arr.shape
                            or not np.isfinite(cur_j_arr).all()
                            or not np.isfinite(tgt_j_arr).all()
                            or float(np.max(np.abs(tgt_j_arr - cur_j_arr))) > 0.50):
                        retract_error = {
                            "arm": arm,
                            "reason": "rewind_joint_jump_rejected",
                            "max_joint_delta_rad": (
                                float(np.max(np.abs(tgt_j_arr - cur_j_arr)))
                                if cur_j_arr.shape == tgt_j_arr.shape and np.isfinite(cur_j_arr).all() and np.isfinite(tgt_j_arr).all()
                                else None
                            ),
                        }
                        break
                    prev_state = state
                    cmd_arms = self._held_joints(state, {arm: preserved_gripper})
                    cmd_arms[arm] = JointTarget(joints=list(target_j), gripper=preserved_gripper)
                    receipt = self._advance(JointCommand(arms=cmd_arms))
                    state = receipt.state
                    if not receipt.accepted:
                        retract_error = _rejection_evidence(receipt.diagnostics)
                        break
                    total_cmd_steps += 1
                    retract_steps += max(1, state.native_steps - prev_state.native_steps)
                    if not _check_retract_safety(prev_state, state):
                        break
                s_after_rewind = float(np.dot(np.asarray(state.arms[arm].control_pose.position, dtype=float) - e, u_axis))
                # If entry_pose was closer than retract_m to contact, try finishing the final clear-air lift from entry.
                if not state.ended and stop_reason != "unsafe_motion" and s_after_rewind <= 0.004 and s_after_rewind > s_retract_eff + 0.003:
                    p_entry_now = np.asarray(state.arms[arm].control_pose.position, dtype=float)
                    for _ in range(min(8, math.ceil((s_after_rewind - s_retract_eff) / 0.008) + 2)):
                        if state.ended:
                            break
                        s_now = float(np.dot(np.asarray(state.arms[arm].control_pose.position, dtype=float) - e, u_axis))
                        if s_now <= s_retract_eff + 0.003:
                            break
                        s_next = max(s_retract_eff, s_now - 0.008)
                        p_next = p_entry_now + (s_next - s_after_rewind) * u_axis
                        if not self._within_workspace(p_next):
                            break
                        prev_state = state
                        cmd_arms = self._hold_other_arms(state, arm)
                        cmd_arms[arm] = ArmCommand(pose=_pose(np.r_[p_next, q_entry]), gripper=preserved_gripper)
                        rec2 = self._advance(PoseCommand(arms=cmd_arms, solver="native"))
                        state = rec2.state
                        if not rec2.accepted:
                            break
                        total_cmd_steps += 1
                        retract_steps += max(1, state.native_steps - prev_state.native_steps)
                        if not _check_retract_safety(prev_state, state):
                            break
                    s_after_rewind = float(np.dot(np.asarray(state.arms[arm].control_pose.position, dtype=float) - e, u_axis))
                if stop_reason != "unsafe_motion" and s_after_rewind <= 0.004 and (
                    s_anchor - s_after_rewind >= 0.015
                    or s_max_meas - s_after_rewind >= 0.015
                    or s_anchor <= 0.004
                ):
                    retract_completed = True

            s_final_after = float(np.dot(np.asarray(state.arms[arm].control_pose.position, dtype=float) - e, u_axis))
            retract_shortfall_m = max(0.0, float(s_final_after - s_retract_eff))
            retract_orientation_drift_rad = float(
                quaternion_distance(quaternion(state.arms[arm].control_pose.quaternion), q_entry)
            )
            if not retract_completed and stop_reason != "unsafe_motion" and s_final_after <= s_retract_eff + 0.004:
                retract_completed = True
            if state.ended and not retract_completed and stop_reason != "unsafe_motion":
                stop_reason = "native_end"
            elif not retract_completed and not state.ended and stop_reason not in {"planning_rejected", "unsafe_motion"}:
                detail = retract_error or {"arm": arm, "final_depth_m": s_final_after, "target_retract_depth_m": s_retract_eff}
                if stop_reason in {"edge_pinched", "deflected"}:
                    retract_blocked_detail = detail
                else:
                    stop_reason = "retract_blocked"
                    stop_evidence = detail
        else:
            s_final_after = s_final_descent

        s_anchor_report = s_onset if s_onset is not None else s_final_descent
        deepest_off_axis_vec = (p_deepest_meas - e) - s_max_meas * u_axis
        deepest_off_axis_m = float(np.linalg.norm(deepest_off_axis_vec))
        deepest_off_axis_dir = (
            (deepest_off_axis_vec / deepest_off_axis_m).tolist()
            if deepest_off_axis_m >= 1e-4
            else [0.0, 0.0, 0.0]
        )
        deepest_aligned_off_axis_vec = (p_deepest_aligned_meas - e) - s_max_aligned_meas * u_axis
        deepest_aligned_off_axis_m = float(np.linalg.norm(deepest_aligned_off_axis_vec))
        deepest_aligned_off_axis_dir = (
            (deepest_aligned_off_axis_vec / deepest_aligned_off_axis_m).tolist()
            if deepest_aligned_off_axis_m >= 1e-4
            else [0.0, 0.0, 0.0]
        )
        final_descent_off_axis_vec = (p_bottom - e) - s_final_descent * u_axis
        final_descent_off_axis_m = float(np.linalg.norm(final_descent_off_axis_vec))
        final_descent_off_axis_dir = (
            (final_descent_off_axis_vec / final_descent_off_axis_m).tolist()
            if final_descent_off_axis_m >= 1e-4
            else [0.0, 0.0, 0.0]
        )
        metrics = {
            "entry_position_m": e.tolist(),
            "deepest_control_pose_xyz_m": p_deepest_meas.tolist(),
            "deepest_off_axis_m": deepest_off_axis_m,
            "deepest_off_axis_vector_m": deepest_off_axis_vec.tolist(),
            "deepest_off_axis_direction_world": deepest_off_axis_dir,
            "deepest_aligned_depth_m": s_max_aligned_meas,
            "deepest_aligned_control_pose_xyz_m": p_deepest_aligned_meas.tolist(),
            "deepest_aligned_off_axis_m": deepest_aligned_off_axis_m,
            "deepest_aligned_off_axis_direction_world": deepest_aligned_off_axis_dir,
            "final_descent_control_pose_xyz_m": p_bottom.tolist(),
            "final_descent_off_axis_m": final_descent_off_axis_m,
            "final_descent_off_axis_vector_m": final_descent_off_axis_vec.tolist(),
            "final_descent_off_axis_direction_world": final_descent_off_axis_dir,
            "axis_unit": u_axis.tolist(),
            "planned_max_travel_m": effective_max_travel_m,
            "contact_onset_depth_m": s_onset,
            "max_depth_m": s_max_meas,
            "final_descent_depth_m": s_final_descent,
            "rebound_m": max(0.0, s_max_meas - s_final_descent),
            "peak_lag_axial_m": peak_lag_axial,
            "peak_lateral_lag_m": peak_g_perp,
            "peak_off_axis_m": peak_d_perp,
            "peak_lag_angle_deg": peak_theta_lag_deg,
            "peak_orientation_error_rad": peak_theta_ori,
            "max_gap_delta_m": round(max_gap_delta, 5),
            "retract_target_depth_m": s_retract_eff,
            "retract_final_depth_m": s_final_after,
            "retract_shortfall_m": round(retract_shortfall_m, 4),
            "retract_orientation_drift_rad": round(retract_orientation_drift_rad, 4),
            "retract_clearance_above_onset_m": s_anchor_report - s_final_after,
            "retract_clearance_above_bottom_m": s_max_meas - s_final_after,
            "max_lead_used_m": max_lead_used,
            "lead_schedule_m": list(lead_levels),
        }
        return _build_feedback(
            state,
            stop_reason=stop_reason,
            stop_evidence=stop_evidence,
            contact_detected=contact_detected,
            surface_crossed=surface_crossed,
            bottom_confirmed=bottom_confirmed,
            retract_completed=retract_completed,
            metrics=metrics,
            deflection=deflection_info,
        )


class ClientPrimitiveBackend:
    """Adapt ``EnvironmentClient`` to the motion program's step interface.

    The adapter keeps the latest state returned by each HTTP receipt, so the
    next command carries the exact ``state_version`` it was planned against.
    This avoids a read-before-every-step request while preserving the service's
    stale-observation guard.  The service remains responsible for one physical
    step; this object only translates its reply for tool-side orchestration.
    """

    def __init__(self, client, state: EnvironmentState | None = None, *, on_reply=None) -> None:
        self.client = client
        if client.info is None:
            raise RuntimeError("EnvironmentClient.connect() must precede motion tools")
        self.description = client.info.environment
        self._state = state.model_copy(deep=True) if state is not None else None
        self.last_reply = None
        self.on_reply = on_reply

    def read_state(self) -> EnvironmentState:
        if self._state is None:
            manifest = self.client.record(-1)
            self._state = EnvironmentState.model_validate(manifest["state"])
        return self._state.model_copy(deep=True)

    def _step(self, command) -> StepReceipt:
        before = self.read_state()
        reply = self.client.step(StepRequest(
            command=command, expected_state_version=before.state_version,
        ))
        self.last_reply = reply
        self._state = reply.state_after.model_copy(deep=True)
        if self.on_reply is not None:
            self.on_reply(reply)
        feedback = dict(reply.feedback)
        return StepReceipt(
            accepted=bool(feedback.get("accepted", True)),
            state=self._state,
            diagnostics=dict(feedback.get("diagnostics", feedback)),
            execution_outcome=feedback.get("execution_outcome"),
            stop_confirmed=feedback.get("stop_confirmed"),
            requires_operator_recovery=bool(feedback.get("requires_operator_recovery")),
        )

    def step_pose(self, command: PoseCommand) -> StepReceipt:
        return self._step(command)

    def step_joints(self, command: JointCommand) -> StepReceipt:
        return self._step(command)

    def step_native(self, command: NativeCommand) -> StepReceipt:
        return self._step(command)

    def step_path(self, command: PathCommand) -> StepReceipt:
        return self._step(command)

    def solve_goal_region(self, request: GoalRegionRequest):
        return self.client.solve_goal_region(request)

    def preview_joints(self, commands) -> dict:
        return self.client.preview(PreviewRequest(commands=commands, expected_state_version=self.read_state().state_version) if isinstance(commands, list) else commands)
