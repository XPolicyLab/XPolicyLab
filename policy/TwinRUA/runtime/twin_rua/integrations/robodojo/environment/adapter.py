"""RoboDojo primitives driven by public observations and acknowledged actions."""

from __future__ import annotations

import math
import os
import time
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from threading import get_ident
from typing import Any

import numpy as np

from twin_rua.integrations.robodojo.environment.finalization import finish_policy
from twin_rua.integrations.robodojo.environment.camera_projection import CAMERA_NAMES, camera_frame
from twin_rua.integrations.robodojo.environment.kinematics import (
    GRASP_SITE,
    GRASP_SITE_DESCRIPTION,
    T_NATIVE_FROM_GRASP,
    DualKinematics,
    grasp_pose,
    native_pose,
    pose_vector,
)
from twin_rua.integrations.robodojo.environment.native_compat import plan_eef_step
from twin_rua.services.environment.contracts import (
    GoalRegionRequest,
    GoalRegionReply,
    ActionCommand,
    ArmCommand,
    ArmDescription,
    ArmControlCapabilities,
    ArmState,
    CameraDescription,
    EnvironmentDescription,
    EnvironmentState,
    JointCommand,
    JointTarget,
    NativeCommand,
    Pose,
    PoseCommand,
    PathCommand,
    RequestRejected,
    StepReceipt,
)
from twin_rua.services.environment.snapshots import CapturedObservation


def _quaternion_distance(left, right) -> float:
    """Return the shortest angular distance without depending on tool math."""
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    left /= np.linalg.norm(left)
    right /= np.linalg.norm(right)
    return 2.0 * math.acos(float(np.clip(abs(np.dot(left, right)), 0.0, 1.0)))


class Adapter:
    def __init__(self, bridge, output, robot, solver, *, episode_id="episode", ik_joint_delta_guard=True):
        self.bridge = bridge
        self._path_cache = {}
        self._path_cache_state = None
        self._phase_retries = {}
        self.output, self.episode_id = Path(output), episode_id
        self.ik_joint_delta_guard = ik_joint_delta_guard
        self.started = self.closed = False
        self.stop_reason = self.finish_request = None
        self.robots = dict.fromkeys(("left", "right"), robot)
        self.gripper_geometry = dict.fromkeys(self.robots, robot.gripper)
        self.gripper_limits = dict.fromkeys(self.robots, robot.gripper_limits[0])
        self.ik_solvers = dict.fromkeys(self.robots, solver)
        self.link6_from_optical = robot.link6_from_optical
        self.description = EnvironmentDescription(
            arms=[ArmDescription(
                name=name, control_frame=GRASP_SITE,
                grasp_site_description=GRASP_SITE_DESCRIPTION,
                rotation_radius_m=float(np.linalg.norm(T_NATIVE_FROM_GRASP[:3, 3])),
                joint_names=list(self.robots[name].arm_joints_name), joint_tracking_tolerance_rad=.35,
                control=ArmControlCapabilities(commands=["joints", "pose"], pose_solver="native", joint_preview=True),
            ) for name in ("left", "right")],
            cameras=[CameraDescription(name=name, role="scene" if name == "head" else "wrist",
                                       has_depth=False, has_calibration=True)
                     for name in CAMERA_NAMES],
            control_frequency_hz=25, max_episode_steps=10000, action_binding="robodojo_pi05",
            metadata={"ik_joint_delta_guard": ik_joint_delta_guard,
                      "goal_region_search": True,
                      "safe_path_preview": True, "joint_home": True,
                      "workspace_bounds": [[-1., -.8, .5], [1., .8, 1.3]]},
        )
        self.fk = None
        self.gripper_commands: dict[str, float] = {}
        self.openings = {}

        from .settling import SETTLE_MODES

        self.settle_mode = os.environ.get("RD_SETTLE_MODE", "all")
        if self.settle_mode not in SETTLE_MODES:
            raise ValueError(f"RD_SETTLE_MODE must be one of {sorted(SETTLE_MODES)}")
        self._last_open_step: dict[str, int] = {}

    @property
    def steps(self):
        return self.bridge.steps

    @property
    def ended(self):
        return self.bridge.ended

    def start(self) -> EnvironmentState:
        if self.started:
            raise RequestRejected("Episode already started")
        self.started = True
        self.fk = DualKinematics(self.robots)
        state = self.bridge.obs["state"]
        self.gripper_commands = {name: float(state[f"{name}_ee_joint_state"][0]) for name in self.robots}
        self._observe(state)
        self.fk.check()
        self._initialize_robot_geometry()
        initial = self.read_state()
        self.initial_joints = {name: tuple(arm.joints) for name, arm in initial.arms.items()}
        return initial

    def _initialize_robot_geometry(self):
        from .interarm import ArmCollisionModel, InterArm

        robot = self.robots["left"]
        model_id = robot.model["asset_sha256"]["X5A.urdf"]
        self.interarm = InterArm({name: ArmCollisionModel(robot.model, robot.arm_joints_name, robot.meshes)
                                  for name in self.robots})
        self.description.metadata.update({
            "gripper_opening_models": {name: g.model for name, g in self.gripper_geometry.items()},
            "robot_manual": "robodojo/robot-reference.md",
            "artifact_payloads": {"robot_calibration": {
                "schema_version": 1, "models": {model_id: robot.model},
                "arms": {name: {"model_id": model_id, "hand": robot.gripper.summary} for name in self.robots},
            }},
        })

        from twin_rua.integrations.robot_resources import add_robot_resources
        add_robot_resources(self.description)

    def _raw_joint_limits(self, arm):
        return self.robots[arm].arm_limits

    def _joint_limits(self, arm):
        from .ik.recovery import x5_physical_joint_limits
        robot = self.robots[arm]
        return x5_physical_joint_limits(getattr(robot, "arm_joints_name", ()), self._raw_joint_limits(arm))

    def _active(self):
        if not self.started or self.ended or self.bridge.sealed:
            raise RequestRejected("Native episode is not active")

    def _observe(self, state):
        from .gripper_geometry import estimate_opening
        self.fk.update(state)
        for name, gripper in self.gripper_geometry.items():
            applied = float(state[f"{name}_ee_joint_state"][0])
            previous = self.openings.get(name)
            self.openings[name] = estimate_opening(
                gripper, applied, self.gripper_commands[name], previous[0] if previous else None,
            )

    def read_state(self) -> EnvironmentState:
        if not self.started:
            raise RequestRejected("Episode has not started")
        raw = self.bridge.obs
        native, arms = raw["state"], {}
        for name, gripper in self.gripper_geometry.items():
            control = grasp_pose(native[f"{name}_ee_pose"])
            gap, deadband = self.openings[name]
            opening = np.clip((gap - gripper.zero_gap) / (gripper.model["max_opening_m"] - gripper.zero_gap), 0., 1.)
            applied = float(native[f"{name}_ee_joint_state"][0])
            target = self.gripper_commands[name]
            arms[name] = ArmState(
                control_pose=Pose(position=control["position"], quaternion=control["quaternion_wxyz"]),
                joints=native[f"{name}_arm_joint_state"].tolist(), gripper=float(opening),
                gripper_command=target,
                metadata={"gripper_opening_m": gap,
                          "gripper_target_opening_m": gripper.target_opening(target),
                          "gripper_applied_command": applied,
                          "gripper_applied_target_opening_m": gripper.target_opening(applied),
                          "T_world_from_root": self.fk.root(name).tolist(),
                          **deadband},
            )
        return EnvironmentState(
            arms=arms, state_version=self.steps, native_steps=self.steps, ended=self.ended,
            metadata={"instruction": raw["instruction"]},
        )

    def _complete(self, command):
        if set(command.arms) != set(self.robots):
            raise RequestRejected("A control step must contain both complete arms")

    def _check_joint_target(self, arm, target, *, measured=None):
        from .ik.recovery import MEASURED_LIMIT_OVERSHOOT_RAD

        use_raw = getattr(self._joint_limits, "__func__", None) is Adapter._joint_limits and hasattr(self, "robots")
        values = np.asarray(target.joints, dtype=float)
        limits = self._raw_joint_limits(arm) if use_raw else self._joint_limits(arm)
        if values.shape != (len(limits),) or not np.isfinite(values).all():
            raise RequestRejected(f"Invalid {arm} joint target")
        tol = 1e-5
        if measured is not None:
            meas = np.asarray(measured, dtype=float)
            if meas.shape == values.shape and np.isfinite(meas).all() and np.allclose(values, meas, atol=1e-5, rtol=0):
                tol = MEASURED_LIMIT_OVERSHOOT_RAD
        if np.any(values < limits[:, 0] - tol) or np.any(values > limits[:, 1] + tol):
            raise RequestRejected(f"{arm} joint target exceeds limits")

    def _clamp_measured_hold(self, arm, joints, measured):
        from .ik.recovery import MEASURED_LIMIT_OVERSHOOT_RAD

        arr = np.asarray(joints, dtype=float)
        meas = np.asarray(measured, dtype=float)
        if arr.shape != meas.shape or not np.allclose(arr, meas, atol=1e-5, rtol=0):
            return list(joints)
        use_raw = getattr(self._joint_limits, "__func__", None) is Adapter._joint_limits
        if use_raw and not hasattr(self, "robots"):
            return list(joints)
        limits = self._raw_joint_limits(arm) if use_raw else self._joint_limits(arm)
        if arr.shape != (len(limits),) or not np.isfinite(arr).all():
            return list(joints)
        overshoot = np.maximum(limits[:, 0] - arr, arr - limits[:, 1])
        if 0.0 < float(np.max(overshoot)) <= MEASURED_LIMIT_OVERSHOOT_RAD:
            return np.clip(arr, limits[:, 0], limits[:, 1]).tolist()
        return list(joints)

    def validate_commands(self, commands: list[ActionCommand], mode: str) -> None:
        self._active()
        initial = self.read_state()
        previous = {name: np.asarray(arm.joints) for name, arm in initial.arms.items()}
        for command in commands:
            if isinstance(command, NativeCommand):
                raise RequestRejected("RoboDojo does not accept opaque native actions")
            self._complete(command)
            for name, target in command.arms.items():
                if isinstance(target, JointTarget):
                    self._check_joint_target(name, target, measured=initial.arms[name].joints if name in initial.arms else None)
                    values = np.asarray(target.joints)
                    if np.max(np.abs(values - previous[name])) > .25:
                        raise RequestRejected(f"{name} action prefix has a joint jump over 0.25 rad")
                    previous[name] = values
                elif mode == "eef":
                    p = initial.arms[name].control_pose
                    measured = [*p.position, *p.quaternion]
                    displacement = np.linalg.norm(np.asarray(target.pose.position) - measured[:3])
                    rotation = _quaternion_distance(target.pose.quaternion, measured[3:])
                    if displacement > .05 + 1e-10 or rotation > .35 + 1e-10:
                        raise RequestRejected("EEF target exceeds 5 cm or 0.35 rad from measured grasp site")

    def _step(self, commands):
        action = {}
        for name, command in commands.items():
            action[f"{name}_arm_joint_state"] = np.asarray(command["joints"], dtype=np.float32)
            action[f"{name}_ee_joint_state"] = np.array([command["gripper"]], dtype=np.float32)
        self.bridge.step(action)
        for name, command in commands.items():
            if command["gripper"] > self.gripper_commands[name] + .08:
                self._last_open_step[name] = self.steps
        self.gripper_commands = {name: float(command["gripper"]) for name, command in commands.items()}
        if not self.ended:
            self._observe(self.bridge.obs["state"])

    def _recovery(self, arm):
        from .ik.recovery import Recovery
        solver, model = self.ik_solvers[arm], self.fk.native_fk[arm]
        guard = self.ik_joint_delta_guard
        root = self.fk.root(arm)
        origin = pose_vector(root).tolist()
        site = self.fk.fk[arm]
        batch = getattr(self, "_batch_recoveries", None)
        if batch is None or batch[0] != get_ident():
            return Recovery(solver, model, self._joint_limits(arm), root, origin, guard=guard, site_fk=site)
        entries = batch[2]
        if arm not in entries:
            entries[arm] = Recovery(solver, model, self._joint_limits(arm), root, origin, guard=guard, site_fk=site)
        return entries[arm]

    @contextmanager
    def _preview_batch(self, state):
        from .ik.goal_region import fast_preview_search

        self._batch_goal_regions = {}
        self._batch_recoveries = get_ident(), state, {}
        try:
            with fast_preview_search(enabled=os.getenv("RD_FAST_PREVIEW") == "1", boxes=self._batch_goal_regions):
                yield
        finally:
            self._batch_goal_regions = None
            self._batch_recoveries = None

    def _solve_ik(self, arm, target, current, **tolerances):
        recovery = self._recovery(arm)
        return recovery.solve(target, current, **tolerances)

    def solve_goal_region(self, request: GoalRegionRequest) -> GoalRegionReply:
        from .ik.goal_region import search
        self._active()
        state = self.read_state()
        if request.expected_state_version != state.state_version:
            raise RequestRejected("Goal-region observation is stale")
        if request.arm not in self.robots:
            raise RequestRejected("Unknown arm")
        recovery = self._recovery(request.arm)
        result = search(
            recovery, self.fk.fk[request.arm], state.arms[request.arm].joints, request.goal,
            request.position_tolerance_m, request.orientation_tolerance_rad,
        )
        return GoalRegionReply(state_version=state.state_version, **result)

    def step_pose(self, command: PoseCommand) -> StepReceipt:
        self._active()
        self._complete(command)
        before = self.read_state()
        holds = {name: target for name, target in command.arms.items() if isinstance(target, JointTarget)}
        clamped_holds = {}
        for name, target in holds.items():
            meas = before.arms[name].joints if name in before.arms else None
            self._check_joint_target(name, target, measured=meas)
            dumped = target.model_dump()
            if meas is not None:
                dumped["joints"] = self._clamp_measured_hold(name, dumped["joints"], meas)
            clamped_holds[name] = dumped
        action = {}
        for name, target in command.arms.items():
            if isinstance(target, ArmCommand):
                action[f"{name}_ee_pose"] = native_pose(target.pose.position, target.pose.quaternion)
                action[f"{name}_ee_joint_state"] = [target.gripper]
        plan = plan_eef_step(before, action, ik_joint_delta_guard=self.ik_joint_delta_guard,
                             joint_holds=clamped_holds, solve=self._solve_ik)
        if not plan["accepted"]:
            return StepReceipt(accepted=False, state=before, diagnostics=plan)
        commands, diagnostic = plan.pop("commands"), plan
        rejection = self._guard_interarm(before, commands)
        if rejection is not None:
            return rejection
        self._step(commands)
        diagnostic["commanded_joints"] = {name: value["joints"] for name, value in commands.items()}
        return StepReceipt(accepted=True, state=self.read_state(), diagnostics=diagnostic)

    def step_joints(self, command: JointCommand) -> StepReceipt:
        from .native_compat import MAX_IK_JOINT_DELTA_RAD

        self._active()
        self._complete(command)
        before = self.read_state()
        commands = {}
        for name, target in command.arms.items():
            meas = before.arms[name].joints if name in before.arms else None
            self._check_joint_target(name, target, measured=meas)
            dumped = target.model_dump()
            if meas is not None:
                dumped["joints"] = self._clamp_measured_hold(name, dumped["joints"], meas)
                if getattr(self, "ik_joint_delta_guard", True):
                    meas_arr = np.asarray(meas, dtype=float)
                    cmd_arr = np.asarray(dumped["joints"], dtype=float)
                    if (not np.isfinite(meas_arr).all()
                            or not np.isfinite(cmd_arr).all()
                            or meas_arr.shape != cmd_arr.shape
                            or float(np.max(np.abs(cmd_arr - meas_arr))) > MAX_IK_JOINT_DELTA_RAD):
                        return StepReceipt(
                            accepted=False, state=before, execution_outcome="none",
                            diagnostics={
                                "reason": "joint_jump", "arm": name,
                                "max_joint_delta_rad": (
                                    float(np.max(np.abs(cmd_arr - meas_arr)))
                                    if np.isfinite(meas_arr).all() and np.isfinite(cmd_arr).all() and meas_arr.shape == cmd_arr.shape
                                    else None
                                ),
                            },
                        )
            commands[name] = dumped
        rejection = self._guard_interarm(before, commands)
        if rejection is not None:
            return rejection
        self._step(commands)
        return StepReceipt(accepted=True, state=self.read_state(), diagnostics={
            "commanded_joints": {name: value["joints"] for name, value in commands.items()},
        })

    def _guard_interarm(self, state, commands):
        from .safe_path import CLEARANCE_M, check_measured
        stationary = all(np.array_equal(arm.joints, commands[name]["joints"]) for name, arm in state.arms.items())
        distance, allowed, _, _ = check_measured(self, state, commands, stationary=stationary, final=True)
        if not allowed:
            if "obstacle_collision" in distance or "self_collision" in distance:
                return StepReceipt(accepted=False, state=state, execution_outcome="none", diagnostics=distance)
            return StepReceipt(accepted=False, state=state, execution_outcome="none",
                               diagnostics={"reason": "inter_arm_collision", "inter_arm": {"required_clearance_m": CLEARANCE_M, **distance}})
        return None

    @staticmethod
    def _canonical_quat(q):
        arr = np.asarray(q, dtype=float)
        norm = float(np.linalg.norm(arr))
        if norm > 1e-12:
            arr = arr / norm
        for val in arr:
            if abs(float(val)) > 1e-6:
                if val < 0:
                    arr = -arr
                break
        return tuple(float(v) for v in arr)

    @staticmethod
    def _quat_distance(a, b):
        dot = float(np.clip(abs(float(np.dot(a, b))), 0.0, 1.0))
        return 2.0 * float(np.arccos(dot))

    @classmethod
    def _command_cache_descriptor(cls, command):
        arms_desc = []
        for name in sorted(command.arms):
            target = command.arms[name]
            if isinstance(target, ArmCommand):
                arms_desc.append((
                    name, "pose",
                    tuple(float(v) for v in target.pose.position),
                    cls._canonical_quat(target.pose.quaternion),
                    float(target.gripper),
                ))
            else:
                arms_desc.append((
                    name, "joints",
                    tuple(float(v) for v in target.joints),
                    float(target.gripper),
                ))
        return (
            bool(command.return_to_initial),
            int(command.max_segments),
            round(float(command.segment_m), 6),
            round(float(command.position_tolerance_m), 6),
            round(float(command.orientation_tolerance_rad), 6),
            round(float(command.min_duration_s), 6),
            tuple(arms_desc),
        )

    @classmethod
    def _descriptors_equivalent(cls, left, right):
        if left[:6] != right[:6] or len(left[6]) != len(right[6]):
            return False
        for a, b in zip(left[6], right[6]):
            if a[:2] != b[:2] or a[-1] != b[-1]:
                return False
            if a[1] == "pose":
                if float(np.linalg.norm(np.subtract(a[2], b[2]))) > 2.5e-5:
                    return False
                if cls._quat_distance(a[3], b[3]) > 5e-5:
                    return False
            elif a != b:
                return False
        return True

    def _plan_path(self, command, state):
        from .safe_path import _interarm_escape_enabled, plan

        # Owner-thread access serializes misses. A change in measured poses,
        # gripper gaps, drive intent or joints invalidates previous plans.
        signature = (state.state_version, state.native_steps, _interarm_escape_enabled(), tuple(
            (name, arm.model_dump_json()) for name, arm in sorted(state.arms.items())))
        if signature != self._path_cache_state:
            self._path_cache_state = signature
            self._path_cache.clear()
        key = command.model_copy(update={"arms": dict(sorted(command.arms.items()))}).model_dump_json()
        entry = self._path_cache.get(key)
        if entry is None:
            descriptor = self._command_cache_descriptor(command)
            if os.environ.get("RD_BATCH15_IK_CACHE", "1").strip().casefold() in ("1", "true", "on"):
                entry = next((item for item in self._path_cache.values()
                              if self._descriptors_equivalent(descriptor, item[0])), None)
        cached = entry is not None
        if not cached:
            entry = descriptor, plan(self, command, state)
            if len(self._path_cache) >= 64:
                self._path_cache.pop(next(iter(self._path_cache)))
            self._path_cache[key] = entry
        rows, report = deepcopy(entry[1])
        return rows, {**report, "cache_hit": cached}

    def preview_path(self, command: PathCommand) -> dict:
        from .safe_path import add_grasp_closure_warnings

        self._active()
        before = self.read_state()
        rows, report = self._plan_path(command, before)
        add_grasp_closure_warnings(self, before, rows, report)
        report.pop("_prefix", None)
        after = self.read_state()
        unchanged = before.arms == after.arms and before.native_steps == after.native_steps
        if not unchanged:
            raise RuntimeError("Read-only reach preview observed an unexpected state change")
        return {**report, "native_steps_before": before.native_steps,
                "native_steps_after": after.native_steps, "executed_native_steps": 0,
                "robot_state_unchanged": unchanged, "state_version": after.state_version}

    def preview_after(self, prefix: PathCommand, commands: list[PathCommand]) -> dict:
        return self.preview_paths(commands, start_path=prefix)

    def preview_paths(self, commands: list[PathCommand], *, start_path: PathCommand | None = None) -> dict:
        from .safe_path import (
            active_preview_deadline, add_grasp_closure_warnings, enter_preview_deadline, exit_preview_deadline,
            nearest_alternative, plan, predicted_state, remaining_command,
        )

        self._active()
        commands = list(commands)
        before = self.read_state()
        results = []
        batch_deadline = (time.monotonic() + 12.0) if len(commands) > 1 else None
        # Push ONLY this call's own batch deadline; never re-wrap an outer deadline into a fresh box.
        token, active_box = enter_preview_deadline(self, batch_deadline)
        try:
            start = before
            if start_path is not None:
                rows, initial = self._plan_path(start_path, before)
                if not rows or not initial["feasible"]:
                    raise RequestRejected("Preview prefix is no longer feasible")
                start = predicted_state(self, before, rows[-1])
            with self._preview_batch(start):
                for command in commands:
                    if start_path is None:
                        rows, report = self._plan_path(command, start)
                    else:
                        # Never publish speculative plans in the measured-state execution cache.
                        command = remaining_command(command, start, command.max_segments)
                        rows, report = plan(self, command, start)
                    add_grasp_closure_warnings(self, start, rows, report)
                    prefix = report.pop("_prefix", None)
                    if not report["feasible"]:
                        eff_deadline = active_preview_deadline(self)
                        if eff_deadline is None or time.monotonic() <= eff_deadline:
                            alternative = nearest_alternative(self, command, start, prefix, report.get("escape_candidates", ()))
                            if alternative is not None:
                                report["nearest_feasible_alternative"] = alternative
                        else:
                            report.setdefault("recovery_search_skipped", "batch_deadline")
                    results.append(report)
        finally:
            exit_preview_deadline(token, active_box)
        after = self.read_state()
        if before.arms != after.arms or before.native_steps != after.native_steps:
            raise RuntimeError("Read-only reach preview observed an unexpected state change")
        return {"results": results, "native_steps_before": before.native_steps,
                "native_steps_after": after.native_steps, "executed_native_steps": 0,
                "robot_state_unchanged": True, "state_version": after.state_version}

    def _record_stagnation(self, command, state, report):
        """Count nearby failed moves once per request, without advancing physics."""
        history = self._phase_retries
        for name, target in command.arms.items():
            if not isinstance(target, ArmCommand):
                continue
            point = target.pose.position
            actual = state.arms[name]
            entry = history.get(name)
            if (entry is None or state.native_steps < entry["step"]
                    or (entry["count"] >= 16 and math.dist(point, entry["points"][0]) > .015)
                    or math.dist(entry["start"], actual.control_pose.position) > .035
                    or abs(actual.gripper - entry["opening"]) > .1
                    or any(math.dist(point, p) > .030 + 1e-12 for p in entry["points"])):
                entry = history[name] = dict(start=actual.control_pose.position, opening=actual.gripper,
                                              points=[], count=0, step=state.native_steps)
            entry["step"] = state.native_steps
            entry["count"] += 1
            if len(entry["points"]) < 16:
                entry["points"].append(point)
            count = entry["count"]
            if count >= 4:
                report.setdefault("phase_stagnation", {})[name] = dict(
                    count=count, reason="local_rejections", retreat_min_m=.035,
                    escalation="change_strategy" if count == 4 else "stop_retrying_basin",
                    next="use_verified_retreat_or_reobserve")

    def _target_opening_m(self, name: str, target_gripper: float, arm_state) -> float | None:
        from twin_rua.tools.gripper.opening import _gap

        geom = getattr(self, "gripper_geometry", None) or {}
        if name in geom and hasattr(geom[name], "target_opening"):
            val = geom[name].target_opening(target_gripper)
            if val is not None:
                return float(val)
        desc = getattr(self, "description", None)
        meta = getattr(desc, "metadata", None) or {}
        model = (meta.get("gripper_opening_models") or {}).get(name)
        if model:
            raw = float(model["command_offset_m"]) + float(model["command_scale_m"]) * float(target_gripper)
            return max(float(model["min_opening_m"]), min(float(model["max_opening_m"]), raw))
        return _gap(arm_state, "gripper_target_opening_m")

    def step_path(self, command: PathCommand) -> StepReceipt:
        from .native_compat import MAX_IK_JOINT_DELTA_RAD
        from .interarm import CLEARANCE_M
        from .safe_path import (
            HOME_TOLERANCE_RAD, add_escape_suggestions, check_measured, escape_route, first_direction,
            goal_clear_for_detour, measured_clearance,
            measured_pose_error, native_segment_clear, remaining_command,
        )

        from .settling import OPEN_COMMAND, phase, residuals, settle_budget
        from twin_rua.tools.gripper.opening import (
            JawStop, OpeningTracker, THIN_GAP_MARGIN_M, TRUE_EMPTY_MARGIN_M, _gap,
        )

        self._active()
        initial = state = self.read_state()
        rows, report = self._plan_path(command, state)
        report.pop("_prefix", None)
        if not rows:
            # A 24..35-period step limit is retried once by the motion tool.
            if not (24 <= command.max_segments < 36 and report.get("reason") == "step_limit"):
                self._record_stagnation(command, state, report)
            return StepReceipt(accepted=False, state=state, diagnostics=report, execution_outcome="none")
        pose_targets = {name: target for name, target in command.arms.items() if isinstance(target, ArmCommand)}
        _idle = lambda rs, ref: {
            n for n in rs[0]
            if n in ref and not command.return_to_initial and n not in pose_targets
            and all(
                np.allclose(r[n]["joints"], ref[n].joints, rtol=0., atol=1e-5)
                or np.allclose(r[n]["joints"], self._clamp_measured_hold(n, ref[n].joints, ref[n].joints), rtol=0., atol=1e-5)
                for r in rs
            )
        }
        idle_arms = _idle(rows, initial.arms)
        budget = max(0, command.max_segments - len(rows)) if pose_targets else 0
        best_error, ref_pos_m, ref_ori_rad, stalled = float("inf"), float("inf"), float("inf"), 0
        previous_error, decreasing_ticks = float("inf"), 0
        # Native position commands can take several control periods to reach a
        # planned joint target. Keep commanding the checked endpoint while the
        # measured pose is improving and the original request has steps left.
        ordinary, origin = False, None
        stationary = not pose_targets and not command.return_to_initial
        gap = report.get("escape_start_m")
        attempts = []
        used = set()
        low_progress = 0
        escape_only, connect = False, True
        if gap is not None:
            family = (report.get("escape_detour") or {}).get("direction") or first_direction(self, state, rows[0])
            attempts.append({"direction": family, "steps": 0, "start_m": gap, "end_m": gap})
            used.add(family)
            report["escape_attempts"] = attempts
        endpoint = None
        settle_limit = budget
        if pose_targets:
            endpoint = report["endpoint_settling_audit"] = {"mode": self.settle_mode}
        command_changed = {
            name for name, target in pose_targets.items()
            if name in initial.arms and abs(target.gripper - initial.arms[name].gripper_command) > 1e-3
        }
        gripper_active = set(command_changed)
        opening_models = (getattr(getattr(self, "description", None), "metadata", None) or {}).get(
            "gripper_opening_models") or {}
        jaw_stops: dict[str, JawStop] = {}

        def receipt(accepted, outcome=None):
            if jaw_stops:
                gsettle = {}
                for name, js in jaw_stops.items():
                    if name in gripper_active and js.executed > 0 and name in state.arms:
                        cur_gap = _gap(state.arms[name])
                        gsettle[name] = {
                            "steps_observed": js.executed,
                            "quiet_steps": js.quiet,
                            "jaw_velocity_settled": js.settled,
                            "opening_reached": bool(
                                cur_gap is not None
                                and js.target_opening_m is not None
                                and abs(cur_gap - js.target_opening_m) <= OpeningTracker.tolerance_m
                            ),
                        }
                if gsettle:
                    report["gripper_settle"] = gsettle
            for name, arm in state.arms.items():
                entry = self._phase_retries.get(name)
                if entry and (math.dist(entry["start"], arm.control_pose.position) > .035
                              or abs(entry["opening"] - arm.gripper) > .1):
                    self._phase_retries.pop(name)
            return StepReceipt(accepted=accepted, state=state, diagnostics=report, execution_outcome=outcome)

        def _saturated_joints(ref_row, threshold):
            sat = {}
            for arm_n in pose_targets:
                if arm_n in ref_row and isinstance(ref_row[arm_n], dict) and "joints" in ref_row[arm_n] and arm_n in state.arms:
                    cmd_j = np.asarray(ref_row[arm_n]["joints"], dtype=float)
                    act_j = np.asarray(state.arms[arm_n].joints, dtype=float)
                    if cmd_j.shape == act_j.shape and np.isfinite(cmd_j).all() and np.isfinite(act_j).all():
                        diffs = act_j - cmd_j
                        arm_sat = {
                            f"joint{ji + 1}": {
                                "commanded_rad": round(float(cmd_j[ji]), 4),
                                "actual_rad": round(float(act_j[ji]), 4),
                                "lag_rad": round(float(diffs[ji]), 4),
                            }
                            for ji in range(len(diffs)) if abs(float(diffs[ji])) >= threshold
                        }
                        if arm_sat:
                            sat[arm_n] = arm_sat
            return sat

        index = 0
        catchup_stalls = 0
        catchup_steps = 0
        while index < len(rows) + budget:
            row = rows[min(index, len(rows) - 1)]
            if self.ended:
                break
            settling = index >= len(rows)
            catchup_tick = False
            if not settling and index > 0 and gap is None and self.ik_joint_delta_guard and catchup_stalls < 2:
                lags = [
                    float(np.max(np.abs(np.asarray(target["joints"], dtype=float) - np.asarray(state.arms[name].joints, dtype=float))))
                    for name, target in row.items()
                    if name in state.arms
                ]
                lag_now = max(lags, default=0.0) if all(np.isfinite(v) for v in lags) else float("nan")
                used_steps = max(state.native_steps - initial.native_steps, index + catchup_steps)
                extra_cap = command.max_segments - used_steps - (len(rows) - index)
                if np.isfinite(lag_now) and lag_now > 0.70 and extra_cap > 0:
                    prev_row = rows[index - 1]
                    prev_lags = [
                        float(np.max(np.abs(np.asarray(target["joints"], dtype=float) - np.asarray(state.arms[name].joints, dtype=float))))
                        for name, target in prev_row.items()
                        if name in state.arms
                    ]
                    prev_lag = max(prev_lags, default=0.0) if all(np.isfinite(v) for v in prev_lags) else float("nan")
                    if np.isfinite(prev_lag) and prev_lag < lag_now - 0.02 and prev_lag <= MAX_IK_JOINT_DELTA_RAD:
                        row = prev_row
                        catchup_tick = True
            if settling:
                error = measured_pose_error(pose_targets, state, command)
                gripper_pending = []
                if pose_targets:
                    for name in gripper_active:
                        if name not in jaw_stops or name not in state.arms:
                            continue
                        cur_gap = _gap(state.arms[name])
                        js = jaw_stops[name]
                        if cur_gap is None or js.target_opening_m is None or js.settled:
                            continue
                        if js.target_opening_m <= js.stop + THIN_GAP_MARGIN_M:
                            if cur_gap > js.stop + TRUE_EMPTY_MARGIN_M:
                                gripper_pending.append(name)
                        elif abs(cur_gap - js.target_opening_m) > OpeningTracker.tolerance_m:
                            gripper_pending.append(name)
                pose_ok = error <= 1.
                effective_limit = (
                    budget
                    if (any(n in command_changed for n in gripper_pending) and self.settle_mode != "off")
                    else settle_limit
                )
                if not pose_ok:
                    improved = error < best_error - .05
                    cur_pos_m = cur_ori_rad = None
                    if pose_targets and all(n in state.arms for n in pose_targets):
                        res = residuals(pose_targets, state)
                        pos_err = max((e["position_error_m"] for e in res.values()), default=0.0)
                        ori_err = max((e["orientation_error_rad"] for e in res.values()), default=0.0)
                        real_err = max(pos_err / command.position_tolerance_m,
                                       ori_err / command.orientation_tolerance_rad)
                        if np.isfinite(real_err) and abs(error - real_err) <= 1e-6:
                            cur_pos_m, cur_ori_rad = pos_err, ori_err
                            if not np.isfinite(best_error):
                                improved = True
                            else:
                                pos_floor = max(0.05 * command.position_tolerance_m, 0.00025)
                                ori_floor = max(0.05 * command.orientation_tolerance_rad, 0.002)
                                # Compare against the coupled (ref_pos_m, ref_ori_rad) from the same tick that set best_error.
                                pos_prog = (ref_pos_m > command.position_tolerance_m
                                            and pos_err <= ref_pos_m - pos_floor)
                                ori_prog = (ref_ori_rad > command.orientation_tolerance_rad
                                            and ori_err <= ref_ori_rad - ori_floor)
                                improved = improved and (pos_prog or ori_prog)
                    decreasing_ticks = decreasing_ticks + 1 if error < previous_error else 0
                    previous_error = error
                    # Once in the two-tick grace period, accumulated sub-floor
                    # progress must not restart the settle window indefinitely.
                    if improved and stalled < 3:
                        best_error, stalled = error, 0
                        decreasing_ticks = 0
                        if cur_pos_m is not None:
                            ref_pos_m, ref_ori_rad = cur_pos_m, cur_ori_rad
                        report.pop("endpoint_tracking", None)
                        report.pop("saturated_joints", None)
                    else:
                        stalled += 1
                        converging = (command.position_tolerance_m < .005
                                      and decreasing_ticks == stalled and stalled < 5)
                        if stalled >= 3 and not converging:
                            report["endpoint_tracking"] = "stalled"
                            sat = _saturated_joints(row, 0.035)
                            if sat:
                                report["saturated_joints"] = sat
                            else:
                                report.pop("saturated_joints", None)
                else:
                    if gripper_pending:
                        best_error, ref_pos_m, ref_ori_rad, stalled = float("inf"), float("inf"), float("inf"), 0
                    else:
                        best_error, ref_pos_m, ref_ori_rad, stalled = error, 0.0, 0.0, 0
                    report.pop("endpoint_tracking", None)
                    report.pop("saturated_joints", None)
                if ((pose_ok and not gripper_pending)
                        or (report.get("endpoint_tracking") == "stalled" and not gripper_pending)
                        or index - len(rows) >= effective_limit):
                    if not pose_ok and "saturated_joints" not in report:
                        sat = _saturated_joints(row, 0.05)
                        if sat:
                            report["saturated_joints"] = sat
                    break
            distance, allowed, near, start = check_measured(
                self, state, row, stationary=stationary, final=(not catchup_tick and index >= len(rows) - 1),
                origin=origin, ordinary=ordinary)
            ordinary = ordinary or not near
            if origin is None:
                origin = start
            reason = None
            if not allowed:
                if "obstacle_collision" in distance:
                    reason = "collision"
                    report["obstacle_collision"] = distance["obstacle_collision"]
                elif "self_collision" in distance:
                    reason = "self_collision"
                    report["self_collision"] = distance["self_collision"]
                else:
                    reason = "inter_arm_collision"
                    report["inter_arm"] = distance
            else:
                for name, target in row.items():
                    if name not in state.arms: reason = "missing_arm_state"; break
                    measured = np.asarray(state.arms[name].joints)
                    delta = float(np.max(np.abs(np.asarray(target["joints"]) - measured)))
                    if self.ik_joint_delta_guard and delta > MAX_IK_JOINT_DELTA_RAD:
                        reason = "joint_jump"
                        break
                    if not (name in idle_arms and delta <= 0.015) and not native_segment_clear(self, name, measured, target["joints"]):
                        reason = "collision"
                        break
            if reason is None:
                prev_state = state
                self._step(row)
                state = self.read_state()
                for name, target in pose_targets.items():
                    if name not in prev_state.arms or name not in state.arms:
                        continue
                    t_gap = self._target_opening_m(name, target.gripper, state.arms[name])
                    cur_gap = _gap(state.arms[name])
                    old_gap = _gap(prev_state.arms[name])
                    if t_gap is None or cur_gap is None:
                        continue
                    if name not in jaw_stops:
                        js_model = opening_models.get(name) or {"closed_command": 0.0, "min_opening_m": 0.0}
                        jaw_stops[name] = JawStop(
                            js_model,
                            target_command=target.gripper,
                            target_opening_m=t_gap,
                        )
                    jaw_stops[name].observe(prev_state.arms[name], state.arms[name])
                    if (name not in gripper_active
                            and target.gripper < OPEN_COMMAND
                            and abs(cur_gap - t_gap) > OpeningTracker.tolerance_m):
                        gap_prog = (abs(old_gap - t_gap) - abs(cur_gap - t_gap)) if old_gap is not None else 0.0
                        if gap_prog >= 0.003:
                            gripper_active.add(name)
                if endpoint is not None and not escape_only and not catchup_tick and index + 1 == len(rows):
                    phases = {
                        name: phase(initial.arms[name], state.arms[name], target,
                                    self._last_open_step.get(name, -100), state.native_steps)
                        for name, target in pose_targets.items()
                    }
                    if any(state.arms[name].gripper_command < OPEN_COMMAND for name in rows[-1] if name not in pose_targets):
                        phases["stationary_arm"] = "narrow_or_closed"
                    settle_limit = settle_budget(self.settle_mode, budget, phases)
                    before = residuals(pose_targets, state)
                    endpoint.update(phase_by_arm=phases, pre=before, post=before,
                                    pre_step=state.native_steps, post_step=state.native_steps,
                                    available=budget, allowed=settle_limit, extra_steps=0,
                                    reached=measured_pose_error(pose_targets, state, command) <= 1.)
                if settling:
                    report["endpoint_settle_steps"] = index + 1 - len(rows)
                    endpoint.update(post=residuals(pose_targets, state), post_step=state.native_steps,
                                    extra_steps=report["endpoint_settle_steps"],
                                    reached=measured_pose_error(pose_targets, state, command) <= 1.)
                if catchup_tick:
                    catchup_steps += 1
                    if pose_targets and budget > 0:
                        budget -= 1
                    moves = [
                        float(np.max(np.abs(np.asarray(state.arms[n].joints, dtype=float) - np.asarray(prev_state.arms[n].joints, dtype=float))))
                        for n in row
                        if n in state.arms and n in prev_state.arms
                    ]
                    moved_max = max(moves, default=0.0) if all(np.isfinite(v) for v in moves) else 0.0
                    catchup_stalls = 0 if moved_max >= 0.02 else catchup_stalls + 1
                else:
                    catchup_stalls = 0
                    index += 1
                if gap is not None:
                    attempts[-1]["steps"] += 1
                    measured_gap = measured_clearance(self, state)
                    attempts[-1]["end_m"] = measured_gap
                    low_progress = low_progress + 1 if measured_gap - gap < .0003 else 0
                    gap = measured_gap
                    if gap >= CLEARANCE_M:
                        ordinary = True
                        attempts[-1]["escaped"] = True
                        gap = None
                    elif low_progress >= 2:
                        reason = "escape_stalled"
                    elif index == len(rows) and not self.ended and gap <= report["escape_start_m"] + .0001:
                        # A one-period proposal can be physically blocked before
                        # two readings are available. Keep its measured recheck.
                        if state.native_steps - initial.native_steps < command.max_segments:
                            rows = [*rows, row]
                            budget = max(0, budget - 1)
                        else:
                            reason = "escape_budget_exhausted"
                if escape_only and index == len(rows) and gap is None:
                    remaining = command.max_segments - (state.native_steps - initial.native_steps)
                    if connect and remaining > 0 and not self.ended:
                        resume = remaining_command(command, state, remaining)
                        tail, resume_report = self._plan_path(resume, state)
                        if tail and len(tail) <= remaining:
                            rows, index, escape_only, idle_arms = tail, 0, False, _idle(tail, state.arms)
                            catchup_stalls = 0
                            budget = remaining - len(tail) if pose_targets else 0
                            report["targets"] = resume_report.get("targets", {})
                            report["planned_native_steps"] = state.native_steps - initial.native_steps + len(tail)
                            continue
            if reason:
                if gap is not None:
                    attempts[-1]["blocked_by"] = reason
                remaining = command.max_segments - (state.native_steps - initial.native_steps)
                if (gap is not None and not self.ended and remaining > 0 and len(attempts) < 4
                        and reason in ("inter_arm_collision", "self_collision", "escape_stalled", "collision", "joint_jump")):
                    retry_command = remaining_command(command, state, remaining)
                    connect = goal_clear_for_detour(self, retry_command, state, report)
                    retry, checked = escape_route(self, retry_command, state, used, allow_escape_only=True,
                                                  connect=connect)
                    if retry:
                        chosen = checked["escape_detour"]
                        used.add(chosen["direction"])
                        attempts.append({"direction": chosen["direction"], "steps": 0, "start_m": gap, "end_m": gap})
                        rows, index, low_progress, stalled, idle_arms = retry, 0, 0, 0, _idle(retry, state.arms)
                        catchup_stalls = 0
                        best_error = ref_pos_m = ref_ori_rad = float("inf")
                        report.pop("endpoint_tracking", None)
                        report.pop("saturated_joints", None)
                        escape_only = checked.get("escape_only", False)
                        budget = remaining - len(rows) if pose_targets and not escape_only else 0
                        report.update(escape_detour=chosen, planned_native_steps=state.native_steps - initial.native_steps + len(rows))
                        continue
                if gap is not None and not self.ended:
                    add_escape_suggestions(self, command, state, report)
                partial = state.native_steps > initial.native_steps
                report.update(reason="tracking_interrupted" if partial else reason,
                              tracking_reason=reason, feasible=False)
                if settling:
                    endpoint["stop"] = reason
                return receipt(False, "partial" if partial else "none")
        if pose_targets and not self.ended and not escape_only and rows:
            if measured_pose_error(pose_targets, state, command) > 1.0 and "saturated_joints" not in report:
                sat = _saturated_joints(rows[-1], 0.05)
                if sat:
                    report["saturated_joints"] = sat
        if escape_only or (attempts and self.ended and index < len(rows)):
            report.update(feasible=False, reason="tracking_interrupted", tracking_reason="escape_only" if escape_only else "episode_ended")
            return receipt(False, "partial" if state.native_steps > initial.native_steps else "none")
        if endpoint is not None and "pre" in endpoint:
            if endpoint["reached"]:
                endpoint["stop"] = "tolerance"
            elif self.ended:
                endpoint["stop"] = "native_end"
            elif report.get("endpoint_tracking") == "stalled":
                endpoint["stop"] = "stalled"
            elif settle_limit < budget:
                endpoint["stop"] = "mode_limit"
            else:
                endpoint["stop"] = "request_limit"
        if command.return_to_initial:
            errors = {name: float(np.max(np.abs(np.subtract(arm.joints, self.initial_joints[name]))))
                      for name, arm in state.arms.items()}
            report.update(home_reached=all(error <= HOME_TOLERANCE_RAD for error in errors.values()),
                          home_joint_error_rad=errors)
        return receipt(True)

    def step_native(self, command: NativeCommand) -> StepReceipt:
        raise RequestRejected("RoboDojo does not accept opaque native actions")

    def preview_joints(self, commands: list[JointCommand]) -> dict[str, Any]:
        self._active()
        actions = []
        for command in commands:
            self._complete(command)
            row = []
            for name in ("left", "right"):
                target = command.arms[name]
                if len(target.joints) != 6:
                    raise RequestRejected("X5 preview requires six joints per arm")
                row.extend([*target.joints, target.gripper])
            actions.append(row)
        out = self.fk.preview(actions)
        if len(commands) >= 2 and getattr(self, "interarm", None) is not None:
            from .safe_path import CLEARANCE_M, _physical_command, check_measured
            base, trans = self.read_state(), []
            for a, b in zip(commands, commands[1:]):
                s0 = base.model_copy(update={"arms": {n: base.arms[n].model_copy(update={"joints": list(t.joints), "gripper": _physical_command(self, n, t.gripper), "gripper_command": t.gripper}) for n, t in a.arms.items()}})
                d, ok, _, _ = check_measured(self, s0, {n: t.model_dump() for n, t in b.arms.items()}, stationary=all(np.array_equal(a.arms[n].joints, b.arms[n].joints) for n in a.arms), final=True)
                trans.append({"required_clearance_m": CLEARANCE_M, **d, "feasible": ok})
            out["transitions"] = trans
        return out

    def capture(self, cameras: list[str] | None = None, *, high_resolution: bool = False) -> CapturedObservation:
        if not self.started:
            raise RequestRejected("Native episode has not started")
        selected = list(CAMERA_NAMES) if cameras is None else cameras
        if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(CAMERA_NAMES):
            raise RequestRejected("cameras must name distinct supported views")
        frames = {name: camera_frame(self.bridge.obs, name, self.link6_from_optical) for name in selected}
        state = self.read_state()
        return CapturedObservation(
            self.episode_id, state.state_version, time.time(), state.model_dump(mode="json"), frames,
            terminated=self.ended, truncated=False,
        ).freeze()

    def outcome(self):
        return {
            "task_success": None, "native_score": None, "complete": self.ended,
            "terminated": self.ended, "truncated": False, "steps": self.steps,
            "finish_request": self.finish_request,
            "stop_reason": self.stop_reason or ("native_terminal" if self.ended else None),
        }

    def finish(self, reason: str, status: str | None = None) -> dict[str, Any]:
        if self.finish_request is None:
            reason, _ = finish_policy(self.output, reason, status)
            if self.ended and reason == "agent_stopped_early":
                reason = "native_end"
            self.stop_reason = reason
            self.finish_request = {"reason": reason, "status": status}
            # Only the supervisor can confirm that the service completed finish.
            with self.bridge.condition:
                self.bridge.finish_requested = True
                self.bridge.condition.notify_all()
        return self.outcome()

    def close(self) -> None:
        self.ik_solvers.clear()
        self.closed = True
