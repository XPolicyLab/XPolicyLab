"""One source of truth for RoboDojo move preflight and read-only reach preview."""
from contextvars import ContextVar
from itertools import product
import math
import os
import time

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from twin_rua.services.environment.contracts import ArmCommand, JointTarget, PathCommand, Pose, RequestRejected
from twin_rua.tools.gripper.contracts import HOME_TOLERANCE_RAD, motion_profiles
from twin_rua.tools.gripper.opening import _gap
from twin_rua.tools.gripper.pose import (
    orientation_waypoint, pose_waypoint, quaternion_distance, quaternion_to_rpy, rpy_to_quaternion,
)
from .interarm import CLEARANCE_M, PASSIVE_OPENING_TOL, SAMPLE_RAD, escape_allowed
from .ik.recovery import MEASURED_LIMIT_OVERSHOOT_RAD
from .kinematics import native_pose, pose, pose_vector
from .native_compat import MAX_IK_JOINT_DELTA_RAD

UNLOADED_CRUISE_STEP_M = .08
LOADED_CRUISE_STEP_M = .030
UNLOADED_HOME_INCREMENT_RAD = .30
HOME_INCREMENT_RAD = .055
HOME_SETTLE_STEPS = 2


_FREE_RATE = 7.5
_LOAD_RATE = 3.3
_LOAD_WRIST_RATE = 1.6
_LOAD_ACC_MPS2 = 4.8
_TRANSLATION_ACC_MPS2 = 8.0
_LOW_TURN_RAD = .15
_LOAD_AXIAL_WRIST_RATE = 3.55
_AXIAL_SPEED_THRESHOLD_M_S = .12
_AXIAL_CHORD_M = .025
_AXIAL_KNOT_RAD = .255


def _open_for_transit(reading, target=1.):
    return (getattr(reading, "gripper_command", 0.) >= .95
            and getattr(reading, "gripper", 0.) >= .95 and target >= .95)


def _min_opening_m(adapter, name):
    models = (getattr(getattr(adapter, "description", None), "metadata", None) or {}).get("gripper_opening_models") or {}
    return (models.get(name) or {}).get("min_opening_m")


def _unloaded_for_transit(reading, target=1., *, min_opening_m=None):
    """Only full opening or measured pad-on-pad closure establishes empty transit."""
    if _open_for_transit(reading, target):
        return True
    if not (getattr(reading, "metadata", None) and reading.gripper_command <= .01
            and target <= .01 and reading.gripper <= .012):
        return False
    gap = _gap(reading)
    applied = _gap(reading, "gripper_applied_target_opening_m")
    minimum = min_opening_m if (isinstance(min_opening_m, (int, float))
                                and not isinstance(min_opening_m, bool)
                                and math.isfinite(min_opening_m)) else _gap(reading, "min_opening_m")
    return (gap is not None and applied is not None and minimum is not None
            and gap <= applied + .0006 and gap <= minimum + .0006)


def _loaded(reading, target, *, min_opening_m=None):
    return not _unloaded_for_transit(reading, target, min_opening_m=min_opening_m)


def _unloaded_for_pose(reading, target=1.):
    """Cartesian pose transit requires open jaws for unloaded speed; closed pads may pinch thin sheets."""
    return _open_for_transit(reading, target)


def _home_increment(spans, readings, targets=None, *, adapter=None):
    moving = [name for name, span in spans.items() if span > HOME_TOLERANCE_RAD]
    if not readings or not moving:
        return HOME_INCREMENT_RAD
    for name in moving:
        reading = readings.get(name)
        if reading is None or not _unloaded_for_transit(
                reading, targets[name].gripper if targets else reading.gripper_command,
                min_opening_m=_min_opening_m(adapter, name)):
            return HOME_INCREMENT_RAD
    return UNLOADED_HOME_INCREMENT_RAD


def home_forecast(initial, arms, *, adapter=None):
    """Estimate the nominal direct interpolation plus vertical clearance travel."""
    if not arms or initial.keys() - arms.keys():
        return None
    spans = {}
    lift = 0
    for name, start in initial.items():
        current = arms[name]
        if len(start.joints) != len(current.joints) or not start.joints:
            return None
        delta = max(abs(a - b) for a, b in zip(start.joints, current.joints, strict=True))
        spans[name] = delta
        home_z, current_z = start.control_pose.position[2], current.control_pose.position[2]
        if delta > HOME_TOLERANCE_RAD and current_z <= home_z - .025:
            lift = max(lift, math.ceil(min(.08, home_z - current_z) / .020))
    largest = max(spans.values(), default=0.)
    increment = _home_increment(spans, arms, adapter=adapter)
    direct = math.ceil(largest / increment) + HOME_SETTLE_STEPS if largest > HOME_TOLERANCE_RAD else 0
    return dict(joint_span_rad=round(largest, 5), direct_native_steps=direct,
                clearance_lift_native_steps=lift, estimated_native_steps=direct + lift)


def _errors(current, goal):
    return dict(position_error_m=float(np.linalg.norm(current[:3] - goal[:3])),
                orientation_error_rad=quaternion_distance(current[3:], goal[3:]))


def _inside(errors, command):
    return (errors["position_error_m"] <= command.position_tolerance_m
            and errors["orientation_error_rad"] <= command.orientation_tolerance_rad)


def _call_solve_ik(adapter, name, target_pose, seed_q, command):
    from .adapter import Adapter
    if isinstance(adapter, Adapter):
        return adapter._solve_ik(
            name,
            target_pose,
            seed_q,
            position_tolerance_m=command.position_tolerance_m,
            orientation_tolerance_rad=command.orientation_tolerance_rad,
        )
    return adapter._solve_ik(name, target_pose, seed_q)


def measured_pose_error(targets, state, command):
    """Largest measured endpoint error as a fraction of its requested tolerance."""
    scaled = []
    for name, target in targets.items():
        actual = state.arms[name].control_pose
        errors = _errors(np.r_[actual.position, actual.quaternion],
                         np.r_[target.pose.position, target.pose.quaternion])
        scaled.extend((errors["position_error_m"] / command.position_tolerance_m,
                       errors["orientation_error_rad"] / command.orientation_tolerance_rad))
    return max(scaled)


def _failure(result):
    rejected = result.get("recovery", {}).get("rejected", {})
    if "collision_or_native_constraint" in rejected or rejected.keys() == {"native_constraint_rejected"}:
        return "collision"
    if "joint_jump_rejected" in rejected or result.get("reason") == "joint_jump_rejected":
        return "joint_jump"
    return "ik_failed"


def _low_horizontal_precision(current, goal, segment, root_z):
    return segment <= .015 and (
        root_z is None or (min(current[2], goal[2]) <= root_z + .035 and abs(goal[2] - current[2]) <= .015)
    )


def _transit_waypoint(
    current, goal, errors, segment, radius, nominal, *,
    launch=False, decelerate=False,
    max_stride=UNLOADED_CRUISE_STEP_M, launch_stride=.045,
    max_angle=.50, launch_angle=.30, floor_min=.030, root_z=None,
):
    """Spend the extra displacement budget only on components outside their settle zone."""
    distance, angle = errors["position_error_m"], errors["orientation_error_rad"]
    # Open-jaw precision strokes may contact material anywhere along the path.
    low_horizontal_precision = (max_stride == UNLOADED_CRUISE_STEP_M
                                and _low_horizontal_precision(current, goal, segment, root_z))
    far = not low_horizontal_precision and distance > (2 * segment if decelerate else max(.045, 2 * segment))
    nominal_angle = quaternion_distance(current[3:], nominal[3:])
    turning = angle > max(.10, 2 * nominal_angle)
    if not (far or turning) or segment >= max_stride:
        return nominal
    angle_limit = max(nominal_angle, min(max_angle, angle - .10)) if turning else nominal_angle
    stride = max_stride
    if launch:
        angle_limit = min(launch_angle, angle_limit)
        if distance > max(.065, 2 * segment):
            stride = min(max_stride, launch_stride)
    fast = pose_waypoint(current, goal[:3], goal[3:], max_step_m=stride,
                         rotation_radius_m=radius, max_rotation_rad=angle_limit)
    if far:
        # Leave a final nominal approach even when this stride could reach the goal.
        delta = fast[:3] - current[:3]
        floor = segment if decelerate else max(segment, floor_min)
        fast[:3] = current[:3] + delta * min(1., (distance - floor) / max(np.linalg.norm(delta), 1e-12))
    else:
        fast[:3] = nominal[:3]
    if not turning:
        fast[3:] = nominal[3:]
    return fast


def _solve_waypoint(
    adapter, name, current, goal, q, command, radius, errors, *,
    launch, decelerate, cruise, loaded_cruise=False, pad_closed_cruise=False, axial,
    max_nominal_step_m=None, root_z=None, sync_translation=False,
):
    def solve(point):
        return _call_solve_ik(adapter, name, native_pose(point[:3], point[3:]), q, command)

    step_cap = command.segment_m if max_nominal_step_m is None else min(command.segment_m, max_nominal_step_m)
    angle_cap = .6
    if sync_translation:
        # Distribute small wrist corrections over the translation so the first
        # IK chord does not consume most of the joint-space arc length.
        angle = errors["orientation_error_rad"]
        span = errors["position_error_m"] + radius * angle
        angle_cap = angle * min(1., step_cap / max(span, 1e-12))
    nominal = pose_waypoint(current, goal[:3], goal[3:], max_step_m=step_cap,
                            rotation_radius_m=radius, max_rotation_rad=angle_cap)
    waypoint = nominal
    if cruise:
        waypoint = _transit_waypoint(current, goal, errors, command.segment_m, radius, nominal,
                                     launch=launch, decelerate=decelerate, root_z=root_z)
    elif pad_closed_cruise:
        # Preserve a nominal final precision step and a gentle launch for thin sheets.
        stride = .012 if launch else .024
        if command.segment_m <= .015:
            stride = min(stride, errors["position_error_m"] - step_cap)
        else:
            stride = min(stride, step_cap)
        angle_cap = .18 if launch else .24
        waypoint = pose_waypoint(current, goal[:3], current[3:], max_step_m=stride, rotation_radius_m=radius)
        waypoint[3:] = orientation_waypoint(current[3:], goal[3:], angle_cap)
    elif loaded_cruise:
        waypoint = _transit_waypoint(
            current, goal, errors, command.segment_m, radius, nominal,
            launch=launch, decelerate=decelerate,
            max_stride=LOADED_CRUISE_STEP_M, launch_stride=.020,
            max_angle=.20, launch_angle=.15, floor_min=.025,
        )
    elif axial and errors["orientation_error_rad"] > .05:
        dist = float(errors["position_error_m"])
        ori = float(errors["orientation_error_rad"])
        linear_step = min(max(float(command.segment_m), .020), .025)
        frac = min(
            1.0,
            linear_step / dist if dist > 1e-9 else 1.0,
            _AXIAL_KNOT_RAD / ori if ori > _AXIAL_KNOT_RAD else 1.0,
        )
        waypoint = np.concatenate((
            current[:3] + (goal[:3] - current[:3]) * frac,
            orientation_waypoint(current[3:], goal[3:], ori * frac),
        ))
    used_fast = (waypoint is not nominal) and not np.allclose(waypoint, nominal, atol=1e-9, rtol=0.0)
    solved = solve(waypoint)
    if used_fast and (solved["status"] != "Success" or
            np.max(np.abs(solved["joint_value"] - q)) > MAX_IK_JOINT_DELTA_RAD):
        used_fast = False
        solved = solve(nominal)
    if solved["status"] == "Success":
        # Limit the actual joint chord across all profiles so a single waypoint never whips a branch flip.
        delta = solved["joint_value"] - q
        peak = float(np.abs(delta).max())
        rate = _LOAD_RATE if loaded_cruise else _FREE_RATE
        cap = rate / adapter.description.control_frequency_hz
        if peak > cap:
            if cruise or loaded_cruise or pad_closed_cruise:
                used_fast = True
            solved = dict(solved, joint_value=q + delta * (cap / peak))
    if used_fast and solved["status"] == "Success":
        solved = dict(solved, _cruise_used=True)
    return solved


def _plan_arm(adapter, name, target, command, initial, root, *, recover=True, reuse=None, cruise=False):
    goal = np.r_[target.pose.position, target.pose.quaternion]
    current = np.r_[initial.control_pose.position, initial.control_pose.quaternion]
    bounds = np.asarray(adapter.description.metadata["workspace_bounds"])
    q = np.asarray(initial.joints)
    path = []
    errors = _errors(current, goal)
    reason, details, arm_cruise_used = None, {}, False
    if np.any(goal[:3] < bounds[0]) or np.any(goal[:3] > bounds[1]):
        reason = "out_of_workspace"
    else:
        radius = next(arm.rotation_radius_m for arm in adapter.description.arms if arm.name == name)
        unloaded = cruise and _unloaded_for_pose(initial, target.gripper)
        pad_closed = (
            not _open_for_transit(initial, target.gripper)
            and _unloaded_for_transit(initial, target.gripper, min_opening_m=_min_opening_m(adapter, name))
        )
        max_nominal_step_m = min(.024, command.segment_m) if pad_closed else command.segment_m
        loaded_precision_cruise = (
            cruise and not unloaded and not pad_closed
            and command.segment_m <= .015
            and errors["position_error_m"] > .045 + 1e-12
        )
        long_transit = errors["position_error_m"] > max(.065, 2 * command.segment_m)
        axial = (cruise and not unloaded and not pad_closed and errors["position_error_m"] <= _AXIAL_CHORD_M
                 and errors["orientation_error_rad"] > .06)
        initial_ori_err = errors["orientation_error_rad"]
        sync_translation = (cruise and not unloaded and not pad_closed and command.segment_m > .015
                            and errors["position_error_m"] > _AXIAL_CHORD_M
                            and 0 < initial_ori_err <= _LOW_TURN_RAD + 1e-12)
        small_turn = (command.position_tolerance_m <= .01
                      and .015 < initial_ori_err <= 2 * command.orientation_tolerance_rad)
        effective_ori_tol = .60 * command.orientation_tolerance_rad
        if small_turn:
            effective_ori_tol = min(effective_ori_tol, max(.015, .30 * initial_ori_err))
        # At the tightest public tolerance the entire requested adjustment may be submillimetre.
        noop_distance = 1e-6 if command.position_tolerance_m <= .001 else .0015
        for step in range(command.max_segments):
            trim = _inside(errors, command)
            start_noop = errors["position_error_m"] <= noop_distance and errors["orientation_error_rad"] <= .015
            tight = (errors["position_error_m"] <= .55 * command.position_tolerance_m
                     and errors["orientation_error_rad"] <= effective_ori_tol)
            if trim and (start_noop if step == 0 else command.position_tolerance_m >= .025 or tight):
                break
            root_z = float(root[2, 3])
            if root_z < .70 and current[2] < .80:
                root_z = max(root_z, float(current[2]) - .035)
            pad_closed_cruise = cruise and pad_closed and (
                command.segment_m >= .018 or (
                    command.segment_m <= .015 and errors["position_error_m"] > 2 * command.segment_m
                    and (long_transit or errors["position_error_m"] > .045 + 1e-12)
                    and not _low_horizontal_precision(current, goal, command.segment_m, root_z)
                )
            )
            solved = _solve_waypoint(adapter, name, current, goal, q, command, radius, errors,
                                     launch=step == 0, decelerate=step > 0 and long_transit,
                                     cruise=unloaded, loaded_cruise=loaded_precision_cruise,
                                     pad_closed_cruise=pad_closed_cruise, axial=axial,
                                     sync_translation=sync_translation,
                                     max_nominal_step_m=max_nominal_step_m,
                                     root_z=root_z)
            if solved.get("_cruise_used"):
                arm_cruise_used = True
            if solved["status"] != "Success":
                if trim and (step > 0 or start_noop):
                    break
                reason, details = _failure(solved), {"ik_diagnostics": solved.get("recovery", {})}
                if not recover:
                    break
                # Keep the existing native goal-region recovery within the original tolerance. The substituted goal still has to connect safely from this predicted state.
                from .ik.goal_region import search
                rec = adapter._recovery(name)
                region = search(rec, adapter.fk.fk[name], q, target.pose,
                                command.position_tolerance_m, command.orientation_tolerance_rad,
                                include_joints=True, trim=trim and step == 0)
                if not region["found"]:
                    break
                recovered = region["pose"]
                waypoint = pose_waypoint(current, recovered["position"], recovered["quaternion"],
                                         max_step_m=max_nominal_step_m, rotation_radius_m=radius)
                wp_native = native_pose(waypoint[:3], waypoint[3:])
                solved = _call_solve_ik(adapter, name, wp_native, q, command)
                # Re-solving a small trim can round the optimized pose back to the seed.
                if ((trim or solved["status"] != "Success")
                        and region.get("joint_value") is not None
                        and np.allclose(waypoint[:3], recovered["position"], atol=1e-6)
                        and quaternion_distance(waypoint[3:], recovered["quaternion"]) <= 1e-5
                        and hasattr(rec, "validate_joint_candidate")
                        and rec.validate_joint_candidate(region["joint_value"], q, wp_native)):
                    solved = {"status": "Success", "joint_value": list(region["joint_value"])}
                if solved["status"] != "Success":
                    break
                reason, details = None, {"goal_region_recovery": True}
            candidate = np.asarray(solved["joint_value"])
            matrix = (reuse.world_fk(name, root, candidate) if reuse else root @ adapter.fk.fk[name].matrix(candidate))
            following = pose_vector(matrix)
            residual = _errors(following, goal)
            if trim:
                max_dq = float(np.abs(candidate - q).max())
                pos_floor = min(command.position_tolerance_m, 0.0015)
                ori_floor = min(command.orientation_tolerance_rad, 0.015)
                regressed = (
                    residual["position_error_m"] > max(errors["position_error_m"], pos_floor) + 1e-6
                    or residual["orientation_error_rad"] > max(errors["orientation_error_rad"], ori_floor) + 1e-6
                )
                improved = (
                    residual["position_error_m"] < errors["position_error_m"] - 1e-6
                    or residual["orientation_error_rad"] < errors["orientation_error_rad"] - 1e-6
                )
                if not _inside(residual, command) or max_dq > MAX_IK_JOINT_DELTA_RAD or regressed or not improved:
                    if step == 0 and not start_noop:
                        reason = "joint_jump" if max_dq > MAX_IK_JOINT_DELTA_RAD else "ik_failed"
                        details = {"rejected_step0_candidate": {
                            "max_joint_delta_rad": round(max_dq, 5),
                            "residual": dict(residual),
                        }}
                    break
            q, current, errors = candidate, following, residual
            path.append(q.tolist())
            if trim and (not small_turn or errors["orientation_error_rad"] <= effective_ori_tol):
                break
        if reason is None and not _inside(errors, command):
            reason = "step_limit"
    result = {"feasible": reason is None, "reason": reason,
              "solution_joints": q.tolist() if reason is None else None,
              "predicted_position_error_m": errors["position_error_m"] if reason is None else None,
              "predicted_orientation_error_rad": errors["orientation_error_rad"] if reason is None else None,
              **details}
    if arm_cruise_used:
        result["_cruise_used"] = True
    if reason is None:
        limits = np.asarray(adapter._joint_limits(name))
        result["min_margin_rad"] = float(np.min(np.minimum(q - limits[:, 0], limits[:, 1] - q)))
    return path, result


def _physical_command(adapter, name, command):
    robot = adapter.robots[name]
    low, high = adapter.gripper_limits[name]
    scale_low, scale_high = robot.gripper_scale
    position = scale_low + command * (scale_high - scale_low)
    return float(np.clip((position - low) / (high - low), 0., 1.))


def _interarm_escape_enabled():
    return os.environ.get("RD_INTERARM_ESCAPE", "0").strip().casefold() in ("1", "true", "on")


def _array_key(array):
    return array.dtype, array.shape, array.tobytes()


class _PathReuse:
    """Memoize pure geometry for a single planning call."""

    def __init__(self, adapter):
        self.adapter = adapter
        self.starts = {}
        self.matrices = {}

    def start_sweep(self, roots, joints, openings):
        arrays = {name: (root, np.asarray(joints[name]), np.asarray(openings[name]))
                  for name, root in roots.items()}
        if any(not a.flags.c_contiguous or not a.flags.aligned for values in arrays.values() for a in values):
            return self.adapter.interarm.sweep(roots, joints, joints, openings)
        key = tuple((name, *map(_array_key, values)) for name, values in arrays.items())
        if key not in self.starts:
            self.starts[key] = self.adapter.interarm.sweep(roots, joints, joints, openings)
        return self.starts[key]

    def world_fk(self, name, root, joints):
        model = self.adapter.fk.fk[name]
        q = np.asarray(joints)
        # Retain the original scalar kernel for layouts that may use a different matrix multiplication path.
        if not all(a.flags.c_contiguous and a.flags.aligned for a in (root, q)):
            return root @ model.matrix(joints)
        key = name, id(model), _array_key(root), _array_key(q)
        if key not in self.matrices:
            self.matrices[key] = model, root @ model.matrix(joints)
        return self.matrices[key][1]


class PathClearance:
    """Keep the ordinary sweep until a measured near start requires escape checks."""

    def __init__(self, adapter, state, targets, stationary, *, reuse=None):
        self.checker = adapter.interarm
        self.roots = {n: np.asarray(a.metadata["T_world_from_root"]) for n, a in state.arms.items()}
        before = {n: a.joints for n, a in state.arms.items()}
        self.openings = {n: a.gripper for n, a in state.arms.items()}
        self.targets = {
            n: (self.openings[n] if abs(t - self.openings[n]) <= 1e-5 + 1e-12 else t)
            for n, target in targets.items()
            for t in (_physical_command(adapter, n, target["gripper"]),)
        }
        # Inter-arm clearance still covers the entire physical drive range.
        self.unchanged_jaws = {n for n, target in targets.items()
                               if target["gripper"] == state.arms[n].gripper_command}
        self.ranges = {n: sorted((v, self.targets[n])) for n, v in self.openings.items()}
        self.closing = (
            stationary and any(t < self.openings[n] or t == 0. for n, t in self.targets.items())
            and all(t <= self.openings[n] or (n in self.unchanged_jaws and t - self.openings[n] <= PASSIVE_OPENING_TOL)
                    for n, t in self.targets.items())
        )
        measured = {n: (v, v) for n, v in self.openings.items()}
        self.near = False
        if reuse is not None or _interarm_escape_enabled():
            start = (self.checker.sweep(self.roots, before, before, measured) if reuse is None
                     else reuse.start_sweep(self.roots, before, measured))
            self.near = start["minimum_link_distance_m"] < CLEARANCE_M
            # Only a pre-existing contact needs signed separation during closure.
            if self.closing and start["minimum_link_distance_m"] > 0:
                self.near = False
        self.escaping = self.near and _interarm_escape_enabled()
        self.stationary = stationary
        self.start = None
        self.previous_openings = self.openings

    def check(self, before, after, *, final=False, origin=None, closest=None, continuation=False):
        self_sweep = getattr(self.checker, "self_sweep", None)
        if self_sweep is not None:
            # Repeated settling rows belong to the moving path. A standalone
            # stationary preview still checks both arms.
            # Pin an arm-only move to the measured opening. A stationary companion
            # with a substantial pending jaw stroke still needs its own sweep.
            self_targets = dict(self.targets)
            for n in self.targets:
                passive = abs(self.targets[n] - self.openings[n]) <= PASSIVE_OPENING_TOL
                moving = not np.array_equal(before[n], after[n])
                if (n in self.unchanged_jaws and (moving or passive)) or (moving and passive):
                    self_targets[n] = self.openings[n]
            hit = self_sweep(self.roots, before, after, self.openings, self_targets,
                             check_stationary=self.stationary or not continuation)
            if hit is not None:
                if hit.get("obstacle"):
                    return {"reason": "collision", "obstacle_collision": hit,
                            "minimum_link_distance_m": hit["minimum_link_distance_m"]}, False
                return {"reason": "self_collision", "self_collision": hit,
                        "minimum_link_distance_m": hit["minimum_link_distance_m"]}, False
        if not self.escaping:
            # A smaller clearance can change the path report or reject this segment. A preceding escape can have a sub-threshold minimum, so check the next ordinary segment independently in that case.
            kw = {"closest": closest} if closest is not None and closest["minimum_link_distance_m"] >= CLEARANCE_M else {}
            if self.closing and all(np.array_equal(before[n], after[n]) for n in before):
                kw["closing"] = True
            distance = self.checker.sweep(self.roots, before, after, self.ranges, **kw)
            return distance, distance["minimum_link_distance_m"] >= distance.get("required_clearance_m", CLEARANCE_M)
        names = tuple(self.targets)
        strokes = [(self.previous_openings, self.targets)]
        if self.openings != self.targets:
            for retain in product((False, True), repeat=len(names)):
                if any(r and self.openings[n] != self.targets[n] for n, r in zip(names, retain)):
                    op = {n: self.openings[n] if r else self.previous_openings[n] for n, r in zip(names, retain)}
                    tg = {n: self.openings[n] if r else self.targets[n] for n, r in zip(names, retain)}
                    if (op, tg) not in strokes: strokes.append((op, tg))
        endpoints, closest = [], None
        for openings, targets in strokes:
            samples = self.checker.clearance_samples(self.roots, before, after, openings, targets)
            start, end = samples[0], samples[-1]
            if self.start is None: self.start = start
            worst = min(samples, key=lambda sample: sample.signed)
            if closest is None or worst.signed < closest.signed: closest = worst
            if start.signed >= CLEARANCE_M:
                ranges = {n: sorted((v, targets[n])) for n, v in openings.items()}
                sweep = self.checker.sweep(self.roots, before, after, ranges)
                if sweep["minimum_link_distance_m"] < CLEARANCE_M: return sweep, False
            elif not escape_allowed(samples, self.stationary): return worst.report(), False
            reference = origin or self.start
            if reference.signed <= 0 and any(sample.deepens(reference) for sample in samples[1:]): return worst.report(), False
            if final and not self.stationary and not end.improved_from(reference): return end.report(), False
            endpoints.append(end.signed)
        if self.stationary:
            # Later predicted holds start at the commanded opening. Execution independently checks the actual finger state before every period.
            self.ranges = {n: (v, v) for n, v in self.targets.items()}
        self.escaping = min(endpoints) < CLEARANCE_M
        self.previous_openings = self.targets
        return closest.report(), True


def check_measured(adapter, state, row, *, stationary, final=False, origin=None, ordinary=False):
    before = {name: arm.joints for name, arm in state.arms.items()}
    after = {name: target["joints"] for name, target in row.items()}
    check = PathClearance(adapter, state, row, stationary)
    near = check.escaping
    if ordinary:
        check.escaping = False
    distance, allowed = check.check(before, after, final=final, origin=origin,
                                    continuation=ordinary or origin is not None)
    return distance, allowed, near, check.start


def _raw_limits(adapter, name):
    if not hasattr(adapter, "_joint_limits"):
        return None
    from .adapter import Adapter
    use_raw = getattr(adapter._joint_limits, "__func__", None) is Adapter._joint_limits
    if use_raw and not hasattr(adapter, "robots"):
        return None
    limits = np.asarray(adapter._raw_joint_limits(name) if use_raw else adapter._joint_limits(name), dtype=float)
    return limits if limits.ndim == 2 and limits.shape[1] == 2 and np.isfinite(limits).all() else None


def _clamped_segment_start(adapter, name, before, after):
    """Clamp tiny <=5 mrad measured PhysX overshoot when moving inward inside raw joint limits."""
    start = np.asarray(before, dtype=float)
    end = np.asarray(after, dtype=float)
    limits = _raw_limits(adapter, name)
    if limits is not None and limits.shape == (len(start), 2):
        overshoot = np.maximum(limits[:, 0] - start, start - limits[:, 1])
        if 0.0 < float(np.max(overshoot)) <= MEASURED_LIMIT_OVERSHOOT_RAD:
            if np.all(end >= limits[:, 0] - 1e-5) and np.all(end <= limits[:, 1] + 1e-5):
                start = np.clip(start, limits[:, 0], limits[:, 1])
    return start, end


def native_segment_clear(adapter, name, before, after):
    start, end = _clamped_segment_start(adapter, name, before, after)
    delta = float(np.max(np.abs(end - start)))
    if delta <= 1e-5:
        return True
    samples = np.linspace(start, end, int(np.ceil(delta / SAMPLE_RAD)) + 1)
    solver = adapter.ik_solvers[name]
    with solver.session():
        valid, _ = solver.constraints(samples)
    return bool(valid.all())


def _home_paths(adapter, command, initial, *, state=None, separating_start=False, allow_partial_home=False):
    offsets = {name: np.abs(np.subtract(adapter.initial_joints[name], joints))
               for name, joints in initial.items()}
    span, arm = max((float(delta.max()), name) for name, delta in offsets.items())
    if span <= HOME_TOLERANCE_RAD:
        return {}, None
    increment = _home_increment({n: d.max() for n, d in offsets.items()},
                                state.arms if state is not None else None, getattr(command, "arms", None), adapter=adapter)
    travel = math.ceil(span / increment)
    count = travel + HOME_SETTLE_STEPS
    partial_home = (command.max_segments == 64 or allow_partial_home) and count > command.max_segments
    if count > command.max_segments and not partial_home:
        return {}, {"feasible": False, "reason": "step_limit", "targets": {},
                    "planned_native_steps": 0, "required_native_steps": count,
                    "home_span": {"arm": arm, "joint_index_zero_based": int(offsets[arm].argmax()),
                                  "span_rad": span, "nominal_limit_rad": max(
                                      HOME_TOLERANCE_RAD,
                                      (command.max_segments - HOME_SETTLE_STEPS) * increment)}}
    paths = {}
    for name, joints in initial.items():
        target = command.arms[name].model_copy(update={"joints": adapter.initial_joints[name]})
        adapter._check_joint_target(name, target)
        if separating_start:
            delta = np.subtract(target.joints, joints)
            first = joints + np.clip(delta, -span / travel, span / travel)
            full_interp = np.linspace(first, target.joints, travel).tolist()
        else:
            full_interp = np.linspace(joints, target.joints, travel + 1)[1:].tolist()
        if partial_home:
            paths[name] = full_interp[:command.max_segments]
        else:
            paths[name] = full_interp + [full_interp[-1]] * HOME_SETTLE_STEPS
    return paths, None


def _batch_fk(model, joints):
    if hasattr(model, "matrices"):
        return model.matrices(joints)
    return np.asarray([model.matrix(q) for q in joints])


def _motion_scale(q, poses, dt, axial, segment, *, acc_limit=_LOAD_ACC_MPS2):
    """Stretch a loaded curve to bound joint speed, site acceleration and wrist speed."""
    velocity = np.diff(poses[:, :3, 3], axis=0) / dt
    speed = np.linalg.norm(velocity, axis=1).max()
    acceleration = np.diff(velocity, axis=0, prepend=np.zeros((1, 3)), append=np.zeros((1, 3))) / dt
    peak_acc = np.linalg.norm(acceleration, axis=1).max()
    joint_rate = np.abs(np.diff(q, axis=0)).max() / dt
    # Frobenius chord of two rotations = sqrt(8) * sin(relative angle / 2).
    chord = np.linalg.norm(np.diff(poses[:, :3, :3], axis=0), axis=(1, 2)).max()
    wrist = 2 * math.asin(min(1., chord / math.sqrt(8))) / dt
    ax = max(0., min(1., float(axial)))
    blend = 0. if ax >= 1.0 - 1e-9 else (min(1., speed / _AXIAL_SPEED_THRESHOLD_M_S) if ax > 0. else 1.)
    eff_axial_wrist = _LOAD_WRIST_RATE + (_LOAD_AXIAL_WRIST_RATE - _LOAD_WRIST_RATE) * ax
    eff_axial_rate = _LOAD_RATE + (_LOAD_AXIAL_WRIST_RATE - _LOAD_RATE) * ax
    wrist_cap = eff_axial_wrist + (_LOAD_WRIST_RATE - eff_axial_wrist) * blend
    rate_cap = eff_axial_rate + (_LOAD_RATE - eff_axial_rate) * blend
    return max(1., joint_rate / rate_cap, math.sqrt(peak_acc / acc_limit), wrist / wrist_cap, speed * dt / segment)


def _path_turn(poses):
    """Accumulate wrist travel, including turns that reverse before arrival."""
    change = np.diff(poses[:, :3, :3], axis=0)
    return float(2. * np.arcsin(np.minimum(1., np.linalg.norm(change, axis=(1, 2)) / math.sqrt(8.))).sum())


def _loaded_acc_limit(segment, turn, chord):
    if turn > _LOW_TURN_RAD + 1e-12:
        return _LOAD_ACC_MPS2
    if segment > .015:
        return _TRANSLATION_ACC_MPS2
    # Within one loaded cruise stride allow a 10 mm precision tick from rest
    # at 25 Hz. Longer precision strokes need a ramp at both ends.
    return 6.25 if chord <= LOADED_CRUISE_STEP_M + 1e-12 else _LOAD_ACC_MPS2


def _axial_blend_factor(end_chord, max_chord, max_turn, *, precision=False):
    """Continuous axial wrist-rate blend in eff_chord = max(end_chord, max_chord - 0.010):
    full 3.55 rad/s <=25mm, smooth linear ramp to 1.6 rad/s over 25..60mm (non-precision)."""
    if max_turn <= .06:
        return 0.0
    eff_chord = max(float(end_chord), float(max_chord) - 0.010)
    if eff_chord <= _AXIAL_CHORD_M + 1e-6:
        return 1.0
    if precision or eff_chord >= 0.060:
        return 0.0
    return max(0.0, min(1.0, (0.060 - eff_chord) / 0.035))


def _retime_pose(adapter, state, command, rows, dt):
    """Reparameterize both arms on one clock, keeping the verified endpoint."""
    names = list(command.arms)
    knots = np.concatenate([np.asarray([state.arms[n].joints, *(r[n]["joints"] for r in rows)])
                            for n in names], axis=1)
    delta = np.abs(knots[1:] - knots[:-1])
    models = adapter.fk.fk
    slices, offset = {}, 0
    for n in names:
        width = len(state.arms[n].joints)
        if delta[:, offset:offset+width].any():
            slices[n] = slice(offset, offset+width)
        offset += width
    delta = delta.max(axis=1)
    if not delta.any():
        return None
    # Preserve synchrony and trailing holds. Internal duplicate knots have no arc length.
    last = int(np.flatnonzero(delta)[-1]) + 1
    dwell = len(rows) - last
    budget = command.max_segments - dwell
    u = np.r_[0., np.cumsum(delta[:last])]
    keep = np.r_[True, np.diff(u) > 0]
    nodes = knots[:last+1][keep]
    max_chord = 0.
    end_chord = 0.
    max_turn = 0.
    stride_caps = {}
    for n, sl in slices.items():
        if n not in models:
            return None
        kposes = _batch_fk(models[n], nodes[:, sl])
        reading, target = state.arms[n], command.arms[n].gripper
        if _unloaded_for_transit(reading, target, min_opening_m=_min_opening_m(adapter, n)):
            # A loaded partner's time curve must not enlarge a tabletop stroke.
            peak = np.linalg.norm(np.diff(kposes[:, :3, 3], axis=0), axis=1).max()
            stride_caps[n] = max(command.segment_m, peak)
            if not _open_for_transit(reading, target):
                stride_caps[n] = min(.024, stride_caps[n])
        chords = np.linalg.norm(kposes[:, :3, 3] - kposes[:1, :3, 3], axis=1)
        max_chord = max(max_chord, float(chords.max()))
        end_chord = max(end_chord, float(chords[-1]))
        max_turn = max(max_turn, _path_turn(kposes))
    acc_limit = _loaded_acc_limit(command.segment_m, max_turn, max_chord)
    fine_translation = (command.segment_m <= .015 and 0 < max_chord <= .045 + 1e-12
                        and max_turn <= _LOW_TURN_RAD + 1e-12)
    axial_factor = _axial_blend_factor(end_chord, max_chord, max_turn, precision=command.segment_m <= .015)
    axial_rot = axial_factor >= 1.0 - 1e-6
    eff_rate = _LOAD_RATE + (_LOAD_AXIAL_WRIST_RATE - _LOAD_RATE) * axial_factor
    eff_segment = LOADED_CRUISE_STEP_M if (not axial_rot and command.segment_m <= .015 and max_chord > .045 + 1e-12) else command.segment_m
    if axial_rot and np.max(np.abs(np.diff(knots[:last+1], axis=0)).sum(axis=0)) > budget * eff_rate * dt:
        return None
    if budget < (2 if axial_rot else last):
        return None
    u = u[keep] / u[-1]
    curve = PchipInterpolator(u, nodes, axis=0)
    min_knots = 2 if axial_rot else last
    req_span = float(delta[:last].sum())
    peak_factor = 1. if fine_translation else 1.5
    if axial_rot and not fine_translation:
        # The axial phase derivative peaks at 1.25. Reserve time for concurrent
        # TCP translation using the wrist-rate reduction per metre/second.
        peak_factor = 1.25
        req_span = max(req_span, max_turn) + max_chord * (eff_rate - _LOAD_WRIST_RATE) / _AXIAL_SPEED_THRESHOLD_M_S
    count = min(budget, max(min_knots, math.ceil(peak_factor * req_span / (eff_rate * dt))))
    if fine_translation:
        edge = min(1., acc_limit * dt**2 / eff_segment)
        count = min(budget, max(count, math.ceil(max_chord / eff_segment + 2 * (1 - edge) - 1e-9)))
    for _ in range(5):
        grid = np.linspace(0., 1., 2 * count + 1)
        if fine_translation:
            # A discrete trapezoid with symmetric launch and landing. Half-tick
            # probes still check joint and wrist speeds, but are never issued.
            strides = np.ones(2 * count)
            strides[:2] = strides[-2:] = edge
            phase = np.r_[0., strides.cumsum() / strides.sum()]
        elif axial_rot:
            phase = grid - .5 * grid * (1. - grid) * (1. - 2. * grid)
        else:
            phase = grid**2 * (3 - 2*grid)
        probes = curve(phase)
        probes[0], probes[-1] = knots[0], knots[-1]
        q = probes[::2]
        scale = 1.
        for n, sl in slices.items():
            poses = _batch_fk(models[n], probes[:, sl])
            probe_limit = math.inf if fine_translation else acc_limit
            segment = min(eff_segment, stride_caps.get(n, eff_segment))
            scale = max(scale, _motion_scale(probes[:, sl], poses, dt / 2, axial_factor, segment, acc_limit=probe_limit),
                        _motion_scale(q[:, sl], poses[::2], dt, axial_factor, segment, acc_limit=acc_limit))
        if scale <= 1.000001:
            break
        if count == budget:
            return None
        count = min(budget, math.ceil(count * scale * 1.01))
    else:
        return None
    q = np.concatenate((q[1:], np.repeat(knots[-1:], dwell, axis=0)))
    timed = []
    for point in q:
        row, offset = {}, 0
        for n in names:
            width = len(state.arms[n].joints)
            row[n] = {"joints": point[offset:offset+width].tolist(), "gripper": command.arms[n].gripper}
            offset += width
        timed.append(row)
    return timed


def _validate(adapter, command, state):
    adapter._complete(command)
    selected = []
    at_home = []
    if not command.return_to_initial and command.max_segments > 36:
        raise RequestRejected("Pose paths accept at most 36 segments")
    for name, target in command.arms.items():
        if isinstance(target, ArmCommand):
            if command.return_to_initial:
                raise RequestRejected("A return to initial joints cannot include pose goals")
        else:
            holding_measured = (
                len(target.joints) == len(state.arms[name].joints)
                and np.allclose(target.joints, state.arms[name].joints, atol=1e-5, rtol=0)
            )
            from .adapter import Adapter
            if holding_measured and getattr(adapter._check_joint_target, "__func__", None) is Adapter._check_joint_target:
                adapter._check_joint_target(name, target, measured=state.arms[name].joints)
            else:
                adapter._check_joint_target(name, target)
            if not holding_measured:
                if not command.return_to_initial or not np.allclose(
                        target.joints, adapter.initial_joints[name], atol=1e-5, rtol=0):
                    raise RequestRejected("Unlisted arm must hold its current measured joints")
                selected.append(name)
            elif command.return_to_initial and np.allclose(
                    target.joints, adapter.initial_joints[name], atol=HOME_TOLERANCE_RAD, rtol=0):
                at_home.append(name)
            if command.return_to_initial and target.gripper != state.arms[name].gripper_command:
                raise RequestRejected("A return to initial joints must preserve gripper commands")
    # Simultaneous callers send both initial targets. If an explicit home
    # already matches the measurement, keep the other measured target fixed.
    if not selected and len(at_home) == 1:
        return at_home[0]
    return selected[0] if len(selected) == 1 else None


def _direct_plan(adapter, command, state, *, recover=True, reuse=None, cruise=True, separating_home=False,
                 allow_partial_home=False, home_arm=None, home_lift=False):
    reuse = reuse or _PathReuse(adapter)
    moving = {n: t for n, t in command.arms.items() if isinstance(t, ArmCommand)}
    clearance = PathClearance(adapter, state, {n: {"gripper": t.gripper} for n, t in command.arms.items()},
                              not moving and not command.return_to_initial, reuse=reuse)
    # Near starts only use the signed escape checks at the conservative stride.
    cruise = cruise and not clearance.near
    initial = {n: a.joints for n, a in state.arms.items()}
    paths, results = {}, {}
    for name, target in moving.items():
        paths[name], results[name] = _plan_arm(adapter, name, target, command, state.arms[name],
                                               clearance.roots[name], recover=recover, reuse=reuse, cruise=cruise)
    cruise_used = any([r.pop("_cruise_used", False) for r in results.values()])
    if command.return_to_initial:
        starts = initial if home_arm is None else {home_arm: initial[home_arm]}
        if cruise:
            spans = {name: float(np.abs(np.subtract(adapter.initial_joints[name], joints)).max())
                     for name, joints in starts.items()}
            if _home_increment(spans, state.arms, getattr(command, "arms", None), adapter=adapter) != HOME_INCREMENT_RAD:
                cruise_used = True
        paths, failed_home = _home_paths(adapter, command, starts, state=state if cruise else None,
                                         separating_start=separating_home, allow_partial_home=allow_partial_home)
        if failed_home:
            if cruise_used:
                failed_home = {**failed_home, "_cruise_used": True}
            return [], failed_home
    failed = next((result["reason"] for result in results.values() if not result["feasible"]), None)
    report = {"feasible": failed is None, "reason": failed, "targets": results, "planned_native_steps": 0}
    if cruise_used:
        report["_cruise_used"] = True
    if failed:
        report["_prefix"] = {name: path[-1] for name, path in paths.items() if path}
        return [], report

    hz = adapter.description.control_frequency_hz
    minimum = math.ceil(command.min_duration_s * hz - 1e-8)
    count = max(1, minimum, *(len(path) for path in paths.values()))
    held_joints = {
        n: (adapter._clamp_measured_hold(n, initial[n], initial[n])
            if hasattr(adapter, "_clamp_measured_hold") else initial[n])
        for n in command.arms
    }
    rows = [{n: {"joints": paths[n][min(i, len(paths[n])-1)] if paths.get(n) else held_joints[n],
                 "gripper": target.gripper} for n, target in command.arms.items()} for i in range(count)]
    loaded = [n for n, target in moving.items()
              if _loaded(state.arms[n], target.gripper, min_opening_m=_min_opening_m(adapter, n))]
    axial = any(math.dist(state.arms[n].control_pose.position, moving[n].pose.position) <= _AXIAL_CHORD_M
                and quaternion_distance(state.arms[n].control_pose.quaternion, moving[n].pose.quaternion) > .06
                for n in loaded)

    def loaded_safe(steps):
        # Check actual control ticks, including launch and landing. A tight
        # request budget cannot justify sending an unsafe unretimed path.
        for n in loaded:
            if not paths[n]:
                continue
            q = np.asarray([initial[n], *(r[n]["joints"] for r in steps)])
            poses = _batch_fk(adapter.fk.fk[n], q)
            chords = np.linalg.norm(poses[:, :3, 3] - poses[0, :3, 3], axis=1)
            turn, chord = _path_turn(poses), float(chords.max())
            segment = command.segment_m
            factor = _axial_blend_factor(chords[-1], chord, turn, precision=segment <= .015)
            # Home clearance launches at the fixed 20 mm increment in home_forecast.
            acc_limit = segment * hz**2 if home_lift else _loaded_acc_limit(segment, turn, chord)
            if segment <= .015 and chord > .045 + 1e-12:
                segment = LOADED_CRUISE_STEP_M
            if _motion_scale(q, poses, 1. / hz, factor, segment, acc_limit=acc_limit) > 1.000001:
                return False
        return True

    safe = loaded_safe(rows)
    if axial or not safe:
        timed = _retime_pose(adapter, state, command, rows, 1. / hz)
        if timed is not None and len(timed) >= minimum:
            rows = timed
            safe = loaded_safe(rows)
            if cruise:
                report["_cruise_used"] = True
        else:
            if cruise:
                return [], dict(report, feasible=False, reason="step_limit", _cruise_used=True)
    if not safe:
        return [], dict(report, feasible=False, reason="step_limit")
    previous, closest = initial, None
    for i, row in enumerate(rows):
        after = {name: target["joints"] for name, target in row.items()}
        distance, allowed = clearance.check(previous, after, final=i + 1 == len(rows), closest=closest,
                                            continuation=i > 0)
        if not allowed and (hit := distance.get("self_collision") or distance.get("obstacle_collision")):
            reason = distance["reason"]
            results.setdefault(hit["arm"], {}).update(feasible=False, reason=reason)
            report["obstacle_collision" if hit.get("obstacle") else "self_collision"] = dict(hit, segment=i + 1)
            return [], dict(report, feasible=False, reason=reason, _prefix=previous if i else {})
        if closest is None or distance["minimum_link_distance_m"] < closest["minimum_link_distance_m"]:
            closest = distance
        if not allowed:
            if command.return_to_initial and clearance.escaping and not separating_home:
                alternate, checked = _direct_plan(adapter, command, state, separating_home=True, reuse=reuse,
                                                   cruise=False, allow_partial_home=allow_partial_home, home_arm=home_arm)
                if alternate:
                    return alternate, checked
            for result in results.values():
                result.update(feasible=False, reason="collision")
            report.update(feasible=False, reason="inter_arm_collision", inter_arm={"required_clearance_m": CLEARANCE_M, **distance, "segment": i + 1},
                          _prefix=previous if i else {})
            return [], report
        previous = after
    if (command.return_to_initial or moving) and not native_path_clear(adapter, state, rows, reuse=reuse):
        return [], dict(report, feasible=False, reason="collision")
    report.update(planned_native_steps=len(rows), inter_arm=closest)
    return rows, report


# Translations are expressed in world axes. Lateral signs are mirrored on the right.
_ESCAPE_AXES = (
    ("lateral", (0, 1, 0)), ("lift", (0, 0, 1)), ("back", (-1, 0, 0)),
    ("front", (1, 0, 0)), ("lower", (0, 0, -1)), ("opposite_lateral", (0, -1, 0)),
    ("back_lateral", (-1, 1, 0)), ("lateral_lift", (0, 1, 1)), ("back_lift", (-1, 0, 1)),
    ("back_opposite", (-1, -1, 0)), ("opposite_lift", (0, -1, 1)),
)
_ESCAPE_WRISTS = (("roll_positive", (1, 0, 0)), ("yaw_positive", (0, 0, 1)),
                  ("roll_negative", (-1, 0, 0)), ("yaw_negative", (0, 0, -1)))


def measured_clearance(adapter, state, *, exact=True, reuse=None):
    roots = {n: np.asarray(a.metadata["T_world_from_root"]) for n, a in state.arms.items()}
    joints = {n: a.joints for n, a in state.arms.items()}
    opening = {n: a.gripper for n, a in state.arms.items()}
    if not exact:
        ranges = {n: (v, v) for n, v in opening.items()}
        d = (adapter.interarm.sweep(roots, joints, joints, ranges) if reuse is None
             else reuse.start_sweep(roots, joints, ranges))
        if d["minimum_link_distance_m"] > 0 or not _interarm_escape_enabled():
            return d["minimum_link_distance_m"]
    return adapter.interarm.clearance_samples(roots, joints, joints, opening, opening, exact=exact)[0].signed


def predicted_state(adapter, state, row):
    arms = {}
    for n, target in row.items():
        a = state.arms[n]
        root = np.asarray(a.metadata["T_world_from_root"])
        p = pose(root @ adapter.fk.fk[n].matrix(target["joints"]))
        control = Pose(position=tuple(p["position"]), quaternion=tuple(p["quaternion_wxyz"]))
        arms[n] = a.model_copy(update={"joints": [float(v) for v in target["joints"]],
                                      "gripper_command": float(target["gripper"]), "control_pose": control})
    # A grasped object may keep the fingers at their measured opening.
    return state.model_copy(update={"arms": arms})


def add_grasp_closure_warnings(adapter, state, rows, report):
    """Preview full preload at the reached pose without changing the move verdict."""
    if not rows or not report.get("targets"):
        return
    endpoint = rows[-1]
    end = predicted_state(adapter, state, endpoint)
    for name, target in report["targets"].items():
        opening = _physical_command(adapter, name, endpoint[name]["gripper"])
        if opening <= 0:
            continue
        # The selected hand starts at its planned aperture. Retain the other
        # hand's full measured-to-commanded range, including a possible load.
        arm = end.arms[name].model_copy(update={"gripper": opening})
        start = end.model_copy(update={"arms": {**end.arms, name: arm}})
        closing = {**endpoint, name: {**endpoint[name], "gripper": 0.}}
        hit, allowed, _, _ = check_measured(adapter, start, closing, stationary=True, final=True)
        if not allowed:
            target["grasp_closure"] = {
                "feasible": False, "reason": hit.get("reason", "inter_arm_collision"),
                **(hit.get("self_collision") or hit.get("obstacle_collision") or hit),
            }


def endpoint_clearance(adapter, state):
    measured = measured_clearance(adapter, state)
    names = tuple(state.arms)
    choices = [tuple(dict.fromkeys((state.arms[n].gripper, _physical_command(adapter, n, state.arms[n].gripper_command)))) for n in names]
    best = measured
    for vals in product(*choices):
        if all(v == state.arms[n].gripper for n, v in zip(names, vals)): continue
        arms = {n: state.arms[n].model_copy(update={"gripper": v}) for n, v in zip(names, vals)}
        best = min(best, measured_clearance(adapter, state.model_copy(update={"arms": arms})))
    return best


def first_direction(adapter, state, row):
    end = predicted_state(adapter, state, row)
    best, family = 0., "direct"
    for name, a in state.arms.items():
        p = end.arms[name].control_pose
        delta = np.subtract(p.position, a.control_pose.position)
        delta[1] *= 1 if name == "left" else -1
        for label, axis in _ESCAPE_AXES:
            score = np.dot(delta, axis) / np.linalg.norm(axis)
            if score > best:
                best, family = score, label
        initial = Rotation.from_quat(np.roll(a.control_pose.quaternion, -1))
        final = Rotation.from_quat(np.roll(p.quaternion, -1))
        rot = (initial.inv() * final).as_rotvec()
        radius = next(x.rotation_radius_m for x in adapter.description.arms if x.name == name)
        for label, axis in _ESCAPE_WRISTS:
            score = radius * np.dot(rot, axis)
            if score > best:
                best, family = score, label
    return family


def escape_waypoints(adapter, command, state, excluded, *, suggestions=False, reuse=None):
    if not _interarm_escape_enabled():
        return

    active = [n for n, t in command.arms.items() if suggestions or command.return_to_initial or isinstance(t, ArmCommand)]
    groups = ([active] if len(active) > 1 else []) + [[n] for n in active]
    bounds = np.asarray(adapter.description.metadata["workspace_bounds"])
    profile = motion_profiles(adapter.description.metadata.get("motion_profiles"))["precision"]
    # Round-trip through the public move representation so a suggestion replays exactly the pose whose IK and collision checks succeeded.
    budget = 12 if suggestions else min(24, command.max_segments)
    spans = (.04, .08) if budget >= 4 else (budget * profile.max_step_m,)
    partial = []
    for span in spans:
        for family, axis in (*_ESCAPE_AXES, *_ESCAPE_WRISTS):
            if family in excluded:
                continue
            wrist = (family, axis) in _ESCAPE_WRISTS
            if wrist and span != spans[0]:
                continue
            for group in groups:
                targets = []
                arms = {n: JointTarget(joints=a.joints, gripper=a.gripper_command) for n, a in state.arms.items()}
                for n in group:
                    a = state.arms[n]
                    xyz = np.array(a.control_pose.position)
                    quat = a.control_pose.quaternion
                    if wrist:
                        rotation = Rotation.from_quat(np.roll(quat, -1)) * Rotation.from_rotvec(.25 * np.array(axis))
                        quat = np.roll(rotation.as_quat(), 1)
                    else:
                        direction = np.array(axis) * [1, 1 if n == "left" else -1, 1]
                        xyz += span * direction / np.linalg.norm(direction)
                    if np.any(xyz < bounds[0]) or np.any(xyz > bounds[1]):
                        break
                    rpy = quaternion_to_rpy(quat)
                    targets.append({"arm": n, "pose": [*xyz.tolist(), *rpy.tolist()]})
                    arms[n] = ArmCommand(pose=Pose(position=tuple(xyz), quaternion=tuple(rpy_to_quaternion(rpy))),
                                         gripper=a.gripper_command)
                if len(targets) != len(group):
                    continue
                probe = PathCommand(arms=arms, max_segments=budget, segment_m=profile.max_step_m,
                                    position_tolerance_m=profile.position_tolerance_m,
                                    orientation_tolerance_rad=profile.orientation_tolerance_rad)
                rows, report = _direct_plan(adapter, probe, state, recover=False, reuse=reuse, cruise=False)
                if not rows or len(rows) > budget:
                    continue
                end = predicted_state(adapter, state, rows[-1])
                gap = endpoint_clearance(adapter, end)
                candidate = {"direction": family, "end_clearance_m": gap, "steps": len(rows),
                             "move": {"targets": targets, "profile": "precision", "max_steps": budget}}
                if gap >= CLEARANCE_M:
                    yield rows, end, candidate
                else:
                    partial.append((rows, end, candidate))
    yield from sorted(partial, key=lambda item: item[2]["end_clearance_m"], reverse=True)


def native_path_clear(adapter, state, rows, *, reuse=None):
    before = {n: a.joints for n, a in state.arms.items()}
    bounds = np.asarray(adapter.description.metadata["workspace_bounds"])
    roots = {n: np.asarray(a.metadata["T_world_from_root"]) for n, a in state.arms.items()}
    reuse = _PathReuse(adapter) if reuse is None else reuse
    solvers = getattr(adapter, "ik_solvers", None) or {}
    batched_segments = {}
    for row in rows:
        for n, target in row.items():
            joints = target["joints"]
            if np.array_equal(joints, before[n]):
                continue
            seg_start, seg_end = _clamped_segment_start(adapter, n, before[n], joints)
            if np.array_equal(seg_start, seg_end):
                continue
            xyz = reuse.world_fk(n, roots[n], joints)[:3, 3]
            if np.any(xyz < bounds[0]) or np.any(xyz > bounds[1]):
                return False
            delta = float(np.max(np.abs(np.subtract(joints, before[n]))))
            if getattr(adapter, "ik_joint_delta_guard", True) and delta > MAX_IK_JOINT_DELTA_RAD:
                return False
            solver = solvers.get(n)
            if callable(getattr(solver, "connection_feasibility", None)):
                seg_delta = float(np.max(np.abs(seg_end - seg_start)))
                if seg_delta > 1e-5:
                    batched_segments.setdefault(n, []).append(
                        np.linspace(seg_start, seg_end, int(np.ceil(seg_delta / SAMPLE_RAD)) + 1)
                    )
            elif not native_segment_clear(adapter, n, before[n], joints):
                return False
        before = {n: t["joints"] for n, t in row.items()}
    for n, segments in batched_segments.items():
        solver = solvers[n]
        with solver.session():
            if not all(solver.connection_feasibility(segments)):
                return False
    return True


def remaining_command(command, state, budget):
    arms = {n: (t if isinstance(t, ArmCommand) else JointTarget(joints=state.arms[n].joints, gripper=t.gripper))
            for n, t in command.arms.items()}
    return command.model_copy(update={"arms": arms, "max_segments": budget})


def escape_route(adapter, command, state, excluded=(), *, allow_escape_only=False, connect=True, reuse=None):
    fallback = None
    for prefix, end, candidate in escape_waypoints(adapter, command, state, set(excluded), reuse=reuse):
        remaining = command.max_segments - len(prefix)
        if connect and remaining > 0:
            rest = remaining_command(command, end, remaining)
            tail, report = _direct_plan(adapter, rest, end, reuse=reuse, cruise=not command.return_to_initial)
            if tail and len(tail) <= remaining:
                report.pop("_cruise_used", None)
                return prefix + tail, {**report, "planned_native_steps": len(prefix) + len(tail),
                                       "escape_detour": candidate}
        if allow_escape_only and (fallback is None or candidate["end_clearance_m"] > fallback[1]["end_clearance_m"]):
            fallback = prefix, candidate
            if (not connect or remaining == 0) and candidate["end_clearance_m"] >= CLEARANCE_M:
                break
    if fallback:
        rows, candidate = fallback
        return rows, {"feasible": True, "escape_detour": candidate, "escape_only": True,
                      "planned_native_steps": len(rows)}
    return [], {}


def goal_clear_for_detour(adapter, command, state, report):
    if command.max_segments < 2:
        return False
    row = {}
    for n, target in command.arms.items():
        q = state.arms[n].joints
        if command.return_to_initial:
            q = adapter.initial_joints[n]
        elif isinstance(target, ArmCommand):
            seed = report["targets"][n].get("solution_joints")
            if seed is None:
                return False
            solved = adapter._solve_ik(n, native_pose(target.pose.position, target.pose.quaternion), seed)
            if solved["status"] != "Success":
                return False
            q = solved["joint_value"]
        row[n] = {"joints": q, "gripper": target.gripper}
    goal = predicted_state(adapter, state, row)
    # Check the requested pose itself, even when a tolerance would let the suffix stop short of a colliding goal.
    return endpoint_clearance(adapter, goal) >= CLEARANCE_M


def add_escape_suggestions(adapter, command, state, report, *, reuse=None):
    found, options = set(), []
    for _, _, candidate in escape_waypoints(adapter, command, state, found, suggestions=True, reuse=reuse):
        if candidate["direction"] not in found:
            options.append(candidate)
            found.add(candidate["direction"])
        if len(options) == 4:
            break
    if options:
        report["escape_candidates"] = options
        # twin_query forwards the per-arm verdict from the preview.
        for target_report in report.get("targets", {}).values():
            target_report["escape_candidates"] = options
    return options


def _unloaded_for_sidestep(reading, target, *, min_opening_m=None):
    """Keep the pad-on-pad tolerance below the 0.50 mm thin-grip threshold."""
    if _open_for_transit(reading, target):
        return True
    if not (getattr(reading, "metadata", None) and reading.gripper_command <= .01
            and target <= .01 and reading.gripper <= .012):
        return False
    gap = _gap(reading)
    applied = _gap(reading, "gripper_applied_target_opening_m")
    return (gap is not None and applied is not None
            and isinstance(min_opening_m, (int, float)) and not isinstance(min_opening_m, bool)
            and abs(gap - applied) < .00045 and abs(gap - min_opening_m) < .00045)


def add_idle_sidestep_plan(adapter, command, state, report, *, reuse=None) -> dict | None:
    """Suggest an empty-arm move only after checking the original path from its endpoint."""
    moving = [n for n, target in command.arms.items() if isinstance(target, ArmCommand)]
    if command.return_to_initial or len(state.arms) != 2 or len(moving) != 1:
        return None
    work_arm, = moving
    idle_arm = next(n for n in state.arms if n != work_arm)
    idle, work = state.arms[idle_arm], state.arms[work_arm]
    hold = command.arms.get(idle_arm)
    if not isinstance(hold, JointTarget) or not _unloaded_for_sidestep(
            idle, hold.gripper, min_opening_m=_min_opening_m(adapter, idle_arm)):
        return None

    idle_xyz = np.asarray(idle.control_pose.position)
    # Preflight both legs with the exact pose published by round_physical.
    rpy = [round(float(v), 5) for v in quaternion_to_rpy(idle.control_pose.quaternion)]
    quat = tuple(rpy_to_quaternion(rpy).tolist())
    bounds = np.asarray(adapter.description.metadata["workspace_bounds"])
    profile = motion_profiles(adapter.description.metadata.get("motion_profiles"))["standard"]
    away_x = {"left": -1., "right": 1.}.get(idle_arm, np.sign(idle_xyz[0] - work.control_pose.position[0]) or 1.)
    offsets = (
        ("lateral_short", (.12 * away_x, 0., 0.)),
        ("lateral_medium", (.18 * away_x, 0., 0.)),
        ("lift_short", (0., 0., .10)),
        ("side_up", (.12 * away_x, 0., .08)),
        ("side_back", (.12 * away_x, -.08, 0.)),
        ("back_short", (0., -.12, 0.)),
        ("lift_medium", (0., 0., .15)),
    )
    work_hold = JointTarget(joints=work.joints, gripper=work.gripper_command)
    verified = []
    for label, delta in offsets:
        xyz = np.array([round(float(v), 5) for v in idle_xyz + delta])
        if np.any(xyz < bounds[0]) or np.any(xyz > bounds[1]):
            continue
        target = ArmCommand(pose=Pose(position=tuple(xyz.tolist()), quaternion=quat), gripper=idle.gripper_command)
        sidestep = PathCommand(arms={work_arm: work_hold, idle_arm: target}, max_segments=12,
                               segment_m=profile.max_step_m, position_tolerance_m=profile.position_tolerance_m,
                               orientation_tolerance_rad=profile.orientation_tolerance_rad)
        steps, _ = _direct_plan(adapter, sidestep, state, recover=False, reuse=reuse, cruise=True)
        if not steps or len(steps) > 12:
            continue
        end = predicted_state(adapter, state, steps[-1])
        resume = remaining_command(command, end, command.max_segments)
        tail, check = _direct_plan(adapter, resume, end, recover=False, reuse=reuse, cruise=True)
        if (not tail and check.get("_cruise_used") and check.get("reason") != "out_of_workspace"
                and measured_clearance(adapter, end, exact=False, reuse=reuse) >= CLEARANCE_M):
            tail, _ = _direct_plan(adapter, resume, end, recover=False, reuse=reuse, cruise=False)
        if not tail:
            continue
        clearance = float(min(endpoint_clearance(adapter, end),
                              endpoint_clearance(adapter, predicted_state(adapter, end, tail[-1]))))
        travel = float(np.linalg.norm(xyz - idle_xyz))
        rank = (len(steps), -round(clearance, 3), travel)
        verified.append((rank, label, xyz, len(tail), clearance))

    if not verified:
        return None
    (count, _, travel), label, xyz, resume_steps, clearance = min(verified, key=lambda item: item[0])
    info = {
        "idle_arm": idle_arm, "direction": label,
        "sidestep_move": {"targets": [{"arm": idle_arm, "pose": [*xyz.tolist(), *rpy]}],
                          "profile": "standard", "max_steps": min(12, max(6, count + 2))},
        "sidestep_steps": count, "travel_m": round(travel, 4),
        "resume_feasible": True, "resume_steps": resume_steps, "min_clearance_m": round(clearance, 4),
        "advice": (f"Unloaded {idle_arm} arm blocks {work_arm}; run sidestep_move (~{count} steps) "
                   f"instead of retreating all the way home, then retry the exact same {work_arm} move (~{resume_steps} steps)."),
    }
    report["sidestep_plan"] = info
    if work_arm in report.get("targets", {}):
        report["targets"][work_arm]["sidestep_plan"] = info
    return info


def _vertical_home(adapter, command, state, reuse, home_arm=None):
    """Preflight a vertical prefix and its joint-home continuation as one route."""
    if not getattr(getattr(adapter, "fk", None), "fk", None):
        return [], {}
    candidates = {}
    origins = {}
    roots = {}
    for name, reading in state.arms.items():
        if home_arm is not None and name != home_arm:
            continue
        if np.max(np.abs(np.subtract(reading.joints, adapter.initial_joints[name]))) <= HOME_TOLERANCE_RAD:
            continue
        root = np.asarray(reading.metadata["T_world_from_root"])
        start = reuse.world_fk(name, root, np.asarray(reading.joints))[:3, 3]
        home = reuse.world_fk(name, root, np.asarray(adapter.initial_joints[name]))[:3, 3]
        if start[2] > home[2] - .025:
            continue
        candidates[name] = (reading, start, home)
        origins[name] = start
        roots[name] = root
    if not candidates:
        return [], {}
    if command.max_segments < 3:
        return [], {"clearance_required": True}
    tried_lifts = set()
    last_tail_report = {}
    for lift_cap in (.08, .055, .035):
        lifts = tuple((name, round(min(lift_cap, float(home[2] - start[2])), 5)) for name, (_, start, home) in candidates.items())
        if lifts in tried_lifts:
            continue
        tried_lifts.add(lifts)
        moving = {}
        for name, (reading, start, home) in candidates.items():
            goal = start.copy()
            goal[2] += min(lift_cap, home[2] - start[2])
            target = Pose(position=tuple(goal), quaternion=reading.control_pose.quaternion)
            moving[name] = ArmCommand(pose=target, gripper=command.arms[name].gripper)
        lift = command.model_copy(update=dict(
            arms={**command.arms, **moving}, return_to_initial=False,
            max_segments=min(12, command.max_segments - 1), segment_m=.020,
            position_tolerance_m=.003, orientation_tolerance_rad=.04, min_duration_s=0.,
        ))
        prefix, lift_report = _direct_plan(adapter, lift, state, recover=False, reuse=reuse, cruise=False, home_lift=True)
        if not prefix or len(prefix) >= command.max_segments:
            continue
        end = predicted_state(adapter, state, prefix[-1])
        vertical_ok = True
        for name, start in origins.items():
            heights = [start[2]]
            for row in prefix:
                p = reuse.world_fk(name, roots[name], row[name]["joints"])[:3, 3]
                if np.linalg.norm(p[:2] - start[:2]) > .003 or p[2] < heights[-1] - .001:
                    vertical_ok = False
                    break
                heights.append(p[2])
            if not vertical_ok or heights[-1] - heights[0] < .022:
                vertical_ok = False
                break
        if not vertical_ok:
            continue
        tail, report = _direct_plan(adapter, remaining_command(command, end, command.max_segments - len(prefix)),
                                    end, reuse=reuse, allow_partial_home=command.max_segments == 64, home_arm=home_arm)
        if not tail or len(prefix) + len(tail) > command.max_segments:
            if not last_tail_report or report.get("reason") in ("collision", "inter_arm_collision", "self_collision"):
                last_tail_report = report
            continue
        count = len(prefix) + len(tail)
        first, second = lift_report.get("inter_arm"), report.get("inter_arm")
        closest = first or second
        if first is not None and second is not None and second["minimum_link_distance_m"] < first["minimum_link_distance_m"]:
            closest = second
        report.pop("_cruise_used", None)
        return prefix + tail, {**report, "planned_native_steps": count, "inter_arm": closest,
                               "home_span": {"planned_native_steps": count, "vertical_lift_steps": len(prefix),
                                             "joint_home_steps": len(tail)}}
    return [], {**last_tail_report, "clearance_required": True}


_PREVIEW_BATCH_DEADLINE: ContextVar[tuple[tuple[int, list[bool], float], ...]] = ContextVar(
    "preview_batch_deadline", default=()
)


def enter_preview_deadline(adapter, deadline: float | None):
    """Push an adapter- and lifetime-scoped preview deadline onto the active ContextVar stack."""
    if deadline is None:
        return None, None
    active_box = [True]
    stack = _PREVIEW_BATCH_DEADLINE.get()
    token = _PREVIEW_BATCH_DEADLINE.set((*stack, (id(adapter), active_box, float(deadline))))
    return token, active_box


def exit_preview_deadline(token, active_box) -> None:
    """Expire and pop a scoped preview deadline (invalidating any copied async contexts immediately)."""
    if active_box is not None:
        active_box[0] = False
    if token is not None:
        _PREVIEW_BATCH_DEADLINE.reset(token)


def active_preview_deadline(adapter=None) -> float | None:
    """Return active deadline scoped to this adapter and still-open preview lifetimes."""
    adapter_id = id(adapter) if adapter is not None else None
    candidates = []
    for owner_id, active_box, dl in _PREVIEW_BATCH_DEADLINE.get():
        if active_box[0] and (adapter_id is None or owner_id == adapter_id):
            candidates.append(dl)
    attr_dl = getattr(adapter, "_preview_batch_deadline", None) if adapter is not None else None
    if attr_dl is not None:
        candidates.append(float(attr_dl))
    return min(candidates) if candidates else None


def plan(adapter, command, state):
    home_arm = _validate(adapter, command, state)
    reuse = _PathReuse(adapter)
    rows, report = _plan(adapter, command, state, reuse, home_arm)
    deadline = active_preview_deadline(adapter)
    if (not rows and home_arm is None and not command.return_to_initial
            and report.get("reason") == "inter_arm_collision"):
        if deadline is None or time.monotonic() <= deadline:
            add_idle_sidestep_plan(adapter, command, state, report, reuse=reuse)
        else:
            report.setdefault("recovery_search_skipped", "batch_deadline")
    if home_arm is not None and rows:
        # Score the entire ordering without dispatching its second leg. The
        # caller must preview that leg again from the acknowledged endpoint.
        for other, arm in state.arms.items():
            if other == home_arm or np.max(np.abs(np.subtract(arm.joints, adapter.initial_joints[other]))) <= HOME_TOLERANCE_RAD:
                continue
            end = predicted_state(adapter, state, rows[-1])
            remaining = command.max_segments - len(rows)
            if remaining <= 0:
                report["remaining_home_feasible"] = False
                break
            rest = remaining_command(command, end, remaining)
            tail, _ = _plan(adapter, rest, end, reuse, other)
            report["remaining_home_feasible"] = bool(tail) and all(
                np.max(np.abs(np.subtract(t["joints"], adapter.initial_joints[n]))) <= HOME_TOLERANCE_RAD
                for n, t in tail[-1].items())
    return rows, report


def _plan(adapter, command, state, reuse, home_arm):
    staged = {}
    if command.return_to_initial:
        raised, staged = _vertical_home(adapter, command, state, reuse, home_arm)
        if raised:
            return raised, staged
    # _direct_plan checks measured clearance and _home_increment checks every moving arm.
    rows, report = _direct_plan(adapter, command, state, reuse=reuse, home_arm=home_arm)
    if report.get("reason") == "step_limit" and staged.get("reason") in ("collision", "inter_arm_collision", "self_collision"):
        report = staged
        report.pop("_cruise_used", None)
    cruise_used = bool(report.pop("_cruise_used", False))
    moving = command.return_to_initial or any(isinstance(t, ArmCommand) for t in command.arms.values())
    if (not rows and moving and cruise_used and report["reason"] != "out_of_workspace"
            and not (command.return_to_initial and report.get("reason") == "step_limit")
            and measured_clearance(adapter, state, exact=False, reuse=reuse) >= CLEARANCE_M):
        # A fast route is optional. Retry from the same measured state at nominal speed.
        fast_report = report
        rows, report = _direct_plan(adapter, command, state, reuse=reuse, cruise=False, home_arm=home_arm)
        if (command.return_to_initial and report.get("reason") == "step_limit"
                and fast_report.get("reason") in ("collision", "inter_arm_collision", "self_collision")):
            report = fast_report
        report.pop("_cruise_used", None)
    # General escape detours can move either arm, which would break a joint hold.
    if home_arm is not None or not _interarm_escape_enabled() or (rows and not moving):
        return rows, report
    gap = measured_clearance(adapter, state, exact=False, reuse=reuse)
    if gap >= CLEARANCE_M:
        return rows, report
    if not rows:
        if (moving and report.get("reason") == "inter_arm_collision"
                and goal_clear_for_detour(adapter, command, state, report)):
            rows, detour = escape_route(adapter, command, state, reuse=reuse)
            if rows:
                report = detour
        if not rows:
            add_escape_suggestions(adapter, command, state, report, reuse=reuse)
    if rows:
        report["escape_start_m"] = gap
    return rows, report


def nearest_alternative(adapter, command, state, prefix, escape_candidates=None):
    """Find a closer goal among bounded, fully preflighted native pose options."""
    reuse = _PathReuse(adapter)
    targets = {name: target for name, target in command.arms.items() if isinstance(target, ArmCommand)}
    radii = {arm.name: arm.rotation_radius_m for arm in adapter.description.arms}

    def distance(poses):
        return sum(np.linalg.norm(np.subtract(value.position, targets[name].pose.position))
                   + radii[name] * quaternion_distance(value.quaternion, targets[name].pose.quaternion)
                   for name, value in poses.items())

    initial = {name: state.arms[name].control_pose for name in targets}
    angles = {name: quaternion_distance(start.quaternion, targets[name].pose.quaternion)
              for name, start in initial.items()}
    if _interarm_escape_enabled() and escape_candidates is None and measured_clearance(adapter, state, exact=False, reuse=reuse) < CLEARANCE_M:
        escape_candidates = add_escape_suggestions(adapter, command, state, {}, reuse=reuse)
    if escape_candidates:
        # The public preview reuses the original move profile and openings for its nearest alternative. Validate those exact arguments separately.
        for option in escape_candidates:
            poses = {}
            for entry in option["move"]["targets"]:
                name, xyzrpy = entry["arm"], entry["pose"]
                poses[name] = Pose(position=tuple(xyzrpy[:3]), quaternion=tuple(rpy_to_quaternion(xyzrpy[3:])))
            if poses.keys() != targets.keys():
                continue
            arms = {**command.arms, **{n: targets[n].model_copy(update={"pose": p}) for n, p in poses.items()}}
            rows, _ = _direct_plan(adapter, command.model_copy(update={"arms": arms}), state, recover=False, reuse=reuse)
            if rows:
                return {"targets": option["move"]["targets"], "direction": option["direction"],
                        "distance_to_requested_pose_m": float(distance(poses)), "planned_native_steps": len(rows)}
        return None
    proposals = []
    if prefix:
        poses = {}
        for name in targets:
            if name not in prefix:
                poses[name] = initial[name]
                continue
            root = np.asarray(state.arms[name].metadata["T_world_from_root"])
            actual = pose(root @ adapter.fk.fk[name].matrix(prefix[name]))
            poses[name] = Pose(position=actual["position"], quaternion=actual["quaternion_wxyz"])
        proposals.append(poses)
    # First test changes that preserve position, then shorter moves toward the goal.
    for translation, rotation in ((1., .5), (1., 0.), (.5, .5), (.25, .25)):
        poses = {}
        for name, start in initial.items():
            goal = targets[name].pose
            position = np.asarray(start.position) + translation * np.subtract(goal.position, start.position)
            poses[name] = Pose(position=position.tolist(), quaternion=orientation_waypoint(
                start.quaternion, goal.quaternion, angles[name] * rotation).tolist())
        proposals.append(poses)

    initial_distance = distance(initial)
    ranked = [(distance(poses), poses) for poses in proposals]
    for error, poses in sorted(ranked, key=lambda item: item[0]):
        if error + 1e-5 >= initial_distance:
            continue
        rpy = {name: quaternion_to_rpy(value.quaternion) for name, value in poses.items()}
        arms = {**command.arms, **{
            name: targets[name].model_copy(update={"pose": Pose(position=value.position,
                         quaternion=rpy_to_quaternion(rpy[name]).tolist())})
            for name, value in poses.items()
        }}
        rows, _ = _direct_plan(adapter, command.model_copy(update={"arms": arms}), state, recover=False, reuse=reuse)
        if rows:
            return {"targets": [{"arm": name, "pose": [*value.position, *rpy[name]]}
                                for name, value in poses.items()],
                    "distance_to_requested_pose_m": float(error),
                    "planned_native_steps": len(rows)}
    return None
