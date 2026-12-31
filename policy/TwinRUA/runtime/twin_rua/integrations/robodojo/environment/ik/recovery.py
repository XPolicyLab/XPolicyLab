"""Strict waypoint IK recovery; this module never advances physics."""
from collections import Counter
from itertools import islice
import os

import numpy as np
from scipy.spatial.transform import Rotation

from ..kinematics import T_NATIVE_FROM_GRASP, transform
from ..native_compat import MAX_IK_JOINT_DELTA_RAD

POSITION_TOLERANCE_M = .001
ORIENTATION_TOLERANCE_RAD = .02
FALLBACK_POSITION_TOLERANCE_M = .0025
FALLBACK_ORIENTATION_TOLERANCE_RAD = .035
CONNECTION_SAMPLE_RAD = .025


def _batch15_ik_enabled() -> bool:
    return os.environ.get("RD_BATCH15_IK_CACHE", "1").strip().casefold() in ("1", "true", "on")


X5_JOINT_NAMES = tuple(f"joint{i}" for i in range(1, 7))
_X5_JOINT_WEIGHTS = np.array([1.8, 1.6, 1.4, 1.0, 1.0, 0.8])
MEASURED_LIMIT_OVERSHOOT_RAD = 5e-3
# Verified URDF/PhysX non-self-colliding stop envelope for ARX X5 arms when USD/URDF
# declares dummy [-10, +10] rad limits while PhysX enables link self-collisions:
# base_link-link2 at q2=-0.35, link2-link3 at q3=-0.035, link3-link5 at q4=+1.80
# and q5-coupled lower stop (-2.20 at |q5|=0 -> -2.12 at 0.50 -> -2.02 at 1.25),
# link4-link6 at q5 in {-1.56, +1.56}, plus 5 mrad inward seam margin on +/-pi joint6.
X5_PHYSICAL_JOINT_LIMITS = np.array([
    [-np.pi, np.pi],
    [-0.30, 3.25],
    [-0.035, 3.15],
    [-2.20, 1.78],
    [-1.56, 1.56],
    [-3.135, 3.135],
], dtype=float)


def x5_j4_lower_limit(q5: float) -> float:
    """PhysX link3-link5 lower stop on joint4 tightens as |joint5| rotates inward."""
    bend = abs(float(q5))
    if bend <= .50:
        return -2.20 + .16 * bend
    return -2.12 + .10 * min(1., (bend - .50) / .75)


def is_x5_arm_chain(names, limits=None):
    return tuple(names) == X5_JOINT_NAMES and (limits is None or np.shape(limits) == (6, 2))


def x5_physical_joint_limits(names, limits, *, current=None):
    """Intersect dummy wide X5 limits (e.g. [-10, 10]) with verified physical self-collision stops."""
    arr = np.array(limits, dtype=float, copy=True)
    if not is_x5_arm_chain(names, arr) or not np.isfinite(arr).all():
        return arr
    wide = (arr[:, 1] - arr[:, 0]) > 7.0
    if not np.any(wide[:5]):
        return arr
    tighten = wide.copy()
    # Apply 5 mrad seam margin to single-turn +/-pi joint6 ([-3.14, 3.14]) or dummy >14 rad ranges, never clamping [-2pi, 2pi].
    single_turn_j6 = (arr[5, 0] >= -np.pi - 0.01) and (arr[5, 1] <= np.pi + 0.01)
    dummy_j6 = (arr[5, 1] - arr[5, 0]) > 14.0
    tighten[5] = bool(dummy_j6 or single_turn_j6)
    low = np.where(tighten, np.maximum(arr[:, 0], X5_PHYSICAL_JOINT_LIMITS[:, 0]), arr[:, 0])
    high = np.where(tighten, np.minimum(arr[:, 1], X5_PHYSICAL_JOINT_LIMITS[:, 1]), arr[:, 1])
    if current is not None:
        cur = np.asarray(current, dtype=float)
        if cur.shape == (6,) and np.isfinite(cur).all():
            low = np.maximum(arr[:, 0], np.minimum(low, cur))
            high = np.minimum(arr[:, 1], np.maximum(high, cur))
    valid = low <= high
    arr[valid, 0] = low[valid]
    arr[valid, 1] = high[valid]
    return arr


def x5_awkward_branch_penalty(joints, current=None):
    q = np.asarray(joints, dtype=float)
    if q.shape != (6,) or not np.isfinite(q).all():
        return 0.0
    penalty = 0.0
    # Penalize inverted upward wrist-pitch + straight-elbow sideways-cocked forearm branch
    # while leaving straight-forward extension (q[3] ~= 0, q[4] ~= 0) untouched.
    if q[3] > 0.20:
        straight_elbow = max(0.0, 1.0 - float(q[2]))
        sideways_wrist = max(0.0, abs(float(q[4])) - 0.60)
        if straight_elbow > 0.0 or sideways_wrist > 0.0 or q[3] > 0.55:
            penalty += 2.8 * float(q[3] - 0.20) * (1.0 + straight_elbow + 1.2 * sideways_wrist)
    if abs(q[4]) > 0.85 and q[2] < 1.10 and q[3] > 0.05:
        penalty += 0.9 * float(abs(q[4]) - 0.85)
    cur = np.asarray(current, dtype=float) if current is not None else None
    if cur is not None and cur.shape == (6,) and cur[3] >= .20:
        penalty *= .25
    # Undiscounted near-stop cliff barrier so IK prefers switching branches over hugging j4/j5 stops.
    if q[3] > 1.50:
        penalty += 4.0 * float(q[3] - 1.50)
    elif q[3] < -1.90:
        penalty += 4.0 * float(-1.90 - q[3])
    if abs(q[4]) > 1.35:
        penalty += 3.0 * float(abs(q[4]) - 1.35)
    # Smooth early elbow-jackknife preference before the 3.05 rad cliff.
    if q[2] > 2.55:
        already_extended = cur is not None and cur.shape == (6,) and cur[2] >= 2.50
        weight = 0.35 if already_extended else 1.4
        penalty += weight * float(q[2] - 2.55)
    # Mild preference against parking joint6 on the +/-pi single-turn seam when an interior branch exists.
    if 2.60 < abs(q[5]) <= np.pi + 0.05:
        already_near_seam = cur is not None and cur.shape == (6,) and abs(cur[5]) >= 2.50
        seam_weight = 0.25 if already_near_seam else 1.2
        penalty += seam_weight * float(abs(q[5]) - 2.60)
    return penalty


def x5_posture_cost(joints, current):
    q = np.asarray(joints, dtype=float)
    cur = np.asarray(current, dtype=float)
    delta = q - cur
    max_step = float(np.max(np.abs(delta)))
    cost = 0.7 * max_step + float(np.linalg.norm(_X5_JOINT_WEIGHTS * delta))
    if q[1] < 0.0:
        cost += 4.0 * float(-q[1])
    elif q[1] > 2.80:
        cost += 1.8 * float(q[1] - 2.80)
    if q[2] > 3.05:
        cost += 3.0 * float(q[2] - 3.05)
    elif q[2] < 0.0:
        cost += 2.0 * float(-q[2])
    if abs(delta[0]) > 1.0:
        cost += 2.5 * float(abs(delta[0]) - 1.0)
    cost += x5_awkward_branch_penalty(q, cur)
    return cost


def equivalent(joints, current, limits):
    """Return actual legal angles, not a wrapped delta hiding a large command."""
    joints, current, limits = map(lambda x: np.asarray(x, float), (joints, current, limits))
    if joints.shape != current.shape or not np.isfinite(joints).all():
        return None
    low = np.ceil((limits[:, 0] - joints) / (2 * np.pi))
    high = np.floor((limits[:, 1] - joints) / (2 * np.pi))
    if np.any(low > high):
        return None
    turns = np.clip(np.rint((current - joints) / (2 * np.pi)), low, high)
    return joints + 2 * np.pi * turns


def pose_errors(actual, goal):
    return (float(np.linalg.norm(actual[:3, 3] - goal[:3, 3])),
            float(Rotation.from_matrix(actual[:3, :3] @ goal[:3, :3].T).magnitude()))


class Recovery:
    def __init__(self, solver, native_fk, limits, root, robot_origin, *, guard=True, site_fk=None):
        self.solver, self.native_fk = solver, native_fk
        self.site_fk = site_fk
        self._x5_posture = is_x5_arm_chain(getattr(native_fk, "names", ()), limits)
        self.limits = np.asarray(limits, float)
        self._x5_coupled_j4 = bool(
            self._x5_posture
            and self.limits.shape == (6, 2)
            and -2.25 <= self.limits[3, 0] <= -2.10
            and self.limits[1, 0] >= -0.35
        )
        self.root, self.robot_origin, self.guard = root, robot_origin, guard

    def candidate_cost(self, q, current):
        if self._x5_posture:
            return x5_posture_cost(q, current)
        return float(np.linalg.norm(q - current))

    def _seam_clamped(self, raw, current, rot_tol):
        """Clamp +/-2pi unwrapped joint angles onto +/-pi URDF seams within rot_tol."""
        turns = np.rint((current - raw) / (2 * np.pi))
        if not np.any(turns != 0):
            return None
        unwrapped = raw + 2 * np.pi * turns
        clamped = np.clip(unwrapped, self.limits[:, 0], self.limits[:, 1])
        if float(np.max(np.abs(clamped - unwrapped))) > max(rot_tol, ORIENTATION_TOLERANCE_RAD) + 1e-6:
            return None
        return clamped

    def _check(self, q, current, goal, *, pos_tol=POSITION_TOLERANCE_M, rot_tol=ORIENTATION_TOLERANCE_RAD):
        low, high = self.limits.T
        violation = np.maximum(low - q, q - high)
        joint = int(violation.argmax())
        limit = low[joint] if q[joint] < low[joint] else high[joint]
        excess = violation[joint]
        if self._x5_coupled_j4:
            coupled_floor = x5_j4_lower_limit(float(q[4]))
            if float(current[3]) < x5_j4_lower_limit(float(current[4])):
                coupled_floor = min(coupled_floor, float(current[3]))
            if coupled_floor - q[3] > max(excess, 1e-9):
                joint, limit, excess = 3, coupled_floor, coupled_floor - q[3]
        if excess > 0:
            names = getattr(self.native_fk, "names", ())
            name = names[joint] if joint < len(names) else f"joint{joint + 1}"
            return "joint_limits", {"blocking_joint": {
                "name": name, "value_rad": float(q[joint]), "limit_rad": float(limit),
            }}
        pe, re = pose_errors(self.root @ self.native_fk.matrix(q), goal)
        if pe > pos_tol or re > rot_tol:
            return "pose_error", {}
        delta = float(np.max(np.abs(q - current)))
        if self.guard and delta > MAX_IK_JOINT_DELTA_RAD:
            return "joint_jump_rejected", {}
        n = max(1, int(np.ceil(delta / CONNECTION_SAMPLE_RAD)))
        return None, {"connection_samples": n + 1, "native_position_error_m": pe,
                      "native_orientation_error_rad": re}

    def _options(self, candidate, current, pos_tol, rot_tol, fallback):
        reasons = set()
        if not candidate.feasible:
            reasons.add("native_constraint_rejected")
        if not candidate.converged and not (fallback and candidate.position_error_m <= pos_tol
                                            and candidate.orientation_error_rad <= rot_tol):
            reasons.add("native_not_converged")
        if reasons:
            return [], reasons
        raw = np.asarray(candidate.joints, float)
        if raw.shape != current.shape or not np.isfinite(raw).all():
            return [], {"invalid_joint_target"}
        # Use the full native joint limits, including both legal turns of joint6.
        # Never wrap only the delta: FK, constraints and dispatch see the same q.
        options = [raw]
        legal = equivalent(raw, current, self.limits)
        if legal is not None and not np.array_equal(legal, raw):
            options.append(legal)
        if self._x5_posture or _batch15_ik_enabled():
            seam = self._seam_clamped(raw, current, rot_tol)
            if seam is not None and all(not np.array_equal(seam, q) for q in options):
                options.append(seam)
        targets = [(q is not raw, q) for q in options]
        if self._x5_posture:
            targets.sort(key=lambda item: self.candidate_cost(item[1], current))
        return targets, reasons

    def _connection_start(self, current):
        start_q = current
        if np.any(current < self.limits[:, 0]) or np.any(current > self.limits[:, 1]):
            overshoot = np.maximum(self.limits[:, 0] - current, current - self.limits[:, 1])
            allowed_over = np.full(len(current), MEASURED_LIMIT_OVERSHOOT_RAD, dtype=float)
            if (self._x5_posture and len(current) == 6
                    and abs(float(self.limits[5, 0]) - (-3.135)) < 1e-4
                    and abs(float(self.limits[5, 1]) - 3.135) < 1e-4):
                # Joint6 has a 5 mrad inward seam margin plus <=5 mrad PhysX overshoot.
                allowed_over[5] = 2.0 * MEASURED_LIMIT_OVERSHOOT_RAD
            if np.all(overshoot <= allowed_over):
                start_q = np.clip(current, self.limits[:, 0], self.limits[:, 1])
        return start_q

    def validate_joint_candidate(self, q, current, target, *, pos_tol=FALLBACK_POSITION_TOLERANCE_M,
                                 rot_tol=FALLBACK_ORIENTATION_TOLERANCE_RAD) -> bool:
        """Validate a pre-solved joint vector with the exact limits, pose error, jump, and path constraints."""
        q = np.asarray(q, float)
        current = np.asarray(current, float)
        if q.shape != current.shape or not np.isfinite(q).all():
            return False
        goal = transform(target[:3], target[3:])
        reason, details = self._check(q, current, goal, pos_tol=pos_tol, rot_tol=rot_tol)
        if reason is not None:
            return False
        start_q = self._connection_start(current)
        path = np.linspace(start_q, q, details["connection_samples"])
        check_paths = getattr(self.solver, "connection_feasibility", None)
        if check_paths is not None:
            return bool(check_paths([path])[0])
        return bool(self.solver.constraints(path)[0].all())

    def _checked_candidates(self, candidates, current, goal, cache, *, pos_tol=POSITION_TOLERANCE_M,
                            rot_tol=ORIENTATION_TOLERANCE_RAD, fallback=False):
        prepared = [(c, *self._options(c, current, pos_tol, rot_tol, fallback)) for c in candidates]
        if self._x5_posture:
            prepared.sort(key=lambda item: self.candidate_cost(item[1][0][1], current) if item[1] else np.inf)
        check_paths = getattr(self.solver, "connection_feasibility", None)
        start_q = self._connection_start(current)
        remaining = iter(prepared)
        # Keep a single-candidate fast path, then combine the next four seeds.
        group_size = 1
        while group := list(islice(remaining, group_size)):
            pending = {}
            for _, targets, _ in group:
                for _, q in targets:
                    key = (q.tobytes(), pos_tol, rot_tol)
                    if key in cache or key in pending:
                        continue
                    reason, details = self._check(q, current, goal, pos_tol=pos_tol, rot_tol=rot_tol)
                    if reason is not None:
                        cache[key] = reason, details
                    else:
                        pending[key] = details, np.linspace(start_q, q, details["connection_samples"])
            if pending:
                paths = [samples for _, samples in pending.values()]
                if check_paths is None:
                    valid = [self.solver.constraints(path)[0].all() for path in paths]
                else:
                    valid = check_paths(paths)
                for (key, (details, _)), ok in zip(pending.items(), valid, strict=True):
                    cache[key] = (None, details) if ok else ("collision_or_native_constraint", {})
            for candidate, targets, reasons in group:
                for converted, q in targets:
                    reason, details = cache[(q.tobytes(), pos_tol, rot_tol)]
                    if reason is None:
                        yield q, {"candidate_source": candidate.source, "seed_index": candidate.seed_index,
                                  "equivalent_turns": converted, **details}, set()
                        break
                    reasons.add(reason)
                else:
                    yield None, {}, reasons
            if check_paths is not None:
                group_size = 4

    def solve(self, target, current, *, position_tolerance_m=None, orientation_tolerance_rad=None):
        current = np.asarray(current, float)
        goal = transform(target[:3], target[3:])
        relaxed = self._x5_posture or _batch15_ik_enabled()
        pt, rt = FALLBACK_POSITION_TOLERANCE_M, FALLBACK_ORIENTATION_TOLERANCE_RAD
        if position_tolerance_m is not None:
            pt = max(POSITION_TOLERANCE_M, min(pt, .55 * position_tolerance_m))
        if orientation_tolerance_rad is not None:
            rt = max(ORIENTATION_TOLERANCE_RAD, min(rt, .65 * orientation_tolerance_rad))
        rejected, checks = Counter(), {}
        stats = {"ik_requests": 1, "ik_request_failures": 0, "solver_calls": 0,
                 "seeds_attempted": 0, "candidates_returned": 0,
                 "candidates_checked": 0, "candidates_rejected": 0}
        raw = None
        q, details = None, {}
        incumbent = None
        all_candidates = []
        with self.solver.session():
            for budget in (32, 128):
                if budget == 128 and incumbent is None and self.site_fk is not None:
                    from .goal_region import _outside_joint_boxes
                    pt_site = pt + float(np.linalg.norm(T_NATIVE_FROM_GRASP[:3, 3])) * 2. * np.sin(min(rt, np.pi) / 2.)
                    if _outside_joint_boxes(self.site_fk, self.root, goal @ T_NATIVE_FROM_GRASP, self.limits, pt_site, rt):
                        break
                candidates = self.solver.solve(target, current, self.robot_origin, seeds=budget)
                stats["solver_calls"] += 1
                stats["seeds_attempted"] += budget
                stats["candidates_returned"] += len(candidates)
                if not candidates:
                    continue
                if raw is None:
                    raw = candidates[0]
                if relaxed:
                    all_candidates.extend(candidates)
                # Each batch contains unique seed IDs. Do not rescan the earlier batch.
                for q, details, reasons in self._checked_candidates(candidates, current, goal, checks):
                    stats["candidates_checked"] += 1
                    if q is not None:
                        break
                    stats["candidates_rejected"] += 1
                    # One candidate may fail different stages in its raw/equivalent forms.
                    # Each stage counts that candidate at most once, only if finally rejected.
                    rejected.update(reasons)
                if q is not None:
                    if incumbent is None or self.candidate_cost(q, current) < self.candidate_cost(incumbent[0], current):
                        incumbent = q, details
                    # Keep the checked branch while looking for a less awkward one.
                    if budget != 32 or not self._x5_posture or float(np.max(np.abs(q - current))) < .15:
                        break
                    penalty = x5_awkward_branch_penalty(q, current)
                    if penalty <= .35 or penalty <= x5_awkward_branch_penalty(current, current) + .15:
                        break
            if incumbent is not None:
                q, details = incumbent
            elif all_candidates:
                for q, fb_details, _ in self._checked_candidates(
                    all_candidates, current, goal, checks, pos_tol=pt, rot_tol=rt, fallback=True,
                ):
                    if q is not None:
                        details = {**fb_details, "tolerance_fallback": True}
                        break
        stats["ik_request_failures"] = int(q is None)
        if raw is None:
            return {"status": "Fail", "reason": "ik_failed", "recovery": {"stats": stats, "rejected": {}}}
        raw_delta = (float(np.max(np.abs(raw.joints - current)))
                     if raw.joints.shape == current.shape and np.isfinite(raw.joints).all() else None)
        diagnostic = {
            "seed_budget": budget, "raw_top1_success": raw.success,
            "raw_top1_feasible": raw.feasible, "raw_top1_converged": raw.converged,
            "raw_top1_position_error_m": raw.position_error_m if np.isfinite(raw.position_error_m) else None,
            "raw_top1_orientation_error_rad": raw.orientation_error_rad if np.isfinite(raw.orientation_error_rad) else None,
            "raw_top1_max_joint_delta_rad": raw_delta,
            "rejected": dict(sorted(rejected.items())), "stats": stats, **details,
        }
        if q is not None:
            return {"status": "Success", "joint_value": q, "recovery": diagnostic}
        # Report the worst bound of the candidate closest to satisfying all limits.
        blockers = [info["blocking_joint"] for reason, info in checks.values() if reason == "joint_limits"]
        if blockers:
            diagnostic["blocking_joint"] = min(blockers, key=lambda b: abs(b["value_rad"] - b["limit_rad"]))
        stages = set(rejected)
        native_stages = {"native_not_converged", "native_constraint_rejected", "native_solver_rejected"}
        reason = ("ik_failed" if stages <= native_stages else
                  "joint_jump_rejected" if stages == {"joint_jump_rejected"} else "ik_candidate_rejected")
        return {"status": "Fail", "reason": reason, "recovery": diagnostic}
