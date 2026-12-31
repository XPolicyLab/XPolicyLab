"""Bounded search about the original final grasp-site goal; no physical steps."""
from contextlib import contextmanager
from contextvars import ContextVar
from math import atan2, hypot, sin, sqrt
from time import monotonic

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation

from ..kinematics import ArmFK, native_pose, pose, transform
from .recovery import equivalent, pose_errors

SEARCH_MARGIN = .8
MAX_STARTS = 4
MAX_ITERATIONS = 90
SEARCH_TIMEOUT_S = 10.

# Local geometry is independent of the target and the choice of probe batching.
_batch_goal_regions = ContextVar("batch_goal_regions", default=None)
_fast_preview = ContextVar("fast_preview_region_search", default=False)


@contextmanager
def fast_preview_search(enabled=True, *, boxes=None):
    scope = _batch_goal_regions.set({} if boxes is None else boxes)
    token = _fast_preview.set(enabled)
    try:
        yield
    finally:
        _fast_preview.reset(token)
        _batch_goal_regions.reset(scope)


class SearchBudgetExceeded(Exception):
    pass


def _two_point_jacobian(x, bounds, abs_step, evaluate):
    """Evaluate forward 2-point bound-adjusted finite-difference Jacobian rows together."""
    x = np.asarray(x, dtype=float)
    low, high = np.asarray(bounds[0], dtype=float), np.asarray(bounds[1], dtype=float)
    if abs_step is None:
        h = np.sqrt(np.finfo(float).eps) * np.maximum(1.0, np.abs(x))
    else:
        h = np.broadcast_to(np.asarray(abs_step, dtype=float), x.shape).copy()
    upper = np.maximum(high - x, 0.0)
    lower = np.maximum(x - low, 0.0)
    step = np.where(
        x + h <= high,
        h,
        np.where(x - h >= low, -h, np.where(upper >= lower, upper, -lower)),
    )
    points = np.repeat(x[None, :], len(x) + 1, axis=0)
    for i in range(len(x)):
        points[i + 1, i] = np.clip(x[i] + step[i], low[i], high[i])
    values = np.asarray(evaluate(points), dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    dx = points[1:].diagonal() - x
    out = np.zeros_like(values[1:], dtype=float)
    nz = dx != 0.0
    if nz.any():
        out[nz] = (values[1:][nz] - values[0]) / dx[nz, None]
    return out.T


def _rotation_vector(matrix):
    """Principal SO(3) log of a proper rotation, stable at zero and at pi."""
    trace = matrix[0, 0] + matrix[1, 1] + matrix[2, 2]
    diagonal = (matrix[0, 0], matrix[1, 1], matrix[2, 2], trace)
    i = diagonal.index(max(diagonal))
    if i == 3:
        x = float(matrix[2, 1] - matrix[1, 2])
        y = float(matrix[0, 2] - matrix[2, 0])
        z = float(matrix[1, 0] - matrix[0, 1])
        w = float(1 + trace)
    else:
        j, k = (i + 1) % 3, (i + 2) % 3
        vector = [0., 0., 0.]
        vector[i] = 1. - trace + 2 * matrix[i, i]
        vector[j] = matrix[j, i] + matrix[i, j]
        vector[k] = matrix[k, i] + matrix[i, k]
        x, y, z = map(float, vector)
        w = float(matrix[k, j] - matrix[j, k])
    norm = sqrt(x*x + y*y + z*z + w*w)
    if w < 0 or (w == 0 and (x or y or z) < 0):
        norm = -norm
    x, y, z, w = x/norm, y/norm, z/norm, w/norm
    angle = 2 * atan2(sqrt(x*x + y*y + z*z), w)
    if angle <= 1e-3:
        squared = angle * angle
        scale = 2. + squared / 12. + 7. * squared * squared / 2880.
    else:
        scale = angle / sin(.5 * angle)
    return (scale*x, scale*y, scale*z)


class _PreviewResidual:
    """Per-search geometry only. Native feasibility is always checked independently."""

    def __init__(self, fk, root, target, pt, rt):
        self.fk, self.root, self.target = fk, root, target
        self.pt, self.rt = pt, rt
        self.cache = {}

    def values(self, joints):
        keys = [q.tobytes() for q in joints]
        missing = {key: q for key, q in zip(keys, joints) if key not in self.cache}
        if missing:
            actual = self.root @ self.fk.matrices(list(missing.values()))
            linear = (actual[:, :3, 3] - self.target[:3, 3]) / self.pt
            relative = actual[:, :3, :3] @ self.target[:3, :3].T
            # Keep SciPy's orthogonalization/error handling for non-rigid inputs.
            gram = relative @ relative.transpose(0, 2, 1)
            if np.max(np.abs(gram - np.eye(3))) < 1e-12 and np.all(np.linalg.det(relative) > 0):
                angular = np.asarray([_rotation_vector(m) for m in relative]) / self.rt
            else:
                angular = Rotation.from_matrix(relative).as_rotvec() / self.rt
            self.cache.update(zip(missing, np.concatenate((linear, angular), axis=1)))
        result = np.stack([self.cache[key] for key in keys])
        if len(self.cache) > 256:
            self.cache.clear()
        return result


def _reach_envelopes(chain, moving):
    """Bound reach both through joint origins and through points on their axes."""
    first, last = moving[0], moving[-1]
    shoulder = chain[0][2]
    for _, _, origin, _ in chain[1:first + 1]:
        shoulder = shoulder @ origin
    tool = chain[last + 1][2] if last + 1 < len(chain) else np.eye(4)
    for _, _, origin, _ in chain[last + 2:]:
        tool = tool @ origin
    links = chain[first + 1:last + 1]
    wrist_radius = sum(hypot(*origin[:3, 3]) for _, _, origin, _ in links)
    wrist_offset = -tool[:3, :3].T @ tool[:3, 3]
    yield shoulder[:3, 3], wrist_radius, wrist_offset, hypot(*wrist_offset)
    if first < last:
        # Any point on a revolute axis is fixed in both adjacent links. Join
        # those points instead of the URDF origins: the triangle inequality
        # bounds the end-to-end distance for *every* joint configuration.
        pivots = []
        for i in range(first, last + 1):
            _, kind, origin, axis = chain[i]
            pivot = np.zeros(3)
            if kind != "fixed":
                # Slide towards the next origin, or back towards the preceding
                # pivot at the wrist. All vectors here are in joint i's frame.
                if i < last:
                    point = chain[i + 1][2][:3, 3]
                else:
                    point = origin[:3, :3].T @ (pivots[-1] - origin[:3, 3])
                pivot = axis * (axis @ point / (axis @ axis))
            pivots.append(pivot)
        radius = sum(hypot(*(origin[:3, :3] @ end + origin[:3, 3] - start))
                     for (_, _, origin, _), start, end in zip(links, pivots[:-1], pivots[1:]))
        center = shoulder[:3, :3] @ pivots[0] + shoulder[:3, 3]
        offset = tool[:3, :3].T @ (pivots[-1] - tool[:3, 3])
        yield center, radius, offset, hypot(*offset)


def _box_rotations(limits, axes, scales, lever):
    """Split the largest angular sweeps, then bound Rodrigues' formula on each leaf."""
    low, high = (limits * scales[:, None]).T
    parts = np.ones(len(low), int)
    for _ in range(4):
        parts[np.argmax((high - low) * lever / parts)] *= 2
    cells = np.indices(parts).reshape(len(parts), -1).T
    step = (high - low) / parts
    # Bound sin and cos together, including endpoints and interior extrema.
    lo = (low + cells * step)[..., None] + [0., np.pi / 2] - 1e-7
    hi = lo + step[:, None] + 2e-7
    left, right = np.sin(lo), np.sin(hi)

    def contains(phase):
        return np.ceil((lo - phase) / (2 * np.pi)) <= np.floor((hi - phase) / (2 * np.pi))

    lower = np.where(contains(-np.pi / 2), -1., np.minimum(left, right))
    upper = np.where(contains(np.pi / 2), 1., np.maximum(left, right))
    unit = axes / scales[:, None]
    parallel = unit[:, :, None] * unit[:, None, :]
    skew = np.cross(unit[:, None, :], np.eye(3)).transpose(0, 2, 1)
    cosine = np.eye(3) - parallel
    mid, rad = (upper + lower) * .5, (upper - lower) * .5
    center = parallel + mid[..., 0, None, None] * skew + mid[..., 1, None, None] * cosine
    radius = rad[..., 0, None, None] * abs(skew) + rad[..., 1, None, None] * abs(cosine)
    return center, radius + 1e-7


def _local_boxes(chain, moving, points, limits, axes, scales):
    lengths = np.array([hypot(*origin[:3, 3]) for _, _, origin, _ in chain])
    lever = np.cumsum(lengths[::-1])[::-1] - lengths + hypot(*points[:, 1])
    rotation, spread = _box_rotations(limits, axes, scales, lever[moving])
    center, radius = points, np.zeros_like(points)
    anchor, reach = points, 0.
    joint = len(axes)
    for _, kind, origin, _ in reversed(chain[moving[0] + 1:]):
        if kind != "fixed":
            joint -= 1
            matrix = rotation[:, joint]
            # (A ± D)(x ± r) lies within |A|r + D(|x| + r) of Ax.
            radius = abs(matrix) @ radius + spread[:, joint] @ (abs(center) + radius) + 1e-7
            center = matrix @ center
            # Rotation preserves a ball around the next joint even for a full turn.
            ball = matrix @ anchor
            extent = spread[:, joint] @ abs(anchor) + reach + 1e-7
            lower = np.maximum(center - radius, ball - extent)
            upper = np.minimum(center + radius, ball + extent)
            if np.any(lower > upper):
                return None
            center, radius = (upper + lower) * .5, (upper - lower) * .5 + 1e-7
            if joint > 1:
                reach = reach + np.linalg.norm(anchor, axis=0) + 1e-7
                anchor = np.zeros_like(points)
        radius = abs(origin[:3, :3]) @ radius + 1e-7
        center = origin[:3, :3] @ center + origin[:3, 3:4]
        if joint > 1:
            anchor = origin[:3, :3] @ anchor + origin[:3, 3:4]
    return center, radius, rotation[:, 0].transpose(0, 2, 1), spread[:, 0].transpose(0, 2, 1)


def _outside_joint_boxes(fk, root, target, limits, pt, rt):
    """Exclude only if every joint box misses the site or its wrist pivot."""
    if type(fk) is not ArmFK:
        return False
    try:
        chain = fk.chain
        moving = [i for i, (_, kind, _, _) in enumerate(chain) if kind != "fixed"]
        if (not moving or len(chain) > 16 or len(moving) != len(fk.names)
                or any(chain[i][1] not in ("revolute", "continuous") for i in moving)):
            return False
        indices = [fk.names.index(chain[i][0]) for i in moving]
        axes = np.asarray([chain[i][3] for i in moving])
        limits = np.asarray(limits, float)
        # Outward padding dominates roundoff on short, rigid float64 chains.
        frames = [root, target, *(link[2] for link in chain)]
        if any(t.shape != (4, 4) or t.dtype != np.float64 for t in frames):
            return False
        frames = np.stack(frames)
        rot = frames[:, :3, :3]
        if (not np.all(abs(frames) <= 10) or np.any(frames[:, 3] != (0, 0, 0, 1))
                or np.max(abs(rot.transpose(0, 2, 1) @ rot - np.eye(3))) > 1e-12
                or np.any(np.linalg.det(rot) <= 0) or len(set(indices)) != len(indices)
                or limits.shape != (len(indices), 2) or not np.all(abs(limits) <= 32)
                or np.any(limits[:, 0] > limits[:, 1]) or axes.shape != (len(indices), 3)
                or axes.dtype != np.float64 or not (0 <= pt <= 10 and 0 <= rt <= 2 * np.pi)):
            return False
        scales = np.linalg.norm(axes, axis=1)
        if not np.all((scales >= .5) & (scales <= 2)):
            return False
        limits = limits[indices]
        cache = _batch_goal_regions.get()
        key = (tuple(moving), frames[2:].tobytes(), axes.tobytes(), limits.tobytes())
        saved = cache.get(fk) if cache is not None else None
        if saved is not None and saved[0] == key:
            _, envelopes, points, boxes = saved
        else:
            envelopes = list(_reach_envelopes(chain, moving))
            boxes = None
        chord = 2 * sin(min(rt, np.pi) / 2)
        for shoulder, reach, offset, length in envelopes:
            delta = target[:3, 3] - root[:3, 3] - root[:3, :3] @ shoulder
            if (hypot(*delta) > reach + pt + length + 1e-6
                    or hypot(*(delta + target[:3, :3] @ offset)) > reach + pt + chord * length + 1e-6):
                return True
        if boxes is None:
            points = np.column_stack((np.zeros(3), envelopes[-1][2]))
            boxes = _local_boxes(chain, moving, points, limits, axes, scales)
            if boxes is None:
                return False
            if cache is not None:
                cache[fk] = key, envelopes, points, boxes
        # Meet in the first rotating frame to keep a wide base sweep out of the arm box.
        goals = root[:3, :3].T @ (target[:3, :3] @ points + target[:3, 3:4] - root[:3, 3:4])
        for _, _, origin, _ in chain[:moving[0] + 1]:
            goals = origin[:3, :3].T @ (goals - origin[:3, 3:4])
        center, radius, inverse, spread = boxes
        gaps = abs(center - inverse @ goals) - radius - spread @ abs(goals) - 1e-6
        distance = np.linalg.norm(np.maximum(gaps, 0.), axis=1)
        tolerance = np.array([pt, pt + chord * envelopes[-1][3]])
        return bool(np.isfinite(distance).all() and np.all(np.any(distance > tolerance + 1e-6, axis=1)))
    except (AttributeError, IndexError, TypeError, ValueError, ArithmeticError, np.linalg.LinAlgError):
        return False


def search(recovery, site_fk, current, goal, position_tolerance, orientation_tolerance, *, include_joints=False, trim=False):
    """Return a pose to feed to the existing waypoint loop (and optional q only when requested internally)."""
    # Batched preview probes for bounded kinematics recovery.
    batch = _fast_preview.get()
    current = np.asarray(current, float)
    target = transform(goal.position, goal.quaternion)
    pt, rt = position_tolerance * SEARCH_MARGIN, orientation_tolerance * SEARCH_MARGIN
    if trim:
        # Keep the other component within the waypoint loop's non-regression floor.
        start_pe, start_re = pose_errors(recovery.root @ site_fk.matrix(current), target)
        pt = min(pt, max(start_pe, .0015))
        rt = min(rt, max(start_re, .015))
    deadline = monotonic() + SEARCH_TIMEOUT_S
    eff_limits = recovery.limits
    low, high = eff_limits.T
    bounds = list(zip(low, high))
    counts = {"optimizer_starts": 0, "constraint_evaluations": 0,
              "solver_calls": 0, "seeds_attempted": 0, "candidates_returned": 0}

    def check_budget():
        if monotonic() >= deadline:
            raise SearchBudgetExceeded

    geometry = (_PreviewResidual(site_fk, recovery.root, target, pt, rt)
                if batch and type(site_fk) is ArmFK else None)

    def residual(q):
        check_budget()
        if geometry is not None:
            return geometry.values([q])[0]
        actual = recovery.root @ site_fk.matrix(q)
        return np.r_[(actual[:3, 3] - target[:3, 3]) / pt,
                     Rotation.from_matrix(actual[:3, :3] @ target[:3, :3].T).as_rotvec() / rt]

    cached_q, cached_cost = None, None
    probe = getattr(recovery.solver, "constraint_costs", None)

    def costs(points):
        return probe(points) if probe is not None else recovery.solver.constraints(points)[1]

    def constraints(q):
        nonlocal cached_q, cached_cost
        errors = residual(q)
        if cached_q is None or not np.array_equal(q, cached_q):
            cached_q, cached_cost = q.copy(), costs([q])[0]
            counts["constraint_evaluations"] += 1
        return np.r_[1 - errors[:3] @ errors[:3], 1 - errors[3:] @ errors[3:], -cached_cost]

    def constraint_rows(points):
        nonlocal cached_q, cached_cost
        check_budget()
        base_cached = cached_q is not None and np.array_equal(points[0], cached_q)
        first = int(base_cached)
        native = costs(points[first:])
        if base_cached:
            native = np.vstack((cached_cost, native))
        cached_q, cached_cost = points[-1].copy(), native[-1]
        counts["constraint_evaluations"] += len(points) - first
        errors = geometry.values(points) if geometry is not None else np.stack([residual(q) for q in points])
        linear, angular = errors[:, None, :3], errors[:, None, 3:]
        return np.column_stack((1 - (linear @ linear.transpose(0, 2, 1))[:, 0, 0],
                                1 - (angular @ angular.transpose(0, 2, 1))[:, 0, 0], -native))

    def jacobian(x):
        x = np.clip(x, low, high)
        return _two_point_jacobian(x, (low, high), 1e-4, constraint_rows)

    constraint_spec = {"type": "ineq", "fun": constraints}
    if batch:
        constraint_spec["jac"] = jacobian

    def residual_jacobian(q):
        check_budget()
        return _two_point_jacobian(q, (low, high), None, geometry.values)

    def trim_cost(q):
        error = residual(q)
        return .5 * (error @ error + 1e-4 * np.sum((q - current) ** 2))

    def accepted(q, source):
        check_budget()
        if not np.isfinite(q).all() or np.any(q < low) or np.any(q > high):
            return None
        actual = recovery.root @ site_fk.matrix(q)
        pe, re = pose_errors(actual, target)
        # Exact independent geometry check: cost-space convergence is not a radius.
        if trim and not (pe < start_pe - 1e-6 or re < start_re - 1e-6):
            return None
        if pe > pt or re > rt:
            return None
        valid, _ = recovery.solver.constraints([q])
        if not valid.all():
            return None
        result = pose(actual)
        out = {"found": True, "pose": {"position": result["position"],
                                       "quaternion": result["quaternion_wxyz"]},
               "diagnostics": {"source": source, "search_margin": SEARCH_MARGIN,
                               "position_error_m": pe, "orientation_error_rad": re,
                               "physical_steps": 0, **counts}}
        if include_joints:
            out["joint_value"] = q.tolist()
        return out

    try:
        with recovery.solver.session():
            candidates = recovery.solver.solve(
                native_pose(goal.position, goal.quaternion), current, recovery.robot_origin, seeds=32,
            )
            # Region queries have their own denominator, separate from strict waypoint IK.
            counts.update(solver_calls=1, seeds_attempted=32, candidates_returned=len(candidates))
            legal = [q for item in candidates
                     if (q := equivalent(item.joints, current, recovery.limits)) is not None]
            cost = getattr(recovery, "candidate_cost", None)
            legal.sort(key=trim_cost if trim else lambda q: cost(q, current) if cost else np.linalg.norm(q - current))
            for q in legal:
                result = accepted(q, "existing_candidate")
                if result is not None:
                    return result
            if _outside_joint_boxes(site_fk, recovery.root, target, eff_limits, pt, rt):
                return {"found": False, "diagnostics": {"reason": "no_feasible_goal",
                                                        "physical_steps": 0, **counts}}
            seeds = [np.clip(current, low, high)]
            fit = least_squares(residual, seeds[0], bounds=(low, high), max_nfev=80,
                                jac=residual_jacobian if geometry is not None else "2-point",
                                ftol=1e-9, xtol=1e-9, gtol=1e-9)
            seeds.insert(0, fit.x)
            for q in legal:
                if len(seeds) >= MAX_STARTS:
                    break
                if all(np.linalg.norm(q - previous) > .1 for previous in seeds):
                    seeds.append(q)
            for seed in seeds:
                check_budget()
                counts["optimizer_starts"] += 1
                fit = minimize(trim_cost if trim else lambda q: .5 * np.sum((q - current) ** 2), seed,
                               jac=None if trim else lambda q: q - current, method="SLSQP", bounds=bounds,
                               constraints=constraint_spec,
                               options={"maxiter": MAX_ITERATIONS, "ftol": 1e-9, "eps": 1e-4})
                result = accepted(fit.x, "constrained_region_search")
                if result is not None:
                    return result
    except SearchBudgetExceeded:
        return {"found": False, "diagnostics": {"reason": "search_budget", "physical_steps": 0, **counts}}
    return {"found": False, "diagnostics": {"reason": "no_feasible_goal", "physical_steps": 0, **counts}}
