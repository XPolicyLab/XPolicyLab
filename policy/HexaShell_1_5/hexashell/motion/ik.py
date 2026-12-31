"""Inverse kinematics and paths for one arm.

Solver: Levenberg-Marquardt on the 6-D pose error of the grasp point (position in metres,
orientation as a rotation vector scaled by ``ROT_LENGTH``), with Marquardt's diagonal scaling and
an adaptive damping factor.  Joint ranges are enforced by clipping every step; a joint at the end of
its range is left out of the step while it would go past it.  It stops where no joint can bring the
grasp point nearer (NEAREST_COS), so that a target out of reach costs little more than one in reach.
Several starting configurations are tried; among the solutions that reach the target without putting
the arm into the table, the one needing the least (weighted) joint travel wins.

Paths: a straight line of the grasp point (orientation interpolated along the shortest turn, near
half a turn along the one the wrist has room for), solved waypoint by waypoint from the previous
solution; or a joint-space swing, checked for table clearance along the way (``swing_curve`` says
how far its grasp point leaves the straight line).  Only the arm and the table are looked at: neither
objects nor the other arm.

Pace: every motion runs at one pace from its first action to its last.  From the joint angles measured
when it starts, no joint's target moves more than ``JOINT_STEP`` per action, and on a straight line the grasp
point's target moves at most ``LINE_STEP_M`` and turns at most ``LINE_STEP_RAD``.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, field
from threading import Lock

import numpy as np

from ..geometry import angle_between, exp_so3, log_so3
from .chain import ArmChain, slide
from .rig import ROBODOJO, Rig

#: Metres of position error that weigh as much as one radian of orientation error.
ROT_LENGTH = 0.12
# The values from here to LINE_JUMP_RAD are those of the open-source RoboDojo tools of PyRUA-Lean
# (robodojo_kinematics.py; JOINT_STEP: robodojo_tools.py), see NOTICE.
#: A pose counts as reached within these.
POS_TOL = 0.002
ROT_TOL = math.radians(1.0)
#: The solver stops when what is left of the error is this close to perpendicular (the cosine) to
#: everything the joints free to move can do about it: it is as near as it gets from there.
NEAREST_COS = 0.01
#: Relative weight of each joint's travel when choosing among solutions (shoulder moves cost more).
TRAVEL_WEIGHTS = np.array([2.0, 2.0, 1.5, 1.0, 1.0, 0.5])
#: Table clearance (metres above the table top) for the arm's joints and for the fingertips.
JOINT_CLEARANCE = 0.015
TIP_CLEARANCE = 0.002
#: Straight lines: the grasp point's target moves and turns at most this much in one action.
LINE_STEP_M = 0.02
LINE_STEP_RAD = math.radians(8.0)
#: No joint's target moves more than this (radians) in one action, whatever the motion: 3.75 rad/s at 0.04 s
#: an action.  RoboDojo limits joint1 to joint6 to 5 rad/s (``velocity_limit_sim`` in its
#: ``env/robot_manager/robot_config/x5.py``), 0.20 rad an action.
JOINT_STEP = 0.15
#: Consecutive line waypoints may not differ by more than this in any joint (a singularity).
LINE_JUMP_RAD = 0.6
# (The values below are our own.)
#: Straight lines are solved at a waypoint per this much travel / turn; actions end between them, so that what one
#: stretch leaves over of an action goes to the next (one action or more per 2 cm waypoint took 7% more of them).
LINE_FINE_M = 0.01
LINE_FINE_RAD = math.radians(4.0)
#: A line that turns the hand by more than this may turn it the other way round (at most a quarter further).
#: At half a turn neither way is the shorter one, and rounding alone would choose.
EITHER_WAY_RAD = math.radians(160.0)


@dataclass
class Solution:
    q: np.ndarray
    pos_err: float
    rot_err: float
    problems: list[str] = field(default_factory=list)

    @property
    def reached(self) -> bool:
        return self.pos_err <= POS_TOL and self.rot_err <= ROT_TOL

    @property
    def clear(self) -> bool:
        return not self.problems


def pose_error(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    """[dp (m); rotation vector taking current to target, in the world frame (rad)]."""
    dp = target[:3, 3] - current[:3, 3]
    w = log_so3(target[:3, :3] @ current[:3, :3].T)
    return np.concatenate([dp, w])


def refine(
    chain: ArmChain,
    target: np.ndarray,
    q0,
    *,
    reach: float | None = None,
    iterations: int = 160,
) -> Solution:
    """Levenberg-Marquardt from ``q0`` toward the grasp-point pose ``target`` (``reach``: another
    point along link6's x axis)."""
    scale = np.array([1.0, 1.0, 1.0, ROT_LENGTH, ROT_LENGTH, ROT_LENGTH])
    q = chain.clip(q0)
    jac, pose = chain.jacobian(q, reach)
    err = pose_error(target, pose)
    cost = float(np.sum((scale * err) ** 2))
    damping = 1e-3
    for _ in range(iterations):
        if np.linalg.norm(err[:3]) < 2e-4 and np.linalg.norm(err[3:]) < math.radians(0.05):
            break
        jw = jac * scale[:, None]
        ew = err * scale
        h = jw.T @ jw
        g = jw.T @ ew
        size = np.diag(h)
        free = ~_leaving(chain, q, g)
        if not np.any(np.abs(g[free]) > NEAREST_COS * np.sqrt(size[free] * cost)):
            break
        step = _step_within(chain, q, h + damping * (np.diag(size) + 1e-9 * np.eye(len(q))), g, free)
        big = float(np.max(np.abs(step)))
        if big > 0.4:
            step *= 0.4 / big
        trial = chain.clip(q + step)
        trial_jac, trial_pose = chain.jacobian(trial, reach)
        trial_err = pose_error(target, trial_pose)
        trial_cost = float(np.sum((scale * trial_err) ** 2))
        if trial_cost < cost:
            q, jac, err, cost = trial, trial_jac, trial_err, trial_cost
            damping = max(damping / 4.0, 1e-7)
        else:
            damping = min(damping * 6.0, 1e4)
            if damping >= 1e4:
                break
    pos_err = float(np.linalg.norm(err[:3]))
    rot_err = float(np.linalg.norm(err[3:]))
    return Solution(q=q, pos_err=pos_err, rot_err=rot_err, problems=clearance_problems(chain, q))


def _leaving(chain: ArmChain, q: np.ndarray, step: np.ndarray) -> np.ndarray:
    """Which joints are at the end of their range and would go past it."""
    return ((q <= chain.low) & (step < 0)) | ((q >= chain.high) & (step > 0))


def _step_within(chain: ArmChain, q: np.ndarray, h: np.ndarray, g: np.ndarray, free: np.ndarray) -> np.ndarray:
    """The step that solves ``h step = g`` for the ``free`` joints, less those it would take out of their
    range; the others stay."""
    while True:
        if free.all():
            step = np.linalg.solve(h, g)
        else:
            step = np.zeros(len(q))
            step[free] = np.linalg.solve(h[np.ix_(free, free)], g[free])
        out = _leaving(chain, q, step)
        if not out.any():
            return step
        free = free & ~out


def clearance_problems(chain: ArmChain, q) -> list[str]:
    """Ways joint angles ``q`` would put the arm into the table (empty when clear)."""
    rig = chain.rig
    frames = chain.frames(q)
    problems = []
    names = ("shoulder", "upper arm", "elbow", "forearm", "wrist", "flange")
    for name, frame in list(zip(names, frames))[1:]:
        if _over_table(frame[:3, 3], rig) and frame[2, 3] < rig.table_z + JOINT_CLEARANCE:
            problems.append(f"{name} below the table top")
    tip = slide(frames[-1], rig.tip_reach)[:3, 3]
    if _over_table(tip, rig) and tip[2] < rig.table_z + TIP_CLEARANCE:
        problems.append("fingertips into the table")
    return problems


def lowest_z(rotation: np.ndarray, rig: Rig = ROBODOJO) -> float:
    """The lowest grasp-point height (to the mm above) at which the fingertips and the flange clear
    the table, with the hand turned by ``rotation`` (its x axis is the pointing direction)."""
    down = -float(rotation[2, 0])  # 1 pointing straight down, 0 level
    tips = rig.table_z + TIP_CLEARANCE + (rig.tip_reach - rig.grasp_reach) * max(down, 0.0)
    flange = rig.table_z + JOINT_CLEARANCE - rig.grasp_reach * down
    return math.ceil(max(tips, flange) * 1000.0 - 1e-6) / 1000.0


def _over_table(p, rig: Rig = ROBODOJO) -> bool:
    return rig.table_x[0] <= p[0] <= rig.table_x[1] and rig.table_y[0] <= p[1] <= rig.table_y[1]


def travel(q_from, q_to) -> float:
    return float(np.sum(TRAVEL_WEIGHTS * np.abs(np.asarray(q_to) - np.asarray(q_from))))


def seeds_for(chain: ArmChain, current, extra=(), count: int = 6) -> list[np.ndarray]:
    """Starting configurations: the current one, its wrist half-turned, extras, perturbations."""
    current = np.asarray(current, float)
    out = [current.copy()]
    for turn in (math.pi, -math.pi):
        q = current.copy()
        q[5] += turn
        if chain.within_range(q):
            out.append(q)
    out.extend(np.asarray(q, float) for q in extra)
    rng = np.random.default_rng(7)
    for _ in range(count):
        out.append(chain.clip(current + rng.normal(0.0, 0.7, 6)))
    return out


def solve(chain: ArmChain, target: np.ndarray, current, extra_seeds=()) -> tuple[Solution, list[Solution]]:
    """The best solution for ``target`` from several seeds, and every solution found.

    Best = reached and clear with the least travel; failing that the closest miss (clear misses
    before ones into the table).
    """
    found = []
    for seed in seeds_for(chain, current, extra_seeds):
        sol = refine(chain, target, seed)
        found.append(sol)
        if sol.reached and sol.clear and travel(current, sol.q) < 1.0:
            break  # an easy nearby solution: no need to search further
    good = [s for s in found if s.reached and s.clear]
    if good:
        return min(good, key=lambda s: travel(current, s.q)), found
    return min(found, key=lambda s: (not s.clear, s.pos_err + ROT_LENGTH * s.rot_err)), found


class CachedSolver:
    """One driver's IK results. A motion may repeat a dry run, but must still check the path."""

    def __init__(self, capacity: int = 256):
        self.capacity = capacity
        self._cache = OrderedDict()
        self._lock = Lock()

    def __call__(self, chain: ArmChain, target: np.ndarray, current, extra_seeds=()) -> tuple[Solution, list[Solution]]:
        extra_seeds = tuple(extra_seeds)
        arrays = map(np.asarray, (target, current, *extra_seeds))
        # The arm and its table are fixed. Never round across a clearance or reachability threshold.
        key = chain, tuple((a.shape, a.dtype.str, a.strides, a.tobytes()) for a in arrays)
        with self._lock:
            result = self._cache.get(key)
            if result is not None:
                self._cache.move_to_end(key)
        if result is None:
            result = solve(chain, target, current, extra_seeds)
            with self._lock:
                self._cache[key] = result
                if len(self._cache) > self.capacity:
                    self._cache.popitem(last=False)
        return deepcopy(result)  # mutable joint arrays and problem lists, best is one of found


# -- paths -----------------------------------------------------------------------------------------
@dataclass
class Path:
    waypoints: list[np.ndarray]  # joint configurations, the first is the start
    kind: str  # "line" or "swing"
    dist: float = 0.0  # a line's travel (m) and turn (rad), spread evenly over its waypoints
    turn: float = 0.0
    #: a line's travel (m) and turn (rad) from each waypoint to the next, as solved
    legs: list[tuple[float, float]] = field(default_factory=list)


def line_path(chain: ArmChain, q_start, goal_q, goal_pose: np.ndarray) -> tuple[Path | None, str]:
    """A straight line of the grasp point from where ``q_start`` puts it to ``goal_pose``.

    The hand turns the shortest way; close to half a turn (EITHER_WAY_RAD), where the wrist's range often
    allows only one of the two ways round, the one the joints take from ``q_start`` to ``goal_q``.

    Where two ways to bend the arm meet (the elbow folded up, say), following the line from one waypoint to the
    next can end up on the one that soon runs out of range: a line that fails, or ends far from ``goal_q``, is
    solved again with every waypoint started off towards ``goal_q``."""
    goal_q = np.asarray(goal_q, float)
    path, why = _solve_line(chain, q_start, goal_q, goal_pose)
    if path is None or not _same_branch(path.waypoints[-1], goal_q):
        other, _ = _solve_line(chain, q_start, goal_q, goal_pose, towards_goal=True)
        if other is not None and (path is None or _same_branch(other.waypoints[-1], goal_q)):
            return other, ""
    return path, why


def _same_branch(q, goal_q) -> bool:
    return float(np.max(np.abs(np.asarray(q) - goal_q))) < 0.05


def _solve_line(chain: ArmChain, q_start, goal_q: np.ndarray, goal_pose: np.ndarray,
                towards_goal: bool = False) -> tuple[Path | None, str]:
    """:func:`line_path`, once."""
    start_pose = chain.grasp_pose(q_start)
    dist = float(np.linalg.norm(goal_pose[:3, 3] - start_pose[:3, 3]))
    turn = angle_between(start_pose[:3, :3], goal_pose[:3, :3])
    way = log_so3(start_pose[:3, :3].T @ goal_pose[:3, :3])
    if turn > EITHER_WAY_RAD:
        halfway = chain.grasp_pose((np.asarray(q_start, float) + goal_q) / 2.0)[:3, :3]
        other = way * (1.0 - 2.0 * math.pi / turn)
        here, there = (angle_between(start_pose[:3, :3] @ exp_so3(w / 2.0), halfway) for w in (way, other))
        if there < here:
            way, turn = other, 2.0 * math.pi - turn
    n = max(1, math.ceil(dist / LINE_FINE_M), math.ceil(turn / LINE_FINE_RAD))
    q = np.asarray(q_start, float)
    out = [q.copy()]
    legs, here = [], start_pose
    for i in range(1, n + 1):
        t = i / n
        pose = np.eye(4)
        pose[:3, :3] = start_pose[:3, :3] @ exp_so3(t * way)
        pose[:3, 3] = (1 - t) * start_pose[:3, 3] + t * goal_pose[:3, 3]
        sol = refine(chain, pose, q + (goal_q - q) / (n + 1 - i) if towards_goal else q, iterations=60)
        if i == n and _same_branch(sol.q, goal_q):
            # same branch: end exactly on the goal the solver chose and checked. Solved again, the
            # last waypoint can come out a hair lower and fail the table check at the height limit.
            sol = Solution(q=goal_q.copy(), pos_err=0.0, rot_err=0.0, problems=clearance_problems(chain, goal_q))
        if not (sol.pos_err <= 0.004 and sol.rot_err <= math.radians(3.0)):
            return None, f"the straight line leaves the arm's reach {100 * t:.0f}% of the way"
        if sol.problems:
            return None, f"the straight line runs into the table ({sol.problems[0]}) {100 * t:.0f}% of the way"
        if float(np.max(np.abs(sol.q - q))) > LINE_JUMP_RAD:
            return None, f"the straight line passes a wrist singularity {100 * t:.0f}% of the way"
        q = sol.q
        out.append(q.copy())
        there = chain.grasp_pose(q)
        legs.append((float(np.linalg.norm(there[:3, 3] - here[:3, 3])), angle_between(here[:3, :3], there[:3, :3])))
        here = there
    return Path(out, "line", dist=dist, turn=turn, legs=legs), ""


def swing_path(chain: ArmChain, q_start, goal_q, samples: int = 12) -> tuple[Path | None, str]:
    """Joints interpolated directly from start to goal (the grasp point moves on a curve).  Checked at the
    joint targets that will be sent, or at ``samples`` points when those are fewer; the first twelfth of the
    way is left out, so that a hand resting on the table can leave it."""
    q0 = np.asarray(q_start, float)
    q1 = np.asarray(goal_q, float)
    samples = max(samples, math.ceil(float(np.max(np.abs(q1 - q0))) / JOINT_STEP))
    for i in range(math.ceil(samples / 12), samples):
        q = q0 + (q1 - q0) * (i / samples)
        problems = clearance_problems(chain, q)
        if problems:
            return None, f"a direct joint swing would put the {problems[0]} on the way"
    return Path([q0.copy(), q1.copy()], "swing"), ""


def swing_curve(chain: ArmChain, q_start, goal_q, samples: int = 24) -> tuple[float, float]:
    """The grasp point on a direct joint swing: (the farthest it gets from the straight line between
    the ends, how far it dips below the lower end), in metres."""
    q0 = np.asarray(q_start, float)
    q1 = np.asarray(goal_q, float)
    a = chain.grasp_pose(q0)[:3, 3]
    b = chain.grasp_pose(q1)[:3, 3]
    ab = b - a
    length2 = float(ab @ ab)
    floor = min(float(a[2]), float(b[2]))
    off = dip = 0.0
    for i in range(1, samples):
        p = chain.grasp_pose(q0 + (q1 - q0) * (i / samples))[:3, 3]
        t = 0.0 if length2 < 1e-12 else min(1.0, max(0.0, float((p - a) @ ab) / length2))
        off = max(off, float(np.linalg.norm(p - (a + t * ab))))
        dip = max(dip, floor - float(p[2]))
    return off, dip


def to_actions(path: Path) -> list[np.ndarray]:
    """Joint targets, one per action, at the one pace of every motion (see the top of this file).

    A swing is spread evenly.  A line's actions are placed along its waypoints by cost: each leg between waypoints
    costs the largest of its travel, turn and joint move over one action's limits, and the actions share the total
    evenly, at most 1 each."""
    if path.kind == "line" and (path.dist > 0.0 or path.turn > 0.0):
        return _line_actions(path)
    out = []
    for a, b in zip(path.waypoints[:-1], path.waypoints[1:]):
        n = max(1, math.ceil(float(np.max(np.abs(b - a))) / JOINT_STEP))
        for i in range(1, n + 1):
            out.append(a + (b - a) * (i / n))
    return out


def _line_actions(path: Path) -> list[np.ndarray]:
    n = len(path.waypoints) - 1
    legs = np.asarray(path.legs, float)
    # the legs as solved, less up to 0.1 % of solver noise (a waypoint may be 0.2 mm, 0.05 degrees off
    # the line), which would put an exact 8 cm descent a hair over 4 actions
    sums = legs.sum(axis=0)
    legs = legs * np.clip(np.divide([path.dist, path.turn], sums, out=np.ones(2), where=sums > 0), 0.999, 1.0)
    moves = np.max(np.abs(np.diff(np.asarray(path.waypoints), axis=0)), axis=1)
    cost = np.maximum.reduce([legs[:, 0] / LINE_STEP_M, legs[:, 1] / LINE_STEP_RAD, moves / JOINT_STEP])
    total = np.concatenate([[0.0], np.cumsum(cost)])  # in actions, at each waypoint
    count = max(1, math.ceil(float(total[-1]) - 1e-9))
    marks = np.interp(total[-1] * np.arange(1, count) / count, total, np.arange(n + 1.0))
    return [_along(path.waypoints, s / n) for s in marks] + [path.waypoints[-1].copy()]


def _along(waypoints: list[np.ndarray], t: float) -> np.ndarray:
    """Joints a fraction ``t`` of the way along evenly spaced waypoints."""
    n = len(waypoints) - 1
    if t >= 1.0:
        return waypoints[-1].copy()
    x = max(t, 0.0) * n
    i = min(int(x), n - 1)
    return waypoints[i] + (waypoints[i + 1] - waypoints[i]) * (x - i)
