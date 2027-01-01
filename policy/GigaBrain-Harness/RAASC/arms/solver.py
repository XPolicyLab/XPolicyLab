"""Inverse kinematics: joint angles that put an arm's grasp point at a pose.

All joint sets that reach the pose come from arms/branches.py in closed form; of those within the joint ranges that touch nothing,
the least travel wins.  When there is none, the closest the arm gets within its ranges is found from each of them (damped least
squares), and a miss within the solver's tolerance counts as reached.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

from ..core.frames import vector_from_rotation
from . import collision_hulls
from .branches import exact_joints
from .kinematics import ArmModel, advance
from .workcell import DOJO, Workcell
from ..core import spec
from . import self_collision

#: metres of position error that weigh as much as a radian of orientation error (the grasp point's lever, core/spec.py)
LEVER = spec.LEVER
_WEIGHTS = np.array([1.0] * 3 + [LEVER] * 3)
#: a pose is reached within these
REACHED_M, REACHED_RAD = spec.REACHED_M, spec.REACHED_RAD
#: iteration stops early within these
_DONE_M, _DONE_RAD = spec.DONE_M, spec.DONE_RAD
_LINKS = ("shoulder", "upper arm", "elbow", "forearm", "wrist", "flange")
_ITERATIONS = 160  #: most iterations of one IK solve; a solve stops early within _DONE_M / _DONE_RAD
#: no_free_joints hands the solver the joint sets that miss a pose by at most NEARLY of its tolerances (REACHED_M / REACHED_RAD):
#: 1.5 mm / 1.5 deg.  A convention: it sets how wide the quick check looks, not a judgement (find_joints tries every joint set)
NEARLY = 3
NEARLY_M, NEARLY_RAD = NEARLY * REACHED_M, NEARLY * REACHED_RAD


def travel_weights(model: ArmModel, q) -> np.ndarray:
    """what a radian of each joint costs: how far it moves the grasp point (its Jacobian column) plus LEVER for the turn
    (the same position/turn weighing as the solver's)."""
    columns = model.jacobian(np.asarray(q, float))[0][:3]
    return np.linalg.norm(columns, axis=0) + LEVER


@dataclass
class JointAnswer:
    q: np.ndarray
    pos_err: float
    rot_err: float
    problems: list[str] = field(default_factory=list)

    #: within REACHED_M and REACHED_RAD of the pose
    reached = property(lambda answer: _close_enough(answer.pos_err, answer.rot_err))
    #: nothing in the way
    clear = property(lambda answer: not answer.problems)
    #: reached and clear
    usable = property(lambda answer: answer.reached and answer.clear)


def _close_enough(shift: float, turn: float) -> bool:
    return shift <= REACHED_M and turn <= REACHED_RAD


def pose_miss(wanted: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Six numbers: the missing shift (m) and turn (rotation vector, world axes, rad)."""
    rot_w, rot_a = wanted[:3, :3], actual[:3, :3]
    return np.concatenate([wanted[:3, 3] - actual[:3, 3], vector_from_rotation(rot_w @ rot_a.T)])


def _above_table(point, cell: Workcell) -> bool:
    (x0, x1), (y0, y1) = cell.table_x, cell.table_y
    return x0 <= point[0] <= x1 and y0 <= point[1] <= y1


def _lowest_over_table(points: np.ndarray, cell: Workcell) -> float:
    """The lowest of ``points`` (world) above the table's extent (inf when none is)."""
    (x0, x1), (y0, y1) = cell.table_x, cell.table_y
    over = (points[:, 0] >= x0) & (points[:, 0] <= x1) & (points[:, 1] >= y0) & (points[:, 1] <= y1)
    return float(points[over, 2].min()) if over.any() else math.inf


def table_conflicts(model: ArmModel, q) -> list[str]:
    """What of the arm would be in the table at joint angles ``q``: each link's collision hull (arms/collision_hulls.py,
    ARX.usd; link6 with the wrist camera and the fingers) with its lowest point over the table less than LINK_MARGIN above
    the top; the fingertip point less than TIP_MARGIN above it.  Then what of it would touch itself or the other arm
    (arms/self_collision.py)."""
    cell, frames = model.rig, model.link_frames(q)
    out = list(_dipping(frames, cell))
    tip = advance(frames[-1], cell.tip_reach)[:3, 3]
    if _above_table(tip, cell) and tip[2] < cell.table_z + spec.TIP_MARGIN:
        out.append("fingertips into the table")
    return out + self_collision.conflicts(model, q)


def _dipping(frames: list, cell: Workcell) -> Iterator[str]:
    """The table_conflicts words for links 2..6 (whose frames are ``frames[1:]``) with hulls too close to the table top."""
    floor = cell.table_z + spec.LINK_MARGIN
    for k, (part, frame) in enumerate(zip(_LINKS[1:], frames[1:]), start=2):
        hull = collision_hulls.frame_vertices(k) @ frame[:3, :3].T + frame[:3, 3]
        if _lowest_over_table(hull, cell) < floor:
            yield f"{part} dipping under the table surface"


def _over_table(cell: Workcell, margin: float) -> float:
    return cell.table_z + margin


def _up_to_mm(height: float) -> float:
    return math.ceil(height * 1000.0 - 1e-6) / 1000.0


def lowest_grasp_height(rotation: np.ndarray, cell: Workcell = DOJO) -> float:
    """Lowest grasp-point height (rounded up to the mm) that keeps the fingertips and the hand (link6 with the wrist camera
    and the fingers, their collision hulls: fixed to the grasp frame, so fixed by the rotation) off the table."""
    lean = max(-float(rotation[2, 0]), 0.0)
    hand = collision_hulls.frame_vertices(6) - np.array([cell.grasp_reach, 0.0, 0.0])  # from the grasp point, in link6's frame
    heights = hand @ np.asarray(rotation, float)[2]
    # the fingertips' need, then the hand's
    needs = (_over_table(cell, spec.TIP_MARGIN) + (cell.tip_reach - cell.grasp_reach) * lean,
             _over_table(cell, spec.LINK_MARGIN) - float(heights.min()))
    return _up_to_mm(max(needs))


class _Fit:
    """One state of the iteration: joints, Jacobian, miss and weighted cost."""

    __slots__ = ("q", "jac", "miss", "cost")

    def __init__(self, model: ArmModel, target: np.ndarray, q: np.ndarray, distance):
        self.q = q
        self.jac, pose = model.jacobian(q, distance)
        self.miss = pose_miss(target, pose)
        self.cost = float(np.sum((_WEIGHTS * self.miss) ** 2))

    def sizes(self):
        return np.linalg.norm(self.miss[:3]), np.linalg.norm(self.miss[3:])

    def step(self, damping: float) -> np.ndarray:
        weighted = self.jac * _WEIGHTS[:, None]
        normal = weighted.T @ weighted
        gradient = weighted.T @ (self.miss * _WEIGHTS)
        return np.linalg.solve(normal + damping * (np.diag(np.diag(normal)) + 1e-9 * np.eye(6)), gradient)


def improve(model: ArmModel, target: np.ndarray, start, *, distance: float | None = None, iterations: int = _ITERATIONS) -> JointAnswer:
    """Iterate from ``start`` towards the pose ``target`` of the point ``distance`` along the wrist (default: the grasp point)."""
    best = _Fit(model, target, model.clamp(start), distance)
    damping = 1e-3
    for _ in range(iterations):
        shift, turn = best.sizes()
        if shift < _DONE_M and turn < _DONE_RAD:
            break
        trial = _Fit(model, target, model.clamp(best.q + best.step(damping)), distance)
        if trial.cost < best.cost:
            best, damping = trial, max(damping / 4.0, 1e-7)
            continue
        damping = min(damping * 6.0, 1e4)
        if damping >= 1e4:
            break
    shift, turn = best.sizes()
    return JointAnswer(best.q, float(shift), float(turn), table_conflicts(model, best.q))


def _frames_of(model: ArmModel, q: np.ndarray) -> list[np.ndarray]:
    """ArmModel.link_frames for many joint sets at once: six arrays (n, 4, 4)."""
    frames, pose = [], np.broadcast_to(model.base, (len(q), 4, 4))
    for k, joint in enumerate(model.joints):
        c, s, (x, y, z) = np.cos(q[:, k]), np.sin(q[:, k]), joint.axis.tolist()
        rest, turn = 1.0 - c, np.zeros((len(q), 4, 4))
        turn[:, 0, 0], turn[:, 0, 1], turn[:, 0, 2] = c + x * x * rest, x * y * rest - z * s, x * z * rest + y * s
        turn[:, 1, 0], turn[:, 1, 1], turn[:, 1, 2] = y * x * rest + z * s, c + y * y * rest, y * z * rest - x * s
        turn[:, 2, 0], turn[:, 2, 1], turn[:, 2, 2] = z * x * rest - y * s, z * y * rest + x * s, c + z * z * rest
        turn[:, 3, 3] = 1.0
        pose = pose @ joint.origin @ turn
        frames.append(pose)
    return frames


def _turns(rots: np.ndarray) -> np.ndarray:
    """vector_from_rotation for many (n, 3, 3)."""
    angle = np.arccos(np.clip((np.trace(rots, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0))
    axial = rots[:, [2, 0, 1], [1, 2, 0]] - rots[:, [1, 2, 0], [2, 0, 1]]
    small, half = angle < 1e-9, math.pi - angle <= 1e-4
    out = axial * np.where(small, 0.5, angle / (2.0 * np.sin(np.where(small | half, 1.0, angle))))[:, None]
    for k in np.nonzero(half)[0]:
        out[k] = vector_from_rotation(rots[k])
    return out


def _fits(model: ArmModel, targets: np.ndarray, q: np.ndarray):
    """_Fit for many at once: Jacobians (n, 6, 6), misses (n, 6) and weighted costs (n,)."""
    frames = _frames_of(model, q)
    last = frames[-1]
    point = last[:, :3, 3] + model.rig.grasp_reach * last[:, :3, 0]
    jac = np.zeros((len(q), 6, 6))
    for k, (joint, frame) in enumerate(zip(model.joints, frames)):
        axis = frame[:, :3, :3] @ joint.axis
        jac[:, :3, k], jac[:, 3:, k] = np.cross(axis, point - frame[:, :3, 3]), axis
    turn = targets[:, :3, :3] @ np.swapaxes(last[:, :3, :3], 1, 2)
    miss = np.concatenate([targets[:, :3, 3] - point, _turns(turn)], axis=1)
    return jac, miss, np.sum((_WEIGHTS * miss) ** 2, axis=1)


def improve_many(model: ArmModel, targets, starts, *, iterations: int = _ITERATIONS) -> Iterator[JointAnswer]:
    """The answers of :func:`improve` for each (target, start), in order, one after the other as they are asked for.

    The same iteration runs for all of them at once, which is many times faster; each one that reaches its pose is then solved
    by improve itself, so a usable answer is improve's own.  One that does not is the joint iteration's (the same closest miss
    but for rounding)."""
    targets, q = np.asarray(targets, float), np.clip(np.asarray(starts, float), model.low, model.high)
    first, damping, live = q.copy(), np.full(len(q), 1e-3), np.arange(len(q))
    jac, miss, cost = _fits(model, targets, q)
    for _ in range(iterations):
        far = (np.linalg.norm(miss[live, :3], axis=1) >= _DONE_M) | (np.linalg.norm(miss[live, 3:], axis=1) >= _DONE_RAD)
        live = live[far & (damping[live] < 1e4)]
        if not len(live):
            break
        weighted = jac[live] * _WEIGHTS[:, None]
        normal = np.swapaxes(weighted, 1, 2) @ weighted
        gradient = np.swapaxes(weighted, 1, 2) @ (miss[live] * _WEIGHTS)[:, :, None]
        diagonal = np.einsum("nii->ni", normal) + 1e-9
        move = np.linalg.solve(normal + (damping[live, None] * diagonal)[:, :, None] * np.eye(6), gradient)[:, :, 0]
        there = np.clip(q[live] + move, model.low, model.high)
        jac_there, miss_there, cost_there = _fits(model, targets[live], there)
        better = cost_there < cost[live]
        on = live[better]
        q[on], jac[on], miss[on], cost[on] = there[better], jac_there[better], miss_there[better], cost_there[better]
        damping[live] = np.where(better, np.maximum(damping[live] / 4.0, 1e-7), np.minimum(damping[live] * 6.0, 1e4))
    for k in range(len(q)):
        shift, turn = float(np.linalg.norm(miss[k, :3])), float(np.linalg.norm(miss[k, 3:]))
        if shift <= 2.0 * REACHED_M and turn <= 2.0 * REACHED_RAD:
            yield improve(model, targets[k], first[k], iterations=iterations)
        else:
            yield JointAnswer(q[k].copy(), shift, turn, table_conflicts(model, q[k]))


def joint_travel(start, end, weights=None) -> float:
    """Weighted joint travel (``weights``: from :func:`travel_weights` at the start; none: plain radians)."""
    move = np.abs(np.asarray(end, float) - np.asarray(start, float))
    return float(np.sum(move if weights is None else weights * move))


def hand_misses(model: ArmModel, targets, joints) -> tuple[np.ndarray, np.ndarray]:
    """How far (m, rad) the grasp point is from each of the poses ``targets`` at the joint sets ``joints``."""
    last = _frames_of(model, np.asarray(joints, float))[-1]
    point = last[:, :3, 3] + model.rig.grasp_reach * last[:, :3, 0]
    turn = _turns(np.asarray(targets)[:, :3, :3] @ np.swapaxes(last[:, :3, :3], 1, 2))
    return np.linalg.norm(np.asarray(targets)[:, :3, 3] - point, axis=1), np.linalg.norm(turn, axis=1)


def answer_at(model: ArmModel, target: np.ndarray, q) -> JointAnswer:
    """Joint angles ``q`` as an answer for ``target``."""
    miss = pose_miss(target, model.grasp_frame(q))
    return JointAnswer(np.asarray(q, float).copy(), float(np.linalg.norm(miss[:3])), float(np.linalg.norm(miss[3:])),
                       table_conflicts(model, q))


def _within_ranges(model: ArmModel, joints) -> list[np.ndarray]:
    """Each of the joint sets put into the joint ranges; a joint that is within the solver's turn tolerance of its range a whole
    turn on, also there."""
    found = []
    for q in joints:
        ways = [q]
        for k in range(6):
            for turn in (2.0 * math.pi, -2.0 * math.pi):
                other = q[k] + turn
                if model.low[k] - REACHED_RAD <= other <= model.high[k] + REACHED_RAD:
                    ways += [np.concatenate([w[:k], [other], w[k + 1:]]) for w in ways]
        found += [model.clamp(w) for w in ways]
    return found


def find_joints(model: ArmModel, target: np.ndarray, current, *, closest: bool = True) -> tuple[JointAnswer, list[JointAnswer]]:
    """The best answer for ``target`` and all that were looked at: the joint set with the least travel that reaches it and touches
    nothing; without one, the closest miss, those off the table first (``closest`` False: not looked for, the first branch's joints
    stand for it)."""
    target, weights = np.asarray(target, float), travel_weights(model, current)
    ways = _within_ranges(model, exact_joints(model, target[None])[0][0])
    shift, turn = hand_misses(model, np.broadcast_to(target, (len(ways), 4, 4)), ways)
    reached = (shift <= REACHED_M) & (turn <= REACHED_RAD)
    tried: list[JointAnswer] = []
    for q in sorted((q for q, ok in zip(ways, reached) if ok), key=lambda q: joint_travel(current, q, weights)):
        tried.append(answer_at(model, target, q))
        if tried[-1].usable:
            return tried[-1], tried
    starts = [q for q, ok in zip(ways, reached) if not ok]
    if not closest:
        return _best(tried or [answer_at(model, target, starts[0])], current, weights), tried
    tried += improve_many(model, [target] * len(starts), starts, iterations=_ITERATIONS) if starts else []
    return _best(tried, current, weights), tried


def no_free_joints(model: ArmModel, target: np.ndarray) -> bool:
    """Whether find_joints has no usable answer, quicker to ask: the same joint sets and checks.  Every joint set that puts the hand
    at ``target`` touches something or is outside the joint ranges, and none that misses it by at most NEARLY_M / NEARLY_RAD
    is brought to a usable answer by the solver (find_joints tries all that miss; those farther off are not asked here)."""
    target = np.asarray(target, float)
    ways = _within_ranges(model, exact_joints(model, target[None])[0][0])
    shift, turn = hand_misses(model, np.broadcast_to(target, (len(ways), 4, 4)), ways)
    reached = (shift <= REACHED_M) & (turn <= REACHED_RAD)
    near = ~reached & (shift <= NEARLY_M) & (turn <= NEARLY_RAD)
    return not (any(not table_conflicts(model, ways[k]) for k in np.flatnonzero(reached))
                or any(improve(model, target, ways[k]).usable for k in np.flatnonzero(near)))


def other_joints(model: ArmModel, target: np.ndarray, current, taken) -> Iterator[JointAnswer]:
    """The other joint sets that reach ``target`` and touch nothing, the one with the least travel first."""
    weights = travel_weights(model, current)
    ways = _within_ranges(model, exact_joints(model, np.asarray(target, float)[None])[0][0])
    for q in sorted(ways, key=lambda q: joint_travel(current, q, weights)):
        answer = answer_at(model, target, q) if float(np.max(np.abs(q - taken))) > REACHED_RAD else None
        if answer is not None and answer.usable:
            yield answer


def _best(tried: list[JointAnswer], current, weights) -> JointAnswer:
    """The usable answer needing the least joint travel; if none is usable, the nearest miss, preferring ones clear of the table."""
    usable = [a for a in tried if a.usable]
    if usable:
        return min(usable, key=lambda a: joint_travel(current, a.q, weights))
    return min(tried, key=lambda a: (not a.clear, a.pos_err + LEVER * a.rot_err))
