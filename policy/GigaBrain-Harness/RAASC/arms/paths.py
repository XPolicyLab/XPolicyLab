"""Paths of the grasp point (straight line, joint swing) and how fast they are run.

The usual pace (core/spec.py): no joint moves more than SPEED_STEP_RAD (velocity limit x action period) in one action; a move may ask
for slower (operator.move pace=, SLOW_STEP_RAD).  A line's
joints are known in closed form at every point of it (arms/branches.py); its waypoints are as close together as the straight joint
motion between them needs to keep the hand on the line.  Contacts on the way are found by arms/sweep.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..core import spec
from ..core.frames import vector_from_rotation
from .branches import exact_joints, wrapped
from .kinematics import ArmModel
from .solver import hand_misses, table_conflicts
from .self_collision import Touch, touch_text
from .sweep import NEAREST_M, first_contact

#: a line is looked at in so many pieces first; a piece is halved where the straight joint motion takes the hand more than STRAY_M
#: off the line, so the answer does not depend on it, only how fast it comes
LINE_PIECES = 8
#: a waypoint is added where the straight joint motion would take the hand further off the line than this (a turn counts by the
#: grasp point's lever): what contacts are found to, so that a contact does not depend on where the waypoints are
STRAY_M = NEAREST_M
#: a piece of a line this short (share of it) across which the joints still jump cannot be followed
LEAST_PIECE = 1e-6
CONTACT_IN = 0.05  #: how far past a contact (waypoints) line_exists looks on the next line; it decides only how fast it answers
REACH_SHARE = 0.001  #: where the arm's reach ends on a line is found to this share of it (it is printed in %)


@dataclass(frozen=True)
class Pace:
    """What one action may do: ``joint`` rad of every joint (core/spec.py SPEED_STEP_RAD); ``ramp`` actions at each end keep the
    same step (the PD time constant is under one action, core/spec.py RAMP_ACTIONS)."""
    joint: float = spec.SPEED_STEP_RAD
    ramp: int = spec.RAMP_ACTIONS


#: the usual pace (slower only when a move asks for it)
PACE = Pace()


@dataclass
class Track:
    waypoints: list[np.ndarray]  #: joint angles, the start first
    kind: str  #: "line" or "swing"
    note: str = ""


def branches_at(model: ArmModel, q) -> set[int]:
    """Which of the closed-form solutions for the hand's own pose ``q`` is (two where they meet: elbow straight)."""
    joints, _ = exact_joints(model, model.grasp_frame(q)[None])
    off = np.max(np.abs(wrapped(joints[0] - np.asarray(q, float))), axis=1)
    return set(np.flatnonzero(off <= max(spec.REACHED_RAD, float(off.min()))).tolist())


def _blends(first, turn, point, shares) -> np.ndarray:
    """The poses a share (n) of the way from ``first`` to ``turn`` (rotation vector in it) and ``point`` (one each, or one for all)."""
    vectors = np.asarray(shares)[:, None] * turn
    angle = np.linalg.norm(vectors, axis=1)
    x, y, z = (vectors / np.maximum(angle, 1e-12)[:, None]).T
    nil = np.zeros(len(angle))
    skew = np.stack([nil, -z, y, z, nil, -x, -y, x, nil], 1).reshape(-1, 3, 3)
    out = np.zeros((len(angle), 4, 4))
    sine, rest = np.sin(angle)[:, None, None], (1.0 - np.cos(angle))[:, None, None]
    out[:, :3, :3] = first[:3, :3] @ (np.eye(3) + sine * skew + rest * skew @ skew)
    out[:, :3, 3] = first[:3, 3] + np.asarray(shares)[:, None] * (point - first[:3, 3])
    out[:, 3, 3] = 1.0
    return out


def may_reach(model: ArmModel, start_q, goals) -> np.ndarray:
    """For each of the poses ``goals``: whether the arm could follow the straight line there from ``start_q``, looking at LINE_PIECES
    points and not at contacts.  It only saves time: no line straight_track takes is ruled out."""
    start_q, goals = np.asarray(start_q, float), np.asarray(goals, float)
    first, shares = model.grasp_frame(start_q), np.linspace(0.0, 1.0, LINE_PIECES + 1)
    turns = np.array([vector_from_rotation(first[:3, :3].T @ goal[:3, :3]) for goal in goals])
    count = len(shares)
    poses = _blends(first, np.repeat(turns, count, 0), np.repeat(goals[:, :3, 3], count, 0), np.tile(shares, len(goals)))
    joints, found = exact_joints(model, poses)[0], np.zeros(len(goals), bool)
    for branch in branches_at(model, start_q):
        off = (joints[:, branch] - start_q).reshape(len(goals), count, 6)
        off = np.unwrap(np.concatenate([np.zeros((len(goals), 1, 6)), off], 1), axis=1)[:, 1:]
        q = model.clamp(start_q + off.reshape(-1, 6))
        shift, turn = hand_misses(model, poses, q)
        near = (shift <= 2.0 * spec.LINE_TOL_M) & (turn <= 2.0 * spec.LINE_TOL_RAD)
        found |= near.reshape(len(goals), count)[:, 1:].all(axis=1)
    return found


class _Line:
    """The hand's straight line from ``start_q`` to ``goal``, its joints on one ``branch`` of the closed form."""

    def __init__(self, model: ArmModel, start_q, goal: np.ndarray, branch: int):
        self.model, self.start_q, self.branch = model, np.asarray(start_q, float), branch
        first = model.grasp_frame(start_q)
        self.ends = first, vector_from_rotation(first[:3, :3].T @ goal[:3, :3]), goal[:3, 3]

    def poses(self, shares) -> np.ndarray:
        first, turn, goal = self.ends
        return _blends(first, turn, goal, shares=np.asarray(shares, float))

    def joints(self, poses) -> np.ndarray:
        return exact_joints(self.model, poses)[0][:, self.branch]

    def reached(self, poses, q) -> np.ndarray:
        """Whether the hand is on the line with each joint set put into the joint ranges."""
        shift, turn = hand_misses(self.model, poses, self.model.clamp(q))
        return (shift <= spec.LINE_TOL_M) & (turn <= spec.LINE_TOL_RAD)

    def solve(self, whole: bool = False):
        """(shares of the line, joint angles there, the share from which the branch does not follow it or None).  ``whole``: where
        it fails is not looked for."""
        shares = np.linspace(0.0, 1.0, LINE_PIECES + 1)
        poses = self.poses(shares)
        q = self.joints(poses)
        while True:
            chain = self.start_q + np.unwrap(np.concatenate([np.zeros((1, 6)), q - self.start_q]), axis=0)[1:]
            good = self.reached(poses, chain)
            good[0] = True
            end = len(shares) if good.all() else int(np.argmin(good))
            if whole and end < len(shares):
                return shares, self.model.clamp(chain), float(shares[end])
            middle = 0.5 * (shares[1:end] + shares[:end - 1])
            wanted = self.poses(middle) if len(middle) else poses[:0]
            near = 0.5 * (chain[1:end] + chain[:end - 1])
            shift, turn = hand_misses(self.model, wanted, near) if len(middle) else (np.zeros(0), np.zeros(0))
            split = shift + spec.LEVER * turn > STRAY_M
            jump = split & (np.diff(shares[:end]) < LEAST_PIECE)
            if jump.any():
                k = int(np.argmax(jump)) + 1
                return shares[:k], self.model.clamp(chain[:k]), float(shares[k])
            more = middle[split].tolist()
            if end < len(shares) and shares[end] - shares[end - 1] > REACH_SHARE:
                more.append(0.5 * (shares[end] + shares[end - 1]))
            if not more:
                return shares[:end], self.model.clamp(chain[:end]), None if end == len(shares) else float(shares[end])
            extra = self.poses(more)
            at = np.searchsorted(shares, more)
            shares, q = np.insert(shares, at, more), np.insert(q, at, self.joints(extra), axis=0)
            poses = np.insert(poses, at, extra, axis=0)


def touches_at(model: ArmModel, start_q, starts: set, goal, shares) -> bool:
    """Whether the straight line to ``goal`` is in contact at one of the ``shares`` of it, on each of the branches ``starts``."""
    poses = _Line(model, start_q, goal, 0).poses(shares)
    joints, _ = exact_joints(model, poses)
    return all(any(table_conflicts(model, q) for q in joints[:, branch]) for branch in starts)


def _line(model: ArmModel, start_q, goal_q, goal_pose, branch: int | None, whole: bool = False):
    """The line on one branch of the start (None: the goal's own solution is on none of them): (shares, joint angles there, from
    where it fails, what fails)."""
    ends = branch is not None
    line = _Line(model, start_q, goal_pose, branch if ends else min(branches_at(model, start_q)))
    shares, joints, lost = line.solve(whole)
    fault = "leaves the arm's reach"
    joints[0] = start_q
    if lost is None and goal_q is not None:
        if ends and float(np.max(np.abs(joints[-1] - goal_q))) <= math.pi:  # not a joint a whole turn on
            joints[-1] = goal_q
        else:
            lost, fault = 1.0, "ends on another joint branch than the solved pose"
    return shares, joints, lost, fault


def _common_branches(model: ArmModel, start_q, goal_q) -> list[int]:
    starts = branches_at(model, start_q)
    return sorted(starts if goal_q is None else starts & branches_at(model, goal_q))


def straight_track(model: ArmModel, start_q, goal_q, goal_pose: np.ndarray) -> tuple[Track | None, str]:
    """The grasp point's straight line from where ``start_q`` puts it to ``goal_q`` (None: to whichever joints it ends on at
    ``goal_pose``), or None and what is wrong with it: from where on the arm does not reach it or touches something, or that the
    goal's joints are on another branch than the start's."""
    start_q, goal_q = np.asarray(start_q, float), None if goal_q is None else np.asarray(goal_q, float)
    why = ""
    for branch in _common_branches(model, start_q, goal_q) or [None]:
        shares, joints, lost, fault = _line(model, start_q, goal_q, goal_pose, branch)
        contact = first_contact(model, joints)
        if contact is not None:
            share = float(np.interp(contact.place, np.arange(len(shares)), shares))
            problem = table_conflicts(model, contact.q)[0]
            fault = touch_text(problem, "line") or f"collides with the table here ({problem}){within_margin(model, start_q)}"
            why = f"a straight-line move {fault} after {100 * share:.0f}% of its length"
        elif lost is None:
            return Track(list(joints), "line"), ""
        else:
            why = f"a straight-line move {fault}" + (f" after {100 * lost:.0f}% of its length" if "branch" not in fault else "")
    return None, why


def within_margin(model: ArmModel, start_q) -> str:
    """Words for a table refusal whose start is already within the table margin (LINK_MARGIN / TIP_MARGIN above the top): there
    the arm may move as long as it goes no lower."""
    if not any(not isinstance(p, Touch) for p in table_conflicts(model, np.asarray(start_q, float))):
        return ""
    return (f"; it starts within the table margin already ({1000 * spec.LINK_MARGIN:.0f} mm links, {1000 * spec.TIP_MARGIN:.0f} mm "
            f"fingertips above the top), from where it may not go lower: rise first")


def line_exists(model: ArmModel, start_q, goal_q, suspects: list, starts: set | None = None) -> Track | None:
    """straight_track to ``goal_q`` without the reason.  ``suspects``: where (share of the line) lines were found in
    contact; new ones are added.  ``starts``: branches_at the start, when it is known."""
    start_q, goal_q = np.asarray(start_q, float), np.asarray(goal_q, float)
    for branch in sorted((starts or branches_at(model, start_q)) & branches_at(model, goal_q)):
        shares, joints, lost, _ = _line(model, start_q, goal_q, model.grasp_frame(goal_q), branch, whole=True)
        if lost is not None:
            continue
        contact = first_contact(model, joints)
        if contact is None:
            return Track(list(joints), "line")
        suspects.insert(0, float(np.interp(contact.place + CONTACT_IN, np.arange(len(shares)), shares)))
        del suspects[3:]
    return None


def _between(start: np.ndarray, end: np.ndarray, pieces: int):
    """The inner points of a joint swing cut into ``pieces``."""
    return (start + (end - start) * (k / pieces) for k in range(1, pieces))


def swing_track(model: ArmModel, start_q, goal_q) -> tuple[Track | None, str]:
    """All joints straight from start to goal; None when that brings the arm into contact on the way, with the first one."""
    start, end = np.asarray(start_q, float), np.asarray(goal_q, float)
    contact = first_contact(model, [start, end])
    if contact is not None:
        problem = table_conflicts(model, contact.q)[0]
        return None, (touch_text(problem, "swing") or
                      f"were the joints swung directly there, partway the arm would have the {problem}{within_margin(model, start)}")
    return Track([start.copy(), end.copy()], "swing"), ""


def swing_detour(model: ArmModel, start_q, goal_q, samples: int | None = None) -> tuple[float, float]:
    """Two metres for a swing in joint space: the grasp point's largest sideways offset from the chord, its deepest drop under the lower end."""
    ends = [np.asarray(q, float) for q in (start_q, goal_q)]
    a, b = (model.grasp_frame(q)[:3, 3] for q in ends)
    path = [model.grasp_frame(q)[:3, 3] for q in _between(*ends, spec.DETOUR_SAMPLES if samples is None else samples)]
    floor = min(float(a[2]), float(b[2]))
    return max([0.0, *_chord_gaps(path, a, b - a)]), max([0.0, *(floor - float(p[2]) for p in path)])


def _chord_gaps(points, a: np.ndarray, chord: np.ndarray):
    """Each point's distance from the chord ``a`` .. ``a + chord`` (the nearest point of it)."""
    length2 = float(chord @ chord)
    for p in points:
        share = 0.0 if length2 < 1e-12 else min(1.0, max(0.0, float((p - a) @ chord) / length2))
        yield float(np.linalg.norm(p - (a + share * chord)))


def _rise(model: ArmModel, q: np.ndarray, here: np.ndarray, lift: float) -> Track | None:
    """The straight line straight up by ``lift`` (m) from ``here`` (the grasp frame at ``q``), or None."""
    goal = here.copy()
    goal[2, 3] += lift
    return straight_track(model, q, None, goal)[0]


def home_lift(model: ArmModel, q, home_q, home_z: float) -> tuple[Track | None, float]:
    """go_home's rise before its joint swing home: (the straight rise or None, how far the swing home then goes below the
    height the hand is at now; <= 0: not below it).

    No rise when the swing home from here does not dip (swing_detour: no lower than its lower end).  Otherwise the lowest
    straight rise after which the swing stays at or above the height the hand rose from (the grasp point's lowest on the
    curve, swing_detour's lower end less its dip; measured from the rise's own end the dip would grow with the rise), found
    by bisection to LIFT_BISECT_M over (0, top], top = the rise to the start height or by the dip, whichever is more; when
    even the top leaves it below, the rise to the top; when the top cannot be risen to in a straight line, the highest rise
    that can (bisection again), none under LIFT_BISECT_M.  Each candidate is a dry run (solver, straight line, swing
    curve)."""
    q, home_q = np.asarray(q, float), np.asarray(home_q, float)
    here = model.grasp_frame(q)
    dip = swing_detour(model, q, home_q)[1]
    if dip <= 0.0:
        return None, dip
    top = max(home_z - float(here[2, 3]), dip)

    home_end = float(model.grasp_frame(home_q)[2, 3])

    def after(track):  # how far the swing from where the rise ends goes below the height risen from
        end = track.waypoints[-1]
        lowest = min(float(model.grasp_frame(end)[2, 3]), home_end) - swing_detour(model, end, home_q)[1]
        return float(here[2, 3]) - lowest

    best = _rise(model, q, here, top)
    if best is not None:
        if after(best) > 0.0:
            return best, after(best)
        low, high = 0.0, top  # low: the swing dips; high: it does not
        while high - low > spec.LIFT_BISECT_M:
            middle = (low + high) / 2.0
            track = _rise(model, q, here, middle)
            if track is not None and after(track) <= 0.0:
                high, best = middle, track
            else:
                low = middle
        return best, after(best)
    low, high, best = 0.0, top, None  # low: a straight rise exists (or none at all); high: it does not
    while high - low > spec.LIFT_BISECT_M:
        middle = (low + high) / 2.0
        track = _rise(model, q, here, middle)
        if track is None:
            high = middle
        else:
            low, best = middle, track
    if best is None:
        return None, dip
    return best, after(best)


def _spans(track: Track):
    """(start, move, largest joint move) of each pair of waypoints."""
    for a, b in zip(track.waypoints[:-1], track.waypoints[1:]):
        yield a, b - a, float(np.max(np.abs(b - a)))


def even_actions(track: Track, max_step: float) -> list[np.ndarray]:
    """Splits each leg evenly, so that within one action no joint turns by more than ``max_step`` radians."""
    actions = []
    for start, move, largest in _spans(track):
        pieces = max(1, math.ceil(largest / max_step))
        actions += [start + move * (k / pieces) for k in range(1, pieces + 1)]
    return actions


def paced_actions(track: Track, pace: Pace = PACE) -> list[np.ndarray]:
    """Joint targets, one per action.  A swing is cut evenly; a line's actions are placed along its waypoints by what each leg
    costs (its largest joint move over ``pace.joint``), so an action may span several short legs."""
    if track.kind != "line" or len(track.waypoints) < 3:
        return even_actions(track, pace.joint)
    return _line_actions(track, pace)


def _line_actions(track: Track, pace: Pace) -> list[np.ndarray]:
    """An action ends where the cost since the last one reaches the same share of the whole (at most 1); every joint then moves
    at most ``pace.joint`` in it, since a leg's cost bounds each of its joints."""
    count = len(track.waypoints) - 1
    joints = np.max(np.abs(np.diff(np.asarray(track.waypoints), axis=0)), axis=1)
    cost = np.concatenate([[0.0], np.cumsum(joints / pace.joint)])
    whole = float(cost[-1])
    plain = max(1, math.ceil(whole - 1e-9))
    marks = np.interp(whole * np.arange(1, plain + 1) / plain, cost, np.arange(count + 1.0))
    return [joints_at(track.waypoints, mark / count) for mark in marks[:-1]] + [track.waypoints[-1].copy()]


def joints_at(waypoints: list[np.ndarray], share: float) -> np.ndarray:
    """The joint angles at a share of the waypoints (by their number)."""
    if share < 1.0 or share != share:  # NaN takes this branch too
        k, part = _leg_at(len(waypoints) - 1, max(share, 0.0))
        start, end = waypoints[k], waypoints[k + 1]
        return start + (end - start) * part
    return waypoints[-1].copy()


def _leg_at(legs: int, share: float) -> tuple[int, float]:
    """(index of the leg, share along that leg) of the point ``share`` of the way over ``legs`` equal legs (0 <= share < 1)."""
    place = share * legs
    k = min(int(place), legs - 1)
    return k, place - k
