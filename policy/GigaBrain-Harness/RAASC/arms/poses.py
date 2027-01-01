"""Finding a pose the arm can take, and what to offer instead when it cannot."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from . import judge as J
from .kinematics import ArmModel
from .paths import PACE, branches_at, line_exists, may_reach, paced_actions, swing_track, touches_at
from .self_collision import beside, finger_key
from .branches import exact_joints
from .solver import JointAnswer, find_joints, joint_travel, lowest_grasp_height, other_joints, travel_weights
from .wrist import fingers_swapped, wrist_angles, wrist_rotation
from ..core import spec
from ..core.frames import make_pose, principal_degrees, rotation_gap

NOTHING_CLOSE = "nothing close"  #: how the last offer begins when there is no other
GOOD, NONE = 0, 1  #: a pose the solver reaches (and off the table), or one it does not: no near-miss grade


@dataclass
class Choice:
    """The best answer for a pose: how good, whether with the fingers half a turn round, and all that were tried."""

    grade: int
    travel: float
    swapped: bool
    goal: np.ndarray
    answer: JointAnswer
    tried: list[JointAnswer]


def _grade(answer: JointAnswer) -> int:
    """GOOD when the solver reaches the pose (within its own tolerance) off the table, else NONE: a pose out of reach is
    refused with the reason and what is reachable instead, however near it is."""
    return GOOD if answer.usable else NONE


def choose(model: ArmModel, goal: np.ndarray, q, *, may_swap: bool, only: bool | None = None, closest: bool = True) -> Choice:
    """The best answer for ``goal`` (with ``may_swap`` also for the fingers half a turn round): by grade, then travel (of
    the two equivalent grasps the one with less weighted joint travel, solver.travel_weights).
    ``only`` (True or False) keeps just the swapped or just the unswapped candidate; ``closest``: find_joints."""
    goals = [(False, goal)]
    if may_swap:
        goals.append((True, make_pose(fingers_swapped(goal[:3, :3]), goal[:3, 3])))
    if only is not None:
        goals = [g for g in goals if g[0] == only]
    best, tried, weights = None, [], travel_weights(model, q)
    found = [find_joints(model, pose, q, closest=closest) for _, pose in goals]
    for (swapped, pose), (answer, all_answers) in zip(goals, found):
        tried += all_answers
        option = Choice(_grade(answer), joint_travel(q, answer.q, weights), swapped, pose, answer, tried)
        if best is None or (option.grade, option.travel) < (best.grade, best.travel):
            best = option
    return best


def _grid(first: float, step: float, last: float) -> list[float]:
    """first, first + step, ... up to ``last`` (step may be negative)."""
    count = int(math.floor((last - first) / step + 1e-9)) + 1 if (last - first) * step >= 0 else 0
    return [first + k * step for k in range(max(count, 0))]


def up_to_mm(height: float) -> float:
    """A least height as it is printed (three decimals): rounded up, so the height named is one that is allowed."""
    return math.ceil(height * 1000.0 - 1e-6) / 1000.0


def beyond_reach(model: ArmModel, point) -> bool:
    """Whether ``point`` is farther from the arm's base than any grasp point gets at any orientation: ARM_SPAN_M bounds
    the wrist's distance from the base, the grasp point is rig.grasp_reach on from the wrist, and an answer may miss by
    REACHED_M (so the bound never excludes a point an answer would count as reached)."""
    gap = float(np.linalg.norm(np.asarray(point, float) - model.base[:3, 3]))
    return gap > spec.ARM_SPAN_M + model.rig.grasp_reach + spec.REACHED_M


class Offers:
    """Reachable poses near one that is not, for one arm as it stands.  Heights are tried at every mm and
    pitches at every degree, as they are printed, yaws YAW_GRID_DEG apart; whether another height or other
    angles are named first is decided by dry-running both (R, :meth:`ordered`)."""

    def __init__(self, operator, arm: str, point, angles, q):
        self.op, self.arm, self.point, self.angles, self.q = operator, arm, point, angles, q
        self.model, self.rig = operator.models[arm], operator.rig
        self.turn = wrist_rotation(*angles)
        self._tracks: dict = {}  #: the straight line to an answer's joints, planned once
        self._starts: set | None = None  #: the joint branches the arm stands on
        self._suspects: list = []  #: where the last lines were refused for a contact

    def _line(self, answer: JointAnswer):
        """The straight line from where the arm stands to ``answer`` (None: there is none)."""
        key = answer.q.tobytes(), finger_key()
        try:
            return self._tracks[key]
        except KeyError:
            made = self._tracks[key] = line_exists(self.model, self.q, answer.q, self._suspects, self._branches())
            return made

    def _branches(self) -> set:
        known = self._starts
        if known is None:
            known = branches_at(self.model, self.q)
            self._starts = known
        return known

    def _works(self, rot, point, model=None, q=None) -> JointAnswer | None:
        """The answer for this pose when it is usable, else None."""
        answer, _ = find_joints(model or self.model, make_pose(rot, point), self.q if q is None else q, closest=False)
        return answer if answer.usable else None

    def _steps(self, answer: JointAnswer | None) -> float:
        """What a move there would cost, as its dry run counts it: the straight line's actions plus settling (inf when
        the straight line cannot be taken)."""
        if answer is None:
            return math.inf
        track = self._line(answer)
        if track is None:
            return math.inf
        return len(paced_actions(track, PACE)) + J.settle_actions(self.model, answer.q)

    def _at(self, z):
        return [self.point[0], self.point[1], z]

    def _apart(self, z: float) -> str:
        """how far another height is from the one asked for."""
        return f"{100.0 * abs(z - self.point[2]):.1f} cm {'higher' if z > self.point[2] else 'lower'} than asked"

    def _nearest(self) -> list[str]:
        """The reachable pose next to one that is just out of reach: the solver's closest miss, when a move that ended there would
        count as arrived (ARRIVED_M, ARRIVED_DEG).  It is named even when no straight line gets there, and says so."""
        found = []
        for turned in (self.turn,) if self.op.carrying(self.arm) else (self.turn, fingers_swapped(self.turn)):
            miss, _ = find_joints(self.model, make_pose(turned, self.point), self.q)
            if not miss.usable and miss.clear and miss.pos_err <= J.ARRIVED_M and math.degrees(miss.rot_err) <= J.ARRIVED_DEG:
                near = self._printed_next_to(miss, turned)
                if near is not None:
                    found.append((*near, "" if turned is self.turn else ", fingers half a turn round"))
        if not found:
            return []
        _, shift, turn, point, (pitch, yaw, roll), answer, how = min(found, key=lambda option: option[0])
        others = other_joints(self.model, make_pose(wrist_rotation(pitch, yaw, roll), point), self.q, answer.q)
        if self._line(answer) is None and all(self._line(other) is None for other in others):
            swings = swing_track(self.model, self.q, answer.q)[0] is not None
            how += "; not in a straight line from here: " + ("path='swing' gets there" if swings else "a waypoint may get there")
        return [f"x {point[0]:.3f} y {point[1]:.3f} z {point[2]:.3f} with pitch {pitch:.1f}, yaw {principal_degrees(yaw):.1f}, "
                f"roll {principal_degrees(roll):.1f} (the nearest it reaches: {1000.0 * shift:.1f} mm and "
                f"{math.degrees(turn):.1f}° from this pose{how})"]

    def _printed_next_to(self, miss: JointAnswer, turned):
        """Offers are printed to the mm and 0.1 deg: of the printed poses next to where ``miss`` ends, the reachable one least
        off what was asked: (cost, m off, rad off, point, angles, answer) or None."""
        there, steps = self.model.grasp_frame(miss.q), np.array(list(itertools.product((-1, 0, 1), repeat=3)))
        points = np.round(there[:3, 3], 3) + 0.001 * steps
        angles = np.round(wrist_angles(there[:3, :3]), 1) + 0.1 * steps
        near = [(p, a, make_pose(wrist_rotation(*a), p)) for a in angles for p in points]
        joints, reaches = exact_joints(self.model, [pose for _, _, pose in near])
        inside = (reaches & np.all((joints >= self.model.low) & (joints <= self.model.high), axis=2)).any(axis=1)
        options = []
        for (p, a, pose), ok in zip(near, inside):
            if ok and p[2] >= lowest_grasp_height(pose[:3, :3], self.rig) - 1e-9:
                shift, turn = float(np.linalg.norm(p - self.point)), rotation_gap(pose[:3, :3], turned)
                options.append((shift + spec.LEVER * turn, shift, turn, p, a, pose))
        options.sort(key=lambda option: option[0])
        for cost, shift, turn, p, a, pose in options:
            answer = self._works(pose[:3, :3], p)
            if answer is not None:
                return cost, shift, turn, p, a, answer
        return None

    def _lowest(self) -> list[str]:
        """The lowest height that works, when the point is too low for these angles (lowest_grasp_height)."""
        low = lowest_grasp_height(self.turn, self.rig)
        if self.point[2] < low:
            for z in _grid(up_to_mm(low), spec.HEIGHT_STEP_M, low + spec.ARRIVED_M):
                if self._lands(z) is not None:
                    return [f"z {z:.3f} (the lowest height at these angles at which the fingertips stay above the table, {self._apart(z)})"]
        return []

    def _flatter(self) -> list[tuple[str, JointAnswer]]:
        """The nearest flatter pitch that works.  Angles are printed in whole degrees, so each of them down to level is tried."""
        pitch, yaw, roll = self.angles
        pitches = list(range(math.ceil(pitch - 1e-6) - 1, -1, -1))
        rots = [wrist_rotation(p, yaw, roll) for p in pitches]
        near = may_reach(self.model, self.q, [make_pose(rot, self.point) for rot in rots]) if rots else []
        for p, rot in ((p, rot) for p, rot, ok in zip(pitches, rots, near) if ok):
            answer = self._accepted(rot, self.point)
            if answer is not None:
                return [(f"pitch {p} instead, the rest as asked", answer)]
        return []

    def _turned(self) -> list[tuple[str, JointAnswer]]:
        """Another yaw at the same point and pitch.  The yaws tried are YAW_GRID_DEG (= ARRIVED_DEG) apart over a whole turn,
        or over half a turn when the hand is empty and points straight down: turned half a turn it is then the same grasp (the
        fingers are two-fold symmetric about the pointing axis: link7/8 hulls agree with each other turned half a turn within
        0.3 mm), and the yaw nearer the one asked for is named.  None when the point is beyond any grasp point's reach
        (beyond_reach).

        An empty hand is tried both ways round, the way asked for first (the other way turns the wrist camera upside down),
        and the roll is named too: with it robot.move takes exactly that way.  Each way is solved once from the joints as they
        stand (_screened); those solved, in order of that weighted joint travel (choose's measure, solver.travel_weights), are
        solved as robot.move solves them (_solved) and dry-run along its default straight line (_line_reaches), and the first
        that passes is offered.  When none does, no yaw is offered."""
        if beyond_reach(self.model, self.point):
            return []
        pitch, yaw, roll = self.angles
        free = not self.op.carrying(self.arm)
        down = free and pitch == 90.0
        ways = []  # (whether the other way round, yaw, roll)
        for k in range(1, int(math.ceil((180.0 if down else 360.0) / spec.YAW_GRID_DEG - 1e-9))):
            on = k * spec.YAW_GRID_DEG
            other = principal_degrees(yaw + on - (180.0 if down and on > 90.0 else 0.0))
            ways.append((False, other, roll))
            if down:
                ways.append((True, principal_degrees(other + 180.0), roll))
            elif free:
                ways.append((True, other, principal_degrees(roll + 180.0)))
        rots = [wrist_rotation(pitch, other, twist) for _, other, twist in ways]
        near = may_reach(self.model, self.q, [make_pose(rot, self.point) for rot in rots])
        ways, rots = [w for w, ok in zip(ways, near) if ok], [r for r, ok in zip(rots, near) if ok]
        screened = zip(self._screened(rots), range(len(rots)))
        for _, _, k in sorted((ways[k][0], travel, k) for travel, k in screened if travel is not None):
            choice = self._solved(rots[k])
            if choice is not None and self._line_reaches(choice):
                _, other, twist = ways[k]
                turn = f", roll {round(twist, 1):g}" if free else ""
                return [(f"yaw {other:.1f}{turn} instead, the rest as asked", choice.answer)]
        return []

    def _screened(self, rots) -> list[float | None]:
        """For each rotation the least weighted joint travel of any joint set in the joint ranges that puts the hand there, or None."""
        weights, travels = travel_weights(self.model, self.q), [None] * len(rots)
        if not rots:
            return travels
        joints, reaches = exact_joints(self.model, [make_pose(rot, self.point) for rot in rots])
        for k, rot in enumerate(rots):
            if self.point[2] >= lowest_grasp_height(rot, self.rig) - 1e-9:
                ways = [q for q, ok in zip(joints[k], reaches[k]) if ok and self.model.allowed(q)]
                travels[k] = min((joint_travel(self.q, q, weights) for q in ways), default=None)
        return travels

    def _solved(self, rot) -> Choice | None:
        """What robot.move would take for this point and rotation, roll given (above the floor, a GOOD answer), or None."""
        if self.point[2] < lowest_grasp_height(rot, self.rig) - 1e-9:
            return None
        choice = choose(self.model, make_pose(rot, self.point), self.q, may_swap=False, closest=False)
        return choice if choice.grade == GOOD else None

    def _line_reaches(self, choice: Choice) -> bool:
        """Whether robot.move's dry run reaches that pose along its default path (the straight line, operator._plan)."""
        track = self._line(choice.answer)
        return track is not None

    def texts(self) -> list[str]:
        lowest = self._lowest()
        out = lowest or self._nearest()
        heights = [] if lowest else self._heights()  # (text, whether it goes last, answer)
        usual = [(t, a) for t, late, a in heights if not late]
        last = [t for t, late, _ in heights if late]
        angled = self._flatter() + self._turned()
        out += [t for t, _ in self.ordered(usual, angled)]
        other = J.other_side(self.arm)
        state = self.op.now.arms[other]
        reaches = self._works(self.turn, self.point, self.op.models[other], state.joints)
        if reaches is not None and self.op.carrying(self.arm):
            if not self.op.carrying(other):
                out.append(f"this exact pose is within reach of the {other} arm (the object in the {self.arm} hand would have to be handed over)")
        elif reaches is not None and self._other_accepts(self.op.models[other], other, state.joints):
            out.append(f"this exact pose is within reach of the {other} arm")
        out += last
        return out or [f"{NOTHING_CLOSE}: use the other arm, or first get the object nearer (push it, or hand it across)"]

    def _other_accepts(self, model: ArmModel, other: str, q) -> bool:
        """Whether robot.move would take the other arm to this exact pose now, with this arm where it stands."""
        if self.point[2] < lowest_grasp_height(self.turn, self.rig) - 1e-9:
            return False
        with beside(self.model, self.q):
            answer, _ = find_joints(model, make_pose(self.turn, self.point), q, closest=False)
            return answer.usable and line_exists(model, q, answer.q, []) is not None

    def ordered(self, heights: list, angled: list) -> list:
        """R  The two orders, another height first or the other angles first: each first alternative is dry-run and the
        order whose first one reaches with fewer steps is taken (the height on a tie: it keeps the angles asked for)."""
        if not heights or not angled:
            return heights + angled
        if self._steps(heights[0][1]) <= self._steps(angled[0][1]):
            return heights + angled
        return angled + heights

    def _heights(self) -> list[tuple[str, bool, JointAnswer]]:
        """Alternatives that change only the height, x, y and angles kept: (text, goes-last flag, answer) each.  For a rise, only heights
        that are still a rise (above where the hand is now) are offered, at every pitch."""
        holding, height = self.op.carrying(self.arm), self.point[2]
        now = float(self.op.grasp_frame(self.arm)[2, 3])
        rising = height > now + J.ARRIVED_M
        floor = lowest_grasp_height(self.turn, self.rig)
        if rising:
            floor = max(floor, now + J.ARRIVED_M)
        lower = self._height(-1, floor, height)
        if rising:
            return [] if lower is None else [
                (f"z {lower[0]:.3f} instead, the rest as asked ({self._apart(lower[0])}: the arm reaches about this high there and no higher{lower[1]})", False, lower[2])]
        below = []
        if lower is not None:
            z, remark, answer = lower
            goes = f"; that sets the held object down {100 * (height - z):.0f} cm lower" if holding else ""
            below.append((f"z {z:.3f} instead, the rest as asked ({self._apart(z)}{goes}{remark})", holding, answer))
            if not holding:
                return below
        top = float(self.model.base[2, 3]) + spec.ARM_SPAN_M + self.rig.grasp_reach  # no arm pose is higher
        higher = self._height(1, floor, top)
        above = [] if higher is None else [(f"z {higher[0]:.3f} instead, the rest as asked ({self._apart(higher[0])}{higher[1]})", False, higher[2])]
        return above + below

    def _lands(self, z) -> JointAnswer | None:
        """_accepted for another height at the same x, y and angles."""
        rot, point = self.turn, self._at(z)
        return self._accepted(rot, point)

    def _accepted(self, rot, point) -> JointAnswer | None:
        """The answer a move to this pose would take, when robot.move would accept it: the solver reaches it off the table (no
        near miss is offered), above the floor, and the straight line gets there."""
        if point[2] < lowest_grasp_height(rot, self.rig) - 1e-9:
            return None
        goal = make_pose(rot, point)
        if touches_at(self.model, self.q, self._branches(), goal, [1.0, *self._suspects]):
            return None  # quicker than solving it: the line there would be refused (but for a contact it only grazes)
        answer, _ = find_joints(self.model, goal, self.q, closest=False)
        return answer if answer.usable and self._line(answer) is not None else None

    def _height(self, way: int, least: float, most: float) -> tuple[float, str, JointAnswer] | None:
        """The nearest height above (``way`` 1) or below (-1) the point's that a move to it would take, what it tilts, and the answer
        there.  Heights are printed to the mm, so every one from ``least`` to ``most`` is looked at (HEIGHT_STEP_M), the
        nearest first."""
        step = spec.HEIGHT_STEP_M
        first = self.point[2] / step
        if way > 0:
            heights = step * np.arange(math.ceil(max(first, least / step) + 1e-6), math.floor(most / step + 1e-6) + 1)
        else:
            heights = step * np.arange(math.floor(first - 1e-6), math.ceil(least / step - 1e-6) - 1, -1)
        if not len(heights):
            return None
        for z in heights[may_reach(self.model, self.q, [make_pose(self.turn, self._at(z)) for z in heights])]:
            answer = self._lands(z)
            if answer is not None:
                return float(z), self.op.tilt_text(self.arm, self.model.grasp_frame(answer.q)[:3, :3], self.turn), answer
        return None
