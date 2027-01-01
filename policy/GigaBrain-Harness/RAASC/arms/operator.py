"""Carries out motion requests one after another as RoboDojo actions, and decides how each of them went.

One action is a full command: six joint angles per arm plus an opening per gripper.  An idle arm is sent its previous target
again and a gripper its latest requested opening, which keeps a shut gripper squeezing.  Every number is from core/spec.py; the
bounds that depend on the joint angles (settled, free residual, the stop cell's grasp-point equivalent, settle count) come
from arms/judge.py at run time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Callable, Protocol, Sequence

import numpy as np

from . import judge as J
from .kinematics import advance, arm_model, centre_line, line_gap
from .obstacles import MeasuredBox, entry_text, first_entry, hand_points, latest_boxes
from .paths import PACE, Pace, Track, home_lift, line_exists, paced_actions, straight_track, swing_detour, swing_track
from .poses import NONE, NOTHING_CLOSE, Choice, Offers, choose, up_to_mm
from . import self_collision
from .self_collision import other_arm_standing
from .solver import joint_travel, lowest_grasp_height, no_free_joints, other_joints, travel_weights
from .wrist import fingers_swapped, wrist_rotation
from .workcell import DOJO, Workcell
from ..calls.motion_reports import Entry, GripReport, HomeReport, MoveReport
from ..core import spec
from ..core.frames import angles_text, make_pose, pose_offset, principal_degrees, rotation_gap
from ..core.observation import Frame

HALT_BLOCKED = "MoveBlocked"


class Link(Protocol):
    def act(self, action: dict) -> Frame: ...


@dataclass
class ArmRecord:
    """What is remembered about one arm."""

    start_q: np.ndarray
    start_pose: np.ndarray
    command: np.ndarray  #: joint targets last sent
    grip_goal: float  #: opening last asked for
    grip_low: float  #: lowest reading since its last motion began
    trail: list  #: joints after the last three actions
    asked: tuple | None = None  #: angles its last motion was asked for; they fill in those a request leaves out
    aim: np.ndarray | None = None  #: the exact rotation that went with them
    grasped: bool = False  #: holds what a close caught
    blocked: bool = False  #: its last motion ended BLOCKED
    caught: tuple | None = None  #: (grasp point, episode step) of the last close that caught something
    caught_width: float | None = None  #: width at that close
    held_width: float | None = None  #: width when it was last reported
    held_thing: tuple | None = None  #: (number, label) of the box that close caught
    let_go: np.ndarray | None = None  #: the grasp frame where the gripper, closed on something, first read closed fully
    emptied: bool = False  #: closed on something, then read closed fully; until the gripper's next command


@dataclass
class _Job:
    """One move request as read, and what became of it."""

    arm: str
    way: str
    dry_run: bool
    contact: bool | str  #: False, True or "stop"
    boxes: Sequence[MeasuredBox]
    pace: Pace
    q: np.ndarray
    start: np.ndarray  #: grasp frame now
    point: np.ndarray
    angles: tuple
    grip: float | None
    target: np.ndarray
    may_swap: bool
    notes: list = field(default_factory=list)
    span: float = 0.0  #: how far open the fingers are on the way
    entry: Entry | None = None  #: the first measured box the planned motion goes into


@dataclass
class _Run:
    """A plan as sent."""

    actions: list
    final_q: np.ndarray
    low: float | None = None  #: lowest gripper reading on the way, when it carried something
    off_line: float | None = None  #: a straight move: the most its grasp point was off the planned line, at the actions' ends (m)
    stopped: tuple | None = None  #: contact="stop": (action it stopped after, of how many, lag m, more than free m, way to the command)


class ArmOperator:
    def __init__(self, link: Link, first: Frame, log: Callable[[dict], None] | None = None, pace: Pace | None = None,
                 rig: Workcell = DOJO):
        self.link, self.now, self.rig = link, first, rig
        self.pace = pace or PACE
        self.models = {arm: arm_model(arm, rig) for arm in rig.arms}
        self.arms = {arm: self._record(first.arms[arm]) for arm in rig.arms}
        self.closes: list[tuple] = []  #: (grasp point, step) of every close that caught something
        self._probe: dict = {}  #: arm -> _off_line's list while a straight move of it runs
        self.actions = 0
        self.log = log or (lambda event: None)

    def _record(self, state) -> ArmRecord:
        reading = float(state.gripper)
        return ArmRecord(start_q=state.joints.copy(), start_pose=advance(state.flange, self.rig.grasp_reach),
                         command=state.joints.copy(), grip_goal=float(np.clip(state.gripper, 0.0, 1.0)), grip_low=reading,
                         trail=[state.joints.copy()])

    # -- state -----------------------------------------------------------------------------------
    def grasp_frame(self, arm: str) -> np.ndarray:
        """The grasp point's pose: the reported flange pose shifted grasp_reach along its own x axis (as kinematics.advance)."""
        flange = self.now.arms[arm].flange
        pose = flange.copy()
        np.add(flange[:3, 3], self.rig.grasp_reach * flange[:3, 0], out=pose[:3, 3])
        return pose

    def _reading(self, arm: str) -> float:
        arms = self.now.arms
        return arms[arm].gripper

    def squeezing(self, arm: str) -> bool:
        goal = self.arms[arm].grip_goal
        return goal <= J.CLOSED

    def holding(self, arm: str) -> bool | None:
        """Not squeezing gives False.  Squeezing: None while the reading stays at the jammed mark or above, True if it stopped above the shut mark, False if the fingers shut."""
        fingers = self.rig.gripper
        reading = self._reading(arm) if self.squeezing(arm) else None
        if reading is None:
            return False
        if reading >= fingers.jammed:
            return None
        return reading > fingers.closed

    def carrying(self, arm):
        """The object a close caught is still in this hand: the gripper squeezes on it and nothing released it since."""
        if not self.arms[arm].grasped:
            return False
        return self.holding(arm) is True

    def from_home(self, arm: str) -> tuple[float, float]:
        """How far the grasp point now is from the pose it started the episode in: distance in metres, turn in degrees."""
        offset = pose_offset(self.grasp_frame(arm), self.arms[arm].start_pose)
        return offset[0], math.degrees(offset[1])

    def _open_span(self, arm: str) -> float:
        return 0.0 if self.squeezing(arm) else float(self._reading(arm))

    def _finger_gap(self, span: float) -> float:
        return self.rig.gripper.gap(span, False) if span > J.CLOSED else 0.0

    def finger_span(self, arm: str, goal: float | None = None) -> tuple[float, float]:
        """D  (least, most) finger joint (m) of an arm now and, with ``goal``, on the way to that opening.  Fingers closed on
        something are GRIP_LEAD further open than the reading (core/spec.py PAD_SQUEEZED); others are at the reading or, with
        something between them that is not known, up to GRIP_LEAD further open."""
        reading = self._reading(arm)
        most = min(1.0, reading + spec.GRIP_LEAD)
        openings = [most if self.holding(arm) else reading, most, *([] if goal is None else [goal])]
        return self_collision.finger_joint(min(openings)), self_collision.finger_joint(max(openings))

    def _tips_above(self, arm: str) -> float:
        """How far the fingertips are above the table top (m)."""
        return float(advance(self.now.arms[arm].flange, self.rig.tip_reach)[2, 3] - self.rig.table_z)

    # -- sending ---------------------------------------------------------------------------------
    def send(self, targets: dict[str, np.ndarray] | None = None) -> Frame:
        action = {}
        for arm, record in self.arms.items():
            if targets and arm in targets:
                record.command = np.asarray(targets[arm], float).copy()
            action[f"{arm}_arm_joint_state"] = [float(v) for v in record.command]
            action[f"{arm}_ee_joint_state"] = [float(record.grip_goal)]
        self.now = self.link.act(action)
        self.actions += 1
        for arm, record in self.arms.items():
            state = self.now.arms[arm]
            probe = self._probe.get(arm)
            if probe is not None:
                probe[3] = max(probe[3], _segment_gap(probe[0].grasp_frame(state.joints)[:3, 3], probe[1], probe[2]))
            record.grip_low = min(record.grip_low, float(state.gripper))
            record.trail = [*record.trail[-2:], state.joints.copy()]
            if not (record.grasped and self.squeezing(arm) and state.gripper <= self.rig.gripper.closed):
                record.let_go = None
            elif record.let_go is None:
                record.let_go = self.grasp_frame(arm)
        return self.now

    def _arrived(self, finals) -> bool:
        """Every joint of the arms named within settled_rad (judge.py) of its final target."""
        return all(float(np.max(np.abs(self.now.arms[a].joints - q))) < J.settled_rad(self.models[a], q)
                   for a, q in finals.items())

    def _settle(self, finals: dict[str, np.ndarray], grips=()) -> None:
        """Hold the final targets until the arms have arrived or had settle_actions (judge.py), and the grippers named have a
        settled reading or had GRIP_LIMIT more."""
        readings = {arm: [self._reading(arm)] for arm in grips}
        limit = max((J.settle_actions(self.models[a], q) for a, q in finals.items()), default=0)
        cap = limit + (J.GRIP_LIMIT if grips else 0)
        for n in range(cap + 1):
            arms_done = n >= limit or self._arrived(finals)
            if arms_done and all(J.reading_settled(r, self.arms[a].grip_goal) for a, r in readings.items()):
                return
            if n == cap:
                return
            self.send(finals)
            for arm, seen in readings.items():
                seen.append(self._reading(arm))

    # -- move ------------------------------------------------------------------------------------
    @other_arm_standing  # the other arm, where it stands, is checked against this one's plan
    def move(self, arm: str, xyz=None, *, by=None, pitch=None, yaw=None, roll=None, grip=None, path: str = "auto",
             dry_run: bool = False, things: Sequence[MeasuredBox] = (), contact: bool | str = False, pace=None,
             offers: bool = True, brief: bool = False, rot: np.ndarray | None = None) -> MoveReport:
        """Move an arm's grasp point.

        ``things``: measured boxes; the report tells when the path enters one, and that never refuses the move.  ``pace``:
        None, the usual step (at most SPEED_STEP_RAD per joint in one action); 'slow', SLOW_STEP_RAD, within the drive's limits;
        or a share (0, 1] of the usual step.  ``contact``: True, the move goes to its end; "stop", also at most SLOW_STEP_RAD, and it stops where the hand
        lags more than a free one by STOP_EXCESS_M (_send_plan).  Without ``contact``, moves
        that end settled with a joint at its torque limit (|command - q| >= STOP_CELL_RAD) set ``halt``.
        ``offers``: whether a refusal names poses within reach instead (finding them takes far longer than the refusal).
        ``brief``: a dry run that is only asked whether it is reached (a refusal does not find out what is in the way).
        ``rot``: the hand rotation (judge.hand_rotation) instead of pitch/yaw/roll, which must then be left out.
        """
        arm = J.known_arm(arm)
        if path not in ("auto", "line", "swing"):
            raise J.MotionFault("unknown path: choose 'auto' or 'line' for a straight line, 'swing' for a joint swing")
        if not (isinstance(contact, (bool, np.bool_)) or contact == "stop"):
            raise J.MotionFault("contact must be False, True or 'stop'")
        job = self._read(arm, xyz, by, (pitch, yaw, roll), grip, path, dry_run, things, contact, rot)
        job.pace = self._pace(pace, contact == "stop")
        floor = lowest_grasp_height(job.target[:3, :3], self.rig)
        if job.point[2] < floor - 1e-9:
            asked = math.floor(job.point[2] * 1000.0 + 1e-6) / 1000.0  # down to the mm, the least up: printed, the one is below the other
            return self._refuse(job, [f"z {asked:.3f} is below {up_to_mm(floor):.3f}, the lowest the grasp point can go at these "
                                      f"angles with the fingertips and the wrist above the table top ({self.rig.table_z:.3f}), at any opening"],
                                self._offers(job) if offers else ())
        brief = brief and dry_run
        if brief and not job.may_swap and no_free_joints(self.models[arm], job.target):
            return self._refuse(job, ["no joint angles for this pose are free"])
        before = self._job_state(job)
        choice, final, track, why, unreachable = self._planned(job)
        if track is None:
            blocker = "" if brief else self._other_in_way(job, before, choice, unreachable)
            named = self._offers(job) if unreachable and offers else []
            if not blocker:
                return self._refuse(job, [why], named)
            advice = (f"the {blocker} arm, which holds something, is in the way" if self.holding(blocker) else
                      f"the {blocker} arm is in the way: with it at home this move is possible - robot.go_home('{blocker}') first, "
                      "or move it aside")
            report = self._refuse(job, [why, advice],
                                  [text for text in named if not text.startswith(NOTHING_CLOSE)])
            report.in_way = blocker
            return report
        closing = job.grip is not None and job.grip <= J.CLOSED and not self.squeezing(arm)
        actions = paced_actions(track, job.pace)
        entry = self._entry(job, actions)
        if entry:
            box, kind, depth = entry
            job.entry = Entry(kind, depth, box.id, box.label)
            job.notes.append(f"along the planned path {entry_text(entry)}, so it may collide - raise the hand first or approach from above")
        if dry_run:
            return self._rehearsed(job, choice, final, track, actions)
        return self._carry_out(job, choice, final, track, actions, closing)

    def _pace(self, pace, stops: bool) -> Pace:
        """The pace of one move: the operator's own unless ``pace`` asks for slower; at most SLOW_STEP_RAD when it ``stops``."""
        if pace is None:
            joint = self.pace.joint
        elif pace == "slow":
            joint = min(self.pace.joint, spec.SLOW_STEP_RAD)
        elif isinstance(pace, (int, float)) and not isinstance(pace, bool) and 0.0 < float(pace) <= 1.0:
            joint = self.pace.joint * float(pace)
        else:
            raise J.MotionFault("pace must be None (the usual pace), 'slow' or a share of the usual pace above 0 and at most 1")
        return replace(self.pace, joint=min(joint, spec.SLOW_STEP_RAD) if stops else joint)

    def _planned(self, job: _Job):
        """_pose_and_track for the better candidate (fingers half a turn round or not), and before a refusal for the other one;
        out of reach, both were tried already."""
        before = self._job_state(job)
        found = self._pose_and_track(job, None)
        choice, _, track, _, unreachable = found
        if track is None and job.may_swap and not unreachable:
            first = self._job_state(job)
            self._put_job_state(job, before)
            other = self._pose_and_track(job, not choice.swapped)
            if other[2] is not None:
                return other
            self._put_job_state(job, first)
        return found

    def _other_in_way(self, job: _Job, before, choice: Choice, unreachable: bool) -> str:
        """The other arm's name when a refused move is possible with it at its start pose, else "".  Planned again so only
        when it stands elsewhere (some joint more than a settled arm's error off) and, for a pose without an answer, when
        one was found that only touches it."""
        other = J.other_side(job.arm)
        model, home = self.models[other], self.arms[other].start_q
        stands = self_collision.standing(model, self.now.arms[other].joints)
        if float(np.max(np.abs(stands - home))) <= J.settled_rad(model, home):
            return ""
        if unreachable and not any(a.reached and a.problems and all(getattr(p, "arms", False) for p in a.problems) for a in choice.tried):
            return ""
        kept = self._job_state(job)
        self._put_job_state(job, before)
        with self_collision.beside(model, home):
            possible = self._planned(job)[2] is not None
        self._put_job_state(job, kept)
        return other if possible else ""

    def _read(self, arm, xyz, by, wishes, grip, way, dry_run, boxes, contact, given=None) -> _Job:
        record, here = self.arms[arm], self.grasp_frame(arm)
        q = self.now.arms[arm].joints.copy()
        # an action is an absolute joint position target and an arm that
        # does not move holds its last one, so angles left out are those of the last request; without one (start, after
        # go_home) the read-back angles as printed (no fold: judge.printed_angles)
        usual = record.asked if record.asked is not None else J.printed_angles(here[:3, :3])
        point = here[:3, 3].copy() if xyz is None else J.three_numbers(xyz, "xyz")
        if by is not None:
            point = point + J.three_numbers(by, "by")
        goal_grip = None if grip is None else J.opening_value(grip)
        if given is not None:  # the rotation itself (judge.hand_rotation): printed as angles, solved as given
            if any(w is not None for w in wishes):
                raise J.MotionFault("give the hand's rotation either as R (or pointing and closing) or as pitch/yaw/roll, not both")
            rot, angles = np.asarray(given, float), J.printed_angles(np.asarray(given, float))
            return _Job(arm, way, dry_run, contact, boxes, self.pace, q, here, point, angles, goal_grip, make_pose(rot, point), False)
        angles = tuple(old if new is None else float(new) for old, new in zip(usual, wishes))
        unchanged = all(abs(principal_degrees(a - b)) <= J.SAME_DEG for a, b in zip(angles, usual))
        if not unchanged:
            rot = wrist_rotation(*angles)
        else:  # the exact orientation: printed angles lose the tilt near vertical
            rot = here[:3, :3] if record.aim is None else record.aim
        # the fingers half a turn about the pointing direction are the same grasp while nothing is held; both are tried
        # and the one with less joint travel taken (poses.choose)
        may_swap = wishes[2] is None and not self.carrying(arm)
        return _Job(arm, way, dry_run, contact, boxes, self.pace, q, here, point, angles, goal_grip,
                    make_pose(rot, point), may_swap)

    def _job_state(self, job: _Job):
        """What finding a pose and a track changes on a job, to try another candidate."""
        return list(job.notes), job.target.copy(), job.point.copy(), job.span

    def _put_job_state(self, job: _Job, state) -> None:
        notes, target, point, span = state
        job.target, job.point = (a.copy() for a in (target, point))
        job.notes, job.span = list(notes), span

    def _pose_and_track(self, job: _Job, only):
        """(choice, final frame, track or None, why not, whether the pose itself is out of reach) for one or both candidates."""
        arm = job.arm
        choice = self._find_pose(job, only)
        if choice.grade == NONE:
            return choice, None, None, J.unreachable_text(choice.answer, self.models[arm], choice.goal, choice.tried), True
        final = self.models[arm].grasp_frame(choice.answer.q)
        job.span = self._open_span(arm)
        if job.grip is not None and job.grip > J.CLOSED:
            job.span = max(job.span, job.grip)
        track, why = self._plan(job, choice.answer.q, final)
        if track is None:  # the joints with the least travel may be on another branch than the arm: the others, in order
            for answer in other_joints(self.models[arm], choice.goal, job.q, choice.answer.q):
                end = self.models[arm].grasp_frame(answer.q)
                other = (self._plan(job, answer.q, end)[0] if job.way == "swing" else
                         line_exists(self.models[arm], job.q, answer.q, []))
                if other is not None:
                    weights = travel_weights(self.models[arm], job.q)
                    least = joint_travel(job.q, choice.answer.q, weights)
                    ratio = joint_travel(job.q, answer.q, weights) / max(least, 1e-9)
                    turn = float(np.max(np.abs(answer.q - job.q)))
                    job.notes.append(f"another set of joint angles than the one with the least travel (no way there from here): "
                                     f"{ratio:.1f} times its joint travel, one joint turns {turn:.2f} rad")
                    choice.answer = answer
                    return choice, end, other, "", False
        return choice, final, track, why, False

    def _find_pose(self, job: _Job, only=None) -> Choice:
        choice = choose(self.models[job.arm], job.target, job.q, may_swap=job.may_swap, only=only)
        if choice.swapped:
            job.notes.append(_swap_note(choice.goal))
        return choice

    def tilt_text(self, arm: str, reached: np.ndarray, asked: np.ndarray) -> str:
        """M  while it carries something, how far the hand's pose tilts it."""
        return J.tilt_note(self.carrying(arm), reached, asked)

    def _offers(self, job: _Job) -> list[str]:
        where = job.point, job.angles, job.q
        return Offers(self, job.arm, *where).texts()

    def _refuse(self, job: _Job, notes, offers=()) -> MoveReport:
        hand = job.start[:3]
        shown = dict(dry_run=job.dry_run, notes=list(notes), alternatives=list(offers))
        report = MoveReport(job.arm, False, False, _floats(job.point), tuple(job.angles), _floats(hand[:, 3]),
                            J.printed_angles(hand[:, :3]), **shown)
        event = dict(kind="goto_refused", arm=job.arm, target=list(_floats(job.point)), angles=list(job.angles))
        self.log(event | {"notes": list(notes), "dry_run": bool(job.dry_run)})
        return report

    # -- planning --------------------------------------------------------------------------------
    def _plan(self, job: _Job, goal_q, final) -> tuple[Track | None, str]:
        """The track to take, or None and why.  'auto' takes only the straight line; a joint swing is taken only when asked
        for, and how far it strays is reported."""
        model, why = self.models[job.arm], ""
        if job.way != "swing":
            line, why = straight_track(model, job.q, goal_q, final)
            if line is not None:
                return line, ""
        if job.way == "line":
            return None, why + self._line_hint(job, goal_q)
        swing, swing_why = swing_track(model, job.q, goal_q)
        if swing is None:
            return None, (f"{why}, and {swing_why}" if why else swing_why) + " (a waypoint may get there)"
        aside, dip = swing_detour(model, job.q, goal_q)
        curve = f"at most {1000 * aside:.0f} mm to the side of the straight line and {1000 * dip:.0f} mm beneath its lower end"
        if job.way == "swing":
            job.notes.append(f"the swing bends the grasp point's path ({curve})")
            return swing, ""
        entry = self._entry(job, paced_actions(swing, job.pace))
        advice = (f"; worse, {entry_text(entry)} on that curve, so route it through a waypoint above it with straight legs" if entry else
                  ": put in a waypoint so every leg is straight, or accept the curve with path='swing'")
        return None, f"{why}; a joint swing reaches it on a curve ({curve}){advice}"

    def _line_hint(self, job: _Job, goal_q) -> str:
        swing, _ = swing_track(self.models[job.arm], job.q, goal_q)
        if swing is None:
            return " (a waypoint may get there)"
        entry = self._entry(job, paced_actions(swing, job.pace)) if job.boxes else None
        if entry:
            return f" (route it through a waypoint; swinging the joints there means {entry_text(entry)})"
        return " (a waypoint, or path='swing', may get there)"

    def _entry(self, job: _Job, actions):
        """The first measured box the planned joints go into."""
        return self._goes_into(job.arm, [job.q, *actions], job.point, job.boxes, job.span)

    def _goes_into(self, arm: str, configs, end, boxes: Sequence[MeasuredBox], span: float):
        """The first of the standing ``boxes`` the hand goes into along joints ``configs`` with the fingers ``span`` open."""
        standing = self._standing(boxes)
        if standing:
            slack = self._held_slack(arm, boxes)
            gap, hang = self._finger_gap(span), self._hang(arm, boxes)
            return first_entry(*hand_points(self.models[arm], configs, gap, hang), standing, end, slack)
        return None

    def _held_slack(self, arm: str, boxes: Sequence[MeasuredBox]) -> float:
        held = self._held_box(arm, boxes)
        return 0.0 if held is None else held.margin

    @staticmethod
    def _picked(point, step, boxes: Sequence[MeasuredBox]) -> MeasuredBox | None:
        """Of the boxes measured no later than ``step`` that hold ``point`` (each allowed its own measurement error), the one
        with the smallest footprint: what a close there took hold of; None if no box qualifies."""
        best = None
        for box in boxes:
            if not box.contains(point) or not _measured_by(box, step):
                continue
            if best is None or _footprint(box) < _footprint(best):  # strict: the first of equal ones stays
                best = box
        return best

    def _standing(self, boxes: Sequence[MeasuredBox]) -> list[MeasuredBox]:
        """The boxes as last measured, without those something was picked from since."""
        taken = boxes and self._taken(boxes)
        return [b for b in latest_boxes(boxes) if b.id not in taken] if boxes else []

    def _taken(self, boxes: Sequence[MeasuredBox]) -> set:
        """The ids of the boxes that a close since took something from."""
        picks = (self._picked(point, step, boxes) for point, step in self.closes)
        return {box.id for box in picks if box is not None}

    def _held_box(self, arm: str, boxes: Sequence[MeasuredBox]) -> MeasuredBox | None:
        caught = self.arms[arm].caught
        if caught is None or not self.carrying(arm):
            return None
        return self._picked(*caught, boxes)

    def _hang(self, arm: str, boxes: Sequence[MeasuredBox]) -> float | None:
        """How far below the grasp point what the arm carries ends: from the measured box it was caught from (None: not
        carrying, or no measured box)."""
        held = self._held_box(arm, boxes)
        if held is None:
            return None
        hang = float(self.arms[arm].caught[0][2] - held.bottom)
        return hang if hang > 0.0 else None

    def _rehearsed(self, job: _Job, choice: Choice, final, track: Track, actions) -> MoveReport:
        other, model = J.other_side(job.arm), self.models[job.arm]
        theirs = centre_line(self.models[other], self_collision.standing(self.models[other], self.now.arms[other].joints))
        closest = min(line_gap(centre_line(model, q), theirs) for q in [*actions[::2], choice.answer.q])
        job.notes.append(f"closest to the {other} arm on the way: {1000 * closest:.0f} mm between their centre lines")
        return MoveReport(job.arm, True, False, tuple(job.point), job.angles, tuple(final[:3, 3]), J.printed_angles(final[:3, :3]),
                          steps=len(actions) + J.settle_actions(model, choice.answer.q), path=track.kind, dry_run=True,
                          notes=job.notes, other_arm_mm=1000 * closest,
                          free_mm=1000 * J.free_residual(model, choice.answer.q), stop_mm=1000 * J.stop_cell_m(model, choice.answer.q),
                          goes_into=job.entry)

    # -- carrying a plan out -----------------------------------------------------------------------
    def _carry_out(self, job: _Job, choice: Choice, final, track: Track, actions, closing: bool) -> MoveReport:
        arm, record, first_action = job.arm, self.arms[job.arm], self.actions
        opens = job.grip is not None and job.grip > J.CLOSED
        # the width it lets go of on the way
        releasing = record.held_width if opens and self.carrying(arm) else None
        self._commit(job, choice, opens)
        probe = self._off_line(self.models[arm], track, self.now.arms[arm].joints, actions[-1])
        if probe is not None:
            self._probe[arm] = probe
        try:
            run = self._send_plan(job, actions)
            self._settle({arm: run.final_q}, grips=[] if job.grip is None else [arm])
            self._wait_still(arm, run.final_q)
        finally:
            self._probe.pop(arm, None)
        run.off_line = None if probe is None else probe[3]
        if closing:
            # a grasp when the fingers stopped on something, not when they shut and were pried apart
            record.grasped = self.holding(arm) is True and record.grip_low > self.rig.gripper.closed
            if record.grasped:
                self._remember_catch(arm, job.boxes)
        closed = self._closed_fully(arm)
        if closed:
            job.notes.insert(0, closed)
        elif run.low is not None and run.low <= self.rig.gripper.closed:
            job.notes.insert(0, f"on the way the gripper reading fell to {run.low:.3f} (closed fully); it is {self._reading(arm):.3f} now")
        return self._judge_move(job, track, run, bool(closed), releasing, first_action)

    def _commit(self, job: _Job, choice: Choice, opens: bool) -> None:
        """Take over what the request asks for."""
        record = self.arms[job.arm]
        if job.grip is not None:
            record.grip_goal = job.grip
        if opens:
            record.grasped = record.emptied = False
        taken = J.printed_angles(choice.goal[:3, :3]) if choice.swapped else job.angles
        record.asked, record.aim = taken, choice.goal[:3, :3].copy()
        record.grip_low = float(self._reading(job.arm))

    def _send_plan(self, job: _Job, actions) -> _Run:
        """Send the actions.  contact="stop": after each one, whether the grasp point lags its command by more than a free arm's
        would (judge.free_motion from where the arm is and how fast it turns now) by more than STOP_EXCESS_M; at the first that
        does, the arm is held where it is measured and the rest is not sent."""
        arm, model, record = job.arm, self.models[job.arm], self.arms[job.arm]
        readings = [] if self.carrying(arm) else None
        free = None
        if job.contact == "stop":
            trail = record.trail
            speed = (trail[-1] - trail[-2]) / spec.ACTION_SECONDS if len(trail) >= 2 else np.zeros(6)
            free = J.free_motion(model, self.now.arms[arm].joints, speed, actions)
        for k, q in enumerate(actions):
            self.send({arm: q})
            if readings is not None:
                readings.append(self._reading(arm))
            if free is not None:
                at = self.now.arms[arm].joints.copy()
                excess, short = J.contact_excess(model, q, at, free[k])
                if excess > spec.STOP_EXCESS_M:
                    low = min(readings) if readings else None
                    lag = float(np.linalg.norm(short))
                    hold = J.stop_hold(at, q, excess, short)
                    self.send({arm: hold})  # backed off by what the contact pushed it in (it may still press there)
                    back = float(np.linalg.norm(model.grasp_frame(hold)[:3, 3] - model.grasp_frame(at)[:3, 3]))
                    return _Run(actions[:k + 1], hold, low, stopped=(k + 1, len(actions), lag, excess, short, back))
        return _Run(actions, actions[-1], min(readings) if readings else None)

    def _off_line(self, model, track, start_q, final_q) -> list:
        """While a straight move runs: [the most its grasp point has been off the planned line (m)] (send keeps it), else None."""
        if track.kind != "line":
            return None
        return [model, *(model.grasp_frame(q)[:3, 3] for q in (start_q, final_q)), 0.0]

    def _wait_still(self, arm: str, final_q) -> None:
        """The stop cell is judged on a settled arm (velocity about zero, so K dq is the contact torque): while a joint is at its
        torque limit and the arm still moves, hold the target up to settle_actions more (then it is judged as it is)."""
        model = self.models[arm]
        for _ in range(J.settle_actions(model, final_q)):
            q = self.now.arms[arm].joints
            if not J.saturated_joints(final_q, q).any() or J.still(self.arms[arm].trail, model, q):
                return
            self.send({arm: final_q})

    def _judge_move(self, job: _Job, track, run: _Run, closed_fully, releasing, first_action) -> MoveReport:
        arm, record, model = job.arm, self.arms[job.arm], self.models[job.arm]
        reading, pose = self._reading(arm), self.grasp_frame(arm)
        q_now = self.now.arms[arm].joints
        err_m = float(np.linalg.norm(pose[:3, 3] - job.target[:3, 3]))
        wanted = job.target[:3, :3]
        err_deg = math.degrees(min(rotation_gap(pose[:3, :3], wanted), rotation_gap(pose[:3, :3], fingers_swapped(wanted))))
        short = model.grasp_frame(run.final_q)[:3, 3] - pose[:3, 3]
        lag = float(np.linalg.norm(short))
        free = J.free_residual(model, q_now)
        saturated = J.saturated_joints(run.final_q, q_now)
        # a joint at its torque limit is not free (a free, settled arm has every joint within settled_rad < STOP_CELL_RAD), so
        # it is BLOCKED whatever the lag: BLOCKED always comes before the stop cell
        blocked = record.blocked = lag > free or bool(saturated.any())
        climb = job.point - job.start[:3, 3]
        way = J.resistance_side(short, climb) if blocked else ""
        force = J.contact_force(model, q_now, run.final_q) if blocked else 0.0
        pushes = self._pushes_other(arm)
        stops_cell = bool(saturated.any()) and not job.contact
        if run.stopped:
            job.notes.insert(0, self._stopped_text(run.stopped, climb))
        # told over STANDS_M; not on a move that met something (blocked, stopped, or meant to: contact), where
        # it is pushed off the line
        if run.off_line is not None and run.off_line > spec.STANDS_M and not (blocked or run.stopped or job.contact):
            job.notes.append(f"on the way the grasp point strayed up to {1000 * run.off_line:.0f} mm off the straight line, read at "
                             f"the end of each step")
        if blocked:
            self._note_block(job, lag, way, force, pushes, -float(short[2]),
                             self._saturated_text(run.final_q, q_now) if saturated.any() else "")
        width = "" if closed_fully else self._width_text(arm)
        if width:
            job.notes.append(width)
        if job.grip is not None and job.grip > J.CLOSED and reading < job.grip - spec.READING_AT_GOAL:
            job.notes.append(J.short_open_text(reading, job.grip, self._open_gap(reading, job.grip), releasing, self._tips_above(arm)))
        halt = HALT_BLOCKED if stops_cell else ""
        report = MoveReport(
            arm, spec.arrived(job.target[:3, 3] - pose[:3, 3], pose[:3, 0]) and err_deg <= J.ARRIVED_DEG, True, tuple(round(float(v), 4) for v in job.point), job.angles,
            tuple(round(float(v), 4) for v in pose[:3, 3]), J.printed_angles(pose[:3, :3]), err_mm=1000 * err_m, err_deg=err_deg,
            steps=self.actions - first_action, path=track.kind, blocked=blocked, closed_fully=closed_fully, lag_mm=1000 * lag,
            halt=halt, notes=job.notes,
            free_mm=1000 * free, force_n=force, stop_mm=1000 * self._stop_lag(model, q_now, short, job.target[:3, 3] - pose[:3, 3]),
            goes_into=job.entry, stopped=bool(run.stopped),
            off_line_mm=None if run.off_line is None else 1000 * run.off_line)
        self._log_move(job, report, run, way, lag, free)
        return report

    @staticmethod
    def _stopped_text(stopped, climb) -> str:
        """where contact="stop" stopped the move, and why."""
        done, of, lag, excess, short, back = stopped
        way = J.resistance_side(short, climb)
        return (f"stopped after step {done} of {of}: the hand lagged {1000 * lag:.1f} mm behind its command, {1000 * excess:.1f} mm "
                f"more than a free arm would, held {way} (towards the command: {_way_text(short)}); it holds there, backed off {1000 * back:.1f} mm, and may "
                f"still press on what it met there - lift or retreat next")

    @staticmethod
    def _stop_lag(model, q, short, off) -> float:
        """the stop cell's grasp-point equivalent (judge.stop_cell_m) along the way the arm was held (``short``: from where
        it stopped to its command), else along the way to its target (``off``, the way a correction goes), else the smallest
        over all directions: each when longer than a settled arm stands off."""
        for way in (short, off):
            if float(np.linalg.norm(way)) > spec.STANDS_M:
                return J.stop_cell_m(model, q, way)
        return J.stop_cell_m(model, q)

    @staticmethod
    def _saturated_text(command_q, q) -> str:
        """the joints at their torque limit, and how far each is off its command."""
        off = np.asarray(command_q, float) - np.asarray(q, float)
        joints = ", ".join(f"joint {j + 1} {math.degrees(abs(off[j])):.1f}°" for j in np.flatnonzero(J.saturated_joints(command_q, q)))
        return (f"at the torque limit ({spec.JOINT_EFFORT_LIMIT:.0f} N m, from {math.degrees(spec.STOP_CELL_RAD):.1f}° off "
                f"the command): {joints} off")

    def _log_move(self, job: _Job, report: MoveReport, run: _Run, way: str, lag: float, free: float) -> None:
        event = {"kind": "goto", "arm": job.arm, "target": list(map(float, job.point)), "angles": list(job.angles),
                 "steps": report.steps, "err_mm": round(report.err_mm, 1), "err_deg": round(report.err_deg, 1),
                 "lag_mm": round(1000 * lag, 1), "free_mm": round(1000 * free, 1), "path": report.path,
                 "planned": len(run.actions), "pace": round(job.pace.joint, 4)}
        if run.off_line is not None:
            event["off_line_mm"] = round(1000 * run.off_line, 1)
        if run.stopped:
            event["stopped"] = [run.stopped[0], run.stopped[1], round(1000 * run.stopped[2], 1), round(1000 * run.stopped[3], 1)]
        if way:
            event["held"] = way
            event["force_n"] = round(report.force_n, 1)
        event.update({k: v for k, v in (("closed_fully", report.closed_fully), ("contact", bool(job.contact)), ("halt", report.halt)) if v})
        self.log(event)

    def _pushes_other(self, arm: str):
        """Asks (when needed) whether the arm pushes the other one."""
        joints = {a: self.now.arms[a].joints for a in self.rig.arms}
        command = {a: r.command for a, r in self.arms.items()}
        return lambda: J.past_residual(self.models, J.other_side(arm), joints, command)

    def _note_block(self, job: _Job, lag, way, force, pushes, up_m: float = 0.0, saturated: str = "") -> None:
        """One note: the lag and force, which way the arm was held (and how much of it upward), what is in the way, and the
        joints at their torque limit (``saturated``)."""
        arm = job.arm
        joints = {a: self.now.arms[a].joints for a in self.rig.arms}
        command = {a: r.command for a, r in self.arms.items()}
        head = f"{1000 * lag:.0f} mm of lag between the grasp point and its command (about {force:.0f} N at the hand)"
        upward = ""
        if (self.carrying(arm) or way == "up") and not pushes():  # the raw numbers, no "pressed" or "resting" judgement
            upward = (f" ({1000 * max(up_m, 0.0):.0f} mm of the lag is upward, the fingertips "
                      f"{1000 * self._tips_above(arm):.0f} mm above the table top)")
        text = J.blocked_text(self.models, arm, joints, command, lag, head=head, touch=self._touching(arm, job.boxes), way=way,
                              held=upward)
        job.notes.append(text + (f"; {saturated}" if saturated else ""))

    def _touching(self, arm: str, boxes: Sequence[MeasuredBox]) -> tuple[MeasuredBox, float] | None:
        """(box, metres) for the measured box closest to the fingers, the wrist or a carried object, held box excluded."""
        around = self._around_hand(arm, boxes)
        if not around:
            return None
        hand = self._hand_now(arm, boxes)
        best, least = None, None
        for box in around:  # the first of equal gaps stays
            gap = float(np.min(box.distance(hand)))
            if best is None or gap < least:
                best, least = box, gap
        return best, least

    def _around_hand(self, arm: str, boxes: Sequence[MeasuredBox]) -> list[MeasuredBox]:
        """The standing boxes but the one a squeezing hand holds (around its grasp point) and the carried one measured again."""
        grasp = self.grasp_frame(arm)[:3, 3]
        gripped = self.holding(arm) is True
        return [b for b in self._standing(boxes) if not (gripped and b.contains(grasp)) and not self._held_again(arm, b)]

    def _hand_now(self, arm: str, boxes: Sequence[MeasuredBox]) -> np.ndarray:
        """The hand's points now: grasp point, fingertips, open fingers, the carried thing's underside, and the centre line
        within the wrist's reach of the tips."""
        model, q = self.models[arm], self.now.arms[arm].joints
        fingers = hand_points(model, [q], self._finger_gap(self._open_span(arm)), self._hang(arm, boxes))[0][0]
        line = centre_line(model, q)
        reach = np.linalg.norm(line - line[-1], axis=1)
        return np.concatenate([fingers, line[reach <= self.rig.tip_reach + spec.WRIST_REACH_M]])

    def _held_again(self, arm: str, box: MeasuredBox) -> bool:
        """Whether ``box`` is what the arm carries, measured again since the close that caught it (within half the open
        pad gap plus its measurement error of the grasp point)."""
        record = self.arms[arm]
        if record.held_thing is None or record.caught is None or not self.carrying(arm):
            return False
        if not _remeasured(box, record.caught[1], *record.held_thing):
            return False
        return float(box.distance(self.grasp_frame(arm)[:3, 3])) <= spec.OPEN_GAP_M / 2.0 + box.margin

    # -- what is held ----------------------------------------------------------------------------
    def _remember_catch(self, arm: str, boxes: Sequence[MeasuredBox] = ()) -> None:
        record = self.arms[arm]
        record.caught = spot = (self.grasp_frame(arm)[:3, 3].copy(), self.now.step)
        self.closes.append(spot)
        record.held_width = record.caught_width = self.rig.gripper.gap(self._reading(arm), True)
        box = self._picked(*spot, boxes)
        record.held_thing = box and (box.id, box.label)

    def _closed_fully(self, arm: str) -> str:
        """The readings when the gripper, closed on something before, now reads closed fully (told until its next command)."""
        record = self.arms[arm]
        if not ((record.grasped or record.emptied) and self.squeezing(arm) and self._reading(arm) <= self.rig.gripper.closed):
            return ""
        record.grasped, record.emptied = False, True
        at_close = "" if record.caught_width is None else f"; its pads were {100 * record.caught_width:.1f} cm apart at the moment it closed"
        return f"the gripper reading has dropped to {self._reading(arm):.3f}, closed fully{at_close}"

    def _width_text(self, arm: str) -> str:
        """While it carries something: the grip width at the close and now."""
        record = self.arms[arm]
        if record.caught_width is None or not self.carrying(arm):
            return ""
        now = record.held_width = self.rig.gripper.gap(self._reading(arm), True)
        return f"grip width {100 * record.caught_width:.1f} cm at the close, {100 * now:.1f} cm now"

    def _open_gap(self, reading: float, goal: float) -> float:
        """The pad gap (m) at a settled reading that is not squeezing: short of its goal the command leads the fingers by
        GRIP_LEAD (core/spec.py READING_AT_GOAL), at its goal the reading is where they are."""
        behind = spec.GRIP_LEAD if reading < goal - spec.READING_AT_GOAL else 0.0
        return self.rig.gripper.gap(max(0.0, reading - behind), False)

    # -- gripper ---------------------------------------------------------------------------------
    def set_gripper(self, arm: str, opening, things: Sequence[MeasuredBox] = ()) -> GripReport:
        """``things``: the measured boxes, so that a close records which of them it caught."""
        arm = J.known_arm(arm)
        goal, record = J.opening_value(opening), self.arms[arm]
        before, was_squeezing, closes = self._reading(arm), self.squeezing(arm), goal <= J.CLOSED
        releasing = record.held_width if not closes and self.carrying(arm) else None
        record.grip_goal, record.emptied, first_action = goal, False, self.actions
        self._run_gripper(arm, before, goal)
        reading = self._reading(arm)
        holding = self.holding(arm) if closes else False
        if holding is not True:
            record.grasped = False
        elif not was_squeezing:
            record.grasped = True
            self._remember_catch(arm, things)
        notes = []
        if holding is None:
            notes.append(self._jammed_text(arm))
        tolerance = spec.READING_AT_GOAL
        if not closes and reading < goal - tolerance:
            notes.append(J.short_open_text(reading, goal, self._open_gap(reading, goal), releasing, self._tips_above(arm)))
        elif not closes and goal < 1.0 - tolerance and reading > goal + tolerance:
            notes.append(f"something is between the fingers: they rest at {reading:.2f} instead of the {goal:.2f} asked")
        wide = self.rig.gripper.gap(reading, True) if closes else self._open_gap(reading, goal)
        report = GripReport(arm, round(reading, 3), wide, holding, self.actions - first_action, goal, notes)
        event = {"kind": "gripper", "arm": arm, "goal": goal, "reading": reading, "steps": report.steps, "holding": holding}
        self.log(event)
        return report

    def _run_gripper(self, arm: str, before: float, goal: float) -> None:
        readings = [before]
        for n in range(1, J.GRIP_LIMIT + 1):
            self.send()
            readings.append(self._reading(arm))
            if n >= 2 and J.reading_settled(readings, goal):
                break
        if self.rig.gripper.leads and goal > before + spec.READING_AT_GOAL:
            # the reading leads opening fingers by up to GRIPPER_EPS: let them arrive (core/spec.py OPEN_EXTRA_ACTIONS)
            for _ in range(spec.OPEN_EXTRA_ACTIONS):
                self.send()

    def _jammed_text(self, arm: str) -> str:
        """Report text for a close after which the fingers stayed almost fully open."""
        before = "; the last move ended BLOCKED" if self.arms[arm].blocked else ""
        return (f"the fingers are still nearly wide open: something is in their way or between them; the fingertips are "
                f"{1000 * self._tips_above(arm):.0f} mm above the table top{before}")

    # -- home and hold -----------------------------------------------------------------------------
    def go_home(self, arm: str = "both", dry_run: bool = False, things: Sequence[MeasuredBox] = ()) -> HomeReport:
        """Brings the named arms back to their start poses, first lifting (paths.home_lift), then swinging.  Each arm that moved is judged as a move is
        (_judge_home: BLOCKED when it lags its command by more than free_residual, or a joint is at its torque limit), told in
        the report; it raises nothing.  ``dry_run``: nothing moves; the steps it would take, how far the swing would dip and
        the first measured box the lift or swing goes into (``things``)."""
        arms = list(self.rig.arms) if arm in ("both", None, "all") else [J.known_arm(arm)]
        first_action, notes = self.actions, []
        away = [a for a in arms if self.from_home(a)[0] > J.ARRIVED_M or self.from_home(a)[1] > J.ARRIVED_DEG]
        if dry_run:
            return self._home_dry_run(arms, away, things)
        starts = {a: self.grasp_frame(a)[:3, 3].copy() for a in away}
        for a in away:
            notes += self._lift_before_swing(a)
        for a in arms:
            record = self.arms[a]
            record.asked = record.aim = None
            record.blocked = False
        if away:
            self._swing_home(away)
        judged = {a: self._judge_home(a, starts[a], things, notes) for a in away}
        closed = [f"{a}: {text}" for a in arms if (text := self._closed_fully(a))]
        offsets = {a: self.from_home(a) for a in arms}
        blocked = [a for a, j in judged.items() if j[0]]
        report = HomeReport({a: (1000 * m, deg) for a, (m, deg) in offsets.items()}, self.actions - first_action,
                            closed + notes, bool(closed), blocked_arms=tuple(blocked),
                            lag_mm={a: 1000 * j[1] for a, j in judged.items()}, free_mm={a: 1000 * j[2] for a, j in judged.items()},
                            force_n={a: j[3] for a, j in judged.items()})
        event = {"kind": "home", "arms": arms, "steps": report.steps,
                 "lag_mm": {a: round(v, 1) for a, v in report.lag_mm.items()}}
        self.log(event | ({"closed_fully": True} if closed else {}) | ({"blocked": blocked} if blocked else {}))
        return report

    def _judge_home(self, arm: str, start, boxes: Sequence[MeasuredBox], notes: list) -> tuple[bool, float, float, float]:
        """move's BLOCKED judgement (_judge_move) for an arm the swing home has settled: (blocked, lag m, free_residual m,
        force N); the same notes as a move's, each headed with the arm."""
        model, home_q, q_now = self.models[arm], self.arms[arm].start_q, self.now.arms[arm].joints
        home = model.grasp_frame(home_q)[:3, 3]
        short = home - self.grasp_frame(arm)[:3, 3]
        lag, free = float(np.linalg.norm(short)), J.free_residual(model, q_now)
        saturated = J.saturated_joints(home_q, q_now)
        blocked = self.arms[arm].blocked = lag > free or bool(saturated.any())
        if not blocked:
            return False, lag, free, 0.0
        way = J.resistance_side(short, home - np.asarray(start, float))
        force = J.contact_force(model, q_now, home_q)
        said = SimpleNamespace(arm=arm, notes=[], boxes=boxes)
        self._note_block(said, lag, way, force, self._pushes_other(arm), -float(short[2]))
        if saturated.any():
            said.notes.append(self._saturated_text(home_q, q_now))
        notes += [f"{arm}: {text}" for text in said.notes]
        return True, lag, free, force

    def _home_dry_run(self, arms: list[str], away: list[str], boxes: Sequence[MeasuredBox]) -> HomeReport:
        """What go_home would do, nothing sent: the lifts one arm after the other, then the swings together, then the settle
        (the same count as a move's dry run: actions + judge.settle_actions at the end)."""
        lifts, swings, settle, notes, entries = 0, 0, 0, [], {}
        for a in away:
            model, home_q, q = self.models[a], self.arms[a].start_q, self.now.arms[a].joints.copy()
            here = self.grasp_frame(a)
            track, dip = home_lift(model, q, home_q, float(self.arms[a].start_pose[2, 3]))
            lift = paced_actions(track, self.pace) if track is not None else []
            swing = paced_actions(Track([(lift[-1] if lift else q).copy(), home_q.copy()], "swing"), self.pace)
            lifts, swings = lifts + len(lift), max(swings, len(swing))
            settle = max(settle, J.settle_actions(model, home_q))
            if dip > 0.0:
                top = model.grasp_frame(lift[-1])[2, 3] if lift else here[2, 3]
                notes.append(self._dip_text(a, track is not None, top, dip, here[2, 3]))
            entry = self._home_entry(a, q, [*lift, *swing], model.grasp_frame(home_q)[:3, 3], boxes)
            if entry:
                entries[a] = Entry(entry[1], entry[2], entry[0].id, entry[0].label)
                notes.append(f"{a}: along the planned path {entry_text(entry)}, so it may collide")
        steps = lifts + swings + settle if away else 0
        report = HomeReport({a: (1000 * m, deg) for a, (m, deg) in ((a, self.from_home(a)) for a in arms)}, steps,
                            notes, dry_run=True, goes_into=entries)
        self.log({"kind": "home", "arms": arms, "steps": steps, "dry_run": True})
        return report

    def _home_entry(self, arm: str, q, actions, end, boxes: Sequence[MeasuredBox]):
        """The first measured box the planned joints home go into (as _entry for a move)."""
        return self._goes_into(arm, [q, *actions], end, boxes, self._open_span(arm)) if actions else None

    @staticmethod
    def _dip_text(arm: str, lifted: bool, top: float, dip: float, z: float) -> str:
        """how far the swing home goes below where the hand rose from."""
        if not lifted:
            return (f"{arm}: no straight rise from here at these angles, so it skipped the lift; the swing home dips "
                    f"{1000 * dip:.0f} mm below z {z:.3f} on the way - check whether it pushed something")
        return (f"{arm}: lifted straight up to z {top:.3f} first; the swing home still dips {1000 * dip:.0f} mm below z "
                f"{z:.3f}, where it rose from - check whether it pushed something")

    def _lift_before_swing(self, arm: str) -> list[str]:
        """Rise first when the swing home from here would dip (paths.home_lift: the lowest straight rise after which it stays
        at or above the height risen from, by dry-run bisection), so it does not drag along the table; a sentence when not."""
        model, here, home_q = self.models[arm], self.grasp_frame(arm), self.arms[arm].start_q
        track, dip = home_lift(model, self.now.arms[arm].joints, home_q, float(self.arms[arm].start_pose[2, 3]))
        if track is not None:
            for target in paced_actions(track, self.pace):
                self.send({arm: target})
        if dip <= 0.0:
            return []
        return [self._dip_text(arm, track is not None, self.grasp_frame(arm)[2, 3], dip, here[2, 3])]

    def _swing_home(self, arms: list[str]) -> None:
        homes = {a: self.arms[a].start_q for a in arms}
        plans = {a: paced_actions(Track([self.now.arms[a].joints.copy(), q.copy()], "swing"), self.pace) for a, q in homes.items()}
        for n in range(max(map(len, plans.values()))):
            self.send({a: plan[min(n, len(plan) - 1)] for a, plan in plans.items()})
        self._settle(homes)

    def hold_still(self, n: int) -> int:
        n = int(n)
        # no upper bound: the policy does not know the episode's step limit; when the episode ends, the next send stops the wait
        if n >= 1:
            for _ in range(n):
                self.send()
            self.log({"kind": "wait", "steps": n})
            return n
        raise J.MotionFault(f"hold_still(steps) takes at least 1 step (each step lasts {self.rig.step_s:g} s)")


def _swap_note(goal: np.ndarray) -> str:
    """The note for a goal whose fingers were turned half a turn: the hand's angles to pass from now on."""
    pitch, yaw, roll = (f"{a:.0f}" for a in J.printed_angles(goal[:3, :3]))
    return (f"fingers turned half a turn about the pointing direction (the same grasp with nothing held, and "
            f"less joint travel), so the wrist camera sees upside down: the hand is now at "
            f"{angles_text(pitch, yaw, roll)}; pass those angles from now on, or the wrist turns back")


def _floats(values) -> tuple:
    return tuple(map(float, values))


def _remeasured(box: MeasuredBox, step, number, label: str) -> bool:
    """Whether ``box`` is the thing ``number`` / ``label`` measured after ``step``."""
    later = box.step is not None and step is not None and box.step > step
    return later and (box.id == number or box.key == label.strip().lower())


def _measured_by(box: MeasuredBox, step) -> bool:
    """Whether ``box`` was measured at or before ``step`` (always, when either step is unknown)."""
    return box.step is None or step is None or box.step <= step


def _footprint(box: MeasuredBox) -> float:
    return box.half[0] * box.half[1]


def _segment_gap(point, a, b) -> float:
    """distance (m) of ``point`` from the segment from ``a`` to ``b``."""
    ab = b - a
    share = float(np.clip((point - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(point - (a + share * ab)))


def _way_text(way) -> str:
    """a direction as x, y and z parts that add up to 1 in length."""
    unit = np.asarray(way, float) / max(float(np.linalg.norm(way)), 1e-12)
    return f"(x, y, z) = ({unit[0]:+.2f}, {unit[1]:+.2f}, {unit[2]:+.2f})"
