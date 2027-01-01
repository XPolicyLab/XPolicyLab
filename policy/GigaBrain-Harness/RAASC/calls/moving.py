"""Arm motion: the plain moves and the composite ones made of them.

Numbers come from core/spec.py; decisions read the structured fields of a MoveReport (goes_into, other_arm_mm, stop_mm),
never its note text.
"""

from __future__ import annotations

import math

import numpy as np

from ..arms.wrist import wrist_angles, wrist_rotation
from . import natives
from .hand_math import TIPS_BEYOND, by_travel, floats, half_turns, numbered, other_arm, point_text, top_error_m, turn_about, turn_about_z, unit, wrist_camera
from .skill_reports import ChainCheck, HandPose, RotateReport, RouteReport
from ..core import spec

_ANGLES = ("pitch", "yaw", "roll")
_ROTATION = ("R", "pointing", "closing")  #: the hand rotation given instead of the angles (judge.hand_rotation)
#: the keywords a plain move hands to the native call, in this order, before any rotation keywords
_PLAIN = ("by", "pitch", "yaw", "roll", "grip", "path", "dry_run", "contact", "pace")
_WHO = ("the fingers go", "the held object goes")  #: entry_words, by whether the entry is of what the hand holds


def _rotation_given(given: dict) -> dict:
    """The rotation keywords of a request that are given."""
    return {name: given[name] for name in _ROTATION if given.get(name) is not None}


def goes_into(report):
    """The measured box a (dry-run) move goes into (motion_reports.Entry), or None."""
    return getattr(report, "goes_into", None)


def entry_words(entry) -> str:
    return f"{_WHO[entry.kind == 'held']} into Located#{entry.id} '{entry.label}', {1000 * entry.depth_m:.0f} mm past its top"


class _Router:
    """One move_around call."""

    def __init__(self, robot, arm, target, angles, options):
        self.robot, self.arm, self.target, self.angles, self.options = robot, arm, target, angles, options
        self.legs, self.notes, self.first_step = [], [], robot._step_now()
        self.other_home = False  #: plan as if the other arm were at home: it goes there first
        self.closed_fully = False  #: the gripper had closed on something and reads closed fully after a leg

    def rehearse(self, point):
        return self.robot._rehearse(self.arm, floats(point), **self.angles, offers=True, other_home=self.other_home)

    def go(self, point, label):
        where = floats(point)
        report = self.robot.move(self.arm, where, **self.angles, path="line")
        self.legs += [(label, where, report.steps)]
        self.read_gripper(report, label)
        return report

    def read_gripper(self, report, label) -> None:
        """the first leg after which the gripper reads closed fully, with its readings."""
        if not report.closed_fully or self.closed_fully:
            return
        self.closed_fully = True
        self.notes += [f"after leg '{label}': {report.notes[0]}"]

    def result(self, ok: bool, *notes, legs=None, executed=True) -> RouteReport:
        planned = legs is not None
        steps = 0 if planned else self.robot._step_now() - self.first_step
        return RouteReport(self.arm, ok and not self.closed_fully, legs if planned else self.legs, steps, executed,
                           self.notes + list(notes), self.closed_fully)

    def note_other_arm(self, report) -> None:
        """how close the direct path comes to the other arm (the model judges it)."""
        if getattr(report, "other_arm_mm", None) is not None:
            self.notes.append(f"the direct path comes within {report.other_arm_mm:.0f} mm of the {other_arm(self.arm)} arm "
                              "(between their centre lines)")

    def other_goes_home(self) -> bool:
        """move_other=True: the other arm goes home first when it holds nothing and is not home (ARRIVED)."""
        other = other_arm(self.arm)
        if not self.options["move_other"]:
            return False
        state = self.robot.status()[other]
        if state.holding:
            self.notes.append(f"the {other} arm stayed put: it is holding something")
            return False
        return not state._home()

    def send_other_home(self) -> None:
        other = other_arm(self.arm)
        self.robot.go_home(other)
        self.legs.append((f"{other} home", floats(self.robot.status()[other].at), None))

    def arrive(self, label) -> RouteReport:
        """The last leg, then (settle_mm given) corrected by aiming past the target as move_precisely does: on while the error is
        over settle_mm, each correction leaves a smaller error (in the 0.1 mm errors are printed to), the aim past the target
        and the error stay within the move's .stop_mm (along the way to the target: no more can put a joint at its torque
        limit), and the gripper does not read closed fully.  The errors only fall, by 0.1 mm at least, so it ends."""
        ended, limit = self.go(self.target, label), self.options["settle_mm"]
        if limit is None:
            return self.result(True)
        aim, errors, last_mm = self.target.copy(), [], math.inf
        while True:
            missing = self.target - np.asarray(ended.at, float)
            size_mm = 1000.0 * float(np.linalg.norm(missing))
            further = aim + missing  # adds up: a steady shortfall is aimed past, a single one is not overshot
            past_mm = 1000.0 * float(np.linalg.norm(further - self.target))
            if getattr(ended, "closed_fully", False) or size_mm <= limit or max(size_mm, past_mm) > float(ended.stop_mm):
                break
            if round(size_mm, 1) >= round(last_mm, 1):
                break
            errors.append(size_mm)
            last_mm, aim = size_mm, further
            ended = self.robot.move(self.arm, floats(aim), **self.angles, path="line", contact=True)
            self.read_gripper(ended, label)
        if errors:
            left = 1000 * float(np.linalg.norm(np.asarray(ended.at) - self.target))
            self.notes.append("settled: " + " -> ".join(f"{e:.1f}" for e in [*errors, left]) + " mm off")
        return self.result(True)

    def run(self, start) -> RouteReport:
        dry = self.options["dry_run"]
        self.other_home = self.other_goes_home()
        first = self.rehearse(self.target)
        if not first.reached:
            return RouteReport(self.arm, False, [], 0, False, [*self.notes, f"the target is not reachable with these angles: {first}"])
        if self.other_home and dry:
            self.notes.append(f"the {other_arm(self.arm)} arm would go home first")
        elif self.other_home:
            self.send_other_home()
            self.other_home = False
            first = self.rehearse(self.target)
            if not first.reached:
                return self.result(False, f"the target is not reachable with these angles: {first}")
        self.note_other_arm(first)
        entry = goes_into(first)
        if entry is not None:
            return self.over(start, entry)
        if dry:
            return self.result(True, legs=[("direct", tuple(self.target), first.steps)], executed=False)
        return self.arrive("direct")

    def clear_level(self, entry) -> float:
        """the height that clears the box hit: its top, its own measurement errors, and the fingertips beyond the grasp
        point; without its measurement, the depth the path went below its top."""
        known = self.robot._located_by_number().get(int(entry.id))
        if known is not None and known.top is not None:
            # as high as its top may be (part of it hidden: SolidFit.top_clear)
            top = float(known.top) if getattr(known, "top_clear", None) is None else max(float(known.top), float(known.top_clear))
            return top + top_error_m(known) + TIPS_BEYOND
        return max(float(self.target[2]), float(np.asarray(self.robot.hand_pose(self.arm).at)[2])) + entry.depth_m + TIPS_BEYOND

    def rise(self, point, label):
        """raise ``point`` by how deep its leg still goes into a measured box (at least the 1 mm heights are printed in); None when a dry run no longer reaches
        it (the highest reachable level is the limit), else the clean rehearsal."""
        while True:
            report = self.rehearse(point)
            if not report.reached:
                self.notes.append(f"leg '{label}' at {point[2]:.3f} m is not reachable")
                return None
            entry = goes_into(report)
            if entry is None:
                return report
            point[2] += max(entry.depth_m, spec.LIFT_BISECT_M)

    def over(self, start, entry) -> RouteReport:
        """Up, across and down, the level raised while a leg still goes into a measured box."""
        dry = self.options["dry_run"]
        self.notes.append(f"direct path: {entry_words(entry)}")
        up = np.array([start[0], start[1], max(float(start[2]), float(self.target[2]), self.clear_level(entry))])
        rising = self.rise(up, "up")
        if rising is None:
            return self.result(False, "no clean way up: lift or clear the way first", executed=not dry)
        across = np.array([self.target[0], self.target[1], up[2]])
        for name, point in (("across", across), ("down", self.target)):
            if not self.rehearse(point).reached:
                return self.result(False, f"leg '{name}' to {point_text(point)} is not reachable", executed=not dry)
        if dry:
            legs = [("up", tuple(up), rising.steps), ("across", tuple(across), None), ("down", tuple(self.target), None)]
            return self.result(True, "legs after the first are path-checked when the arm gets there", legs=legs, executed=False)
        self.go(up, "up")
        level = across[2]
        if self.rise(across, "across") is None:
            return self.result(False, "the way across still goes into a measured box at every reachable level")
        if across[2] > level:
            self.go([up[0], up[1], across[2]], "up more")
        self.go(across, "across")
        down = goes_into(self.rehearse(self.target))
        if down is not None:
            return self.result(False, f"the way down: {entry_words(down)} - stopped above the target")
        return self.arrive("down")


class Moving:
    """move, go_home, hold_still | hand_pose, tool_tip, look_down_at, check_chain, move_around, move_precisely, retreat, rotate_hand"""

    @numbered
    def move(self, arm, xyz=None, **kw):
        """Sends ``arm`` so its grasp point - the midpoint of the two finger pads - arrives at ``xyz``, posed at the requested pitch/yaw/roll.

        arm: 'left' or 'right'.  xyz: a world point; with ``by=(dx, dy, dz)`` the target is that far from xyz, or from where the
        grasp point is now when xyz is None.  Angles are in degrees; any of pitch/yaw/roll not given stays as last requested.
        pitch 90 has the fingers point straight down; yaw is the turn about the vertical (at pitch 90: yaw 0 closes the fingers
        along world x, yaw 90 along y); roll is the turn about the pointing direction (with the hand pointing level, +roll leans
        the top of an upright held object to the hand's right).  In place of the angles: R= (3x3; its columns are the pointing,
        closing and third axes, as in hand_pose().R, or written to at least 3 decimals) or pointing= with closing= (two
        perpendicular directions of any length); the fingers then hold exactly that rotation, never the half turn tried when roll
        is left out.  grip: an opening ('open', 'close' or 0..1) the gripper starts towards as the motion starts - right for
        opening on an approach; to let go of something held, call set_gripper() after arriving (grip= would drop it as the move
        starts).  path: 'auto' and 'line' both take a straight line; where there is none, only the refusal for 'auto' says how far
        a joint swing would stray; 'swing' allows any joint swing.  dry_run=True checks reachability alone (no motion, no steps).
        The MoveReport has .reached, .blocked, .err_mm and .err_deg (how far from the target it ended, printed as 'the error'), .at,
        .angles, .steps, .goes_into (the measured Located the path enters), .other_arm_mm on a dry run, and .lag_mm, .free_mm,
        .stop_mm, .force_n (see BLOCKED).  A pose out of reach, or a height lower than the fingertips can go above the table at
        these angles, raises MoveRefused: nothing moves, and the message gives the lowest height allowed; a dry run reports this
        instead of raising.  The move is BLOCKED when it trails its command (.lag_mm) by more than a free arm would there
        (.free_mm), or when it ends with a joint at its torque limit; one note then gives the lag, the force at the hand
        (.force_n), the cause and the joint.  MoveBlocked is raised when a joint is at its torque limit after the arm has
        settled (.stop_mm: the lag at the hand, along the way the arm was held, at which that is judged).  If the gripper reads fully
        closed after having closed on something, the note gives the readings (.closed_fully).  contact=True, for a press, push
        or insertion meant to meet resistance: MoveBlocked is not raised.  contact='stop': likewise, but slower (each joint at
        most {slow_deg}° per step instead of {pace_deg}°), and the move ends at the first step at which the hand trails by more
        than a free arm would (.stopped; the note says where, by how much and in which direction it was held).  There the hand
        may still press on what it met: lift or retreat next.  Carrying a load, it can stop with nothing met.  On a straight
        move the grasp point can drift off the line, by up to about {off_line_mm} mm (the largest in an offline model's sample;
        it can be more); .off_line_mm is how far it drifted, read at the end of every step."""
        if not kw.get("dry_run"):
            try:
                self._came_from[arm] = tuple(self.status()[arm].at)
            except Exception:  # noqa: BLE001  (only a memory for retreat)
                pass
        return self._plain_move(arm, xyz, **kw)

    def _plain_move(self, arm, xyz=None, *, by=None, pitch=None, yaw=None, roll=None, grip=None, path="auto", dry_run=False,
                    contact=False, pace=None, R=None, pointing=None, closing=None):
        """The motion of help(robot.move): the grasp point to ``xyz`` at the given angles."""
        asked = dict(zip(_PLAIN, (by, pitch, yaw, roll, grip, path, dry_run, contact, pace)))
        asked.update(_rotation_given(dict(zip(_ROTATION, (R, pointing, closing)))))
        return self._send[natives.MOVE.label](arm, xyz, **asked)

    def _rehearse(self, arm, xyz, *, path="auto", offers=False, other_home=False, brief=False, **angles):
        """A dry run for a call: without the poses within reach instead when its refusal is not shown (``offers``), or as if the
        other arm were at home (``other_home``); ``brief``: only whether it is reached."""
        trial = {"path": path, "dry_run": True, "offers": offers, "other_home": other_home, "brief": brief}
        return self._send[natives.MOVE.label](arm, xyz, **angles, **trial)  # a dry_run among the angles is refused

    def go_home(self, arm="both", dry_run=False):
        """Take one arm, or both, back to the start pose, rising first when it is low.  The HomeReport has .blocked
        (.blocked_arms, .lag_mm, .free_mm, .force_n), judged the way a move is; nothing is raised.  dry_run=True moves nothing
        and reports the .steps it would take, with notes on a swing that dips and on a measured object in the way (.goes_into)."""
        return self._send[natives.GO_HOME.label](arm, **({"dry_run": True} if dry_run else {}))

    @numbered
    @natives.sends(natives.HOLD_STILL)
    def hold_still(self, steps):
        """Keeps both arms and both grippers exactly where they are for ``steps`` steps ({step_s} s each).  A count
        below 1 raises ValueError; there is no upper bound, and the wait stops when the episode ends. The HoldReport's .status is the robot as the wait ends."""
        return locals()

    # -- helpers -----------------------------------------------------------------------------------
    def _step_now(self) -> int:
        return self.status().step or 0

    def _located_by_number(self) -> dict:
        try:
            known = self._send[natives.KNOWN_OBJECTS.label]()  # the native itself: a cell may shadow robot.known_objects
            return {int(t.id): t for t in known if getattr(t, "found", False) and t.center_xyz is not None}
        except Exception:  # noqa: BLE001  (no perception: nothing known)
            return {}

    # -- frames ------------------------------------------------------------------------------------
    def hand_pose(self, arm):
        """Where a hand is now: grasp point, angles and rotation matrix .R (columns: pointing direction
        wrist -> fingertips, closing direction, third axis).  No steps."""
        now = self.status()[arm]
        R = getattr(now, "R", None)
        R = wrist_rotation(*now.angles) if R is None else np.array(R, float)
        return HandPose(arm, tuple(now.at), tuple(now.angles), R, float(now.gripper), now.holding)

    def tool_tip(self, arm, offset_hand):
        """World point of a point fixed in the hand (``offset_hand`` from the grasp point, in the hand
        frame: columns of hand_pose().R).  No steps."""
        hand = self.hand_pose(arm)
        offset = hand.R @ np.asarray(offset_hand, float)
        return floats(offset + hand.at)

    @numbered
    def look_down_at(self, arm, point, height, *, yaws=None, pitch=90, roll=0, dry_run=False):
        """Move ``arm`` so its wrist camera looks at world ``point`` from ``height`` m above it (uses
        steps; height is yours to choose: higher sees more, lower sees finer).  The camera sits beside the hand
        and looks slightly off the pointing direction; this puts the point on the camera's own view line.
        Yaws {yaw_grid}° apart over the whole turn (or ``yaws``) are dry-run, those the arm has an answer for, and it moves to
        the reachable one with the fewest steps.  Returns the MoveReport (dry_run=True: that dry run; none reachable: the last dry run).
        Then robot.view(cam) from there."""
        camera, hand = self.camera_info(wrist_camera(arm)), self.hand_pose(arm)
        mount = hand.R.T @ (np.asarray(camera.position, float) - np.asarray(hand.at, float))
        axis = hand.R.T @ (-np.asarray(camera.R, float)[:, 2])
        tried, best, places = None, None, []
        for yaw in np.arange(0.0, 360.0, spec.YAW_GRID_DEG) if yaws is None else yaws:
            turn = wrist_rotation(pitch, yaw, roll)
            way = turn @ axis
            if way[2] >= 0.0:  # the camera does not look down
                continue
            lens = np.asarray(point, float) - (float(height) / -way[2]) * way
            places.append((floats(lens - turn @ mount), half_turns(float(yaw)) if yaws is None else yaw))
        if yaws is None:
            order = by_travel(arm, self.status()[arm].joints, [(place, pitch, yaw, roll) for place, yaw in places])
            places = [places[k] for k in order] or places[:1]
        for place, yaw in places:
            tried = self._rehearse(arm, place, pitch=pitch, yaw=yaw, roll=roll, offers=len(places) == 1)
            if tried.reached and (best is None or tried.steps < best[0].steps):  # the fewest steps
                best = tried, yaw, place
        if tried is None:
            raise ValueError("look_down_at: with these angles the wrist camera does not look down")
        if best is None:
            return tried
        report, yaw, place = best
        return report if dry_run else self.move(arm, place, pitch=pitch, yaw=yaw, roll=roll)

    # -- chains ------------------------------------------------------------------------------------
    def check_chain(self, arm, poses, variants=({},)):
        """Dry-run every pose of a chain for each variant and return the first variant that reaches them
        all (no steps).  Choose grasps, rolls or arms by the whole chain - hand-over, above the target,
        the final depth, the turn - before moving.

        poses: list of dicts with xyz=, pitch=, yaw=, roll= (or R=, or pointing= and closing=; and path=) or tuples
        (xyz, pitch, yaw, roll).
        variants: dicts applied to every pose: pitch/yaw/roll replace, dpitch/dyaw/droll/dxyz add;
        default only the poses as given.  E.g. [{}, {'droll': 180}] (the hand turned half a turn about its
        pointing direction: the other side, at any roll) or [{}, {'dyaw': 180}].  Each pose is dry-run from where the arm
        is now (reachability of the pose itself, not of the path between poses).  Returns ChainCheck (.ok,
        .choice, .variant, .poses: the poses with the variant applied, .rows: one line per variant)."""
        wanted = [dict(p) if isinstance(p, dict) else dict(zip(("xyz", *_ANGLES), (list(p) + [None] * 4)[:4])) for p in poses]
        rows = []
        for number, variant in enumerate(variants):
            resolved = [self._varied(pose, variant) for pose in wanted]
            runs = [self._rehearse(arm, q.get("xyz"), pitch=q.get("pitch"), yaw=q.get("yaw"), roll=q.get("roll"), path=q.get("path", "auto"),
                                   **_rotation_given(q)) for q in resolved]
            good = all(r.reached for r in runs)
            rows.append(f"variant {number} {variant}: " + " ".join(f"{r.steps}" if r.reached else "NO" for r in runs)
                        + ("  -> all reachable" if good else ""))
            if good:
                return ChainCheck(arm, True, number, dict(variant), resolved, rows)
        return ChainCheck(arm, False, None, None, None, rows)

    @staticmethod
    def _varied(pose: dict, variant: dict) -> dict:
        out = dict(pose)
        if _rotation_given(pose) and any(name in variant or f"d{name}" in variant for name in _ANGLES):
            raise ValueError("check_chain: a pose given by its rotation (R, or pointing and closing) takes no angle variants")
        for name in _ANGLES:
            if name in variant:
                out[name] = variant[name]
            if f"d{name}" in variant:
                out[name] = (out.get(name) or 0.0) + variant[f"d{name}"]
        if "dxyz" in variant:
            out["xyz"] = tuple(float(a) + float(b) for a, b in zip(out["xyz"], variant["dxyz"]))
        return out

    # -- around things -------------------------------------------------------------------------------
    @numbered
    def move_around(self, arm, xyz, *, pitch=None, yaw=None, roll=None, move_other=False, settle_mm=None, dry_run=False, R=None,
                    pointing=None, closing=None):
        """Move to ``xyz`` without going into measured objects (uses steps; dry_run=True plans only).  The
        planner's own dry run says which measured object a path goes into (MoveReport.goes_into: the fingers, or
        what the hand holds); a path into none is taken as is.  Otherwise up (to the object's top plus its
        measurement error plus the {tips_mm} mm the fingertips reach past the grasp point, raised by how deep
        a leg still goes in while a leg still goes into one, as long as a dry run reaches it), across, and down, each leg
        dry-run from where the arm then is.  The notes give how close the direct path comes to the other arm
        (mm between the arms' centre lines); move_other=True first sends the other arm home when it holds
        nothing and is not home.  settle_mm: after
        the last leg, correct as move_precisely does while it is further off: as long as each correction leaves a
        smaller error and they aim past by no more than its .stop_mm (the lag along the way to the target at which
        a joint would reach its torque limit).  R=, or pointing= and closing=, give the hand's
        rotation instead of the angles, as in robot.move.  An angle left out is taken from the hand's measured angles now (not
        the last requested ones), and roll is always passed on, so the half-turn choice of robot.move does not apply.
        Returns RouteReport (.ok, .legs, .steps, .notes; .closed_fully: as in MoveReport, after any leg).  Measure the objects near the path first: only measured
        objects are seen."""
        hand = self.hand_pose(arm)
        rotation = _rotation_given({"R": R, "pointing": pointing, "closing": closing})
        if rotation and any(v is not None for v in (pitch, yaw, roll)):
            raise ValueError("move_around: give the hand's rotation either as R (or pointing and closing) or as pitch/yaw/roll, not both")
        angles = rotation or {name: now if asked is None else asked for name, now, asked in zip(_ANGLES, hand.angles, (pitch, yaw, roll))}
        options = {"move_other": move_other, "settle_mm": settle_mm, "dry_run": dry_run}
        return _Router(self, arm, np.asarray(xyz, float), angles, options).run(hand.at)

    @numbered
    def move_precisely(self, arm, xyz, *, pitch=None, yaw=None, roll=None, tol_mm=None, tries=None, R=None, pointing=None, closing=None):
        """Go to ``xyz`` and correct the remaining error by aiming past it (uses steps): a move counts as
        reached with the target within the pads ({arrived_mm} mm ahead of the grasp point, {arrived_behind_mm} mm behind,
        {arrived_across_mm} mm across), and a loaded straight move can end short; corrections (at most ``tries``
        when given) go on as long as each leaves a smaller error, while the error is over ``tol_mm`` (default {stands_mm} mm, how far off a
        settled arm stands) and as long as they aim past the target by no more than the move's .stop_mm in all (along the way to the target:
        more could put a joint at its torque limit if the hand is held; a joint that ends there raises MoveBlocked), unless the gripper
        reads closed fully after it had closed on something.  R=, or pointing= and closing=, as in robot.move.  Returns the last
        MoveReport."""
        tol_mm = 1000.0 * spec.STANDS_M if tol_mm is None else float(tol_mm)
        target = np.asarray(xyz, float)
        angles = {"pitch": pitch, "yaw": yaw, "roll": roll, **_rotation_given({"R": R, "pointing": pointing, "closing": closing})}
        aim = target.copy()
        report = self.move(arm, tuple(target), **angles, path="line")
        done, last_mm = 0, math.inf
        while tries is None or done < int(tries):
            missing = target - np.asarray(report.at, float)
            size_mm = 1000.0 * float(np.linalg.norm(missing))
            further = aim + missing  # adds up: a steady shortfall is aimed past, a single one is not overshot
            past_mm = 1000.0 * float(np.linalg.norm(further - target))
            if report.closed_fully or size_mm <= tol_mm or max(size_mm, past_mm) > float(report.stop_mm):
                break
            if round(size_mm, 1) >= round(last_mm, 1):  # no better than before it, in the 0.1 mm errors are printed to
                break
            done, last_mm, aim = done + 1, size_mm, further
            report = self.move(arm, floats(aim), **angles, path="line")
        return report

    def retreat(self, arm, dist, *, up=0.0):
        """Back the hand ``dist`` m (yours to choose) the way its last move came (and ``up`` m higher), e.g. after
        MoveBlocked or after letting go beside something, instead of lifting or swinging through it (uses steps).
        Returns the MoveReport."""
        hand = self.hand_pose(arm)
        at, came_from = np.asarray(hand.at, float), self._came_from.get(arm)
        way = -hand.R[:, 0] if came_from is None else np.asarray(came_from, float) - at
        if np.linalg.norm(way) < 1e-3:
            way = -hand.R[:, 0]
        target = at + float(dist) * unit(way) + np.array([0.0, 0.0, float(up)])
        return self.move(arm, floats(target), **dict(zip(_ANGLES, hand.angles)), path="line", contact=True)

    # -- turning -------------------------------------------------------------------------------------
    @numbered
    def rotate_hand(self, arm, degrees, *, about="vertical", step=None, contact=True):
        """Turn the hand (and what it holds) by ``degrees`` about the vertical through the grasp point
        (about='vertical': + is counter-clockwise seen from above, - clockwise) or about its pointing
        direction (about='pointing'), in steps of at most ``step`` degrees (default {rotate_deg}: one joint's
        travel in one action), keeping the grasp point where it is (uses steps).  Each step is
        dry-run first; it stops at the first step that cannot be reached, or when the hand lets go.
        contact=True: meeting resistance does not raise MoveBlocked.
        Returns RotateReport (.turned_deg, .stopped)."""
        step = spec.ROTATE_STEP_DEG if step is None else float(step)
        hand, first_step = self.hand_pose(arm), self._step_now()
        at, pieces = tuple(hand.at), max(1, int(math.ceil(abs(degrees) / step)))
        done, stopped = 0.0, "done"
        for k in range(1, pieces + 1):
            so_far = degrees * k / pieces
            turn = turn_about_z(so_far) @ hand.R if about == "vertical" else hand.R @ turn_about([1, 0, 0], so_far)
            angles = dict(zip(_ANGLES, wrist_angles(turn)))
            if not self._rehearse(arm, at, **angles).reached:
                stopped = f"step to {so_far:+.0f}° not reachable"
                break
            self.move(arm, at, **angles, contact=contact)
            done = so_far
            if hand.holding and self.status()[arm].holding is False:
                stopped = "the hand no longer holds"
                break
        return RotateReport(arm, done, float(degrees), stopped, self._step_now() - first_step)
