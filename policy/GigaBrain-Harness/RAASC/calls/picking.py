"""Choosing and making grasps.

Numbers come from core/spec.py.  Room and clearance come from the measurements' own reported errors; what a close
caught is reported as the closed width next to the part's measured width.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from ..arms.kinematics import arm_model
from ..arms.paths import may_reach
from ..arms.solver import lowest_grasp_height, no_free_joints
from ..arms.wrist import wrist_rotation
from .faults import MoveBlocked
from .hand_math import (PAD_ACROSS, PAD_MOST, TABLE_HEIGHT, TIPS_BEYOND, Footprint, by_travel, closing_direction, error_m, top_error_m, half_turns,
                                    numbered, opening_for, place_error_m, shape_m)
from .moving import entry_words, goes_into
from .skill_reports import GraspChoice, GraspChoices, PickReport, grip_verdict
from ..core import spec
from ..core.frames import make_pose

_EVEN = (-0.5, 0.0, 0.5)


def default_grasp_height(top: float, base: float, pitch: float, yaw: float = 0.0) -> float:
    """list_grasps' grasp height when none is given: GRASP_BELOW_TOP_M below the part's top (the pads still reach it), at
    least GRASP_ABOVE_BASE_M above what it stands on (the fingertips stay above it), and never below the lowest grasp height
    robot.move accepts for this wrist rotation (solver.lowest_grasp_height: fingertips and flange off the table), so a short
    part still gets a reachable grasp."""
    floor = lowest_grasp_height(wrist_rotation(float(pitch), float(yaw), 0.0))
    return max(float(top) - spec.GRASP_BELOW_TOP_M, float(base) + spec.GRASP_ABOVE_BASE_M, floor)



def approach_height(target, z: float) -> float:
    """where a pick comes down from: the fingertips (TIPS_BEYOND past the grasp point) clear the part's top, as high as it may be
    (top_clear when part of it is hidden: a cone's tip, a bottle's neck), by its own measured top's error (hand_math.top_error_m:
    its place's and a pixel's height there) and the most the arm is off its command, never below the grasp height ``z``."""
    top = max(float(target.top), float(getattr(target, "top_clear", None) or 0.0))
    return max(float(z), top + top_error_m(target) + spec.FREE_LAG_MOST_M + TIPS_BEYOND)


class _Fingers:
    """The open fingers across a part's middle, shifted along the closing line."""

    def __init__(self, middle, pitch, yaw, gap, thickness, neighbours, margin):
        closing = wrist_rotation(pitch, yaw, 0.0)[:2, 1]
        self.middle, self.closing = middle, closing / np.linalg.norm(closing)
        side = np.array([-self.closing[1], self.closing[0]])
        self.gap, self.neighbours, self.margin = gap, neighbours, margin
        self.pads = [(a * thickness * self.closing, b * PAD_ACROSS * side) for a in _EVEN for b in (-1.0, 0.0, 1.0)]
        self.reach = 0.5 * gap + 0.5 * thickness

    def grasp_point(self, shift) -> np.ndarray:
        return self.middle + shift * self.closing

    def clearance(self, shift: float) -> float:
        """Least gap between a finger and a neighbour, less that neighbour's own measurement error (or ``margin`` when
        given); inf without neighbours."""
        centre = self.grasp_point(shift)
        points = np.array([centre + sign * self.reach * self.closing + along + across for sign in (-1.0, 1.0) for along, across in self.pads])
        gaps = [float(n.distance(points).min()) - (self.margin if self.margin is not None else (n.err or 0.0)) for n in self.neighbours]
        return min(gaps, default=math.inf)

    def best(self, most: float) -> tuple[float, float]:
        """(clearance, shift): shifted, by at most ``most`` either way, only when a finger is within a neighbour's error."""
        best = self.clearance(0.0), 0.0
        if best[0] < 0.0 and most > 0.0:
            steps = math.floor(most / spec.SHIFT_STEP_M)
            for shift in spec.SHIFT_STEP_M * np.arange(-steps, steps + 1):
                room = self.clearance(float(shift))
                if room > best[0]:
                    best = room, float(shift)
        return best


class Picking:
    """list_grasps, pick"""

    @numbered
    def list_grasps(self, target, *, arms=("left", "right"), pitch=90.0, z=None, margin=None, room=None, finger_t=None, others=None,
                    yaws=None, max_options=None):
        """Top-down grasps of a measured object whose open fingers clear its neighbours (no steps).

        For each candidate yaw (across the narrow side and across the long side: the pads are flat and lie flat on those; a round
        part is the same at every yaw, so each arm gets one: of those {yaw_grid}° apart the one with the most clearance, then the
        least joint travel, that it reaches) the opening leaves ``room`` m each side of the part's width across the closing line
        (default: the part's own measurement error; fully open when it has none); it must be wider than the part.
        Each open finger (``finger_t`` m thick, default {finger_mm} mm; pads {pad_across_mm} mm either side) is checked against
        the footprints of the other measured objects (or ``others``) that reach above the fingertips: its clearance is
        the gap less that neighbour's own measurement error (or ``margin`` m when given), and must not be negative.
        When a finger is too close the grasp point is shifted along the closing line, keeping the part between the
        fingers.  Each option is dry-run (grasp pose and the approach point above it, where
        the fingertips clear the part's top by its measurement error and the arm's own) for each arm.  z: grasp height (default
        {grasp_below_mm} mm below the top - the pads' reach back towards the wrist -, at least {tips_mm} mm - the fingertips' reach - above what it
        stands on, and never below the lowest height robot.move takes at that pitch).  Returns GraspChoices (a list of GraspChoice, each printed as GraspOption), most clearance first, then fewest steps (at most ``max_options`` when given), those whose
        open fingers leave less room beside the part than its measurement error last, saying so;
        its .notes name the other arm when it is in the way of more."""
        middle = np.asarray(target.center, float)[:2]
        base = float(target.on_z if target.on_z is not None else TABLE_HEIGHT)
        height = float(z) if z is not None else default_grasp_height(float(target.top), base, pitch)  # the floor: pitch only, yaw turns about the vertical
        # its edge may reach shape_mm past the footprint, and the whole of it lie off by its place's error
        own = None if error_m(target) is None else (place_error_m(target) or 0.0) + shape_m(target)
        each_side = own if room is None else float(room)
        thickness = spec.FINGER_THICK_M if finger_t is None else float(finger_t)
        if others is None:
            others = [t for number, t in self._located_by_number().items()
                      if number != getattr(target, "id", None) and not str(getattr(t, "on", "")).startswith("held")]
        # a neighbour counts when the fingertips come down beside it: as high as its top may be (part hidden: top_clear)
        tall = [t for t in others if t.size is not None and t.top is not None
                and max(float(t.top), float(getattr(t, "top_clear", None) or 0.0)) > height - TIPS_BEYOND]
        neighbours, choices, blocked = [Footprint(t) for t in tall], [], Counter()
        above = approach_height(target, height)
        each_way = yaws is None and (target.grip_yaw is None or getattr(target, "round", False))
        turned = []  # a round part's yaws: one is taken per arm

        def gap_for(width):
            return PAD_MOST if each_side is None else min(PAD_MOST, width + 2 * each_side)

        for yaw, width in self._yaws_to_try(target, pitch, yaws):
            gap = gap_for(width)
            if not gap > width:  # the part fits between the pads
                continue
            fingers = _Fingers(middle, pitch, yaw, gap, thickness, neighbours, None if margin is None else float(margin))
            clearance, shift = fingers.best(max(0.0, 0.5 * (gap - width) - (own or 0.0)))
            if clearance < 0.0:
                continue
            x, y = fingers.grasp_point(shift)
            turned.append(((float(x), float(y), height), yaw, opening_for(gap), width, clearance, shift))
        for arm in arms:
            met = Counter() if each_way else blocked
            ways, sifted = self._by_travel(arm, turned, pitch) if each_way else list(turned), not each_way
            while ways:
                xyz, yaw, opening, width, clearance, shift = ways.pop(0)
                reached = self._reach_grasp(arm, xyz, above, pitch, yaw, opening, met, ways=1 if each_way else 2,
                                            count=not (each_way and met))
                if reached is not None:
                    choices.append(GraspChoice(arm, xyz, float(pitch), reached[0], opening, width, clearance, shift, reached[1], above,
                                               0.5 * (gap_for(width) - width), own))
                    if each_way:
                        break
                elif not sifted:
                    ways, sifted = self._on_lines(arm, ways, above, pitch), True
            else:
                if each_way:  # a round part has one grasp per arm
                    blocked.update(met)
        choices.sort(key=lambda c: (c.tight, -c.clearance_m, c.steps or 0))
        notes = [f"the {other} arm, which holds something, is in the way of {count} more" if self.status()[other].holding else
                 f"the {other} arm is in the way of {count} more: robot.go_home('{other}') first, or move it aside"
                 for other, count in blocked.items()]
        return GraspChoices(choices[:None if max_options is None else int(max_options)], notes)

    def _by_travel(self, arm, grasps, pitch) -> list:
        """``grasps`` in order of clearance, then of the joint travel from where the arm stands, each solved once from there (either
        way round: the fingers repeat after half a turn); those without an answer are left out, as in arms/poses.py Offers."""
        ways = [(xyz, yaw + turn, *rest) for xyz, yaw, *rest in grasps for turn in (0.0, 180.0)]
        order = by_travel(arm, self.status()[arm].joints, [(xyz, pitch, yaw, 0.0) for xyz, yaw, *_ in ways])
        return sorted((ways[k] for k in order), key=lambda way: -way[4])

    def _on_lines(self, arm, ways, above, pitch) -> list:
        """The ``ways`` whose grasp and approach point the arm could follow a straight line to (paths.may_reach), with joints for the
        approach point that touch nothing; the dry runs of the others would all be refused."""
        goals = [make_pose(wrist_rotation(pitch, half_turns(yaw), 0.0), (x, y, height)) for (x, y, z), yaw, *_ in ways for height in (above, z)]
        if not goals:
            return []
        model = arm_model(arm)
        near = may_reach(model, self.status()[arm].joints, goals)
        return [way for way, (over, there), approach in zip(ways, near.reshape(-1, 2), goals[::2])
                if over and there and not no_free_joints(model, approach)]

    @staticmethod
    def _yaws_to_try(target, pitch, yaws):
        """(yaw, the part's width across it)."""
        length, width = (float(v) for v in target.size[:2])
        round_part = target.grip_yaw is None or getattr(target, "round", False)
        if yaws is None:
            if round_part:
                return [(float(a), length) for a in np.arange(0.0, 180.0, spec.YAW_GRID_DEG)]
            return [(float(target.grip_yaw), width), (float(target.grip_yaw) + 90.0, length)]
        if round_part:
            return [(float(a), length) for a in yaws]
        narrow = closing_direction(float(target.grip_yaw))
        out = []
        for a in yaws:
            closing = wrist_rotation(pitch, float(a), 0.0)[:2, 1]
            across, along = abs(float(closing @ narrow)), abs(float(closing @ np.array([-narrow[1], narrow[0]])))
            out.append((float(a), width if across >= along else length))  # the closing line is nearer the narrow side
        return out

    def _reach_grasp(self, arm, xyz, above_z, pitch, yaw, opening, blocked, ways=2, count=True) -> tuple[float, int] | None:
        """(yaw, steps to the approach point above it) when the arm, open that far, reaches the grasp and that point (``ways`` 2: either
        way round); else None, counted in
        ``blocked`` under the other arm when it would with that arm at home (asked only with ``count``)."""
        over, in_way = (xyz[0], xyz[1], above_z), ""
        how = {"pitch": pitch, "roll": 0.0, "grip": opening}
        ask = {**how, "brief": True}
        for turned in (half_turns(yaw), half_turns(yaw + 180.0))[:ways]:
            there = self._rehearse(arm, xyz, yaw=turned, **ask)
            if there.reached:
                above = self._rehearse(arm, over, yaw=turned, **ask)
                if above.reached:
                    return turned, int(above.steps)
                if count and self._rehearse(arm, over, yaw=turned, **ask, other_home=True).reached:
                    in_way = self._rehearse(arm, over, yaw=turned, **how).in_way
                break
            if count and self._rehearse(arm, over, yaw=turned, **ask, other_home=True).reached:  # the quicker question first
                in_way = self._rehearse(arm, xyz, yaw=turned, **how).in_way or in_way
        if count and in_way:
            blocked[in_way] += 1
        return None

    @numbered
    def pick(self, arm, target, *, lift=None, option=None):
        """Pick up a measured object with the best list_grasps() grasp for ``arm`` (uses steps): a hand that holds
        something first opens to the option's opening where it is, dropping that part; a hand lower than the approach above the
        part rises straight up to it; then it opens to the option's opening (unless it just did), goes above it with move_around()
        (around measured objects; the fingertips clear the part's top), down, close, and
        say what the close did: held, empty (closed fully: re-measure, the part is not where it was measured) or
        blocked (the fingers did not close), with the closed width next to the part's measured width (compare
        them).  Lifts ``lift`` m (required, yours to give; 0: no lift; left out, ValueError) when held, or as far as the arm goes, saying how far.  One grasp is tried: after an empty close the hand
        goes back up above the part.  Returns PickReport (.ok, .verdict, .width_mm, .expected_mm, .lifted_mm: how far it lifted;
        .ok is True for a held part also when the lift fell short)."""
        if lift is None:
            raise ValueError("pick: give lift, how many metres to lift what it holds (0: none)")
        first_step = self._step_now()
        choices = [option] if option is not None else self.list_grasps(target, arms=(arm,))
        if not choices:
            return PickReport(arm, "not tried", None, None, None, 0, choices.notes or [
                "no grasp clears the neighbours and is reachable: measure the neighbours again, move one, or pass margin=/room=/yaws="])
        choice, notes, most = choices[0], [], 0.0
        fault = self._descend_to(arm, choice)
        if fault:
            return PickReport(arm, "not reached", None, None, choice, self._step_now() - first_step, [fault])
        grip = self.set_gripper(arm, "close")
        verdict = grip_verdict(grip)
        if verdict == "empty":  # nothing between the fingers: back up, clear of the part
            self.move(arm, (*choice.xyz[:2], choice.above_z), pitch=choice.pitch, yaw=choice.yaw, roll=0.0, path="line", contact=True)
        if choice.tight:
            notes.append(choice.room_text())
        if verdict == "held" and lift:
            most, why = self._lifts(arm, float(lift))
            if why:
                top = float(self.hand_pose(arm).at[2]) + most
                notes.append(f"held, but lifted {1000 * most:.0f} of {1000 * float(lift):.0f} mm: straight up from there the grasp point gets to "
                             f"z {top:.3f} at most ({why})")
            if most:
                self.move(arm, by=(0.0, 0.0, most), path="line")
            if self.status()[arm].holding is False:
                verdict = "empty"
                notes.append(f"the gripper reading had dropped to {self.status()[arm].gripper:.3f} after the lift, closed fully")
        return PickReport(arm, verdict, 1000.0 * float(grip.width_m), 1000.0 * choice.width_m, choice, self._step_now() - first_step, notes,
                          1000.0 * most)

    def _lifts(self, arm, lift: float) -> tuple[float, str]:
        """(how much of ``lift`` the hand can rise straight up, why not all of it): by dry runs, to LIFT_BISECT_M."""
        def rise(height, **how):
            return self._rehearse(arm, None, by=(0.0, 0.0, height), path="line", **how)

        whole = rise(lift)
        if whole.reached:
            return lift, ""
        low, high = 0.0, lift
        while high - low > spec.LIFT_BISECT_M:
            middle = 0.5 * (low + high)
            low, high = (middle, high) if rise(middle, brief=True).reached else (low, middle)
        return low, "; ".join(whole.notes)

    def _descend_to(self, arm, choice) -> str:
        """Open, go above the grasp and down to it; what went wrong.  A hand below the approach height first rises straight up to it:
        the direct way there would go through the part."""
        hand = self.hand_pose(arm)
        if hand.holding:  # let go where it is
            self.set_gripper(arm, choice.opening)
        if float(hand.at[2]) < choice.above_z:
            up = (*hand.at[:2], choice.above_z)
            rising = self._rehearse(arm, up, path="line")
            if not rising.reached:
                return "the hand is lower than the approach above the part and cannot rise straight up from there: move it above first"
            if goes_into(rising) is not None:
                return f"the hand is lower than the approach above the part, and straight up from there {entry_words(goes_into(rising))}: move it above first"
            try:
                self.move(arm, up, path="line")
            except MoveBlocked as exc:
                return f"the hand's way up was blocked - {str(exc)[:160]}"
        if not hand.holding:
            self.set_gripper(arm, choice.opening)
        angles = {"pitch": choice.pitch, "yaw": choice.yaw, "roll": 0.0}
        x, y, _ = choice.xyz
        approach = self.move_around(arm, (x, y, choice.above_z), **angles)
        if not approach.ok:
            return "approach failed - " + "; ".join(approach.notes)
        try:
            self.move(arm, choice.xyz, **angles, path="line")
        except MoveBlocked as exc:
            back = self._stop_m(arm)
            if back:
                self.retreat(arm, back)
            return f"the descent was blocked - {str(exc)[:160]}"
        return ""

    def _stop_m(self, arm) -> float:
        """the stop cell's grasp-point equivalent at the hand's pose now (MoveReport.stop_mm of a dry run there: the
        smallest lag, over all directions, at which a joint reaches its torque limit), m; 0 when not known."""
        here = self.move(arm, None, dry_run=True)
        return float(here.stop_mm) / 1000.0 if here.reached else 0.0
