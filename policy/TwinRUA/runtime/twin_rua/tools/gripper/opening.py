"""Model-facing metric openings over an integration-declared drive calibration."""
import math
import os

from twin_rua.services.environment.contracts import RequestRejected
from twin_rua.services.environment.input_errors import InputRejected

OPENING_ROUNDING_M = 1e-4


def native_opening(opening_m, model):
    if model["kind"] != "affine_pad_gap_v1":
        raise RequestRejected("Unsupported gripper opening calibration")
    if (isinstance(opening_m, bool) or not isinstance(opening_m, (float, int))
            or not math.isfinite(opening_m) or not 0 <= opening_m <= model["max_opening_m"] + OPENING_ROUNDING_M):
        raise RequestRejected(f"Opening must be finite and between 0 and {model['max_opening_m']} meters")
    if opening_m <= model["min_opening_m"]:
        command, effective = model["closed_command"], model["min_opening_m"]
    else:
        effective = min(opening_m, model["max_opening_m"])
        command = (effective - model["command_offset_m"]) / model["command_scale_m"]
    if not 0 <= command <= 1:
        raise RequestRejected("Calibrated opening exceeds native command limits")
    return float(command), {"requested_opening_m": float(opening_m), "effective_target_opening_m": float(effective),
                            "opening_saturated": opening_m != effective}


class JawStop:
    """Count quiet single-step control periods at the closed stop or under steady anti-windup preload."""

    def __init__(self, model, *, target_command=None, target_opening_m=None):
        self.closed = float(model["closed_command"])
        self.stop = float(model["min_opening_m"])
        self.target_command = None if target_command is None else float(target_command)
        self.target_opening_m = None if target_opening_m is None else float(target_opening_m)
        self.quiet = 0
        self.executed = 0
        self.has_applied = False

    def observe(self, previous, current, *, ticks=1):
        gap = _gap(current)
        old = _gap(previous)
        applied = _gap(current, "gripper_applied_target_opening_m")
        old_applied = _gap(previous, "gripper_applied_target_opening_m")
        if self.target_command is None:
            driven = current.gripper_command <= self.closed + 0.01
        else:
            driven = abs(current.gripper_command - self.target_command) <= 0.01
        # Under steady clamp load on wide rigid objects, anti-windup can hold applied target above min_opening.
        self.executed += 1
        if self.has_applied != (applied is not None):
            self.quiet = 0
        self.has_applied = applied is not None
        if self.target_opening_m is None:
            steady = (applied is None or applied <= self.stop + .00015 or (
                gap is not None and old_applied is not None and gap - applied >= OBSTRUCTION_MARGIN_M
                and abs(applied - old_applied) <= .0002 + 1e-12))
        else:
            steady = (applied is None or abs(applied - self.target_opening_m) <= .0005 or (
                gap is not None and old_applied is not None and abs(gap - applied) >= OBSTRUCTION_MARGIN_M
                and abs(applied - old_applied) <= .0002 + 1e-12))
        stable = driven and steady and gap is not None and old is not None and abs(gap - old) <= .0002 + 1e-12
        self.quiet = self.quiet + 1 if stable and ticks == 1 else 0
        return self.settled

    @property
    def settled(self):
        quiet = 2 if self.has_applied else 3
        return self.executed >= quiet + 1 and self.quiet >= quiet

    def annotate(self, report, *, interrupted=False):
        gap = report.get("actual_opening_m")
        settled = self.settled and not interrupted
        report["jaw_velocity_settled"] = settled
        report["grasp_clamped"] = bool(settled and gap is not None and gap > self.stop + 0.00065)


class OpeningTracker:
    """Track a calibrated gap target independently of arm arrival and contact identity."""

    tolerance_m = .002
    progress_m = .0005
    window_steps = 8

    def __init__(self, command, model):
        target = model["command_offset_m"] + model["command_scale_m"] * command
        self.closed = float(model.get("closed_command", 0.))
        self.max_m = model["max_opening_m"]
        self.target_m = max(model["min_opening_m"], min(self.max_m, target))
        self.actual_m = None
        self.errors = []

    def wedged_open(self, start_arm, *, established=False):
        if established and start_arm.gripper_command <= self.closed + .01:
            return False  # Reasserting preload on a wide object requires no additional travel.
        start = _gap(start_arm)
        return (start is not None and start >= .85 * self.max_m and self.actual_m is not None
                and start - self.actual_m + 1e-12 < .0015)

    def update(self, arm, *, advanced=True):
        """Refresh the gap; rejected attempts must pass advanced=False."""
        self.actual_m = _gap(arm)
        if self.actual_m is None:
            self.errors.clear()
        elif advanced:
            self.errors.append(abs(self.actual_m - self.target_m))
            self.errors = self.errors[-self.window_steps:]

    @property
    def reached(self):
        return None if self.actual_m is None else abs(self.actual_m - self.target_m) <= self.tolerance_m

    @property
    def stalled(self):
        return (self.reached is False and len(self.errors) == self.window_steps
                and self.errors[0] - min(self.errors[1:]) <= self.progress_m)

    def feedback(self):
        status = ("unknown" if self.reached is None else "reached" if self.reached
                  else "stalled" if self.stalled else "pending")
        return {"target_opening_m": self.target_m, "actual_opening_m": self.actual_m,
                "opening_error_m": None if self.actual_m is None else abs(self.actual_m - self.target_m),
                "opening_tolerance_m": self.tolerance_m, "opening_reached": self.reached,
                "opening_status": status}


class NormalizedOpeningTracker:
    """Track a 0-1 opening target against the measured 0-1 opening when no metric model exists.

    An environment enables it by declaring ``normalized_opening_tolerance``. Only a reading the
    environment marks with arm metadata ``gripper_opening_measured: true`` counts; any other
    reading stays unknown rather than being judged from the command.
    """

    progress = .01
    window_steps = OpeningTracker.window_steps

    def __init__(self, command, tolerance):
        self.target = float(command)
        self.tolerance = float(tolerance)
        self.actual = None
        self.errors = []

    def update(self, arm, *, advanced=True):
        """Refresh the opening; rejected attempts must pass advanced=False."""
        measured = arm.metadata.get("gripper_opening_measured") is True and math.isfinite(arm.gripper)
        self.actual = float(arm.gripper) if measured else None
        if self.actual is None:
            self.errors.clear()
        elif advanced:
            self.errors.append(abs(self.actual - self.target))
            self.errors = self.errors[-self.window_steps:]

    @property
    def reached(self):
        return None if self.actual is None else abs(self.actual - self.target) <= self.tolerance

    @property
    def stalled(self):
        return (self.reached is False and len(self.errors) == self.window_steps
                and self.errors[0] - min(self.errors[1:]) <= self.progress)

    def feedback(self):
        status = ("unknown" if self.reached is None else "reached" if self.reached
                  else "stalled" if self.stalled else "pending")
        return {"target_opening": self.target, "actual_opening": self.actual,
                "opening_error": None if self.actual is None else round(abs(self.actual - self.target), 4),
                "opening_tolerance": self.tolerance, "opening_basis": "measured_normalized_opening",
                "opening_reached": self.reached, "opening_status": status}


def normalized_opening_tolerance(metadata):
    """The declared tolerance for 0-1 opening checks, or None when the environment declares none."""
    tolerance = metadata.get("normalized_opening_tolerance")
    if tolerance is None:
        return None
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not 0 < tolerance <= .5:
        raise InputRejected("normalized_opening_tolerance must be in (0, 0.5]")
    return float(tolerance)


def opening_tracker(command, arm, metadata):
    """A metric tracker when the arm has a calibration model, else a normalized one when declared."""
    models = metadata.get("gripper_opening_models", {})
    if arm in models:
        return OpeningTracker(command, models[arm])
    tolerance = normalized_opening_tolerance(metadata)
    return None if tolerance is None else NormalizedOpeningTracker(command, tolerance)


# Measured closure outcome (RD_GRIP_REPORT). A gap within this margin of the geometric
# minimum means the fingers met: nothing was between the pads.
EMPTY_MARGIN_M = .002
# Narrow-gap margins for thin objects (RD_THIN_GRIP_FIX): <= 0.5 mm above minimum is
# pad-on-pad empty closure; 0.5..2.5 mm above minimum may retain a thin rigid item.
TRUE_EMPTY_MARGIN_M = .0005
THIN_GAP_MARGIN_M = .0025
# Pads held this far outside the drive's applied target are stopped by an obstruction;
# the same margin the Twin uses to infer contact from gripper state.
OBSTRUCTION_MARGIN_M = .004


def _switch(name):
    value = os.environ.get(name, "0").strip().casefold()
    if value in ("1", "true", "on"):
        return True
    if value in ("0", "false", "off", ""):
        return False
    raise InputRejected(f"{name} must be on or off")


def grip_report_enabled():
    return _switch("RD_GRIP_REPORT")


def thin_grip_fix_enabled():
    return _switch("RD_THIN_GRIP_FIX")


def _gap(arm, key="gripper_opening_m"):
    if key == "gripper_opening_m" and (
        arm.metadata.get("gripper_opening_measured") is False
        or arm.metadata.get("opening_status") == "unknown"
        or arm.metadata.get("gripper_opening_status") == "unknown"
    ):
        return None
    value = arm.metadata.get(key)
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def _obstruction_margin(applied, tracker):
    """While the drive target still slews the pads may trail it; once it has arrived they may not."""
    return tracker.tolerance_m if applied <= tracker.target_m + tracker.tolerance_m else OBSTRUCTION_MARGIN_M


def closure_report(start_arm, end_arm, tracker, model, *, jaw_velocity_settled=None):
    """How a commanded closure ended, from measured pad gaps only.

    ``stopped_on_obstruction``: the pads rest wider than both the commanded gap and the drive's
    applied target (or stopped making progress), so something is between them; it does not say
    what. ``closed_empty``: the pads reached the geometric minimum. ``reached_commanded_gap``:
    a partial closure arrived at its gap. ``not_applied``: neither the pads nor the drive target
    moved. ``still_closing``: none of these yet. Returns None when the command did not narrow
    the gap or no metric calibration exists.
    """
    if not isinstance(tracker, OpeningTracker) or not model:
        return None
    start = _gap(start_arm)
    if start is None or tracker.target_m >= start - tracker.tolerance_m:
        return None
    final, applied = _gap(end_arm), _gap(end_arm, "gripper_applied_target_opening_m")
    minimum = float(model["min_opening_m"])
    thin_fix = thin_grip_fix_enabled()
    deadband = thin_fix and end_arm.metadata.get("gripper_in_close_deadband") is True
    if deadband:
        outcome = "still_closing" if jaw_velocity_settled is False else "thin_gap_retained"
    elif final is None:
        outcome = "unknown"
    elif thin_fix and final <= minimum + TRUE_EMPTY_MARGIN_M:
        outcome = "closed_empty"
    elif thin_fix and final <= minimum + THIN_GAP_MARGIN_M:
        outcome = "still_closing" if jaw_velocity_settled is False else "thin_gap_retained"
    elif not thin_fix and final <= minimum + EMPTY_MARGIN_M:
        outcome = "closed_empty"
    elif abs(final - tracker.target_m) <= tracker.tolerance_m:
        outcome = "reached_commanded_gap"
    elif final >= start - tracker.tolerance_m and (applied is None or applied >= start - tracker.tolerance_m):
        outcome = "not_applied"
    elif final > tracker.target_m + tracker.tolerance_m and (tracker.stalled or (
            applied is not None and final >= applied + _obstruction_margin(applied, tracker))):
        outcome = "still_closing" if jaw_velocity_settled is False else "stopped_on_obstruction"
    else:
        outcome = "still_closing"
    report = {"outcome": outcome, "commanded_gap_m": tracker.target_m, "start_gap_m": start,
              "final_gap_m": final, "min_gap_m": minimum,
              "final_minus_commanded_m": None if final is None else final - tracker.target_m}
    if deadband and outcome == "thin_gap_retained":
        report.update(in_close_deadband=True,
                      deadband_max_gap_m=float(end_arm.metadata.get("gripper_deadband_max_m", minimum + .0016)))
        report["thin_object_note"] = (
            "Public gripper reading reached the 0.0 close deadband (physical pad gap <= 2.4 mm: either closed "
            "empty at 0.8 mm or pinching a <= 2.4 mm thin/compliant item). Check wrist RGB co-motion during "
            "a small lift before treating as empty or transporting. Use visual_audit if possession remains uncertain."
        )
    elif outcome == "thin_gap_retained":
        report["thin_object_note"] = (
            "Pad gap stopped 0.5-2.5 mm above physical minimum; a thin object may be held. "
            "Check wrist RGB co-motion during a small lift before treating as empty."
        )
    if applied is not None:
        report["applied_target_gap_m"] = applied
    return report


def held_check_enabled():
    return _switch("RD_HELD_CHECK")


def _pressed(arm):
    """True when the pads rest wider than the drive's applied target: something holds them apart."""
    gap, applied = _gap(arm), _gap(arm, "gripper_applied_target_opening_m")
    target = _gap(arm, "gripper_target_opening_m")
    if gap is None or applied is None:
        return None
    # A settled drive (applied target at the commanded target) leaves no slew lag to allow for.
    settled = target is not None and abs(applied - target) <= OpeningTracker.progress_m
    return gap > applied + (EMPTY_MARGIN_M if settled else OBSTRUCTION_MARGIN_M)


def _closed_applied_spike(start_arm, end_arm, model):
    """True when a continuously closed-command grip held its pad gap while native applied target stayed/spiked high."""
    if not model:
        return False
    closed = model.get("closed_command")
    minimum = model.get("min_opening_m")
    if (isinstance(closed, bool) or isinstance(minimum, bool)
            or not isinstance(closed, (int, float)) or not isinstance(minimum, (int, float))
            or not (math.isfinite(closed) and math.isfinite(minimum))):
        return False
    cmd_start = getattr(start_arm, "gripper_command", None)
    cmd_end = getattr(end_arm, "gripper_command", None)
    if (isinstance(cmd_start, bool) or isinstance(cmd_end, bool)
            or not isinstance(cmd_start, (int, float)) or not isinstance(cmd_end, (int, float))
            or not (math.isfinite(cmd_start) and math.isfinite(cmd_end))):
        return False
    if cmd_start > float(closed) + 0.01 or cmd_end > float(closed) + 0.01:
        return False
    start_gap, end_gap = _gap(start_arm), _gap(end_arm)
    end_app = _gap(end_arm, "gripper_applied_target_opening_m")
    target = _gap(end_arm, "gripper_target_opening_m")
    if None in (start_gap, end_gap, end_app, target):
        return False
    return (
        target <= float(minimum) + EMPTY_MARGIN_M
        and end_gap <= start_gap + OBSTRUCTION_MARGIN_M
        and end_gap > target + OBSTRUCTION_MARGIN_M
        and end_app > target + OBSTRUCTION_MARGIN_M
    )


def hold_check(arm, uids, start_arm, end_arm, model):
    """Whether measured pad gaps still support a hold the Twin believes in (RD_HELD_CHECK).

    ``collapsed_to_minimum``: the pads met. ``not_pressing``: the pads sit at the drive target,
    so nothing holds them apart. ``narrowed``: still pressed but the gap shrank. ``opened``: the
    gap widened (a release). ``gap_held``: pressed with an unchanged gap. Returns the per-arm
    report and a warning line or None. Evidence only: it never stops or changes an action.
    """
    start, end = _gap(start_arm), _gap(end_arm)
    minimum = float(model["min_opening_m"]) if model else None
    pressed = _pressed(end_arm)
    if pressed is False and _closed_applied_spike(start_arm, end_arm, model):
        pressed = None
    thin_fix = thin_grip_fix_enabled()
    if thin_fix and end_arm.metadata.get("gripper_in_close_deadband") is True:
        deadband_max = float(end_arm.metadata.get("gripper_deadband_max_m", (minimum or .0008) + .0016))
        status = "collapsed_to_minimum" if start is not None and start > deadband_max + .001 else "thin_gap_held"
    elif end is None or minimum is None:
        status = "unknown"
    elif thin_fix and end <= minimum + TRUE_EMPTY_MARGIN_M:
        status = "collapsed_to_minimum"
    elif thin_fix and end <= minimum + THIN_GAP_MARGIN_M and (start is None or end <= start + OBSTRUCTION_MARGIN_M):
        status = "thin_gap_held"
    elif not thin_fix and end <= minimum + EMPTY_MARGIN_M:
        status = "collapsed_to_minimum"
    elif start is not None and end > start + OBSTRUCTION_MARGIN_M:
        status = "opened"
    elif pressed is False:
        status = "not_pressing"
    elif start is not None and end < start - OBSTRUCTION_MARGIN_M:
        status = "narrowed"
    else:
        status = "gap_held"
    report = {"objects": list(uids), "status": status, "start_gap_m": start, "end_gap_m": end,
              "min_gap_m": minimum, "start_pressed": _pressed(start_arm), "end_pressed": pressed}
    names = ", ".join(uids)
    warning = None
    if status == "collapsed_to_minimum":
        warning = (f"Twin lists {names} as held by {arm}, but the {arm} pads closed to their minimum gap: "
                   f"nothing is between them. Re-observe before relying on the hold.")
    elif status == "not_pressing":
        warning = (f"Twin lists {names} as held by {arm}, but the {arm} pads rest at their drive target "
                   f"and press on nothing. Re-observe before relying on the hold.")
    elif status == "narrowed":
        warning = (f"Twin lists {names} as held by {arm}; the {arm} pad gap narrowed during this action, "
                   f"so the object may have slipped or rotated in the grip.")
    return report, warning
