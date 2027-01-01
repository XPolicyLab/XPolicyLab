"""Rules by which a finished motion is judged, and the sentences that say so.

Every number comes from core/spec.py.  These bounds depend on the arm's joint angles and are computed here at run time from
the Jacobian of the grasp point (``J_j``: the grasp point's velocity per unit speed of joint j):

* settled_rad(q)   = STANDS_M / max_j |J_j|             a joint this close to its target moves the grasp point less
                                                              than a settled arm stands off
* free_residual(q) = sum_j |J_j| * settled_rad(q) + REACHED_M  (gravity is off: a free arm that has settled lags its command
                                                              by no more than this; more is BLOCKED)
* stop cell          some joint |command - q| >= STOP_CELL_RAD after settling: that joint's PD torque K dq is at the effort
                                                              limit (100 N m).  Decided in joint space (operator._judge_move).
* stop_cell_m(q, u) = STOP_CELL_RAD / max_j |(J+ u)_j|     its grasp-point equivalent, for reporting (MoveReport.stop_mm):
                                                              the lag along u at which a point force at the grasp point
                                                              (joint errors J^T w / K, i.e. the least-norm J+ lag) saturates a
                                                              joint; without u the smallest over all directions,
                                                              STOP_CELL_RAD / max_j |row j of J+|.  J+ = pinv of the position rows.
* settle_actions(q) = max_j settle_limit(settled_rad(q), I_j(q))  I_j the joint's inertia: the diagonal of the URDF
                                                              mass matrix at q plus the armature (second-order PD response, drive torque and speed clamped)
"""

from __future__ import annotations

import math

import numpy as np

from .kinematics import centre_line, line_gap
from .self_collision import Touch, touch_text
from .obstacles import MeasuredBox
from .wrist import wrist_angles
from ..core import spec
from ..core.scene_facts import SIDES

# arriving
ARRIVED_M, ARRIVED_DEG = spec.ARRIVED_M, spec.ARRIVED_DEG
# what the gripper holds
GRIP_LIMIT = spec.GRIP_LIMIT  #: actions for one opening change
# asking for a pose
SAME_DEG = spec.SAME_DEG

CLOSED = spec.CLOSED  #: an opening goal up to this squeezes


class MotionFault(Exception):
    """Invalid arguments in a motion request (the cell gets a ValueError)."""


class EpisodeEnded(Exception):
    """Raised once the evaluation has finished the episode, whether by success, by running out of steps or by an outside stop."""

    def __init__(self, verdict: dict | None = None):
        self.verdict = verdict if verdict else {}
        Exception.__init__(self, _OVER)


_OVER = "the episode is over"


# -- arguments ---------------------------------------------------------------------------------------
def known_arm(arm) -> str:
    if any(arm == side for side in SIDES):
        return arm
    raise MotionFault(f"the arm name {arm!r} is unknown; the arms are 'left' and 'right'")


def other_side(arm: str) -> str:
    return "left" if arm != "left" else "right"


def three_numbers(value, name: str) -> np.ndarray:
    try:
        out = np.asarray(value, float).reshape(-1)
    except (TypeError, ValueError):
        out = np.empty(0)
    if out.size == 3 and np.isfinite(out).all():
        return out
    raise MotionFault(f"{name} takes x, y and z in metres - give exactly three numbers") from None


_OPENING_WORDS = {"open": 1.0, "opened": 1.0, "close": 0.0, "closed": 0.0, "shut": 0.0}


def opening_value(opening) -> float:
    try:
        value = _OPENING_WORDS[opening.strip().lower()] if isinstance(opening, str) else float(opening)
    except (KeyError, TypeError, ValueError):
        value = None
    if value is None:
        raise MotionFault(f"opening {opening!r} is not understood: use a number from 0 to 1, or the word 'open' or 'close'")
    if 0.0 <= value <= 1.0:
        return value
    raise MotionFault(f"opening={value} is out of bounds: 0 means closed, 1 means open")


def width_opening(gripper, width_m) -> float:
    """The opening (0..1) that leaves the pads ``width_m`` apart, not squeezing (the gripper's gap model solved for the
    reading); from 0 (the pads touch) to the gap fully open, else MotionFault."""
    width = _metres(width_m)
    if 0.0 <= width <= gripper.open_gap_m:
        return min(1.0, max(0.0, float(gripper.reading(width))))
    raise MotionFault(f"width_m={width:g} is out of bounds: it runs from 0 (pads together) to {gripper.open_gap_m:.4f} m (gap fully open)")


def _metres(width_m) -> float:
    """``width_m`` as a float, else MotionFault."""
    try:
        return float(width_m)
    except (TypeError, ValueError):
        raise MotionFault(f"width_m is the gap between the pads in metres, not {width_m!r}") from None


# -- run-time bounds -------------------------------------------------------------------------------
def lever_arms(model, q, distance: float | None = None) -> np.ndarray:
    """|J_j|: how far the point ``distance`` along the wrist (default the grasp point) moves per radian of each joint."""
    q = np.asarray(q, float)
    linear, _ = model.jacobian(q, distance)
    return np.linalg.norm(linear[:3], axis=0)


def settled_rad(model, q) -> float:
    """a joint within this of its target counts as there: STANDS_M over the longest lever."""
    return spec.STANDS_M / max(float(np.max(lever_arms(model, q))), 1e-9)


def free_residual(model, q, distance: float | None = None) -> float:
    """the most a free, settled arm lags its command at the point ``distance`` along the wrist: every joint settled_rad off,
    added up along the levers, plus the solver's position tolerance."""
    levers = lever_arms(model, q, distance)
    return float(np.sum(levers)) * settled_rad(model, q) + spec.REACHED_M


def saturated_joints(command_q, q) -> np.ndarray:
    """the joints whose PD torque K (command - q) is at the effort limit: |command - q| >= STOP_CELL_RAD (settled arm, so the
    torque is what holds it off its command)."""
    lag = np.asarray(command_q, float) - np.asarray(q, float)
    return np.abs(lag) >= spec.STOP_CELL_RAD


def stop_cell_m(model, q, direction=None) -> float:
    """The grasp-point equivalent of the stop cell: the lag along ``direction`` at which the joint errors of a point force at
    the grasp point (J^T w / K with one K for all joints: the least-norm dq = J+ lag) reach STOP_CELL_RAD on some joint.
    Without a direction (or a zero one), the smallest such lag over all directions."""
    jac, _ = model.jacobian(np.asarray(q, float))
    inverse = np.linalg.pinv(jac[:3])  # 6 x 3
    way = None if direction is None else np.asarray(direction, float)
    if way is None or float(np.linalg.norm(way)) < 1e-9:
        per_metre = float(np.max(np.linalg.norm(inverse, axis=1)))
    else:
        per_metre = float(np.max(np.abs(inverse @ (way / np.linalg.norm(way)))))
    return spec.STOP_CELL_RAD / max(per_metre, 1e-12)


def still(trail, model, q) -> bool:
    """the arm moved less than settled_rad on every joint over its last action (its velocity is about zero)."""
    if len(trail) < 2:
        return True
    return float(np.max(np.abs(np.asarray(trail[-1]) - np.asarray(trail[-2])))) < settled_rad(model, q)


def contact_force(model, q, command_q) -> float:
    """Estimated force at the grasp point (N) of a settled arm held off its command: the PD torques K (command - q), each
    clipped to the effort limit, balanced by a wrench at the grasp point (tau = J^T w, least squares)."""
    torque = np.clip(spec.JOINT_STIFFNESS * (np.asarray(command_q, float) - np.asarray(q, float)),
                     -spec.JOINT_EFFORT_LIMIT, spec.JOINT_EFFORT_LIMIT)
    jac, _ = model.jacobian(np.asarray(q, float))
    wrench = np.linalg.lstsq(jac.T, torque, rcond=None)[0]
    return float(np.linalg.norm(wrench[:3]))


def joint_inertias(model, q) -> np.ndarray:
    """each arm joint's inertia (kg m^2): the diagonal of the joint-space mass matrix at ``q`` from the URDF inertials
    (kinematics.inertia_diagonal) plus the actuator's armature (x5.py:44)."""
    armature = spec.JOINT_ARMATURE
    return model.inertia_diagonal(np.asarray(q, float)) + armature


def free_motion(model, q, speed, actions) -> np.ndarray:
    """The joints at the end of each of ``actions`` (joint targets) of a free arm that starts at joints ``q`` turning at ``speed``
    (rad/s): each joint by itself, the drive's response at its inertia at that action's target (core/spec.py implicit_action_map:
    saturated_response's drive, linear below its limits, where a pace up to SLOW_STEP_RAD keeps it).  The coupling between the joints is left out
    (core/spec.py STOP_EXCESS_M allows for it)."""
    q, speed, out = np.array(q, float), np.array(speed, float), []
    for target in actions:
        target = np.asarray(target, float)
        error = q - target
        for j, inertia in enumerate(joint_inertias(model, target)):
            error[j], speed[j] = spec.implicit_action_map(round(float(inertia), 5)) @ np.array([error[j], speed[j]])
        q = target + error
        out.append(q.copy())
    return np.array(out)


def stop_hold(at, command, excess: float, short) -> np.ndarray:
    """The joints contact="stop" holds once it stopped: where the arm is measured (``at``), backed off by the share of its lag
    that a free arm would not have (``excess`` of the lag ``|short|``, contact_excess) along the joints' way to the action sent
    (``command``): the part the contact pushed it in by, linearly."""
    at, command = np.asarray(at, float), np.asarray(command, float)
    lag = float(np.linalg.norm(short))
    share = min(1.0, max(0.0, excess / lag)) if lag > 0.0 else 0.0
    return at - share * (command - at)


def contact_excess(model, command, q, free_q) -> tuple[float, np.ndarray]:
    """How much further the grasp point at joints ``q`` is behind where ``command`` puts it than a free arm's would be (at
    ``free_q``, free_motion), and the way from where it is to its command (m)."""
    aim, at, free = (model.grasp_frame(x)[:3, 3] for x in (command, q, free_q))
    return float(np.linalg.norm(aim - at) - np.linalg.norm(aim - free)), aim - at


def settle_actions(model, q) -> int:
    """actions to wait after the last target for every joint to come within settled_rad: the largest over the joints of
    core/spec.py settle_limit (the saturated second-order response at that joint's inertia at ``q``, worst motion)."""
    tolerance = settled_rad(model, q)
    return max(spec.settle_limit(tolerance, inertia) for inertia in joint_inertias(model, q))


# -- angles ------------------------------------------------------------------------------------------
def printed_angles(rot: np.ndarray) -> tuple:
    """Wrist angles for printing: pitch, yaw and roll as the hand has them, at every pitch (no display fold; only within the
    solver's orientation tolerance of vertical, where yaw and roll are one turn, arms/wrist.py reports it as yaw, roll 0)."""
    pitch, yaw, roll = wrist_angles(rot)
    return pitch, yaw, roll


def tilt_note(carrying: bool, reached: np.ndarray, asked: np.ndarray) -> str:
    """While ``carrying``, how far a held thing leans: the angle (deg) between the world vertical as seen from the hand at
    ``reached`` and at ``asked``, as the note's text; else nothing."""
    if not carrying:
        return ""
    cosine = min(1.0, max(-1.0, float((reached @ asked.T)[2, 2])))
    return f"; the held object ends up tilted by {math.degrees(math.acos(cosine)):.0f}°"


# -- resistance --------------------------------------------------------------------------------------
RESISTANCE_TEXT = {"up": "held up from below", "down": "held down from above", "back": "held back against its direction of travel",
                   "ahead": "shoved forward in the direction it was travelling", "sideways": "pushed sideways"}


def resistance_side(short, move) -> str:
    """Which way an arm was held: the largest of the vertical, along-path and sideways parts of ``short`` (from where it
    stopped to its command); ``move`` (start to target) gives the horizontal path direction."""
    short = np.asarray(short, float)
    if float(np.linalg.norm(short)) < 1e-9:
        return ""
    flat_move = np.asarray(move, float)[:2]
    along_dir = flat_move / np.linalg.norm(flat_move) if float(np.linalg.norm(flat_move)) > 1e-9 else None
    flat = short[:2]
    along = float(flat @ along_dir) if along_dir is not None else 0.0
    sideways = float(np.linalg.norm(flat - along * along_dir)) if along_dir is not None else float(np.linalg.norm(flat))
    parts = {"vertical": abs(float(short[2])), "along": abs(along), "sideways": sideways}
    largest = max(parts, key=parts.get)
    if largest == "vertical":
        return "up" if short[2] < 0 else "down"
    if largest == "along":
        return "back" if along > 0 else "ahead"
    return "sideways"


def other_arm_state(models: dict, arm: str, joints: dict, command: dict) -> tuple[float, float, float]:
    """Three distances in metres: the other arm's largest offset from its command, that arm's free residual, the centre-line gap."""
    other = other_side(arm)
    lines = {side: centre_line(models[side], joints[side]) for side in (arm, other)}
    model = models[other]
    off = np.linalg.norm(lines[other] - centre_line(model, command[other]), axis=1)
    return float(np.max(off)), free_residual(model, joints[other], model.rig.tip_reach), line_gap(lines[arm], lines[other])


def blocked_text(models: dict, arm: str, joints: dict, command: dict, lag: float, head: str | None = None,
                 touch: tuple[MeasuredBox, float] | None = None, way: str = "", held: str = "") -> str:
    """Why an arm lags its command: the other arm (pushed beyond its free residual), else the numbers: the nearest
    measured box and the other arm's distance.  ``held``: added after which way it was held."""
    lead = "".join((head or f"{1000 * lag:.0f} mm of lag between the grasp point and its command",
                    f", {RESISTANCE_TEXT[way]}" if way else "", held))
    off, bound, gap = other_arm_state(models, arm, joints, command)
    other = other_side(arm)
    return lead + (_shoved(other, off) if off > bound else _in_the_way(other, touch, gap, off))


def _shoved(other: str, off: float) -> str:
    return f": the {other} arm is in the way and has been shoved {1000 * off:.0f} mm from its own pose - separate the two arms"


def _in_the_way(other: str, touch, gap: float, off: float) -> str:
    near = "" if touch is None else f"nearest measured object {touch[0].name}, {1000 * touch[1]:.0f} mm from the hand; "
    return (f": blocked by something ({near}the {other} arm is {1000 * gap:.0f} mm away and has strayed "
            f"{1000 * off:.0f} mm from its own pose)")


# -- gripper -----------------------------------------------------------------------------------------
def reading_settled(readings: list[float], goal: float) -> bool:
    """The last two readings are at the goal, or the last three agree."""
    if len(readings) < 2:
        return False
    at_goal = [abs(r - goal) < spec.READING_AT_GOAL for r in readings[-2:]]
    if all(at_goal):
        return True
    return len(readings) >= 3 and all(abs(b - a) < spec.READING_STILL for a, b in zip(readings[-3:-1], readings[-2:]))


def short_open_text(reading: float, goal: float, gap_m: float, held_m: float | None, tips_above_m: float) -> str:
    """An open that stopped short: how far the pads are apart now and were on what they held, and the fingertips' height."""
    held = "" if held_m is None else f", {100 * held_m:.1f} cm apart on what they held"
    return (f"opened only to {reading:.2f} of {goal:.2f}: the pads are about {100 * gap_m:.1f} cm apart{held}; the fingertips are "
            f"{1000 * tips_above_m:.0f} mm above the table top")


# -- unreachable poses -------------------------------------------------------------------------------
def table_answer(best, tried=()):
    """Among answers that get to the pose, one that hits the table or an arm, or else ``best`` if it hits them near the pose;
    otherwise None.  One that only touches (off the table) comes first: when the pose is reached only folded into the arm, the
    refusal names the links, not a table contact of another branch or a miss."""
    blocked = [answer for answer in tried if answer.reached and answer.problems]
    for answer in blocked:
        if all(isinstance(p, Touch) for p in answer.problems):
            return answer
    if blocked:
        return blocked[0]
    return best if best.problems and best.pos_err <= ARRIVED_M else None


def unreachable_text(best, model, goal, tried=()) -> str:
    in_table = table_answer(best, tried)
    if in_table is None:
        return _out_of_reach(best, model, goal)
    first = in_table.problems[0]
    return touch_text(first, "pose") or f"this pose is impossible: it has the {first}"


def _out_of_reach(best, model, goal) -> str:
    away = float(np.linalg.norm(goal[:3, 3][:2] - model.base[:3, 3][:2]))
    return (f"the {model.name} arm cannot get there: the point is {away:.2f} m out from its base, and its nearest pose stays "
            f"{100 * best.pos_err:.0f} cm and {math.degrees(best.rot_err):.0f}° off")


# -- a hand rotation given directly ------------------------------------------------------------------
def _direction(value, name: str) -> np.ndarray:
    out = three_numbers(value, name)
    length = float(np.linalg.norm(out))
    if length > 0.0:
        return out / length
    raise MotionFault(f"{name} has no direction: its three numbers are all zero")


def hand_rotation(R=None, pointing=None, closing=None) -> np.ndarray | None:
    """The hand rotation a request gives instead of pitch/yaw/roll: ``R`` (3x3, columns the pointing direction, the closing
    direction and the third axis, as hand_pose().R), or ``pointing`` and ``closing`` (directions, any length; the third axis
    is pointing x closing).  Without either, the answer is None.  Columns off unit or perpendicular by more than spec.ROTATION_TOL are
    refused; the rest are replaced by the nearest rotation."""
    if R is None and pointing is None and closing is None:
        return None
    if R is not None and (pointing is not None or closing is not None):
        raise MotionFault("R excludes pointing and closing: give the hand's rotation one way only")
    if R is None:
        if pointing is None or closing is None:
            raise MotionFault("pointing and closing go together: the directions the fingers point and close along")
        ahead, across = _direction(pointing, "pointing"), _direction(closing, "closing")
        off = float(ahead @ across)
        if abs(off) > spec.ROTATION_TOL:
            raise MotionFault(f"pointing and closing must be perpendicular; they are {math.degrees(math.acos(max(-1.0, min(1.0, off)))):.1f}° apart")
        across = across - off * ahead
        across = across / np.linalg.norm(across)
        return np.column_stack([ahead, across, np.cross(ahead, across)])
    try:
        rot = np.asarray(R, float)
    except (TypeError, ValueError):
        rot = np.empty(0)
    if rot.shape != (3, 3) or not np.isfinite(rot).all():
        raise MotionFault("R must be a 3x3 rotation matrix (columns: pointing, closing, third axis, as hand_pose().R)")
    gap = float(np.max(np.abs(rot.T @ rot - np.eye(3))))
    if gap > spec.ROTATION_TOL or np.linalg.det(rot) <= 0.0:
        raise MotionFault(f"R must be a rotation matrix: its columns (pointing, closing, third axis = pointing x closing) unit and "
                          f"perpendicular, the third the cross product of the first two; R^T R is {gap:.3g} off the identity")
    left, _, right = np.linalg.svd(rot)
    return left @ right


def past_residual(models: dict, arm: str, joints: dict, command: dict) -> bool:
    """Whether some point of ``arm``'s centre line is farther from where its command puts it than the arm's free residual.
    Asked of the other arm, it tells whether a move pushes that arm (the same rule as BLOCKED), judged on that arm alone."""
    model, now = models[arm], joints[arm]
    off = np.linalg.norm(centre_line(model, now) - centre_line(model, command[arm]), axis=1)
    return float(np.max(off)) > free_residual(model, now, model.rig.tip_reach)
