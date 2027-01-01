"""The numbers the system prompt cites, filled in when it is rendered: each comes from a code constant or a derivation from
code constants, never from text.

Template syntax (prompts/<bench>/*.md): ``{{format:name}}`` or ``{{format.digits:name}}``.

* ``name`` is a key of :data:`DERIVED` (values worked out below) or a dotted path into one of :data:`SOURCES`, with ``[i]``
  for an item: ``spec.PAD_AHEAD_M``, ``facts.TABLE.height``, ``lookout.PITCHES[0]``.
* ``format`` (:data:`FORMATS`): ``n`` a plain number, ``m`` metres as a plain number (3 decimals), ``mm`` / ``cm`` metres
  shown in mm (whole) / cm (one decimal, none when it is 0) with the unit, ``deg`` degrees with the sign, ``rad`` radians shown in degrees, ``steps`` a count of steps,
  ``xy`` / ``xyz`` a point, ``text`` a string worked out here.

A placeholder that names nothing, or a format that does not exist, raises PromptError: a prompt never goes out with a gap.
"""

from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import Any, Callable

import numpy as np

from ..arms import judge
from ..arms.kinematics import arm_model
from ..arms.paths import PACE, home_lift, paced_actions
from ..arms.solver import find_joints, improve, lowest_grasp_height
from ..arms.wrist import wrist_rotation
from ..calls.motion_reports import GripReport, MoveReport
from ..calls.software import NATIVE_CALLS
from ..core import scene_facts, spec
from ..core.frames import make_pose
from ..sight import cameras, lookout


class PromptError(ValueError):
    """A placeholder in a prompt template that cannot be filled."""


SOURCES = {"spec": spec, "facts": scene_facts, "cameras": cameras, "lookout": lookout}

# -- derivations ---------------------------------------------------------------------------------------
REACH_ARM = "right"  #: the reach rows are worked out for this arm (the left one is its mirror image)
REACH_PITCHES = (90, 60, 45, 0)  #: the pitches the forward-reach rows show
REACH_HEIGHTS = (0.80, 0.90, 1.00)  #: the grasp-point heights they show
REACH_SIDE_ROWS = (-0.30, -0.15, 0.0)  #: the y of the sideways rows (pointing down, at the lowest height)
REACH_SEEDS_Y = tuple(round(-0.25 + 0.1 * k, 2) for k in range(8))  #: points the walk may start from
REACH_STEP_M = 0.005  #: the walk's step; a row prints the last reached point rounded down to the cm
OPENING_ROWS = (1.0, 0.8, 0.6, 0.5)  #: the openings the pad-gap row shows


def _round_down_cm(value: float) -> float:
    return math.floor(value * 100.0 + 1e-6) / 100.0


def _round_up_cm(value: float) -> float:
    return math.ceil(value * 100.0 - 1e-6) / 100.0


def _walk(model, pitch: float, start, step, q):
    """From a reachable ``start``, the last point in ``step`` increments that the solver still reaches without touching
    the table, each solved from the joints of the one before (the solver behind robot.move)."""
    point, last = np.asarray(start, float), np.asarray(start, float)
    for _ in range(int(2.0 / float(np.linalg.norm(step)))):
        point = point + step
        answer = improve(model, make_pose(wrist_rotation(pitch, 0.0, 0.0), point), q)
        if not answer.usable:
            break
        q, last = answer.q, point.copy()
    return last


@lru_cache(maxsize=1)
def reach_rows() -> dict:
    """(pitch, z) -> farthest y the grasp point reaches with the hand pointing away (+y), or None; and y -> (least x, most
    x) pointing straight down at the lowest height.  From the URDF chain and the solver, for REACH_ARM at its base's x."""
    model = arm_model(REACH_ARM)
    base_x = float(scene_facts.MOUNTS[REACH_ARM][0][0])
    rest = np.zeros(6)
    forward = {}
    for pitch in REACH_PITCHES:
        for z in REACH_HEIGHTS:
            seed = None
            for y in REACH_SEEDS_Y:  # the nearest seed it reaches, then walk on
                answer, _ = find_joints(model, make_pose(wrist_rotation(pitch, 0.0, 0.0), (base_x, y, z)), rest)
                if answer.usable:
                    seed = (y, answer.q)
                    break
            forward[pitch, z] = None if seed is None else _round_down_cm(
                float(_walk(model, pitch, (base_x, seed[0], z), np.array([0.0, REACH_STEP_M, 0.0]), seed[1])[1]))
    sideways, z = {}, REACH_HEIGHTS[0]
    for y in REACH_SIDE_ROWS:
        answer, _ = find_joints(model, make_pose(wrist_rotation(90.0, 0.0, 0.0), (base_x, y, z)), rest)
        if not answer.usable:
            sideways[y] = None
            continue
        ends = [float(_walk(model, 90.0, (base_x, y, z), np.array([sign * REACH_STEP_M, 0.0, 0.0]), answer.q)[0]) for sign in (-1, 1)]
        sideways[y] = (_round_up_cm(ends[0]), _round_down_cm(ends[1]))
    return {"forward": forward, "sideways": sideways, "base_x": base_x}


def _reach_forward_text() -> str:
    rows, lines = reach_rows()["forward"], []
    for pitch in REACH_PITCHES:
        name = {90: "straight down (pitch 90)", 0: "level (pitch 0)"}.get(pitch, f"pitch {pitch}")
        parts = []
        for z in REACH_HEIGHTS:
            y = rows[pitch, z]
            if y is None:
                parts.append(f"out of reach at z {z:.2f}")
            else:  # the first reachable height names the coordinate, the rest give only the numbers
                named = any(rows[pitch, h] is not None for h in REACH_HEIGHTS[:REACH_HEIGHTS.index(z)])
                parts.append(f"{y:.2f} at {z:.2f}" if named else f"as far as y {y:.2f} at z {z:.2f}")
        lines.append(f"- {name} - " + ", ".join(parts) + ";")
    lines[-1] = lines[-1][:-1] + "."
    return "\n".join(lines)


def _reach_sideways_text() -> str:
    rows = reach_rows()["sideways"]
    parts = [f"{rows[y][0]:.2f} to {rows[y][1]:.2f} where y is {y:.2f}" for y in REACH_SIDE_ROWS if rows[y] is not None]
    parts[0] = "from x " + parts[0]
    return ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1]


def _openings_text() -> str:
    return ", ".join(f"g={g:g}: {100 * spec.pad_gap(g, False):.1f} cm" for g in OPENING_ROWS)


def _home_steps() -> int:
    """steps go_home may need from anywhere: the straight rise it makes first when the hand is low (_lift_steps), then every
    joint swings at the one pace, so the widest joint range over the largest joint step, plus the actions to settle at the
    start pose."""
    widest = max(high - low for low, high in scene_facts.JOINT_SPANS)
    return _lift_steps() + math.ceil(widest / spec.SPEED_STEP_RAD) + _settle_steps()


@lru_cache(maxsize=1)
def _lift_steps() -> int:
    """actions of go_home's first rise from low down (operator._lift_before_swing: paths.home_lift, the lowest straight
    rise after which the swing home no longer dips, at the pace of every motion; no settle before the swing): the most over
    the prompt's reach sample points, each pitch of REACH_PITCHES at its lowest grasp height, at y in REACH_SIDE_ROWS, for
    REACH_ARM, going home to the zero joints (the start pose _settle_steps takes)."""
    model, home = arm_model(REACH_ARM), np.zeros(6)
    base_x, most = float(scene_facts.MOUNTS[REACH_ARM][0][0]), 0
    home_z = float(model.grasp_frame(home)[2, 3])
    for pitch in REACH_PITCHES:
        rot = wrist_rotation(float(pitch), 0.0, 0.0)
        for y in REACH_SIDE_ROWS:
            low = make_pose(rot, (base_x, y, lowest_grasp_height(rot)))
            start, _ = find_joints(model, low, home)
            if not start.usable:
                continue
            track, _ = home_lift(model, start.q, home, home_z)
            if track is not None:
                most = max(most, len(paced_actions(track, PACE)))
    return most


def _settle_steps() -> int:
    """the actions a motion settles for at the start pose (core/spec.py settle_limit at that pose's tolerance: the
    saturated drive's worst motion)."""
    return judge.settle_actions(arm_model(REACH_ARM), np.zeros(6))


def _head_tilt_deg() -> float:
    """how far below level the head camera looks: its axis (sight/cameras.py HEAD_AT)."""
    axis = -cameras.HEAD_AT[:3, 2]
    return math.degrees(math.asin(-float(axis[2])))


def _lowest_down_m() -> float:
    """how close the grasp point may come to the table pointing straight down (solver.lowest_grasp_height)."""
    return lowest_grasp_height(wrist_rotation(90.0, 0.0, 0.0)) - scene_facts.TABLE.height


def _pads_at_reading_zero_m() -> float:
    """the pad gap left at reading 0, where the finger joints stop at their lower limit 0: the free pad line at reading 1
    (PAD_FREE intercept + slope = OPEN_GAP_M) less the fingers' whole travel, 2 x FINGER_TRAVEL_M."""
    return spec.PAD_FREE[0] + spec.PAD_FREE[1] - 2.0 * spec.FINGER_TRAVEL_M


def _wrist_turn_deg() -> float:
    """how far the wrist (joint 6) turns either way from its middle (scene_facts.JOINT_SPANS)."""
    low, high = scene_facts.JOINT_SPANS[5]
    return math.degrees((high - low) / 2.0)


# illustrative report lines: the values are made up for the example, the format is the real one (the report classes print them);
# the move is one the right arm reaches in that many steps from its start in the stand-in world, and
# the grip's opening and width are those the test doubles give
def _example_move() -> str:
    return str(MoveReport("right", True, True, (0.413, 0.096, 0.826), (45.0, -65.0, 0.0), (0.413, 0.096, 0.826), (45.0, -65.0, 0.0),
                          err_mm=2.0, err_deg=0.5, steps=20, path="line"))


def _example_grip() -> str:
    return str(GripReport("left", 0.4, 0.0456, True, steps=7, goal=0.0))


DERIVED: dict[str, Callable[[], Any]] = {
    "native_count": lambda: len(NATIVE_CALLS),
    "base_left": lambda: scene_facts.MOUNTS["left"][0][:2],
    "base_right": lambda: scene_facts.MOUNTS["right"][0][:2],
    "head_position": lambda: tuple(cameras.HEAD_AT[:3, 3]),
    "head_tilt_deg": _head_tilt_deg,
    "lowest_down_m": _lowest_down_m,
    "pad_slope_cm": lambda: 100.0 * spec.PAD_FREE[1],
    "pad_zero_cm": lambda: -100.0 * spec.PAD_FREE[0],
    "openings": _openings_text,
    "half_open_m": lambda: spec.OPEN_GAP_M / 2.0,
    "pads_at_reading_zero_m": _pads_at_reading_zero_m,
    "joint_step_deg": lambda: math.degrees(spec.SPEED_STEP_RAD),
    "settle_steps": _settle_steps,
    "grip_most_steps": lambda: spec.GRIP_LIMIT + spec.OPEN_EXTRA_ACTIONS,
    "home_steps": _home_steps,
    "lift_steps": _lift_steps,
    "reach_forward": _reach_forward_text,
    "reach_sideways": _reach_sideways_text,
    "reach_base_x": lambda: reach_rows()["base_x"],
    "wrist_turn_deg": _wrist_turn_deg,
    "lookout_pitches": lambda: ", ".join(str(p) for p in lookout.PITCHES[:-1]) + f" and {lookout.PITCHES[-1]}",
    "example_move": _example_move,
    "example_grip": _example_grip,
}

# -- formats -------------------------------------------------------------------------------------------
def _number(value: float, digits: int | None) -> str:
    value = float(value)
    text = f"{value:g}" if digits is None else f"{value:.{digits}f}"
    return text[1:] if text.startswith("-") and float(text) == 0.0 else text  # never "-0"


def _short(value: float) -> str:
    """One decimal, without a trailing ".0"."""
    text = _number(value, 1)
    return text.removesuffix(".0")


def _steps(value, digits) -> str:
    count = int(value)
    if count != value:
        raise PromptError(f"steps come in whole numbers, so {value} will not do")
    return f"{count} step" + ("" if count == 1 else "s")


def _point(value, digits) -> str:
    return "(" + ", ".join(_number(v, 2 if digits is None else digits) for v in value) + ")"


FORMATS: dict[str, Callable[[Any, int | None], str]] = {
    "n": lambda v, d: _number(v, d),
    "m": lambda v, d: _number(v, 3 if d is None else d),
    "mm": lambda v, d: f"{_number(1000.0 * float(v), 0 if d is None else d)} mm",
    "cm": lambda v, d: f"{_short(100.0 * float(v)) if d is None else _number(100.0 * float(v), d)} cm",
    "deg": lambda v, d: f"{_number(v, 0 if d is None else d)}°",
    "rad": lambda v, d: f"{_number(math.degrees(float(v)), 0 if d is None else d)}°",
    "steps": _steps,
    "xy": _point,
    "xyz": _point,
    "text": lambda v, d: str(v),
}

PLACEHOLDER = re.compile(r"\{\{\s*([a-z]+)(?:\.(\d))?:\s*([A-Za-z_][\w.\[\]]*)\s*\}\}")
_BRACES = re.compile(r"\{\{|\}\}")
_PART = re.compile(r"\.?([A-Za-z_]\w*)|\[(\d+)\]")


def value_of(name: str) -> Any:
    """The value a placeholder names (see the module docstring)."""
    if name in DERIVED:
        return DERIVED[name]()
    head, _, rest = name.partition(".")
    if head not in SOURCES or not rest:
        raise PromptError(f"unknown prompt value {name!r} (not derived here, not in {', '.join(SOURCES)})")
    value, at = SOURCES[head], 0
    for match in _PART.finditer(rest):
        if match.start() != at:
            break
        attribute, index = match.groups()
        try:
            value = getattr(value, attribute) if attribute else value[int(index)]
        except (AttributeError, IndexError, KeyError, TypeError):
            raise PromptError(f"unknown prompt value {name!r}") from None
        at = match.end()
    if at != len(rest):
        raise PromptError(f"the prompt asks for {name!r}, which cannot be read")
    if callable(value) or isinstance(value, type(spec)):
        raise PromptError(f"prompt value {name!r} is not a number")
    return value


def fill(template: str) -> str:
    """The template with every placeholder replaced; anything left in ``{{ }}`` raises PromptError."""

    def one(match: re.Match) -> str:
        kind, digits, name = match.groups()
        if kind not in FORMATS:
            raise PromptError(f"{match.group(0)} uses a format the prompt does not know: {kind!r}")
        return FORMATS[kind](value_of(name), None if digits is None else int(digits))

    text = PLACEHOLDER.sub(one, template)
    left = _BRACES.search(text)
    if left is not None:
        raise PromptError(f"unresolved placeholder near {text[max(0, left.start() - 40):left.start() + 40]!r}")
    return text
