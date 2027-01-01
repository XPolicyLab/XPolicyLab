"""Result types the ``robot.*`` calls return.

They are plain data (they cross between the host and the sandboxed worker, and back when a cell hands
one to a later call: :mod:`hexashell.kernel.wire`) and they print as one compact line or a few: the model
mostly reads what is printed, so the important facts come first and warnings lead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _xyz(v) -> str:
    return "(" + ", ".join(f"{float(a):.3f}" for a in v) + ")"


def _deg(v) -> str:
    v = float(v)
    return f"{v:.0f}" if v != v or v in (float("inf"), float("-inf")) else str(round(v))  # no "-0"


class NotFound(Exception):
    """Raised when a missing measurement's position is used."""


# -- motion ----------------------------------------------------------------------------------------
@dataclass
class Move:
    arm: str
    reached: bool
    moved: bool
    target: tuple[float, float, float]
    target_angles: tuple[float, float, float]
    at: tuple[float, float, float]
    angles: tuple[float, float, float]
    err_mm: float = 0.0
    err_deg: float = 0.0
    steps: int = 0
    path: str = ""
    blocked: bool = False  # the grasp point ended more than 5 mm behind its command
    dropped: bool = False  # what the gripper had caught is gone: it closed fully, on this motion or before it
    lag_mm: float = 0.0  # how far the grasp point ended behind its command
    dry_run: bool = False
    notes: list[str] = field(default_factory=list)
    alternatives: list[str] = field(default_factory=list)
    steps_used: int | None = None
    #: the gap between the pads at the end when the hand holds something (m); None: not holding, or not reported
    #: (the setting held_width, robot/host.py)
    held_m: float | None = None
    #: and that gap when the fingers closed on it, where it has changed since: it turns or slides in them (m)
    held_was: float | None = None
    #: dry runs: the id a reachable dry run is kept under, for a dry run
    #: after it (goto(..., dry_run=this Move)); and whether this one started where an earlier one left the arm
    chain: int | None = None
    after: bool = False
    #: Carry dry runs only. World unit vector at the close that would point down here without slip.
    down_at_grasp: tuple[float, float, float] | None = None
    #: what the hand holds, supposing it has not moved in it since the close: how it is turned there (motion/pose.py: turned),
    #: and where the points named on it are (robot.mark)
    turned: tuple[str, str, str] | None = None
    marks: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    #: the height of the lowest point of the hand and what it holds - there, or for a dry run at the pose it
    #: checks - and what that point belongs to (None: the hand's shape is not known)
    lowest: float | None = None
    lowest_part: str = ""
    #: where that point is on the held Thing: how low the hand itself comes, and with what
    lowest_hand: float | None = None
    lowest_hand_part: str = ""
    #: for a gripper that ends closed fully, what its wrist picture shows between the fingertips: "empty", "something"
    #: or "unclear" (vision/fingertips.py); None: not closed fully, or not looked at (the setting fingertips)
    tips: str | None = None

    @property
    def ok(self) -> bool:
        return self.reached and not self.blocked and not self.dropped

    def __repr__(self) -> str:
        p, y, r = self.angles
        pose = f"{_xyz(self.at)} pitch {_deg(p)} yaw {_deg(y)} roll {_deg(r)}"
        tp, ty, tr = self.target_angles
        goal = f"{_xyz(self.target)} pitch {_deg(tp)} yaw {_deg(ty)} roll {_deg(tr)}"
        low = f"  lowest z {self.lowest:.3f} ({self.lowest_part})" if self.lowest is not None else ""
        if self.lowest_hand is not None:
            low += f", the hand itself {self.lowest_hand:.3f} ({self.lowest_hand_part})"
        left = low + ("" if self.steps_used is None else f"  [{self.steps_used} steps used]")
        if self.held_m is not None:
            was = f" (~{100 * self.held_was:.1f} at the close)" if self.held_was is not None else ""
            left = f"  holding ~{100 * self.held_m:.1f} cm{was}" + left
        elif self.tips == "something":
            left = "  holding something thin" + left
        if self.dry_run:
            head = f"Move {self.arm} (dry run{', continued' if self.after else ''}): " + (
                f"reachable, {self.steps} steps by {self.path}" if self.reached else "NOT reachable"
            )
            lines = [head + f"  target {goal}{low}"]
            if self.down_at_grasp is not None and round(self.down_at_grasp[2], 2) != -1:
                lines.append(f"  with a rigid grip, the direction {_xyz(self.down_at_grasp)} in world xyz"
                             " at the close points DOWN here")
        elif not self.moved:
            lines = [f"Move {self.arm}: NOT executed — target {goal}"]
        elif self.reached and not self.blocked:
            lines = [f"Move {self.arm}: at {pose}  ±{self.err_mm:.0f} mm {self.err_deg:.0f}°  "
                     f"{self.steps} steps ({self.path}){left}"]
        else:
            what = "BLOCKED" if self.blocked else "short of target"
            lines = [f"Move {self.arm}: {what} — at {pose}, {self.err_mm:.0f} mm / {self.err_deg:.0f}° "
                     f"from {goal}  {self.steps} steps{left}"]
        if self.moved or self.dry_run and self.reached:
            lines += self._held()
        lines += [f"  note: {n}" for n in self.notes]
        if self.alternatives:
            lines.append("  reachable instead: " + "; ".join(self.alternatives))
        return "\n".join(lines)

    def _held(self) -> list[str]:
        """How what the hand holds lies there, and where its named points are."""
        lines, would = [], self.dry_run
        if self.turned is not None:
            bottom, top, lid = self.turned
            lines.append(f"  what it holds {'would be' if would else 'is'} turned over: at the bottom the side that faced {bottom} "
                         f"at the close, on top the side that faced {top}; its former top {'would face' if would else 'faces'} {lid}")
        for name, p in self.marks.items():
            up = 100 * (p[2] - self.at[2])
            where = "level with the grasp point" if abs(up) < 0.5 else f"{abs(up):.1f} cm {'above' if up > 0 else 'BELOW'} the grasp point"
            lines.append(f"  '{name}' {'would be ' if would else ''}at {_xyz(p)}, {where}")
        return lines

    __str__ = __repr__


@dataclass
class Marked:
    """robot.mark: points named on what a hand holds, or is to catch."""
    arm: str
    points: dict[str, tuple[float, float, float]]
    held: bool | None  # None: its fingers are closed, and it is not clear whether they hold something thin

    def __repr__(self) -> str:
        if not self.points:
            return f"Marks {self.arm}: none"
        names = ", ".join(f"'{name}' {_xyz(p)}" for name, p in self.points.items())
        where = {True: "on what it holds now", False: "they go with what this hand catches at its next close",
                 None: "on what is between its closed fingers, if anything is"}[self.held]
        return f"Marks {self.arm}: {names} - {where}; its results say where they are"

    __str__ = __repr__


@dataclass
class Reach:
    """robot.reach: the angles an arm reaches a point with, or - pitch and yaw given - the heights it reaches
    with them over that x, y.  ``.ok``: it reaches the point itself; ``.reaches``: every (pitch, yaw, roll) tried
    that does; ``.steepest``: the one of them that points most steeply down (None: none)."""
    arm: str
    xyz: tuple[float, float, float]
    roll: float
    rows: list[tuple[float, list[float], list[float]]]  # per pitch tried: (pitch, the yaws tried, those reached)
    heights: list[tuple[float, float]] | None = None  # (lowest, highest) of each range of z reached
    notes: list[str] = field(default_factory=list)

    @property
    def reaches(self) -> list[tuple[float, float, float]]:
        return [(pitch, yaw, self.roll) for pitch, _, reached in self.rows for yaw in reached]

    @property
    def ok(self) -> bool:
        return bool(self.reaches)

    @property
    def steepest(self) -> tuple[float, float, float] | None:
        return max(self.reaches, key=lambda a: (a[0], -abs(a[1])), default=None)

    def __repr__(self) -> str:
        head = f"Reach {self.arm} {_xyz(self.xyz)}"
        if self.heights is not None:
            pitch, yaws, _ = self.rows[0]
            spans = ", ".join(f"{lo:.3f}" if lo == hi else f"{lo:.3f} to {hi:.3f}" for lo, hi in self.heights)
            lines = [f"{head} pitch {_deg(pitch)} yaw {_deg(yaws[0])} roll {_deg(self.roll)}: "
                     f"{'reachable' if self.ok else 'NOT reachable'}; at this x, y with these angles: z {spans or 'nowhere'}"]
        else:
            lines = [f"{head} at roll {_deg(self.roll)}:"]
            for pitch, tried, reached in self.rows:
                lines.append(f"  pitch {_deg(pitch)}: " + (f"yaw {_runs(tried, reached)}" if reached else "none"))
        return "\n".join(lines + [f"  note: {n}" for n in self.notes])

    __str__ = __repr__


def _runs(tried: list[float], reached: list[float]) -> str:
    """Those of the values tried that were reached, neighbours as one range: '-45 to 30, 75' ('any': all of several)."""
    if len(reached) == len(tried) > 1:
        return "any"
    out, run = [], []
    for value in [*tried, None]:
        if value is not None and value in reached:
            run.append(value)
        elif run:
            out.append(_deg(run[0]) if len(run) == 1 else f"{_deg(run[0])} to {_deg(run[-1])}")
            run = []
    return ", ".join(out)


@dataclass
class Grip:
    arm: str
    opening: float
    width_m: float
    holding: bool | None
    steps: int = 0
    goal: float = 1.0
    steps_used: int | None = None
    notes: list[str] = field(default_factory=list)
    tips: str | None = None  # as Move.tips

    @property
    def ok(self) -> bool:
        """The fingers opened or closed as they were told; whether they caught something is ``holding``."""
        return self.goal > 0.05 or self.holding is not None

    def __repr__(self) -> str:
        left = "" if self.steps_used is None else f"  [{self.steps_used} steps used]"
        if self.goal <= 0.05:
            if self.tips == "something":
                state = "closed fully on something thin (holding: seen between the fingertips in its wrist picture)"
            elif self.holding:
                state = f"closed on something ~{100 * self.width_m:.1f} cm wide (holding)"
            elif self.holding is None:
                state = f"the fingers did not close (still ~{100 * self.width_m:.1f} cm apart)"
            elif self.tips == "empty":
                state = "closed fully, empty (nothing between the fingertips in its wrist picture)"
            else:
                state = "closed fully (nothing between the pads, or something as thin as cloth or paper)"
        else:
            state = f"open {self.opening:.2f} (gap ~{100 * self.width_m:.1f} cm)"
        lines = [f"Grip {self.arm}: {state}  {self.steps} steps{left}"]
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)

    __str__ = __repr__


@dataclass
class Both:
    """robot.both: a motion of each arm in the same steps."""
    left: Move | Grip | PlannedGrip | Homing
    right: Move | Grip | PlannedGrip | Homing
    steps: int = 0  # of the longer one
    steps_used: int | None = None

    @property
    def ok(self) -> bool:
        """Both arms did what they were told (.ok of each)."""
        return self.left.ok and self.right.ok

    def __repr__(self) -> str:
        used = "" if self.steps_used is None else f"  [{self.steps_used} steps used]"
        ran = all(done.moved if isinstance(done, Move) else not getattr(done, "planned", False) for done in (self.left, self.right))
        lines = [f"Both arms: {self.steps} steps{used}" if ran else "Both arms: NOT executed"]
        return "\n".join(lines + ["  " + line for done in (self.left, self.right) for line in repr(done).split("\n")])

    __str__ = __repr__


@dataclass
class Homing:
    arms: dict[str, tuple[float, float]]  # arm -> (distance mm, turn deg) from its start pose
    steps: int = 0
    steps_used: int | None = None
    notes: list[str] = field(default_factory=list)
    dropped: bool = False  # what a gripper had caught is gone: it closed fully, on this motion or before it
    planned: bool = False  # not done: robot.both could not do the other arm's motion

    @property
    def ok(self) -> bool:
        return all(d <= 10.0 and t <= 3.0 for d, t in self.arms.values()) and not self.dropped and not self.planned

    def __repr__(self) -> str:
        if self.planned:
            return "\n".join([f"Home {arm}: can be done" for arm in self.arms] + [f"  note: {n}" for n in self.notes])
        left = "" if self.steps_used is None else f"  [{self.steps_used} steps used]"
        parts = []
        for arm, (d, t) in self.arms.items():
            parts.append(f"{arm} home" if d <= 10.0 and t <= 3.0 else f"{arm} {d:.0f} mm / {t:.0f}° from home")
        lines = ["Home: " + ", ".join(parts) + f"  {self.steps} steps{left}"]
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)

    __str__ = __repr__


@dataclass
class PlannedGrip:
    """robot.gripper(..., dry_run=...): a gripper change planned, not done."""
    arm: str
    opening: float
    steps: int = 0  # what it is counted at (driver.CHAIN_GRIP_STEPS)
    reached: bool = True
    dry_run: bool = True
    chain: int | None = None  # the id it is kept under, for a dry run after it
    after: bool = False  # planned where an earlier dry run left the arm
    ok: bool = True  # as a Move's, so that a chain of dry runs can test every result alike

    @property
    def holding(self) -> bool:
        """A planned close is supposed to catch what is between the fingers."""
        return self.opening <= 0.05

    def __repr__(self) -> str:
        head = f"Grip {self.arm} (dry run{', continued' if self.after else ''}): "
        if self.opening <= 0.05:
            return (head + f"close, about {self.steps} steps - supposed to catch what is between the fingers: "
                    "dry runs after it carry it")
        return head + f"open {self.opening:.2f}, about {self.steps} steps"

    __str__ = __repr__


# -- perception ------------------------------------------------------------------------------------
@dataclass
class Mask:
    """One object outline in one camera picture."""

    id: int
    cam: str
    label: str
    score: float
    pixels: np.ndarray  # bool (H, W)
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 (inclusive)
    centroid: tuple[float, float]  # (x, y)
    area: int
    seq: int = 0  # observation the picture belongs to
    robot_share: float = 0.0  # share of the outline on the robot's own pixels
    prompt: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        x0, y0, x1, y1 = self.box
        cx, cy = self.centroid
        warn = f"  ⚠ {100 * self.robot_share:.0f}% on the robot" if self.robot_share > 0.2 else ""
        return (f"Mask#{self.id} {self.cam} '{self.label}' score {self.score:.2f}  centroid ({cx:.0f}, {cy:.0f})  "
                f"box ({x0}, {y0})-({x1}, {y1})  {self.area} px{warn}")

    __str__ = __repr__


class MaskList(list):
    """A list of masks that prints one per line."""

    def __repr__(self) -> str:
        if not self:
            return "[] (nothing found: name how it looks - colour, shape - or point at it with at=(x, y))"
        return "\n".join(repr(m) for m in self)

    __str__ = __repr__


def mask_items(masks) -> list:
    """What ``look(masks=...)`` was given, as a flat list: one Mask or Thing, or a list, tuple or dict
    of them (a Thing's ``.masks``), nested in any way."""
    if masks is None:
        return []
    if isinstance(masks, dict):
        masks = list(masks.values())
    elif not isinstance(masks, (list, tuple)):
        return [masks]
    out = []
    for item in masks:
        out.extend(mask_items(item) if isinstance(item, (list, tuple, dict)) else [item])
    return out


class Views(dict):
    """A Thing's outlines by camera (cam -> Mask).  Adding two of them, or one and a list, gives a list
    of Masks: ``look(masks=a.masks + b.masks)`` draws both."""

    def __add__(self, other):
        return list(self.values()) + mask_items(other)

    def __radd__(self, other):
        return mask_items(other) + list(self.values())


@dataclass
class Thing:
    """An object measured in 3-D."""

    id: int
    label: str
    found: bool
    center_xyz: tuple[float, float, float] | None = None
    top: float | None = None
    size: tuple[float, float, float] | None = None  # length (long side), width, height (m)
    grip_yaw: float | None = None  # yaw for a top-down grasp closing across the short side (None: round)
    on: str = "table"  # what it rests on: "table", "Thing#2", "held by left", "something at z 0.812"
    on_z: float | None = None
    views: list[str] = field(default_factory=list)
    agree: float | None = None  # two views or more: the share of the outlines (of the worst one) the size and place explain
    err_mm: float | None = None  # one view: how far the centre may be off through the guessed height
    warning: str | None = None
    why_missing: str | None = None
    candidates: list[str] = field(default_factory=list)
    masks: dict[str, Mask] = field(default_factory=Views)
    seq: int = 0
    round: bool = False
    notes: list[str] = field(default_factory=list)
    step: int | None = None  # episode step of the pictures it was measured in

    def __post_init__(self):
        if not isinstance(self.masks, Views):
            self.masks = Views(self.masks or {})

    @property
    def center(self) -> tuple[float, float, float]:
        if not self.found or self.center_xyz is None:
            name = f"Thing#{self.id} '{self.label}'" if self.id else f"'{self.label}'"
            raise NotFound(f"{name} was not found: {self.why_missing or 'no outline'}")
        return self.center_xyz

    @property
    def xyz(self) -> tuple[float, float, float]:
        return self.center

    def __repr__(self) -> str:
        name = f"Thing#{self.id} '{self.label}'" if self.id else f"Thing '{self.label}'"
        if not self.found:
            lines = [f"{name}  NOT FOUND: {self.why_missing or 'no outline'}"]
            lines += [f"  candidate: {c}" for c in self.candidates]
            lines += [f"  note: {n}" for n in self.notes]
            return "\n".join(lines)
        head = name
        if self.warning:
            head += f"  ⚠ {self.warning}"
        size = "×".join(f"{v:.3f}" for v in self.size) if self.size else "?"
        on = self.on if self.on_z is None or self.on == "table" or self.on.startswith(("something", "z ")) \
            else f"{self.on} (z {self.on_z:.3f})"
        shape = " round" if self.round else ""
        yaw = "any" if self.grip_yaw is None else f"{self.grip_yaw:.0f}°"
        sure = f" agree {100 * self.agree:.0f}%" if self.agree is not None \
            else f" ±{self.err_mm:.0f}mm" if self.err_mm is not None else ""
        lines = [f"{head}  center {_xyz(self.center_xyz)}  top {self.top:.3f}  size {size}{shape}  "
                 f"grip_yaw {yaw}  on {on}  {len(self.views)} view{'s' if len(self.views) != 1 else ''}"
                 f" ({', '.join(self.views)}){sure}"]
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)

    __str__ = __repr__


@dataclass
class Spot:
    """A world point recovered from a picture point."""

    xyz: tuple[float, float, float] | None
    cam: str
    px: tuple[float, float]
    source: str
    gap_mm: float | None = None
    angle_deg: float | None = None
    warning: str | None = None
    others: list[str] = field(default_factory=list)
    mm_per_px: float | None = None  # how far one pixel of picking error moves the point

    def __iter__(self):
        if self.xyz is None:
            raise NotFound(f"no world point for {self.cam} {self.px}: {self.warning}")
        return iter(self.xyz)

    def __getitem__(self, i):
        if self.xyz is None:
            raise NotFound(f"no world point for {self.cam} {self.px}: {self.warning}")
        return self.xyz[i]

    def __len__(self):
        return 3

    def __repr__(self) -> str:
        if self.xyz is None:
            return f"Spot {self.cam} ({self.px[0]:.0f}, {self.px[1]:.0f}): NONE — {self.warning}"
        warn = f"  ⚠ {self.warning}" if self.warning else ""
        extra = ""
        if self.gap_mm is not None:
            extra = f"  rays {self.gap_mm:.1f} mm apart, {self.angle_deg:.0f}° between them"
        if self.mm_per_px is not None:
            extra += f"  (~{self.mm_per_px:.1f} mm per pixel)"
        lines = [f"Spot {_xyz(self.xyz)} from {self.cam} ({self.px[0]:.0f}, {self.px[1]:.0f}) on {self.source}{extra}{warn}"]
        lines += [f"  also: {o}" for o in self.others]
        return "\n".join(lines)

    __str__ = __repr__


# -- reading ---------------------------------------------------------------------------------------
@dataclass
class ArmStatus:
    arm: str
    at: tuple[float, float, float]
    angles: tuple[float, float, float]
    gripper: float
    goal: float
    holding: bool | None
    joints: tuple[float, ...]
    home_dist_m: float
    home_turn_deg: float
    #: the gap between the pads when closed on something (m); None: not holding, or not reported (held_width)
    width_m: float | None = None
    thin: bool = False  # closed fully, with something thin seen between the fingertips

    @property
    def xyz(self):
        return self.at

    def __repr__(self) -> str:
        p, y, r = self.angles
        if self.goal <= 0.05:
            grip = ("closed, holding" + (" something thin" if self.thin else f" ~{100 * self.width_m:.1f} cm"
                                         if self.width_m is not None else "")
                    if self.holding else "closed fully (empty, or something thin)"
                    if self.holding is not None else "told to close, but the fingers stayed about fully open")
        else:
            grip = f"open {self.gripper:.2f}"
        home = "home" if self.home_dist_m < 0.01 and self.home_turn_deg < 3 else \
            f"{100 * self.home_dist_m:.0f} cm / {self.home_turn_deg:.0f}° from home"
        return (f"{self.arm}: grasp point {_xyz(self.at)} pitch {_deg(p)} yaw {_deg(y)} roll {_deg(r)}  "
                f"gripper {grip}  ({home})")

    __str__ = __repr__


@dataclass
class Status:
    step: int | None  # the steps used so far
    arms: dict[str, ArmStatus]

    def __getitem__(self, arm: str) -> ArmStatus:
        return self.arms[arm]

    @property
    def left(self) -> ArmStatus:
        return self.arms["left"]

    @property
    def right(self) -> ArmStatus:
        return self.arms["right"]

    def __repr__(self) -> str:
        used = [] if self.step is None else [f"{self.step} steps used"]
        return "\n".join(used + [repr(a) for a in self.arms.values()])

    __str__ = __repr__


@dataclass
class CameraInfo:
    name: str
    width: int
    height: int
    focal_px: float
    center_px: tuple[float, float]
    position: tuple[float, float, float]
    rotation: list[list[float]]  # camera-to-world; the camera looks along its -z, image up is +y
    fy_px: float  # the vertical focal length (the same: square pixels)
    k: list[list[float]]  # the intrinsic matrix

    def __repr__(self) -> str:
        return (f"Camera {self.name}: {self.width}x{self.height}, focal {self.focal_px:.1f} px, "
                f"at {_xyz(self.position)}, looking {_xyz([-v[2] for v in self.rotation])}")

    __str__ = __repr__


@dataclass
class Waited:
    steps: int
    steps_used: int | None = None
    #: simulated seconds of a step in which nothing moves (RoboDojo: 0.04)
    step_s: float = 0.04
    #: how far a hand moved meanwhile (m)
    moved_m: float = 0.0

    def __repr__(self) -> str:
        left = "" if self.steps_used is None else f"  [{self.steps_used} steps used]"
        still = f"the arms moved {1000 * self.moved_m:.0f} mm" if self.moved_m >= 0.001 else "the arms were still already"
        return f"Waited {self.steps} steps ({self.step_s * self.steps:.2f} s): {still}{left}"

    __str__ = __repr__


@dataclass
class Picture:
    """What ``look`` attached to the cell's result."""

    cams: list[str]
    what: str
    notes: list[str] = field(default_factory=list)

    def __repr__(self) -> str:
        lines = [f"[picture attached: {self.what}]"]
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)

    __str__ = __repr__


@dataclass
class TaskInfo:
    instruction: str
    step: int | None  # the steps used so far
    start: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]]
    end_state: str = ""  # the end state in the skill the model wrote from the demonstration

    def __repr__(self) -> str:
        lines = [f"Task: {self.instruction}"]
        if self.step is not None:
            lines.append(f"Steps used: {self.step}")
        for arm, (xyz, ang) in self.start.items():
            lines.append(f"Start pose {arm}: grasp point {_xyz(xyz)} pitch {_deg(ang[0])} yaw {_deg(ang[1])} "
                         f"roll {_deg(ang[2])}")
        if self.end_state:
            lines.append(f"End state in your skill: {self.end_state}")
        return "\n".join(lines)

    __str__ = __repr__


class ThingList(list):
    """Things that print one per line."""

    def __repr__(self) -> str:
        if not self:
            return "[] (nothing measured yet)"
        return "\n".join(repr(t) for t in self)

    __str__ = __repr__
