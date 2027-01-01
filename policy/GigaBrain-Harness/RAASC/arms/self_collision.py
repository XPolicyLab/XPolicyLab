"""Self collision in planning: whether an arm at given joint angles would touch itself or the other arm.

The bodies and the pair test are arms/collision_hulls.py (ARX.usd's collision hulls, GJK).  This module decides which
pairs the planner checks, checks them fast, and words the refusals; the solver and the path checks call it through one hook
(arms/solver.py table_conflicts) and the operator through one decorator (arms/operator.py move).

Pairs.  One arm's own: collision_hulls.Hulls.pairs (RoboDojo's x5.py:17 turns self collision on; ARX.usd filters only
the two bodies of each joint; pairs within the hand are rigid to each other for joints 1-6).  Arm against arm: every body
of one against every body of the other.  The two arms are two articulations in one scene (env_cfg/robot/dual_x5.yml,
robot0 and robot1; RoboDojo adds no collision group or filtered pair, robot_manager.py), and PhysX collides bodies of
different articulations whatever their self-collision flag.  RoboDojo's task/RoboDojo/config/_task.yml switches self
collision off for some tasks (robot_self_collision: false, utils/pipeline_utils.py:105); the policy never reads the task's
name (core/observation.py), so the own-arm check stays on there too: it refuses only poses with one link inside another.

Fingers.  In an arm's own pairs a finger is its hull over the whole travel.  Arm against arm it is where the finger is, or, when
the move changes the opening, everywhere between the two openings (operator.finger_span): hands meet to pass an object on.

Clearance.  PhysX pushes two bodies apart only once they are closer than their rest offset, which RoboDojo leaves at 0
(ARX.usd and x5.py set none): a contact is an intersection of the collision hulls.  So hulls must not intersect; no margin
is added.  The check is made at the joint angles that will be commanded.

Speed: a bounding-sphere test over all pairs at once (numpy), world vertices only for pieces that pass it, and for each
pair the last direction that separated it tried first (two support points; joint angles change little between checks).
"""

from __future__ import annotations

import contextlib
import copy
import functools
from contextvars import ContextVar

import numpy as np

from . import collision_hulls as CH
from .kinematics import ArmModel
from ..core import spec

#: the other arm, standing still, while one arm is planned (None: only the arm's own bodies) ...
_BESIDE: ContextVar = ContextVar("self_collision_beside", default=None)
#: arm name -> (least, most) finger joint (m) while one arm is planned; an arm not named: the whole travel ...
_FINGERS: ContextVar = ContextVar("self_collision_fingers", default={})
#: ... and whether the check is on at all
_ON: ContextVar = ContextVar("self_collision_on", default=True)


class Touch(str):
    """A conflict: ``parts`` (e.g. 'link2 and link5 of the left arm') would touch."""

    parts: str
    arms: bool  #: the two arms, not one arm's own links

    def __new__(cls, parts: str, arms: bool = False):
        out = str.__new__(cls, f"{parts} would touch")
        vars(out).update(parts=parts, arms=arms)
        return out


def touch_text(problem: str, where: str) -> str | None:
    """A refusal's words for a self-collision ``problem`` (None for any other problem); ``where``: 'line', 'swing', 'pose'."""
    if not isinstance(problem, Touch):
        return None
    return {"line": f"brings {problem.parts} into contact",
            "swing": f"were the joints swung directly there, {problem.parts} would touch partway",
            "pose": f"this pose is impossible: {problem}"}[where]


class _Layout:
    """The pieces as arrays, and the piece pairs to check (own arm; arm against arm)."""

    def __init__(self, found: CH.Hulls):
        self.found = found
        self.body = np.array([p[0] for p in found.pieces])
        self.frame = np.array([found.frames[b] for b in self.body])
        self.vertices = [p[1] for p in found.pieces]
        self.centre = np.array([p[2] for p in found.pieces])
        self.radius = np.array([p[3] for p in found.pieces])
        allowed = set(found.pairs)
        n = len(found.pieces)
        own = [(i, j) for i in range(n) for j in range(n) if (self.body[i], self.body[j]) in allowed]
        self.own = (np.array([p[0] for p in own]), np.array([p[1] for p in own]))
        every = np.arange(n)
        self.cross = (np.repeat(every, n), np.tile(every, n))
        self.fingers = frozenset(k for k in range(n) if self.body[k] in {f[0] for f in found.fingers})

    def with_fingers(self, span) -> _Layout:
        """The same pieces with each finger covering only finger joints ``span`` (least, most; m)."""
        out = copy.copy(self)
        out.vertices, out.centre, out.radius = list(self.vertices), self.centre.copy(), self.radius.copy()
        for body, vertices, slide in self.found.fingers:
            k = int(np.flatnonzero(self.body == body)[0])
            v = np.concatenate([vertices + slide * at for at in sorted(set(span))])
            out.vertices[k], out.centre[k] = v, (v.min(0) + v.max(0)) / 2.0
            out.radius[k] = np.linalg.norm(v - out.centre[k], axis=1).max()
        return out


@functools.lru_cache(maxsize=2)
def layout(path: str | None = None) -> _Layout:
    hulls = CH.hulls(path)
    return _Layout(hulls)


@functools.lru_cache(maxsize=32)
def _with_fingers(span) -> _Layout:
    return layout().with_fingers(span)


class _Placed:
    """One arm's pieces at one set of joint angles; world vertices made when first needed."""

    def __init__(self, model: ArmModel, q, lay: _Layout):
        self.frames, self.lay = np.stack(CH.frames_of(model, np.asarray(q, float))), lay
        poses = self.frames[lay.frame]
        self.centre = np.einsum("pij,pj->pi", poses[:, :3, :3], lay.centre) + poses[:, :3, 3]
        self._world: dict = {}

    def with_fingers(self, span) -> _Placed:
        """The same arm, its fingers covering only ``span`` (None: the whole travel)."""
        if span is None:
            return self
        out = copy.copy(self)
        out.lay = _with_fingers(span)
        poses = out.frames[out.lay.frame]
        out.centre = np.einsum("pij,pj->pi", poses[:, :3, :3], out.lay.centre) + poses[:, :3, 3]
        out._world = {k: v for k, v in self._world.items() if k not in out.lay.fingers}
        return out

    def world(self, k: int) -> np.ndarray:
        try:
            return self._world[k]
        except KeyError:
            pose = self.frames[self.lay.frame[k]]
            rot, origin = pose[:3, :3], pose[:3, 3]
            made = self._world[k] = self.lay.vertices[k] @ rot.T + origin
            return made


_last_axis: dict = {}  #: (kind, piece, piece) -> a direction that last separated the pair (only a first guess, tested on
#: the hulls as they are now: an opening that has changed since cannot make it wrong)


def _apart(a: np.ndarray, b: np.ndarray, axis: np.ndarray) -> bool:
    """Every point of a is below every point of b along ``axis``: a plane separates them."""
    return float(np.max(a @ axis)) < float(np.min(b @ axis))


def _touching(one: _Placed, two: _Placed, ia: np.ndarray, ib: np.ndarray, kind: str) -> list[tuple[int, int]]:
    near = np.linalg.norm(one.centre[ia] - two.centre[ib], axis=1) <= one.lay.radius[ia] + two.lay.radius[ib]
    found = []
    for i, j in zip(ia[near].tolist(), ib[near].tolist()):
        a, b = one.world(i), two.world(j)
        axis = _last_axis.get((kind, i, j))
        if axis is not None and _apart(a, b, axis):
            continue
        if CH.within(a, b, 0.0):
            found.append((i, j))
            continue
        # a separating direction for next time: from a's support point towards b's along the centre line
        axis = two.centre[j] - one.centre[i]
        if _apart(a, b, axis):
            _last_axis[(kind, i, j)] = axis
    return found


def conflicts(model: ArmModel, q) -> list[Touch]:
    """What would touch at joint angles ``q``: pairs of the arm's own bodies, then (when planned beside it) the arm's
    bodies and the other arm's; one entry per pair of bodies."""
    if not _ON.get():
        return []
    lay = layout()
    names = lay.found.names
    here = _Placed(model, q, lay)
    out, seen = [], set()
    for i, j in _touching(here, here, *lay.own, "own"):
        pair = tuple(sorted((int(lay.body[i]), int(lay.body[j]))))
        if pair not in seen:
            seen.add(pair)
            out.append(Touch(f"the {model.name} arm's own {names[pair[0]]} and {names[pair[1]]}"))
    beside = _BESIDE.get()
    if beside is not None and beside[0].name != model.name:
        other, other_q = beside
        spans = _FINGERS.get()
        there = _Placed(other, other_q, lay).with_fingers(spans.get(other.name))
        for i, j in _touching(here.with_fingers(spans.get(model.name)), there, *lay.cross, "cross"):
            pair = ("x", int(lay.body[i]), int(lay.body[j]))
            if pair not in seen:
                seen.add(pair)
                out.append(Touch(f"the {model.name} arm's {names[pair[1]]} and the {other.name} arm's {names[pair[2]]}", arms=True))
    return out


def is_on() -> bool:
    """True while self-collision checking is enabled."""
    return _ON.get()


def shape_of(model: ArmModel) -> _Layout:
    """An arm's bodies as they count against the other arm: the fingers where they are."""
    span = _FINGERS.get().get(model.name)
    return layout() if span is None else _with_fingers(span)


def beside_now(model: ArmModel) -> _Placed | None:
    """The other arm as it stands while ``model`` is planned (None: not checked)."""
    found = _BESIDE.get()
    if not _ON.get() or found is None or found[0].name == model.name:
        return None
    return _Placed(found[0], found[1], layout()).with_fingers(_FINGERS.get().get(found[0].name))


def standing(model: ArmModel, q) -> np.ndarray:
    """The joints at which ``model`` is taken to stand while the other arm is planned (``q`` when none is set)."""
    found = _BESIDE.get()
    return np.asarray(q, float) if found is None or found[0].name != model.name else found[1]


@contextlib.contextmanager
def _within(var: ContextVar, value):
    """Within: ``var`` holds ``value`` (what it held before comes back on the way out)."""
    token = var.set(value)
    try:
        yield
    finally:
        var.reset(token)


def beside(model: ArmModel, q):
    """Within: arms planned are also checked against ``model`` (the other arm) standing at ``q``."""
    return _within(_BESIDE, (model, np.asarray(q, float).copy()))


def fingers(spans: dict):
    """Within: arm name -> (least, most) finger joint (m) it counts with against the other arm."""
    return _within(_FINGERS, dict(spans))


def finger_key() -> tuple:
    """The finger spans now in use, as part of a cache key."""
    return tuple(sorted(_FINGERS.get().items()))


def finger_joint(opening: float) -> float:
    """finger joint (m) at a true opening 0..1 (core/spec.py GRIPPER_SCALE), within its travel."""
    low, high = spec.GRIPPER_SCALE
    return min(max(low + (high - low) * float(opening), 0.0), spec.FINGER_TRAVEL_M)


def checking(on: bool):
    """Within: the check on or off."""
    return _within(_ON, bool(on))


def other_arm_standing(method):
    """For ArmOperator.move: plan the arm named with the other arm where it now is (``other_home=True``, for a dry run: as if it
    were at its start pose), both hands as far open as they are; ``grip``: the arm's own also as far as it will be."""
    @functools.wraps(method)
    def wrapped(op, arm, *args, other_home=False, **kwargs):
        from . import judge
        try:
            mine = judge.known_arm(arm)
        except Exception:  # noqa: BLE001  the method itself says what is wrong with the name
            return method(op, arm, *args, **kwargs)
        others = [a for a in op.models if a != mine]
        if len(others) != 1:
            return method(op, arm, *args, **kwargs)
        place = op.arms[others[0]].start_q if other_home else op.now.arms[others[0]].joints
        try:
            grip = None if kwargs.get("grip") is None else judge.opening_value(kwargs["grip"])
        except judge.MotionFault:  # likewise
            return method(op, arm, *args, **kwargs)
        spans = {mine: op.finger_span(mine, grip), others[0]: op.finger_span(others[0])}
        with beside(op.models[others[0]], place), fingers(spans):
            return method(op, arm, *args, **kwargs)
    return wrapped
