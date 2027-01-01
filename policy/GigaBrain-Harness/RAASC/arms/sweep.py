"""Where a joint motion first brings the arm into the table, itself or the other arm: found, not sampled.

The motion runs straight in joint space from waypoint to waypoint.  Over a stretch of it no point of the arm moves further than a
bound computed from the joint changes and its distance from each axis, so two bodies further apart than that in the middle of
the stretch stay apart all along it; likewise a body and the table.  A stretch that this does not clear is halved, until nothing
moves further than NEAREST_M in it: a contact it misses is shallower than that.  The bodies and the conflicts are those of
solver.table_conflicts.

What is in contact where the motion starts may part, and only that: all along the motion it overlaps no deeper than there
(to NEAREST_M), and once apart it stays apart.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import collision_hulls as CH, self_collision as SC
from .branches import cross
from .kinematics import ArmModel, advance
from ..core import spec

#: a tenth of the 1 mm print resolution: a contact the sweep misses is shallower than this
NEAREST_M = 0.0001
PIECE_RAD = 0.25  #: a stretch begins with no more joint change than this in all; it decides only how fast the answer is found


@dataclass
class Contact:
    place: float  #: index of the waypoint before it, plus the share of the way to the next
    q: np.ndarray


class _Surroundings:
    """What can meet what, for one arm: its own pairs of bodies, the other arm standing beside it, the table (named, so that a
    stretch looks only at what the stretch it is half of did not clear)."""

    def __init__(self, model: ArmModel):
        self.model, self.lay = model, SC.layout()
        self.other = SC.beside_now(model)
        self.mine = self.lay if self.other is None else SC.shape_of(model)
        frame, count = self.lay.frame, len(self.lay.frame)
        one, two = self.lay.own if SC.is_on() else (np.empty(0, int), np.empty(0, int))
        swap = frame[one] > frame[two]
        self.low, self.high = np.where(swap, two, one), np.where(swap, one, two)  # the second is nearer the hand
        k = np.arange(6)[None, :]
        #: the joints between them move one relative to the other; joint k + 1 carries the bodies of link k + 1 and beyond
        self.between = (k >= frame[self.low][:, None]) & (k < frame[self.high][:, None])
        self.carried = k < frame[:, None]
        every = np.arange(count if self.other is not None else 0)
        self.hand, self.there = np.repeat(every, count), np.tile(np.arange(count), len(every))
        self.all = np.arange(len(self.low)), np.arange(len(self.hand)), (2, 3, 4, 5, 6)
        self.held: dict = {}  #: what has touched since the start -> how far it overlapped there, 0 once apart (table: its lowest point)
        self.axes: dict = {}  #: a direction that last kept a pair apart (a first guess, tested again)


class _At:
    """Arm geometry evaluated for one set of joint angles."""

    def __init__(self, around: _Surroundings, q):
        self.around, self.frames = around, np.stack([around.model.base, *around.model.link_frames(q)])
        self.centre = self.centres(around.lay)
        self._world: dict = {}

    def centres(self, lay) -> np.ndarray:
        poses = self.frames[lay.frame]
        return np.einsum("pij,pj->pi", poses[:, :3, :3], lay.centre) + poses[:, :3, 3]

    def world(self, lay, k: int) -> np.ndarray:
        key = (lay is self.around.lay or k not in lay.fingers, k)
        if key not in self._world:
            pose = self.frames[lay.frame[k]]
            self._world[key] = lay.vertices[k] @ pose[:3, :3].T + pose[:3, 3]
        return self._world[key]

    def pair(self, name):
        """The vertices of a pair of bodies, those of an arm's own seen from the first one."""
        kind, i, j = name
        lay = self.around.lay
        if kind == "cross":
            return self.world(self.around.mine, i), self.around.other.world(j)
        seen = np.linalg.inv(self.frames[lay.frame[i]]) @ self.frames[lay.frame[j]]
        return lay.vertices[i], lay.vertices[j] @ seen[:3, :3].T + seen[:3, 3]

    def points(self, k: int):
        """What the table check looks at on link ``k``: (points, height they must keep)."""
        cell, frame = self.around.model.rig, self.frames[k]
        out = [(CH.frame_vertices(k) @ frame[:3, :3].T + frame[:3, 3], cell.table_z + spec.LINK_MARGIN)]
        if k == 6:
            out.append((advance(frame, cell.tip_reach)[None, :3, 3], cell.table_z + spec.TIP_MARGIN))
        return out


def _meeting(around, name, a, b, most: float) -> str:
    """"" further apart than ``most``; "near"; or "touch"."""
    axis = around.axes.get(name)
    if axis is not None and float((b @ axis).min() - (a @ axis).max()) > most:
        return ""
    axis = CH.apart_along(a, b, most)
    if axis is None:
        return "touch" if CH.within(a, b, 0.0) else "near"
    around.axes[name] = axis
    return ""


def _parting(around, name, places, most: float, whole: float) -> str:
    """_meeting for a pair in contact since the start: "" it overlaps no deeper than there all along the stretch; "near"; or "touch".
    ``places``: the arm at the stretch's middle, start and end; between them an overlap along a fixed direction is off its value at
    the ends by no more than the curve of the motion."""
    middle, start, end = (at.pair(name) for at in places)
    limit, curve = around.held[name] + NEAREST_M, 0.5 * whole * most
    axis = around.axes.get(name)

    def along(pair):
        return float((pair[0] @ axis).max() - (pair[1] @ axis).min())

    if axis is None or max(along(middle), along(start), along(end)) + curve > limit:
        depth, axis = CH.overlap(*middle, 0.1 * NEAREST_M)
        around.axes[name] = axis
        if depth > limit:
            return "touch"
        if max(along(start), along(end)) + curve > limit and most > NEAREST_M:
            return "near"
    if along(end) <= 0.0:
        around.held[name] = 0.0
    return ""


def _parted(around, kind: str, one, two, clear) -> None:
    for name in [name for name in around.held if name[0] == kind]:
        if np.any(clear & (one == name[1]) & (two == name[2])):
            around.held[name] = 0.0


def _touching(around, q) -> dict:
    """What is in contact at ``q`` -> by how much (_Surroundings.held)."""
    at, held = _At(around, q), {}
    for name in _look(around, q, np.zeros(6), around.all)[0]:
        kind, i, j = name
        if kind == "table":
            (x0, x1), (y0, y1) = around.model.rig.table_x, around.model.rig.table_y
            x, y, z = at.points(i)[j][0].T
            held[name] = float(z[(x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)].min())
        else:
            held[name] = CH.overlap(*at.pair(name), 0.1 * NEAREST_M)[0]
    return held


def _look(around: _Surroundings, q, turn, left):
    """One stretch, ``q`` in its middle and ``turn`` half its joint change; of ``left`` (own pairs, pairs with the other arm, links
    over the table) whether something is in contact in the middle, what is, and what may still touch on the stretch."""
    lay, cell, at = around.lay, around.model.rig, _At(around, q)
    own, facing, links = left
    size = np.abs(turn)
    whole = float(size.sum())
    axes = np.stack([at.frames[k + 1, :3, :3] @ joint.axis for k, joint in enumerate(around.model.joints)])
    lever = np.linalg.norm(cross(at.centre[:, None] - at.frames[None, 1:, :3, 3], axes[None]), axis=2) + lay.radius[:, None]
    shift = lever * size / max(1.0 - whole, 0.25)  # levers change on the way by no more than the motion
    total = np.sum(shift * around.carried, axis=1)
    found, own_left, cross_left, links_left = set(), [], [], []
    places = (at, _At(around, q - turn), _At(around, q + turn)) if around.held else ()

    def met(name, one, two, most):
        if name in around.held:
            return _parting(around, name, places, most, whole)
        return _meeting(around, name, one, two, most)

    def settle(name, outcome, most, keep, n):
        if outcome == "touch":
            found.add(name)
        if outcome and (most > NEAREST_M or outcome == "touch"):
            keep.append(n)

    low, high = around.low[own], around.high[own]
    most = np.sum(shift[high] * around.between[own], axis=1)
    apart = np.linalg.norm(at.centre[low] - at.centre[high], axis=1) - lay.radius[low] - lay.radius[high]
    for n in np.flatnonzero(apart <= most):
        i, j = int(low[n]), int(high[n])
        outcome = met(("own", i, j), at.world(lay, i), at.world(lay, j), float(most[n]))
        settle(("own", i, j), outcome, most[n], own_left, own[n])
    _parted(around, "own", low, high, apart > most)
    if len(facing):
        other, mine = around.other, around.mine
        hand, there = around.hand[facing], around.there[facing]
        apart = np.linalg.norm(at.centres(mine)[hand] - other.centre[there], axis=1) - mine.radius[hand] - other.lay.radius[there]
        for n in np.flatnonzero(apart <= total[hand]):
            i, j = int(hand[n]), int(there[n])
            outcome = met(("cross", i, j), at.world(mine, i), other.world(j), float(total[i]))
            settle(("cross", i, j), outcome, total[i], cross_left, facing[n])
        _parted(around, "cross", hand, there, apart > total[hand])
    (x0, x1), (y0, y1) = cell.table_x, cell.table_y
    turns = turn[:, None] * axes
    for k in links:
        bodies = lay.frame == k
        reach = float(total[bodies].max())
        if float((at.centre[bodies, 2] - lay.radius[bodies]).min()) - reach > cell.table_z + max(spec.LINK_MARGIN, spec.TIP_MARGIN):
            continue
        # a point goes down by its speed, and by the curve of its way
        spin, push = turns[:k].sum(0), -cross(turns[:k], at.frames[1:k + 1, :3, 3]).sum(0)
        curve = 0.5 * whole * whole * float(lever[bodies].max()) / max(1.0 - whole, 0.25)
        open_, lowest = False, {}
        for part, (points, limit) in enumerate(at.points(k)):
            x, y, z = points.T
            over = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
            if ("table", k, part) in around.held:
                if not np.any(over & (z < limit)):
                    lowest["table", k, part] = limit
                if around.held["table", k, part] < limit:
                    limit = around.held["table", k, part] - NEAREST_M
            if np.any(over & (z < limit)):
                found.add(("table", k, part))
                open_ = True
                continue
            fall = np.minimum(np.abs(push[2] + spin[0] * y - spin[1] * x) + curve, reach)
            near = (x >= x0 - reach) & (x <= x1 + reach) & (y >= y0 - reach) & (y <= y1 + reach) & (z - fall < limit)
            open_ = open_ or (reach > NEAREST_M and bool(near.any()))
        if open_:
            links_left.append(k)
        else:
            around.held.update(lowest)
    return found, (np.array(own_left, int), np.array(cross_left, int), tuple(links_left))


def first_contact(model: ArmModel, waypoints) -> Contact | None:
    """The first contact on the way along ``waypoints`` (None: none)."""
    points = np.asarray(waypoints, float)
    steps = np.diff(points, axis=0)
    around = _Surroundings(model)
    around.held = _touching(around, points[0])
    # stretches still to look at, the next one last: (leg, from, to) as shares of the leg, and what may touch there
    todo = []
    for k in range(len(steps) - 1, -1, -1):
        pieces = max(1, int(np.ceil(np.abs(steps[k]).sum() / PIECE_RAD)))
        todo += [(k, i / pieces, (i + 1) / pieces, around.all) for i in range(pieces - 1, -1, -1)]
    while todo:
        k, a, b, left = todo.pop()
        middle = 0.5 * (a + b)
        q, turn = points[k] + steps[k] * middle, steps[k] * (0.5 * (b - a))
        found, left = _look(around, q, turn, left)
        if not any(len(part) for part in left):
            continue
        if found and float(np.sum(np.abs(turn))) * (spec.ARM_SPAN_M + spec.TIP_OFFSET) <= NEAREST_M:
            return Contact(k + middle, q)
        todo += [(k, middle, b, left), (k, a, middle, left)]
    return None
