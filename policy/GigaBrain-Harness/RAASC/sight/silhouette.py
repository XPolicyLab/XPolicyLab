"""Robot self-masking: decide for every pixel of a camera image whether one of the arms covers it.

The arms are drawn from their meshes (RoboDojo's meshes whole, assets/x5, built at start-up by arms/robot_files.py): base and links 1-5 placed by forward kinematics, the hand by the
reported wrist pose.  For a watertight part, the edges where a camera-facing triangle meets a back-facing one form closed loops,
and a pixel counts as covered when these loops wind around its centre.  The housing mesh of the camera has holes, so its convex
hull is filled instead.  Geometry nearer to the camera than a near plane is clipped away.  A wrist camera ignores its own housing,
and any of its own arm that is closer than the housing's front face.

Fingers are drawn at ``openings`` when given, else swept from the reading to RoboDojo's limit further open (the reading is the
command, up to that much ahead of the fingers).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from ..arms import robot_files
from ..arms.kinematics import arm_model
from ..core import spec
from ..core.frames import inverse_pose
from ..core.observation import ArmState
from ..core.scene_facts import SIDES
from .cameras import WRIST_OFFSET, PinholeCamera

#: default widening of the mask: one pixel in every camera (see core/spec.py GROWTH_PX)
GROWTH_PX = {"head": spec.GROWTH_PX, "left_wrist": spec.GROWTH_PX, "right_wrist": spec.GROWTH_PX}
NEAR_M = 0.00125  #: near plane (numeric guard)
#: finger joint (m) at readings 0 and 1: the free pad line less the pads' gap at joint 0 (OPEN_GAP_M - 2 x FINGER_TRAVEL_M),
#: halved: -0.01 + 0.054 x reading; its limits 0..FINGER_TRAVEL_M (URDF:257, :286)
_PADS_AT_ZERO = spec.OPEN_GAP_M - 2.0 * spec.FINGER_TRAVEL_M
FINGER_SPAN = tuple((spec.PAD_FREE[0] + spec.PAD_FREE[1] * g - _PADS_AT_ZERO) / 2.0 for g in (0.0, 1.0))
FINGER_LIMITS = (0.0, spec.FINGER_TRAVEL_M)
GRIP_LEAD = spec.GRIP_LEAD  #: fingers may be so much further open than the reading (0.200, the command clamp)

_GROUP_PARTS = (("base", "base_link link1"), ("upper_arm", "link2"), ("forearm", "link3"), ("wrist", "link4 link5"),
                ("hand", "link6 camera_base camera"), ("fingers", "link7 link8"))
GROUPS = tuple(name for name, _ in _GROUP_PARTS)
_GROUP_OF = {part: i for i, (_, parts) in enumerate(_GROUP_PARTS) for part in parts.split()}
_FINGERS = GROUPS.index("fingers")
#: what a wrist camera never sees of its own arm
_OWN_UNSEEN = ("camera_base", "camera")
#: sides counted at a time (memory per step); any chunk size paints the same pixels
_CHUNK = 6000


@lru_cache(maxsize=1)
def own_near_m() -> float:
    """a wrist camera's near plane for its own arm: how far its housing (the camera_base and camera meshes, placed in the
    link6 frame by the URDF's fixed joints hand_to_camera_mount and camera_joint) reaches in front of the camera's origin
    (WRIST_OFFSET) along its line of sight.  What of its own arm lies nearer is level with or behind the housing's front."""
    into_camera = inverse_pose(WRIST_OFFSET)
    housing = [part.points.astype(float) for part in robot_mesh().parts if part.name in _OWN_UNSEEN]
    return float(max((-(into_camera[2, :3] @ points + into_camera[2, 3])).max() for points in housing))


def part_label(arm_index: int, group: int) -> int:
    return 1 + arm_index * len(GROUPS) + group


_LABEL_TEXT = {part_label(a, g): f"{arm} {name}" for a, arm in enumerate(SIDES) for g, name in enumerate(GROUPS)}


def label_text(value: int) -> str:
    # any other value labels no part
    try:
        return _LABEL_TEXT[int(value)]
    except KeyError:
        return "none"


# -- meshes ------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class _PartName:
    name: str  #: which part: its mesh, the link that carries it, its group, whether it is drawn as a hull
    link: str
    group: int
    as_hull: bool


@dataclass(frozen=True)
class MeshPart(_PartName):
    """A part's name fields (first, from _PartName), then its bounding sphere and triangles."""

    center: np.ndarray  #: the bounding sphere
    radius: float
    points: np.ndarray  #: the triangles: (3, V) float32 in the link frame
    faces: np.ndarray  #: (F, 3)
    corners: tuple  #: the columns of faces
    sides: tuple  #: (start, end, face, neighbour): each side once as it runs in face; neighbour F: none
    normals: np.ndarray  #: which way the triangles face: (F, 3) float32, not unit length
    offsets: np.ndarray  #: normal . first corner


@dataclass(frozen=True)
class RobotMesh:
    parts: tuple[MeshPart, ...]
    finger_frames: dict[str, np.ndarray]  #: link -> joint origin in the wrist frame
    finger_axes: dict[str, np.ndarray]

    def fingers(self):
        """(link, joint origin, sliding axis) of each finger."""
        frames = self.finger_frames
        return [(link, frames[link], self.finger_axes[link]) for link in frames]


def _mesh_part(data, i: int, name: str, points: np.ndarray, faces: np.ndarray, twins: np.ndarray) -> MeshPart:
    first, *others = (points[faces[:, k]] for k in range(3))
    normals = np.cross(others[0] - first, others[1] - first)
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    reach = np.sqrt(((points - center) ** 2).sum(axis=1).max())
    return MeshPart(name=name, link=str(data["part_links"][i]), group=_GROUP_OF[name], as_hull=bool(data["part_kinds"][i] == 1),
                    center=center, radius=float(reach) + 1e-4, points=np.ascontiguousarray(points.T, dtype=np.float32), faces=faces,
                    corners=tuple(np.ascontiguousarray(c) for c in faces.T), sides=_sides_once(faces, twins),
                    normals=np.ascontiguousarray(normals, dtype=np.float32), offsets=np.einsum("ij,ij->i", normals, first).astype(np.float32))


@lru_cache(maxsize=2)
def robot_mesh(path: str | None = None) -> RobotMesh:
    """From assets/x5 (robot_files.robot_model), or from a file of the same arrays at ``path``."""
    data = robot_files.robot_model() if path is None else np.load(path, allow_pickle=False)
    points, faces, twins = data["vertices"].astype(np.float64), data["faces"].astype(np.int64), data["twins"].astype(np.int64)

    def span(kind, i):
        start = int(data[f"{kind}_start"][i])
        return slice(start, start + int(data[f"{kind}_count"][i]))

    names = map(str, data["part_names"])
    parts = tuple(_mesh_part(data, i, name, points[span("vertex", i)], np.ascontiguousarray(faces[span("face", i)]), twins[span("face", i)])
                  for i, name in enumerate(names) if name in _GROUP_OF)
    fingers = [str(n) for n in data["finger_links"]]
    return RobotMesh(parts, dict(zip(fingers, data["finger_origins"])), dict(zip(fingers, data["finger_axes"])))


# -- placing -------------------------------------------------------------------------------------------
def finger_joint(opening: float) -> float:
    joint = _between(*FINGER_SPAN, float(opening))
    return float(np.clip(joint, *FINGER_LIMITS))


def link_frames(arm: str, state: ArmState, opening: float | None = None) -> dict[str, np.ndarray]:
    """Map each link name of one arm to its 4x4 pose in world coordinates (fingers at ``opening``, else at the reading's gripper)."""
    model = arm_model(arm)
    joints, wrist = np.asarray(state.joints, float).reshape(-1)[:6], np.asarray(state.flange, float)
    grip = float(state.gripper if opening is None else opening)
    if not (np.isfinite(joints).all() and np.isfinite(wrist).all() and np.isfinite(grip)):
        raise ValueError(f"NaN or infinite numbers in the {arm} arm reading")
    # links 1-5 from the joints (forward kinematics from scene_facts.MOUNTS, dual_x5.yml); the hand from the reported wrist pose
    links = model.link_frames(joints)[:5]
    poses = {"base_link": model.base, **{f"link{k}": frame for k, frame in enumerate(links, 1)}, "link6": wrist}
    mesh, travel = robot_mesh(), finger_joint(grip)
    for link, origin, axis in mesh.fingers():
        slide = np.eye(4)
        slide[:3, 3] = axis * travel
        poses[link] = wrist @ origin @ slide
    return poses


def finger_moves(arm: str, state: ArmState) -> dict[str, np.ndarray]:
    """How far each finger link travels in the world when the gripper goes from its reading to GRIP_LEAD more open; empty
    when there is no room left to open."""
    travel, moves = _lead_travel(float(state.gripper)), {}
    if travel > 1e-6:
        mesh, wrist = robot_mesh(), np.asarray(state.flange, float)
        for link, origin, axis in mesh.fingers():
            moves[link] = (wrist @ origin)[:3, :3] @ axis * travel
    return moves


_placed: dict = {}


def _placing(arm: str, state: ArmState, opening: float | None) -> tuple[dict, dict]:
    """Cached pair of link poses and finger travel per arm reading (all cameras ask for the same; at most 16 kept)."""
    key = _reading_key(arm, state, opening)
    if key in _placed:
        return _placed[key]
    frames, moves = link_frames(arm, state, opening), {} if opening is not None else finger_moves(arm, state)
    if len(_placed) >= 16:
        _placed.clear()
    _placed[key] = placed = frames, moves
    return placed


# -- filling -------------------------------------------------------------------------------------------
class _Winding:
    """Counts how often closed chains of sides wind around the pixels of a region (columns from x0, rows from y0)."""

    _scratch = threading.local()

    def __init__(self, x0: int, y0: int, width: int, height: int):
        self.x0, self.y0, self.width, self.height = x0, y0, width, height
        size = height * (width + 1)
        held = getattr(self._scratch, "arrays", None)
        if held is None or held[0].size < size:  # kept per thread: big fresh arrays are slow to touch
            held = self._scratch.arrays = tuple(np.zeros(size, np.int16) for _ in range(2))
        self._turns, self._sums = (a[:size] for a in held)
        self._turns[:] = 0
        # the same two buffers seen as rows of width + 1 (the last column takes turns right of every pixel)
        self._grid_turns, self._running = (a.reshape(height, width + 1) for a in (self._turns, self._sums))

    def add(self, sides) -> None:
        for k in range(0, len(sides[0]), _CHUNK):
            self.add_chunk([column[k:k + _CHUNK] for column in sides])

    @classmethod
    def over(cls, box: tuple) -> "_Winding":
        x0, y0, x1, y1 = box
        return cls(x0, y0, x1 - x0, y1 - y0)

    def add_chunk(self, sides) -> None:
        """Where a side crosses a row of pixel centres: +1 (down the picture) or -1 at the first centre right of it."""
        xa, ya, xb, yb = sides
        top, last = _row_range(ya, yb, self.y0, self.height)
        crossing = np.flatnonzero(last >= top)
        if crossing.size:
            top = top[crossing].astype(np.intp)
            side, row = _rows_of(top, last[crossing].astype(np.intp) - top + 1)
            ends = [column[crossing] for column in (xa, ya, xb, yb)]
            column = np.clip(np.ceil(self._crossing_x(*ends, side, row)), 0, self.width).astype(np.intp)
            np.add.at(self._turns, row * (self.width + 1) + column, _turn(ends[1], ends[3])[side])

    def _crossing_x(self, xa, ya, xb, yb, side: np.ndarray, row: np.ndarray) -> np.ndarray:
        # from the side's middle: a side and its reverse then cross each row at the same x
        middle_x, middle_y, slope = (xa + xb) * 0.5 - self.x0, (ya + yb) * 0.5 - self.y0, (xb - xa) / (yb - ya)
        return middle_x[side] + (row.astype(middle_x.dtype) - middle_y[side]) * slope[side]

    def inside(self, out: np.ndarray) -> None:
        running = self._running
        self._grid_turns.cumsum(axis=1, dtype=np.int16, out=running)
        out[...] = running[:, :-1] != 0


def _fill_polygon(image: np.ndarray, polygon: np.ndarray, value: int) -> None:
    corners = np.round(polygon * 16).astype(np.int32)
    cv2.fillConvexPoly(img=image, points=corners, color=value, lineType=cv2.LINE_8, shift=4)


# -- seen parts ----------------------------------------------------------------------------------------
@dataclass
class _Seen:
    """A part on the picture: outline sides (xa, ya, xb, yb), or a convex polygon."""

    arm: int
    group: int
    depth: float  #: of its centre (m)
    box: tuple  #: (x0, y0, x1, y1), ends excluded
    sides: tuple | None = None
    polygon: np.ndarray | None = None

    @property
    def label(self) -> int:
        return part_label(self.arm, self.group)


def _pixel_box(xs: np.ndarray, ys: np.ndarray, width: int, height: int) -> tuple | None:
    low = [max(int(np.floor(v.min())), 0) for v in (xs, ys)]
    high = [min(int(np.ceil(v.max())) + 1, limit) for v, limit in ((xs, width), (ys, height))]
    return None if any(end <= start for start, end in zip(low, high)) else (*low, *high)


def _around(boxes) -> tuple | None:
    if not boxes:
        return None
    lefts, uppers, rights, lowers = zip(*boxes)
    return min(lefts), min(uppers), max(rights), max(lowers)


def _cut_at(near: float, triangles: np.ndarray) -> np.ndarray:
    """Clip camera-frame triangles (N, 3, 3) to depths beyond ``near``.  Every resulting piece keeps the winding order of its
    source triangle."""
    ahead = -triangles[:, :, 2] > near
    count = ahead.sum(axis=1)
    pieces = [triangles[count == 3]]
    for kept in (1, 2):
        chosen = count == kept
        if chosen.any():
            pieces += _cut_pieces(near, triangles[chosen], ahead[chosen], kept)
    return np.concatenate(pieces)


def _to_pixels(cam: PinholeCamera, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project camera-frame points shaped (3, ...) that lie ahead of the lens, computing in the points' own dtype."""
    kind = points.dtype.type
    focal, cx, cy = kind(cam.focal), kind(cam.cx), kind(cam.cy)
    x, y, z = points[0], points[1], points[2]
    per_depth = focal / -z
    return x * per_depth + cx, cy - y * per_depth


@dataclass(eq=False)
class _Outliner:
    """Outline sides of closed parts for one camera and near plane."""

    cam: PinholeCamera
    near: float

    def _once(self, part: MeshPart, points: np.ndarray, eye: np.ndarray, whole: bool):
        """Return the silhouette edges of ``part`` as four coordinate columns, viewed from ``eye`` given in part
        coordinates.  Also return what a sweep needs: pixel coordinates, the corner indices of each edge, and the flags of
        points ahead of the near plane (None when everything is ahead)."""
        facing = part.normals @ eye.astype(np.float32) > part.offsets
        ahead, pieces, visible = (None, None, points) if whole else self._near_cut(part, points, facing)
        u, v = _to_pixels(self.cam, visible)
        first, second = _rim(part.sides, facing)
        columns = [[u[first]], [v[first]], [u[second]], [v[second]]]
        for more in self._piece_sides(pieces) if pieces is not None and len(pieces) else ():
            self._extend(columns, more)
        return columns, (u, v, first, second, ahead)

    def _near_cut(self, part: MeshPart, points: np.ndarray, facing: np.ndarray) -> tuple:
        # a face with a corner behind the near plane does not face the camera (``facing`` is updated in place); the faces
        # partly ahead are cut there; the points behind are moved to depth 1 so that they project to finite pixels
        ahead = -points[2] > self.near
        one, two, three = (ahead[c] for c in part.corners)
        whole = one & two & three
        partly = (one | two | three) & ~whole
        facing &= whole
        visible = np.where(ahead, points, np.float32(-1.0))
        return ahead, _cut_at(self.near, points.T[part.faces[partly]]) if partly.any() else None, visible

    def _piece_sides(self, pieces: np.ndarray) -> list[tuple]:
        # the sides of the cut pieces that face the camera, as (xa, ya, xb, yb)
        px, py = _to_pixels(self.cam, pieces.transpose(2, 0, 1))
        area = (px[:, 1] - px[:, 0]) * (py[:, 2] - py[:, 0]) - (px[:, 2] - px[:, 0]) * (py[:, 1] - py[:, 0])
        px, py = px[area < 0], py[area < 0]
        return [(px[:, k], py[:, k], px[:, j], py[:, j]) for k, j in ((0, 1), (1, 2), (2, 0))]

    @staticmethod
    def _extend(columns, more) -> None:
        for column, extra in zip(columns, more):
            column.append(extra)

    def sides(self, part: MeshPart, rot: np.ndarray, shift: np.ndarray, whole: bool, move: np.ndarray | None) -> tuple | None:
        """Silhouette edges of a part posed in the camera frame by ``rot``, ``shift``; with ``move``, of all it covers sliding so."""
        points = rot.astype(np.float32) @ part.points + shift.astype(np.float32)[:, None]
        columns, view = self._once(part, points, -rot.T @ shift, whole)
        if move is not None:
            self._add_moved(columns, view, part, points + move.astype(np.float32)[:, None], -rot.T @ (shift + move), whole)
        joined = tuple(np.concatenate(c) for c in columns)
        return joined if len(joined[0]) else None

    def _add_moved(self, columns, view: tuple, part: MeshPart, moved: np.ndarray, eye: np.ndarray, whole: bool) -> None:
        # the outline at the end of the move, and what each outline side sweeps on the way there
        u, v, first, second, ahead = view
        others, (u2, v2, _, _, ahead2) = self._once(part, moved, eye, whole)
        for column, extra in zip(columns, others):
            column.extend(extra)
        if ahead is not None:  # only sides ahead of the near plane at both ends of the move
            both = np.flatnonzero(ahead[first] & ahead[second] & ahead2[first] & ahead2[second])
            first, second = first[both], second[both]
        self._sweep(columns, [(u[i], v[i]) for i in (first, second)] + [(u2[i], v2[i]) for i in (second, first)])

    def _sweep(self, columns, quad) -> None:
        """What each outline side sweeps: the quads' sides, turned like the outline."""
        ring = list(zip(quad, quad[1:] + quad[:1]))
        twice_area = sum(a[0] * b[1] - b[0] * a[1] for a, b in ring)
        flip = twice_area > 0
        for (xa, ya), (xb, yb) in ring:
            self._extend(columns, (np.where(flip, xb, xa), np.where(flip, yb, ya), np.where(flip, xa, xb), np.where(flip, ya, yb)))

    def polygon(self, points: np.ndarray) -> np.ndarray | None:
        """Clip the camera-frame points (3, P) at the near plane and return the convex hull of their pixels, shape (K, 2)."""
        depth = -points[2]
        ahead = depth > self.near
        if not ahead.any():
            return None
        corners = points[:, ahead]
        if not ahead.all():
            corners = np.concatenate([corners, _plane_crossings(points, depth, ahead, self.near)], axis=1)
        pixels = np.stack(_to_pixels(self.cam, corners), axis=1)
        return cv2.convexHull(pixels.astype(np.float32)).reshape(-1, 2)


def _view_planes(cam: PinholeCamera, pad: float) -> np.ndarray:
    """Unit normals of the viewing pyramid's four sides, ``pad`` pixels wider each way; p is within when all normals . p >= 0."""
    f = cam.focal
    (left, right), (upper, lower) = (_reaches(middle, size, pad) for middle, size in ((cam.cx, cam.width), (cam.cy, cam.height)))
    planes = np.array([[f, 0.0, -left], [-f, 0.0, -right], [0.0, -f, -upper], [0.0, f, -lower]])
    return planes / np.linalg.norm(planes, axis=1, keepdims=True)


#: the arm that carries a camera, by the camera's name (any other name: the head, carried by none)
_CARRIED = {name: arm for arm in SIDES for name in (f"{arm}_wrist", f"cam_{arm}_wrist", f"wrist_{arm[0]}")}


def _seen_parts(cam: PinholeCamera, arms: dict[str, ArmState], openings: dict[str, float] | None, groups=None, pad: float = 16.0) -> list[_Seen]:
    into_camera, planes, own = inverse_pose(np.asarray(cam.pose, float)), _view_planes(cam, pad), _CARRIED.get(cam.name)
    seen = []
    for index, arm in enumerate(SIDES):
        state = (arms or {}).get(arm)
        if state is None:
            continue
        frames, moves = _placing(arm, state, None if openings is None else openings.get(arm))
        outliner = _Outliner(cam, own_near_m() if arm == own else NEAR_M)
        for part in robot_mesh().parts:
            if (groups is None or part.group in groups) and not (arm == own and part.name in _OWN_UNSEEN):
                found = _see(outliner, part, into_camera, frames[part.link], moves.get(part.link), planes, index)
                if found is not None:
                    seen.append(found)
    return seen


def _see(outliner: _Outliner, part: MeshPart, into_camera, frame, move, planes, arm: int) -> _Seen | None:
    cam, near = outliner.cam, outliner.near
    place = into_camera @ frame
    rot, shift = place[:3, :3], place[:3, 3]
    center, radius = rot @ part.center + shift, part.radius
    if move is not None:
        move = into_camera[:3, :3] @ move
        center = center + move / 2
        radius += float(np.linalg.norm(move)) / 2
    depth = -center[2]
    if depth + radius <= near or (planes @ center < -radius).any():
        return None
    found = _Seen(arm, part.group, float(depth), ())
    if part.as_hull:
        found.polygon = outliner.polygon(rot.astype(np.float32) @ part.points + shift.astype(np.float32)[:, None])
        extent = None if found.polygon is None else found.polygon.T
    else:
        found.sides = outliner.sides(part, rot, shift, depth - radius > near, move)
        extent = None if found.sides is None else found.sides[:2]  # every corner of the chains starts a side
    found.box = None if extent is None else _pixel_box(*extent, cam.width, cam.height)
    return found if found.box is not None else None


def _painted(seen: list[_Seen], cam: PinholeCamera) -> tuple[np.ndarray, tuple | None]:
    """(bool picture of everything seen, its bounds)."""
    mask = np.zeros((cam.height, cam.width), bool)
    chains = [s for s in seen if s.sides is not None]
    box = _around([s.box for s in chains])
    if box is not None:
        winding = _Winding.over(box)
        for sides in _batches([s.sides for s in chains]):
            winding.add_chunk(sides)
        winding.inside(_within(mask, box))
    for polygon in (s.polygon for s in seen if s.polygon is not None):
        _fill_polygon(mask.view(np.uint8), polygon, 1)
    return mask, _around([s.box for s in seen])


def _batches(all_sides: list):
    # the sides of consecutive parts joined, at least _CHUNK of them at a time (the rest at the end)
    waiting, count = [], 0
    for k, sides in enumerate(all_sides, 1):
        waiting.append(sides)
        count += len(sides[0])
        if count >= _CHUNK or k == len(all_sides):
            yield [np.concatenate(c) for c in zip(*waiting)]
            waiting, count = [], 0


def _within(image: np.ndarray, box: tuple) -> np.ndarray:
    x0, y0, x1, y1 = box
    return image[y0:y1, x0:x1]


@lru_cache(maxsize=16)
def _disc(radius: int) -> np.ndarray:
    size = (2 * radius + 1,) * 2
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, size)


def _grow(image: np.ndarray, by: int, box: tuple | None) -> np.ndarray:
    """Widen the marked pixels of ``image`` with a round kernel, working only near ``box``, and write the result back in
    place."""
    if by > 0 and box is not None:
        near = _widened(box, by, image.shape)
        part = np.ascontiguousarray(image[near])
        image[near] = cv2.dilate(part.view(np.uint8), _disc(by)).view(image.dtype)
    return image


def _widened(box: tuple, by: int, shape: tuple) -> tuple[slice, slice]:
    # the rows, then the columns, within ``by`` of ``box`` and inside a picture of ``shape``
    h, w = shape
    return slice(max(box[1] - by, 0), min(box[3] + by, h)), slice(max(box[0] - by, 0), min(box[2] + by, w))


def usual_growth(cam: PinholeCamera) -> int:
    return GROWTH_PX.get(cam.name, GROWTH_PX["left_wrist" if _CARRIED.get(cam.name) else "head"])


def _growth_px(cam: PinholeCamera, growth: int | None) -> int:
    # the widening asked for, never negative; the camera's usual one when none is
    return usual_growth(cam) if growth is None else max(0, int(growth))


def _mask(cam, arms, openings, growth, groups=None) -> np.ndarray:
    px = _growth_px(cam, growth)
    seen = _seen_parts(cam, arms, openings, groups, pad=px + 2.0)
    mask, box = _painted(seen, cam)
    return _grow(mask, by=px, box=box)


def _ray_depths(triangles: np.ndarray, rays: np.ndarray, near: float) -> np.ndarray:
    """Per ray (R, 3) from the camera's origin, in camera axes with z = -1, the depth of the nearest triangle (N, 3, 3) it meets
    beyond depth ``near`` (Moller-Trumbore; inf: none)."""
    first, one, two = triangles[:, 0], triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    across = np.cross(rays[:, None, :], two[None])
    det = np.einsum("nk,rnk->rn", one, across)
    with np.errstate(divide="ignore", invalid="ignore"):
        inverse = 1.0 / det
        u = np.einsum("nk,rnk->rn", -first, across) * inverse
        turned = np.cross(-first, one)
        v = np.einsum("rk,nk->rn", rays, turned) * inverse
        depth = np.einsum("nk,nk->n", two, turned)[None] * inverse
    met = (det != 0) & (u >= 0) & (v >= 0) & (u + v <= 1) & (depth > near)
    return np.where(met, depth, np.inf).min(axis=1, initial=np.inf)


def arm_before(cam: PinholeCamera, arms: dict[str, ArmState], openings: dict[str, float] | None, point, *,
               growth: int | None = None) -> str | None:
    """Which arm, if any, covers the world position ``point`` from the viewpoint of ``cam``.  Its pixel must be on the robot's part labels
    widened by ``growth`` (default: the camera's; as Lookout.covered_pixel looks up a pixel), and the arm's surface must be
    nearer than the point along the rays through that pixel and the pixels within ``growth`` of it (the widening's disc): the
    nearest surface the meshes meet there, cut at the same near planes as the mask; so a point within ``growth`` pixels of an
    arm's edge counts as hidden.  The fingers are taken at their opening, without the GRIP_LEAD sweep the mask adds: near the
    fingers (above all in their own wrist picture) None does not promise the point shows."""
    return arms_before(cam, arms, openings, [point], growth=growth)[0]


def arms_before(cam: PinholeCamera, arms: dict[str, ArmState], openings: dict[str, float] | None, points, *,
                growth: int | None = None) -> list[str | None]:
    """arm_before for each of several world points, the part labels drawn once (when a point falls in the picture) and the arm
    surfaces placed once for all of them."""
    growth = _growth_px(cam, growth)
    labels, surfaces, out = None, None, []
    for point in points:
        pixels, depth = cam.project(point)
        x, y, far = float(pixels[0, 0]), float(pixels[0, 1]), float(depth[0])
        if not (far > 0 and cam.holds(x, y)):
            out.append(None)
            continue
        if labels is None:
            labels = part_pixels(cam, arms, openings, growth=growth)
        column, row = (min(max(int(round(v)), 0), size - 1) for v, size in ((x, cam.width), (y, cam.height)))
        if labels[row, column] == 0:
            out.append(None)
            continue
        if surfaces is None:
            surfaces = _arm_surfaces(cam, arms, openings)
        out.append(_nearer_arm(cam, surfaces, x, y, far, growth))
    return out


def _arm_surfaces(cam: PinholeCamera, arms, openings) -> list[tuple[str, np.ndarray, float]]:
    """(arm, triangles in the camera's frame, near plane) of every part ``cam`` can see, arm by arm in SIDES order."""
    into_camera, own, out = inverse_pose(np.asarray(cam.pose, float)), _CARRIED.get(cam.name), []
    for arm in SIDES:
        state = (arms or {}).get(arm)
        if state is None:
            continue
        frames, _ = _placing(arm, state, None if openings is None else openings.get(arm))
        near = own_near_m() if arm == own else NEAR_M
        for part in robot_mesh().parts:
            if arm == own and part.name in _OWN_UNSEEN:
                continue
            place = into_camera @ frames[part.link]
            corners = (place[:3, :3] @ part.points.astype(float) + place[:3, 3:4]).T
            out.append((arm, corners[part.faces], near))
    return out


def _nearer_arm(cam: PinholeCamera, surfaces, x: float, y: float, far: float, growth: int) -> str | None:
    """The arm whose surface the rays through pixel (x, y) and its ``growth`` disc meet nearest, when nearer than ``far``."""
    rows, columns = np.nonzero(_disc(growth))
    u, v = x + columns - growth, y + rows - growth
    rays, nearest = cam.local_rays(u, v), {}
    for arm, triangles, near in surfaces:
        nearest[arm] = min(nearest.get(arm, np.inf), float(_ray_depths(triangles, rays, near).min()))
    arm = min(nearest, key=nearest.get, default=None)
    return arm if arm is not None and nearest[arm] < far else None


def robot_pixels(cam: PinholeCamera, arms: dict[str, ArmState], openings: dict[str, float] | None = None, *,
                 growth: int | None = None) -> np.ndarray:
    """Bool picture: either arm, widened by ``growth`` pixels (default: the camera's)."""
    return _mask(cam, arms, openings, growth)


def finger_pixels(cam: PinholeCamera, arms: dict[str, ArmState], openings: dict[str, float] | None = None, *, arm: str | None = None,
                  growth: int | None = None) -> np.ndarray:
    """Boolean mask of finger pixels only, for one ``arm`` or for both arms."""
    return _mask(cam, _only(arms, arm), openings, growth, {_FINGERS})


def _only(arms, arm):
    # every arm when ``arm`` is None, else just that one (none if it is missing)
    if arm is None:
        return arms
    return dict(item for item in arms.items() if item[0] == arm)


def part_pixels(cam: PinholeCamera, arms: dict[str, ArmState], openings: dict[str, float] | None = None, *, growth: int = 0) -> np.ndarray:
    """uint8 picture of part labels (see :func:`label_text`; 0: none), nearer parts on top, the band around them alike."""
    growth = max(0, int(growth))
    seen = _seen_parts(cam, arms, openings, pad=growth + 2.0)
    seen.sort(key=lambda s: -s.depth)  # the nearer parts last, on top
    out = np.zeros((cam.height, cam.width), np.uint8)
    for s in seen:
        _put_label(out, s)
    if not (growth and seen):
        return out
    # the band around the labelled pixels takes the label next to it
    grown = _grow(out.copy(), growth, _around([s.box for s in seen]))
    return np.where(out > 0, out, grown)


def _put_label(out: np.ndarray, s: _Seen) -> None:
    # one part's label over its pixels
    if s.polygon is not None:
        _fill_polygon(out, s.polygon, s.label)
        return
    winding = _Winding.over(s.box)
    winding.add(s.sides)
    inside = np.empty((winding.height, winding.width), bool)
    winding.inside(inside)
    _within(out, s.box)[inside] = s.label


def _lead_travel(grip: float) -> float:
    # finger joint travel from the reading ``grip`` to GRIP_LEAD further open (0 or less: no room)
    return finger_joint(min(1.0, grip + GRIP_LEAD)) - finger_joint(grip)


def _reading_key(arm: str, state: ArmState, opening: float | None) -> tuple:
    joints, flange = (np.asarray(v, float).tobytes() for v in (state.joints, state.flange))
    return arm, joints, flange, float(state.gripper), None if opening is None else float(opening)


def _plane_crossings(points: np.ndarray, depth: np.ndarray, ahead: np.ndarray, near: float) -> np.ndarray:
    """Where the segment from every point ahead of the near plane to every point behind it crosses the plane, as
    (3, ahead x behind)."""
    back = ~ahead
    front_points, back_points = points[:, ahead], points[:, back]
    share = (near - depth[back][None, :]) / (depth[ahead][:, None] - depth[back][None, :])
    span = front_points[:, :, None] - back_points[:, None, :]
    return (back_points[:, None, :] + span * share[None]).reshape(3, -1)


def _kept(columns, keep: np.ndarray) -> tuple:
    return tuple(np.ascontiguousarray(column[keep]) for column in columns)


def _between(start: float, stop: float, share: float) -> float:
    return start + (stop - start) * share


def _row_range(ya, yb, y0: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    # the first and the last row of pixel centres each side crosses, as floats (last before first: none)
    top = np.maximum(np.ceil(np.minimum(ya, yb) - y0), 0)
    return top, np.minimum(np.ceil(np.maximum(ya, yb) - y0) - 1, height - 1)


def _rows_of(top: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # for every crossing, the side it belongs to and its row
    side = np.repeat(np.arange(len(rows)), rows)
    return side, np.arange(len(side)) - np.repeat(np.cumsum(rows) - rows - top, rows)


def _turn(ya, yb) -> np.ndarray:
    downward = yb > ya
    return downward.astype(np.int16) * 2 - 1


def _cut_pieces(near: float, triangles: np.ndarray, flags: np.ndarray, kept: int) -> list[np.ndarray]:
    # triangles with ``kept`` corners ahead, turned so that the corner on its own comes first, then cut
    lone = np.argmax(flags if kept == 1 else ~flags, axis=1)
    order = (lone[:, None] + np.arange(3)[None, :]) % 3
    a, b, c = np.take_along_axis(triangles, order[:, :, None], axis=1).transpose(1, 0, 2)
    on_ab, on_ac = (_at_depth(a, other, near) for other in (b, c))
    corners = [(a, on_ab, on_ac)] if kept == 1 else [(on_ab, b, c), (on_ab, c, on_ac)]
    return [np.stack(t, axis=1) for t in corners]


def _at_depth(a: np.ndarray, b: np.ndarray, near: float) -> np.ndarray:
    # where each segment a -> b reaches depth ``near``
    da = -a[:, 2]
    return a + (b - a) * ((near - da) / (-b[:, 2] - da))[:, None]


def _rim(sides: tuple, facing: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # the sides between a face turned to the camera and one turned away (or none), as corner indices, each run as in
    # the face turned to the camera
    start, end, face, neighbour = sides
    turned = np.append(facing, False)
    there = turned[neighbour]
    edge = np.flatnonzero(turned[face] != there)
    reverse = there[edge]
    a, b = start[edge], end[edge]
    return np.where(reverse, b, a), np.where(reverse, a, b)


def _reaches(middle: float, size: int, pad: float) -> tuple[float, float]:
    # how far the picture, ``pad`` pixels wider, reaches from the axis: to the first pixel's side, to the last one's
    return middle + 0.5 + pad, size - 0.5 + pad - middle


def _sides_once(faces: np.ndarray, twins: np.ndarray) -> tuple:
    # side k of a face runs from its corner k to corner k + 1; a side shared by two faces is kept with the lower face
    count, other = len(faces), twins.reshape(-1)
    lone, owner = other < 0, np.arange(count).repeat(3)
    columns = (faces.reshape(-1), np.roll(faces, -1, axis=1).reshape(-1), owner, np.where(lone, count, other))
    return _kept(columns, lone | (owner < other))
