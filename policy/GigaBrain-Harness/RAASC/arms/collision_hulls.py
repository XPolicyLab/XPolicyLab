"""The arm's own collision bodies (ARX.usd) as convex hulls, and whether two of them meet.

The hulls are built when the policy starts (arms/robot_files.py collision_hulls) from RoboDojo's meshes, shipped verbatim in
assets/x5 (Assets/Robots/x5):
base_link and link1-link6 are the convex hulls of their STL meshes (ARX.usd physics:approximation convexHull; link3 is
convexDecomposition there and is approximated by the hulls of overlapping slices along its length); camera_base and camera
the hulls of their glb meshes (ARX.usd convexHull); link7 and link8 each the hull of the finger at both ends of its travel
(0 and 0.044 m, X5A.urdf:257/:286), so a finger is covered at any opening.  Vertices are in the frame of the link that moves
them: base_link in the arm's base frame, linkk in link k's frame (k = 1..6), and every part of the hand (link6, camera_base,
camera, link7, link8) in link6's frame.

Which pairs can collide: ARX.usd turns self collision on (x5.py:17) and filters nothing by hand (no physics:filteredPairs);
PhysX leaves out the two bodies of each articulation joint (joint1-6 along the chain; hand_to_camera_mount, camera_joint,
joint7, joint8 tie the hand parts to link6).  The hand parts do not move against each other with joints 1-6, so pairs
within the hand are not checked either.  Hulls.pairs is every other pair (base_link-link2 .. link4-link8, link5-camera_base, ...).

Whether two hulls meet (or come closer than a margin) is decided by GJK on their vertices: the distance between two convex
hulls is that of the origin to their Minkowski difference, approached through simplices of support points; it stops as soon
as the distance is known to be under or over the margin.  numpy only.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import robot_files

_EPS = 1e-12
_ITERATIONS = 64  #: most iterations of the hull distance search (apart_along; the depth search takes 4 x this): a numeric cap


@dataclass(frozen=True, eq=False)
class Hulls:
    names: tuple  #: body names
    frames: tuple  #: per body: 0 the arm's base frame, k link k's frame
    pieces: tuple  #: (body index, vertices (V, 3) in its frame, centre (3,), radius)
    pairs: tuple  #: (body index, body index) that may collide
    fingers: tuple  #: (body index, vertices with the finger joint at 0, unit vector it slides along), in link6's frame


def _pairs(names, frames) -> tuple:
    out = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if frames[i] == frames[j]:
                continue  # the same link frame: the hand parts (fixed to link6 for joints 1-6)
            low, high = sorted((i, j), key=lambda k: frames[k])
            chain = names[low] == ("base_link" if frames[low] == 0 else f"link{frames[low]}")
            if frames[high] == frames[low] + 1 and chain and names[high] == f"link{frames[high]}":
                continue  # the two bodies of an articulation joint
            out.append((i, j))
    return tuple(out)


@lru_cache(maxsize=2)
def hulls(path: str | None = None) -> Hulls:
    """``pieces`` has the fingers swept over their whole travel; ``fingers`` has them alone.  From assets/x5
    (robot_files.collision_hulls), or from a file of the same arrays at ``path``."""
    data = robot_files.collision_hulls() if path is None else np.load(path)
    names, frames = tuple(map(str, data["body_names"])), tuple(int(k) for k in data["body_frames"])
    vertices = data["vertices"].astype(np.float64)
    pieces = []
    for body, start, count in zip(data["piece_body"], data["vertex_start"], data["vertex_count"]):
        v = np.ascontiguousarray(vertices[start:start + count])
        centre = (v.min(0) + v.max(0)) / 2.0
        pieces.append((int(body), v, centre, float(np.linalg.norm(v - centre, axis=1).max())))
    alone = np.split(data["finger_vertices"].astype(np.float64), np.cumsum(data["finger_count"])[:-1])
    fingers = tuple((int(body), v, slide) for body, v, slide in zip(data["finger_body"], alone, data["finger_slide"]))
    return Hulls(names, frames, tuple(pieces), _pairs(names, frames), fingers)


@lru_cache(maxsize=8)
def frame_vertices(k: int, path: str | None = None) -> np.ndarray:
    """Every hull vertex given in frame ``k`` (0 the arm's base, 1 .. 6 link k), in that frame: for k = 6 the whole hand
    (link6, camera_base, camera and both fingers over their travel), which joints 1-6 move as one body.  The lowest point
    of a set of hulls along a direction is the lowest of these vertices, so the table checks (solver.table_conflicts,
    lowest_grasp_height) take them as they are."""
    found = hulls(path)
    out = np.concatenate([v for body, v, _, _ in found.pieces if found.frames[body] == k])
    out.flags.writeable = False
    return out


def frames_of(model, q) -> list:
    """The frames hull vertices are given in: the arm's base, then link1 .. link6 at joint angles ``q``."""
    return [model.base, *model.link_frames(q)]


def placed(frames, found: Hulls | None = None) -> list:
    """Per piece: (body index, world vertices, world centre, radius)."""
    found = found or hulls()
    out = []
    for body, v, centre, radius in found.pieces:
        pose = frames[found.frames[body]]
        rot, at = pose[:3, :3], pose[:3, 3]
        out.append((body, v @ rot.T + at, rot @ centre + at, radius))
    return out


# -- GJK -----------------------------------------------------------------------------------------------------
def _segment(a, b):
    ab = b - a
    length = float(ab @ ab)
    t = 0.0 if length < _EPS else -float(a @ ab) / length
    if t <= 0.0:
        return a, [a]
    if t >= 1.0:
        return b, [b]
    return a + t * ab, [a, b]


def _triangle(a, b, c):
    """Closest point of triangle abc to the origin and the corners that span it (Ericson, Real-Time Collision Detection 5.1.5)."""
    ab, ac = b - a, c - a
    d1, d2 = -float(ab @ a), -float(ac @ a)
    if d1 <= 0.0 and d2 <= 0.0:
        return a, [a]
    d3, d4 = -float(ab @ b), -float(ac @ b)
    if d3 >= 0.0 and d4 <= d3:
        return b, [b]
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        return a + ab * (d1 / (d1 - d3)), [a, b]
    d5, d6 = -float(ab @ c), -float(ac @ c)
    if d6 >= 0.0 and d5 <= d6:
        return c, [c]
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        return a + ac * (d2 / (d2 - d6)), [a, c]
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and d4 - d3 >= 0.0 and d5 - d6 >= 0.0:
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))), [b, c]
    total = va + vb + vc
    if abs(total) < _EPS:  # a degenerate (flat) triangle: its edges
        return min((_segment(a, b), _segment(b, c), _segment(a, c)), key=lambda r: float(r[0] @ r[0]))
    return a + ab * (vb / total) + ac * (vc / total), [a, b, c]


def _tetrahedron(a, b, c, d):
    best, inside = None, True
    for p, q, r, o in ((a, b, c, d), (a, c, d, b), (a, d, b, c), (b, d, c, a)):
        (ax, ay, az), (bx, by, bz) = (q - p).tolist(), (r - p).tolist()
        normal = np.array((ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx))
        side_o, side_origin = float(normal @ (o - p)), -float(normal @ p)
        if side_o * side_origin < 0.0 or abs(side_o) < _EPS:
            inside = False
            found = _triangle(p, q, r)
            if best is None or float(found[0] @ found[0]) < float(best[0] @ best[0]):
                best = found
    return (np.zeros(3), [a, b, c, d]) if inside else best


def _closest(simplex):
    if len(simplex) == 1:
        return simplex[0], simplex
    if len(simplex) == 2:
        return _segment(*simplex)
    if len(simplex) == 3:
        return _triangle(*simplex)
    return _tetrahedron(*simplex)


def within(a: np.ndarray, b: np.ndarray, margin: float = 0.0) -> bool:
    """Do the convex hulls of point sets ``a`` and ``b`` meet or come within ``margin`` (m) of each other?"""
    return apart_along(a, b, margin) is None


def apart_along(a: np.ndarray, b: np.ndarray, margin: float = 0.0) -> np.ndarray | None:
    """A unit vector from ``a`` to ``b`` along which their convex hulls are more than ``margin`` apart (None: they are not)."""
    v = a[0] - b[0]
    simplex: list = []
    for _ in range(_ITERATIONS):
        size = float(np.sqrt(v @ v))
        if size <= max(margin, 1e-9):
            return None
        w = a[int(np.argmax(a @ -v))] - b[int(np.argmax(b @ v))]
        reach = float(v @ w)
        if reach > margin * size:
            return v / -size  # a plane separates them by more than the margin
        if size * size - reach <= 1e-12 + 1e-9 * size * size:
            return None if size <= margin else v / -size  # no support point gets closer: size is the distance
        simplex.append(w)
        v, simplex = _closest(simplex)
    return None  # not settled: taken as touching


def overlap(a: np.ndarray, b: np.ndarray, close: float) -> tuple[float, np.ndarray]:
    """(how far the convex hulls of ``a`` and ``b`` would have to move apart to part, the unit vector from ``a`` to ``b`` along which
    that is least), to within ``close`` (m); not more than 0: they are apart.

    The difference of the two hulls is grown from support points, always beyond its face nearest to the origin, until that face is
    the difference's own (expanding polytope).  What is returned is measured on all points, so it is never too small."""
    def support(d):
        return a[int(np.argmax(a @ d))] - b[int(np.argmin(b @ d))]

    points = [support(d) for d in np.eye(3)] + [support(d) for d in -np.eye(3)]
    far = max(points, key=lambda p: float(np.linalg.norm(p - points[0])))
    along = far - points[0]
    third = max(points, key=lambda p: float(np.linalg.norm(np.cross(along, p - points[0]))))
    normal = np.cross(along, third - points[0])
    fourth = max((support(normal), support(-normal)), key=lambda p: abs(float(normal @ (p - points[0]))))
    corners = [points[0], far, third, fourth]
    inside = np.mean(corners, axis=0)
    faces: dict = {}  #: corner numbers -> (outward unit normal, distance from the origin)

    def add(i, j, k):
        n = np.cross(corners[j] - corners[i], corners[k] - corners[i])
        size = float(np.linalg.norm(n))
        if size > 1e-14:
            n = n / size
            if float(n @ (corners[i] - inside)) < 0.0:
                n, j, k = -n, k, j
            faces[(i, j, k)] = n, float(n @ corners[i])

    for face in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        add(*face)
    least, axis = np.inf, np.array([0.0, 0.0, 1.0])
    for _ in range(4 * _ITERATIONS):
        if not faces:
            break
        n, out = min(faces.values(), key=lambda face: face[1])
        new = support(n)
        reach = float(n @ new)
        if reach < least:
            least, axis = reach, n
        if least - out <= close:
            break
        seen = [face for face, (m, at) in faces.items() if float(m @ new) > at + 1e-12]
        edges = [edge for i, j, k in seen for edge in ((i, j), (j, k), (k, i))]
        for face in seen:
            del faces[face]
        corners.append(new)
        for i, j in edges:
            if (j, i) not in edges:
                add(i, j, len(corners) - 1)
    return least, axis


def distance(a: np.ndarray, b: np.ndarray) -> float:
    """Distance between the convex hulls of ``a`` and ``b`` (0 when they meet)."""
    v, simplex = a[0] - b[0], []
    for _ in range(_ITERATIONS):
        size = float(np.sqrt(v @ v))
        if size < 1e-9:
            return 0.0
        w = a[int(np.argmax(a @ -v))] - b[int(np.argmax(b @ v))]
        if size * size - float(v @ w) <= 1e-12 + 1e-9 * size * size:
            return size
        simplex.append(w)
        v, simplex = _closest(simplex)
    return float(np.sqrt(v @ v))


def self_contacts(model, q, margin: float = 0.0, found: Hulls | None = None) -> list[tuple[str, str]]:
    """Pairs of the arm's own bodies (Hulls.pairs) that meet or come within ``margin`` at joint angles ``q``."""
    found = found or hulls()
    pieces = placed(frames_of(model, q), found)
    by_body: dict = {}
    for piece in pieces:
        by_body.setdefault(piece[0], []).append(piece)
    out = []
    for i, j in found.pairs:
        if any(float(np.linalg.norm(ca - cb)) <= ra + rb + margin and within(va, vb, margin)
               for _, va, ca, ra in by_body[i] for _, vb, cb, rb in by_body[j]):
            out.append((found.names[i], found.names[j]))
    return out


def box_contacts(model, q, corners: np.ndarray, margin: float = 0.0, skip=("base_link",),
                 found: Hulls | None = None) -> list[str]:
    """Bodies (except ``skip``) that meet or come within ``margin`` of the convex hull of ``corners`` (e.g. the table top)."""
    found = found or hulls()
    centre = (corners.min(0) + corners.max(0)) / 2.0
    radius = float(np.linalg.norm(corners - centre, axis=1).max())
    out = []
    for body, v, c, r in placed(frames_of(model, q), found):
        name = found.names[body]
        if name in skip or name in out:
            continue
        if float(np.linalg.norm(c - centre)) <= r + radius + margin and within(v, corners, margin):
            out.append(name)
    return out
