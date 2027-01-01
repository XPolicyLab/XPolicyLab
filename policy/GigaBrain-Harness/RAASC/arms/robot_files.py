"""RoboDojo's X5 robot files, and the geometry built from them when the policy starts.

assets/x5/ holds RoboDojo's Assets/Robots/x5/X5A.urdf and the eleven meshes the policy uses, byte for byte: meshes/base_link.STL,
link1-8.STL (the URDF's visual meshes) and the wrist camera's camera_base.glb and camera.glb.  MD5 names them (where they come
from); check_files() compares them before anything is built and stops the policy if one differs.  From them, with numpy only:

* robot_model(): what sight/silhouette.py draws.  Per part (PARTS) its vertices in the frame of the link it rides on, and for a
  closed mesh its faces and, per face side, the face across it (twins); the camera meshes are not closed and are kept as the
  vertices of their convex hull.  The camera parts sit in the wrist (link6) frame by the fixed joints hand_to_camera_mount
  (X5A.urdf:210-213) and camera_joint (:224-227) and the camera's visual origin (:218); the fingers' joint origins and axes are
  joint7 / joint8 (:252-258, :281-287).  Every mesh whole.
* collision_hulls(): the arm's collision bodies (ARX.usd): base_link and link1-6 the convex hulls of their STL meshes
  (physics:approximation convexHull), link3 (convexDecomposition there) the hulls of LINK3_SLABS overlapping slabs along its
  longest axis, camera_base and camera the hulls of their glb meshes, link7 and link8 each the hull of the finger at both ends
  of its travel (0 and FINGER_TRAVEL_M); vertices in the frame of the link that moves them (the hand parts: link6's).

Both are built once per process (a few seconds) and kept in a cache file outside the package,
named by the files' md5, this module's source and the outside values the build reads (cache_key):
$GIGABRAIN_RAASC_CACHE_DIR, else ~/.cache/gigabrain_raasc ('off': no cache; no home directory: no cache either).  A cache file
holds the sha256 of its arrays and is built again when they do not match it.

STL vertices are merged as trimesh merges them on load (positions rounded to 1e-8 m, first occurrence kept, in order of first
occurrence).  Convex hulls by quickhull; points within HULL_EPS of a facet's plane count as on it, and a hull vertex whose
facets' normals do not span three directions (it lies on a flat face or a straight edge) is left out, as Qhull leaves it out.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import tempfile
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..core.frames import quaternion_matrix

X5_DIR = Path(__file__).resolve().parents[1] / "assets" / "x5"
#: the X5 arm's robot description from RoboDojo (links, joints, limits, meshes)
URDF = X5_DIR / "X5A.urdf"
#: the files in assets/x5, as RoboDojo ships them (Assets/Robots/x5, RoboDojo a2bf7a7e with Assets 2026.12.01; Hugging Face dataset RoboDojo-Benchmark/RoboDojo)
MD5 = {
    "X5A.urdf": "fbbe0d2a1de2f19119de37943c956fab",
    "meshes/base_link.STL": "1fe0f9410022004f2dc4308fe0ed0755",
    "meshes/link1.STL": "14eef0514c455a1ec07dc1dae113e3ea",
    "meshes/link2.STL": "b5a6dfe5d68a3a9c0d2fcfc98e006143",
    "meshes/link3.STL": "638ac7fe4423431db21e8035c32b238f",
    "meshes/link4.STL": "f95bf778563fef5cb2ad6a6edee17ab2",
    "meshes/link5.STL": "77ce9c7eeb5d777909e46fbd3bf23b21",
    "meshes/link6.STL": "2376f784711b5ba38c9a00fc6e0d1b20",
    "meshes/link7.STL": "b9dc31d170dc413bb7bd520983b0cea6",
    "meshes/link8.STL": "caf08923151cf28f2dbc8c5c2107b80d",
    "meshes/camera_base.glb": "9f0090f5512fca4d549195fc4ea61f20",
    "meshes/camera.glb": "23785e9a21314f98201c0bfbe622a7f1",
}

#: (mesh, link it rides on) for each X5A.urdf body drawn; the wrist camera's camera_base and camera ride on link6
PARTS = (("base_link", "base_link"), ("link1", "link1"), ("link2", "link2"), ("link3", "link3"), ("link4", "link4"),
         ("link5", "link5"), ("link6", "link6"), ("camera_base", "link6"), ("camera", "link6"), ("link7", "link7"),
         ("link8", "link8"))
HULLS = ("camera_base", "camera")  #: drawn as convex hulls (not closed surfaces)
FINGERS = ("link7", "link8")
#: the X5A.urdf bodies that get convex collision pieces (the camera parts in link6's frame)
HULL_BODIES = ("base_link", "link1", "link2", "link3", "link4", "link5", "link6", "camera_base", "camera", "link7", "link8")
LINK3_SLABS = 8  #: slabs of link3's approximate convex decomposition
MERGE_DIGITS = 8  #: STL corners closer than 1e-8 m are one vertex (trimesh's tol.merge)
HULL_EPS = 1e-10  #: m: a point this close to a hull facet's plane is on it (numeric guard; metres, far below any print)
FLAT_SINGULAR = 1e-9  #: a hull vertex whose facet normals have a third singular value under this is not a corner
DEGENERATE_NORMAL = 1e-15  #: m^2: three extreme points whose cross product is shorter than this span no plane (prefilter)
SIDE_EPS = 1e-12  #: m: an extreme point this close to a prefilter plane counts as on it
INSIDE_MARGIN = 1e-9  #: times max(1, largest coordinate): a point must be this far inside every prefilter plane to be dropped


class RobotFilesError(RuntimeError):
    """assets/x5 is missing a file or holds one that is not RoboDojo's."""


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_files(root: Path = X5_DIR) -> None:
    """Raise RobotFilesError unless every file of MD5 is in ``root`` with its md5."""
    bad = []
    for name, expected in MD5.items():
        path = Path(root) / name
        if not path.is_file():
            bad.append(f"{name}: missing")
        elif (found := file_md5(path)) != expected:
            bad.append(f"{name} has md5 {found} where {expected} is expected")
    if bad:
        raise RobotFilesError(f"{root} does not hold RoboDojo's X5 robot files (Assets/Robots/x5): " + "; ".join(bad))


# -- reading ------------------------------------------------------------------------------------------------
def rpy_matrix(roll, pitch, yaw) -> np.ndarray:
    """URDF rpy: about fixed x, then y, then z."""
    def turn(axis, angle):
        c, s = math.cos(angle), math.sin(angle)
        out = np.eye(3)
        i, j = [(1, 2), (2, 0), (0, 1)][axis]
        out[i, i] = out[j, j] = c
        out[i, j], out[j, i] = -s, s
        return out
    return turn(2, yaw) @ turn(1, pitch) @ turn(0, roll)


def _origin(node) -> np.ndarray:
    if node is None:
        return np.eye(4)
    numbers = lambda key, empty: [float(v) for v in node.get(key, empty).split()]  # noqa: E731
    pose = np.eye(4)
    pose[:3, :3] = rpy_matrix(*numbers("rpy", "0 0 0"))
    pose[:3, 3] = numbers("xyz", "0 0 0")
    return pose


def urdf_origins(path: Path = URDF) -> dict:
    """{"joints": joint name -> (4x4 origin, axis or None), "parents": child link -> (parent link, joint name, type),
    "visuals": link name -> 4x4 visual origin}."""
    root = ET.parse(path).getroot()
    joints, parents, visuals = {}, {}, {}
    for node in root.findall("joint"):
        axis = node.find("axis")
        joints[node.get("name")] = (_origin(node.find("origin")),
                                    None if axis is None else np.array([float(v) for v in axis.get("xyz").split()]))
        parents[node.find("child").get("link")] = (node.find("parent").get("link"), node.get("name"), node.get("type"))
    for link in root.findall("link"):
        visual = link.find("visual")
        if visual is not None:
            visuals[link.get("name")] = _origin(visual.find("origin"))
    return {"joints": joints, "parents": parents, "visuals": visuals}


def stl_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(vertices (V, 3) float64, faces (F, 3)) of a binary STL, corners merged as trimesh merges them on load."""
    with open(path, "rb") as stream:
        stream.seek(80)
        count = int(np.fromfile(stream, "<u4", 1)[0])
        rows = np.fromfile(stream, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count)
    if len(rows) != count:
        raise RobotFilesError(f"{path}: {len(rows)} of {count} triangles")
    corners = rows["v"].reshape(-1, 3).astype(np.float64)
    keys = np.round(corners * 10.0 ** MERGE_DIGITS).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return corners[first[order]], rank[inverse.reshape(-1)].reshape(-1, 3)


def _node_pose(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T  # glTF matrices are column-major
    x, y, z, w = node.get("rotation", (0.0, 0.0, 0.0, 1.0))  # glTF order: x, y, z, w
    out = np.eye(4)
    out[:3, :3] = quaternion_matrix(w, x, y, z) * np.array(node.get("scale", (1.0, 1.0, 1.0)))
    out[:3, 3] = node.get("translation", (0.0, 0.0, 0.0))
    return out


def _glb_parts(path) -> tuple:
    """(JSON document, binary buffer) of a .glb file: the last chunk of each kind, None for a kind it lacks."""
    data = Path(path).read_bytes()
    magic, _, _ = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67:
        raise RobotFilesError(f"{path}: not a binary glTF file")
    found, offset = {}, 12
    while offset < len(data):
        length, kind = struct.unpack_from("<II", data, offset)
        body = data[offset + 8: offset + 8 + length]
        if kind == 0x4E4F534A:
            found["doc"] = json.loads(body)
        elif kind == 0x004E4942:
            found["blob"] = body
        offset += 8 + length
    return found.get("doc"), found.get("blob")


def _vec3_rows(views: list, accessor: dict, blob: bytes, path) -> np.ndarray:
    """The float64 copy of the (count, 3) float32 rows ``accessor`` points to in ``blob``."""
    if accessor["componentType"] != 5126 or accessor["type"] != "VEC3" or "sparse" in accessor:
        raise RobotFilesError(f"{path}: positions are not plain float32 VEC3")
    view = views[accessor["bufferView"]]
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    rows = np.ndarray((accessor["count"], 3), "<f4", buffer=blob, offset=start, strides=(view.get("byteStride", 12), 4))
    return rows.astype(np.float64)


def glb_points(path: Path) -> np.ndarray:
    """Every vertex position of a binary glTF (.glb), placed by its scene's node transforms (float64, scene frame)."""
    doc, blob = _glb_parts(path)
    views, accessors = doc["bufferViews"], doc["accessors"]
    found = []
    # depth first, each node before its children, as the scene lists them: a stack popped from its end
    todo = [(index, np.eye(4)) for index in reversed(doc["scenes"][doc.get("scene", 0)]["nodes"])]
    while todo:
        index, parent = todo.pop()
        node = doc["nodes"][index]
        pose = parent @ _node_pose(node)
        for primitive in (doc["meshes"][node["mesh"]]["primitives"] if "mesh" in node else ()):
            rows = _vec3_rows(views, accessors[primitive["attributes"]["POSITION"]], blob, path)
            found.append(rows @ pose[:3, :3].T + pose[:3, 3])
        todo.extend((child, pose) for child in reversed(node.get("children", ())))
    return np.concatenate(found)


# -- convex hulls ------------------------------------------------------------------------------------------
_DIRECTIONS = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)], float)


def _candidates(points: np.ndarray) -> np.ndarray:
    """Indices of the points not strictly inside the polytope of their extremes along 26 directions (Akl-Toussaint): every
    hull vertex is among them."""
    extreme = np.unique(np.argmax(points @ _DIRECTIONS.T, axis=0))
    corners = points[extreme]
    normals, offsets = [], []
    for i in range(len(corners)):
        for j in range(i + 1, len(corners)):
            for k in range(j + 1, len(corners)):
                normal = np.cross(corners[j] - corners[i], corners[k] - corners[i])
                size = float(np.linalg.norm(normal))
                if size < DEGENERATE_NORMAL:
                    continue
                normal = normal / size
                side = corners @ normal - normal @ corners[i]
                if (side <= SIDE_EPS).all():
                    normals.append(normal), offsets.append(normal @ corners[i])
                elif (side >= -SIDE_EPS).all():
                    normals.append(-normal), offsets.append(-normal @ corners[i])
    if not normals:
        return np.arange(len(points))
    margin = INSIDE_MARGIN * max(1.0, float(np.abs(points).max()))
    inside = (points @ np.array(normals).T < np.array(offsets)[None, :] - margin).all(axis=1)
    return np.flatnonzero(~inside)


def hull_indices(points: np.ndarray) -> np.ndarray:
    """Indices (ascending) into ``points`` of the corners of their convex hull (3D quickhull)."""
    points = np.asarray(points, float)
    candidates = _candidates(points)
    candidates = candidates[np.unique(points[candidates], axis=0, return_index=True)[1]]
    pts = points[candidates]
    a, b = int(np.argmin(pts[:, 0])), int(np.argmax(pts[:, 0]))
    c = int(np.argmax(np.linalg.norm(np.cross(pts - pts[a], pts[b] - pts[a]), axis=1)))
    d = int(np.argmax(np.abs((pts - pts[a]) @ np.cross(pts[b] - pts[a], pts[c] - pts[a]))))
    centre = pts[[a, b, c, d]].mean(0)
    faces, normals, offsets, alive = np.zeros((64, 3), np.int64), np.zeros((64, 3)), np.zeros(64), np.zeros(64, bool)
    count = 0

    def add(i, j, k) -> int:
        nonlocal faces, normals, offsets, alive, count
        if count == len(faces):
            faces, normals, offsets, alive = (np.concatenate([x, np.zeros_like(x)]) for x in (faces, normals, offsets, alive))
        normal = np.cross(pts[j] - pts[i], pts[k] - pts[i])
        normal /= np.linalg.norm(normal)
        if normal @ (pts[i] - centre) < 0:
            j, k, normal = k, j, -normal
        faces[count], normals[count], offsets[count], alive[count] = (i, j, k), normal, normal @ pts[i], True
        count += 1
        return count - 1

    first = np.array([add(*f) for f in ((a, b, c), (a, b, d), (a, c, d), (b, c, d))])
    over = pts @ normals[first].T - offsets[first] > HULL_EPS
    owner = np.where(over.any(1), first[np.argmax(over, 1)], -1)  #: the facet whose outside set holds the point
    while True:
        waiting = np.flatnonzero(owner >= 0)
        if not len(waiting):
            break
        f = owner[waiting[0]]
        mine = waiting[owner[waiting] == f]
        apex = int(mine[np.argmax(pts[mine] @ normals[f] - offsets[f])])
        live = np.flatnonzero(alive[:count])
        visible = live[normals[live] @ pts[apex] - offsets[live] > HULL_EPS]
        sides = faces[visible]
        edges = set(map(tuple, np.concatenate([sides[:, [0, 1]], sides[:, [1, 2]], sides[:, [2, 0]]]).tolist()))
        horizon = [e for e in edges if (e[1], e[0]) not in edges]
        orphans = np.flatnonzero(np.isin(owner, visible))
        orphans = orphans[orphans != apex]
        alive[visible] = False
        owner[apex] = -1
        new = np.array([add(i, j, apex) for i, j in horizon])
        if len(orphans):
            over = pts[orphans] @ normals[new].T - offsets[new] > HULL_EPS
            owner[orphans] = np.where(over.any(1), new[np.argmax(over, 1)], -1)
    kept = faces[:count][alive[:count]]
    kept_normals = normals[:count][alive[:count]]
    corners = []
    for vertex in np.unique(kept):
        around = kept_normals[(kept == vertex).any(axis=1)]
        if np.linalg.svd(around, compute_uv=False)[-1] > FLAT_SINGULAR:
            corners.append(vertex)
    return np.sort(candidates[np.array(corners, np.int64)])


def hull_vertices(points: np.ndarray) -> np.ndarray:
    cloud = np.asarray(points, float)
    keep = hull_indices(cloud)
    return cloud[keep]


# -- what silhouette.py draws --------------------------------------------------------------------------
def twins_of(faces: np.ndarray) -> tuple[np.ndarray, int]:
    """Per face and side k (corner k -> k+1) the face that runs that side the other way; sides shared by more faces are
    paired in order.  Also the count of sides left without a twin."""
    starts, ends = faces, np.roll(faces, -1, axis=1)
    waiting: dict = {}
    twins = np.full((len(faces), 3), -1, np.int64)
    for f in range(len(faces)):
        for k in range(3):
            a, b = int(starts[f, k]), int(ends[f, k])
            other = waiting.get((b, a))
            if other:
                g, m = other.pop()
                twins[f, k], twins[g, m] = g, f
            else:
                waiting.setdefault((a, b), []).append((f, k))
    return twins, int((twins < 0).sum())


@lru_cache(maxsize=4)
def _glb(root: str, name: str) -> tuple[np.ndarray, np.ndarray]:
    """(points, indices of their hull corners) of a glb mesh in its own frame."""
    points = glb_points(Path(root) / "meshes" / f"{name}.glb")
    return points, hull_indices(points)


def mesh_parts(root: Path = X5_DIR) -> dict:
    """Part name -> (vertices (V, 3) in the frame of the link it rides on, faces (F, 3), or None for a hull)."""
    urdf = urdf_origins(Path(root) / "X5A.urdf")
    joints, visuals = urdf["joints"], urdf["visuals"]
    mount = joints["hand_to_camera_mount"][0]
    placed = {"camera_base": mount @ visuals["camera_base"], "camera": mount @ joints["camera_joint"][0] @ visuals["camera"]}
    out = {}
    for name, _ in PARTS:
        if name in HULLS:
            points, corners = _glb(str(root), name)
            out[name] = (points[corners] @ placed[name][:3, :3].T + placed[name][:3, 3], None)
        else:
            vertices, faces = stl_mesh(Path(root) / "meshes" / f"{name}.STL")
            out[name] = (vertices @ visuals[name][:3, :3].T + visuals[name][:3, 3], faces)
    return out


def model_arrays(parts: dict, root: Path = X5_DIR, note: str = "RAASC/arms/robot_files.py") -> dict:
    """The arrays silhouette.robot_mesh reads (part spans into shared vertices, faces and twins; finger joints)."""
    names, links, kinds, vs, fs, ts, vstart, vcount, fstart, fcount = ([] for _ in range(10))
    nv = nf = 0
    for name, link in PARTS:
        v, f = parts[name]
        if f is None:
            f, t = np.zeros((0, 3), np.int64), np.zeros((0, 3), np.int64)
        else:
            t = twins_of(f)[0]
        names.append(name), links.append(link), kinds.append(1 if name in HULLS else 0)
        vstart.append(nv), vcount.append(len(v)), fstart.append(nf), fcount.append(len(f))
        vs.append(v.astype(np.float32)), fs.append(f.astype(np.int32)), ts.append(t.astype(np.int32))
        nv, nf = nv + len(v), nf + len(f)
    joints = urdf_origins(Path(root) / "X5A.urdf")["joints"]
    return dict(part_names=np.array(names), part_links=np.array(links), part_kinds=np.array(kinds, np.int8),
                vertex_start=np.array(vstart, np.int32), vertex_count=np.array(vcount, np.int32),
                face_start=np.array(fstart, np.int32), face_count=np.array(fcount, np.int32),
                vertices=np.concatenate(vs), faces=np.concatenate(fs), twins=np.concatenate(ts),
                finger_links=np.array(FINGERS), finger_origins=np.array([joints[n][0] for n in ("joint7", "joint8")]),
                finger_axes=np.array([joints[n][1] for n in ("joint7", "joint8")]), generator=np.array(note))


# -- collision bodies ---------------------------------------------------------------------------------------
def hull_pieces(root: Path = X5_DIR, slabs: int = LINK3_SLABS) -> dict:
    """Collision body -> list of convex pieces (hull vertices) in the body's own link frame."""
    visuals = urdf_origins(Path(root) / "X5A.urdf")["visuals"]
    bodies = {}
    for name in ("base_link", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "link8"):
        vertices, faces = stl_mesh(Path(root) / "meshes" / f"{name}.STL")
        if name == "link3" and slabs:
            # an approximate convex decomposition: hulls of slabs along the longest axis, each slab overlapping the next by the
            # mesh's own triangles that cross it (every triangle goes to every slab it touches)
            axis = int(np.argmax(np.ptp(vertices, axis=0)))
            edges = np.linspace(vertices[:, axis].min(), vertices[:, axis].max(), slabs + 1)
            triangles = vertices[faces]
            low, high = triangles[:, :, axis].min(axis=1), triangles[:, :, axis].max(axis=1)
            pieces = []
            for a, b in zip(edges[:-1], edges[1:]):
                chosen = triangles[(high >= a) & (low <= b)].reshape(-1, 3)
                if len(chosen) >= 4:
                    pieces.append(hull_vertices(chosen))
            bodies[name] = pieces
        else:
            bodies[name] = [hull_vertices(vertices)]
    for name in HULLS:  # the glb meshes in their link frames (visual origins, X5A.urdf:204, :218)
        points, corners = _glb(str(root), name)
        bodies[name] = [points[corners] @ visuals[name][:3, :3].T + visuals[name][:3, 3]]
    return bodies


def _frames_at_zero(root: Path, fingers: float) -> dict:
    """Every link's pose in the base frame with joints 1-6 at 0 and both fingers at ``fingers``."""
    urdf = urdf_origins(Path(root) / "X5A.urdf")
    frames, pending = {"base_link": np.eye(4)}, dict(urdf["parents"])
    while pending:
        for child, (parent, joint, kind) in list(pending.items()):
            if parent not in frames:
                continue
            origin, axis = urdf["joints"][joint]
            move = np.eye(4)
            if kind == "prismatic":
                move[:3, 3] = axis * fingers
            frames[child] = frames[parent] @ origin @ move
            del pending[child]
    return frames


def hull_arrays(root: Path = X5_DIR, slabs: int = LINK3_SLABS) -> dict:
    """The arrays arms/collision_hulls.py reads: every body's convex pieces in the frame of the link that moves it (base_link:
    the base frame; the hand parts: link6's), the fingers swept over their travel (hull of both ends); each finger alone at
    joint 0 and the unit vector it slides along."""
    from ..core.spec import FINGER_TRAVEL_M
    pieces_of = hull_pieces(root, slabs)
    ends_frames = [_frames_at_zero(root, travel) for travel in (0.0, FINGER_TRAVEL_M)]
    frame_index = {"base_link": 0, **{f"link{k}": k for k in range(1, 7)}}
    body_frames, piece_body, counts, verts, alone, finger_body, slides = [], [], [], [], [], [], []
    for b, name in enumerate(HULL_BODIES):
        index = frame_index.get(name, 6)
        own = "base_link" if index == 0 else f"link{index}"
        body_frames.append(index)
        for piece in pieces_of[name]:
            ends = []
            for frames in ends_frames:
                to_own = np.linalg.inv(frames[own]) @ frames[name]
                ends.append(piece @ to_own[:3, :3].T + to_own[:3, 3])
            if name in FINGERS:
                finger_body.append(b), alone.append(ends[0]), slides.append((ends[1] - ends[0]).mean(0) / FINGER_TRAVEL_M)
                v = hull_vertices(np.concatenate(ends))
            else:
                v = ends[0]  # does not move with the fingers: both ends are the same piece
            piece_body.append(b), counts.append(len(v)), verts.append(v)
    counts = np.array(counts, np.int32)
    return dict(body_names=np.array(HULL_BODIES), body_frames=np.array(body_frames, np.int32),
                piece_body=np.array(piece_body, np.int32), vertex_start=(np.cumsum(counts) - counts).astype(np.int32),
                vertex_count=counts, vertices=np.concatenate(verts), finger_body=np.array(finger_body, np.int32),
                finger_count=np.array([len(v) for v in alone], np.int32), finger_vertices=np.concatenate(alone),
                finger_slide=np.array(slides), generator=np.array(f"RAASC/arms/robot_files.py; link3 slabs {slabs}"))


# -- built once ----------------------------------------------------------------------------------------------
def cache_dir() -> Path | None:
    """Where the cache file goes; None: no cache ('off', or no home directory to put it in)."""
    chosen = os.environ.get("GIGABRAIN_RAASC_CACHE_DIR", "").strip()
    if chosen.lower() == "off":
        return None
    try:
        return Path(chosen).expanduser() if chosen else Path.home() / ".cache" / "gigabrain_raasc"
    except (RuntimeError, KeyError):  # HOME unset and the uid not in /etc/passwd: built every time, nothing cached
        return None


def _build_inputs() -> dict:
    """The values from outside this module that the build reads (hull_arrays: the fingers' travel)."""
    from ..core.spec import FINGER_TRAVEL_M

    return {"FINGER_TRAVEL_M": repr(float(FINGER_TRAVEL_M))}


def cache_key() -> str:
    """The files' md5, this module's source and _build_inputs(): a cache file made from other files, by other code or with
    other values is not read."""
    digest = hashlib.md5(json.dumps(MD5, sort_keys=True).encode())
    digest.update(Path(__file__).read_bytes())
    digest.update(json.dumps(_build_inputs(), sort_keys=True).encode())
    return digest.hexdigest()


_SHA_KEY = "_sha256"


def content_sha256(arrays: dict) -> str:
    """sha256 over the arrays' names, dtypes, shapes and bytes (in name order)."""
    digest = hashlib.sha256()
    for name in sorted(arrays):
        value = np.ascontiguousarray(arrays[name])
        digest.update(json.dumps([name, value.dtype.str, list(value.shape)]).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _read_cache(path: Path) -> dict | None:
    """The arrays in a cache file, or None when it cannot be read or its arrays do not match the sha256 stored with them."""
    try:
        with np.load(path, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
    except Exception:  # noqa: BLE001 - a damaged cache file is built again
        return None
    stored = arrays.pop(_SHA_KEY, None)
    if stored is None or str(stored) != content_sha256(arrays):
        return None
    return arrays


def _write_cache(path: Path, arrays: dict) -> None:
    """Write through a temporary file in the same folder (removed if anything fails), then rename it into place."""
    temp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}-", suffix=".npz", delete=False) as stream:
            temp = Path(stream.name)
            np.savez(stream, **arrays, **{_SHA_KEY: np.array(content_sha256(arrays))})
        os.replace(temp, path)
        temp = None
    except Exception:  # noqa: BLE001 - no cache: built again next time
        pass
    finally:
        if temp is not None:
            try:
                temp.unlink()
            except OSError:
                pass


def _cached(kind: str, build) -> dict:
    folder = cache_dir()
    path = None if folder is None else folder / f"{kind}-{cache_key()}.npz"
    if path is not None and path.is_file():
        arrays = _read_cache(path)
        if arrays is not None:
            return arrays
    arrays = build()
    if path is not None:
        _write_cache(path, arrays)
    return arrays


_checked: set = set()


def _checked_root() -> Path:
    if X5_DIR not in _checked:
        check_files(X5_DIR)
        _checked.add(X5_DIR)
    return X5_DIR


@lru_cache(maxsize=1)
def robot_model() -> dict:
    """The arrays silhouette.py draws (see model_arrays), from assets/x5."""
    root = _checked_root()
    return _cached("robot_model", lambda: model_arrays(mesh_parts(root), root))


@lru_cache(maxsize=1)
def collision_hulls() -> dict:
    """The arrays arms/collision_hulls.py reads (see hull_arrays), from assets/x5."""
    root = _checked_root()
    return _cached("collision_hulls", lambda: hull_arrays(root))


def prepare() -> None:
    """Check the files and build both (at start-up, so that a wrong file stops the policy before an episode)."""
    robot_model()
    collision_hulls()
