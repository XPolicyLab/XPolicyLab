"""Measure the native X5 grasp point from its two finger contact faces.

RoboDojo's legacy ``gripper_bias`` names a different point.  The public TCP
uses the centre of the fingers' shared gripping span on the flange +X axis,
matching the official EEF reference convention.  The axis-centred convention
does not silently move the TCP sideways to the CAD face's bounding-box centre.
"""
from __future__ import annotations

import hashlib
from math import cos, isfinite, sin
from pathlib import Path
import struct
from typing import Any
import xml.etree.ElementTree as ET


Point = tuple[float, float, float]


def _vector(text: str, default: str) -> Point:
    values = tuple(float(value) for value in (text or default).split())
    if len(values) != 3 or not all(isfinite(value) for value in values):
        raise ValueError('Native X5 geometry needs finite three-dimensional vectors')
    return values


def _rotate(point: Point, rpy: Point) -> Point:
    roll, pitch, yaw = rpy
    cr, sr, cp, sp, cy, sy = cos(roll), sin(roll), cos(pitch), sin(pitch), cos(yaw), sin(yaw)
    x, y, z = point
    return (
        cy * cp * x + (cy * sp * sr - sy * cr) * y + (cy * sp * cr + sy * sr) * z,
        sy * cp * x + (sy * sp * sr + cy * cr) * y + (sy * sp * cr - cy * sr) * z,
        -sp * x + cp * sr * y + cp * cr * z,
    )


def _transform(point: Point, origin: ET.Element | None) -> Point:
    if origin is None:
        return point
    rotated = _rotate(point, _vector(origin.get('rpy', ''), '0 0 0'))
    position = _vector(origin.get('xyz', ''), '0 0 0')
    return (rotated[0] + position[0], rotated[1] + position[1], rotated[2] + position[2])


def _triangles(path: Path) -> list[tuple[Point, Point, Point]]:
    data = path.read_bytes()
    if len(data) < 84:
        raise ValueError(f'Native X5 collision mesh is not a binary STL: {path}')
    count = struct.unpack_from('<I', data, 80)[0]
    if not count or len(data) != 84 + count * 50:
        raise ValueError(f'Invalid native X5 binary STL size: {path}')
    triangles = []
    for index in range(count):
        row = struct.unpack_from('<12fH', data, 84 + index * 50)
        points = tuple(tuple(float(value) for value in row[start:start + 3]) for start in (3, 6, 9))
        if not all(isfinite(value) for point in points for value in point):
            raise ValueError(f'Non-finite native X5 collision mesh: {path}')
        triangles.append(points)
    return triangles


def stl_vertices(path: str | Path) -> list[Point]:
    """Read native binary STL vertices; no geometry-processing package is needed."""
    return [point for triangle in _triangles(Path(path)) for point in triangle]


def _contact_face(tree: ET.Element, joint: ET.Element, urdf: Path,
                  fingerprints: dict[str, str]) -> tuple[Point, Point]:
    parent, child, axis = joint.find('parent'), joint.find('child'), joint.find('axis')
    if joint.get('type') != 'prismatic' or parent is None or child is None or axis is None:
        raise ValueError('X5 contact measurement requires two parallel prismatic finger joints')
    origin = joint.find('origin')
    rpy = _vector(origin.get('rpy', '') if origin is not None else '', '0 0 0')
    direction = _rotate(_vector(axis.get('xyz', ''), '0 0 0'), rpy)
    if abs(direction[0]) > 1e-8 or abs(abs(direction[1]) - 1) > 1e-8 or abs(direction[2]) > 1e-8:
        raise ValueError('X5 jaws must translate along flange Y without changing grasp-point depth')
    link = tree.find(f"link[@name='{child.attrib['link']}']")
    if link is None:
        raise ValueError('Native X5 finger link is missing')
    triangles = []
    for collision in link.findall('collision'):
        mesh = collision.find('geometry/mesh')
        if mesh is None:
            raise ValueError('X5 contact measurement requires its native collision CAD mesh')
        mesh_path = Path(mesh.attrib['filename'].removeprefix('file://'))
        if not mesh_path.is_absolute():
            mesh_path = urdf.parent / mesh_path
        mesh_path = mesh_path.resolve(strict=True)
        scale = _vector(mesh.get('scale', ''), '1 1 1')
        for triangle in _triangles(mesh_path):
            transformed = []
            for point in triangle:
                scaled = (point[0] * scale[0], point[1] * scale[1], point[2] * scale[2])
                transformed.append(_transform(_transform(scaled, collision.find('origin')), origin))
            triangles.append(tuple(transformed))
        fingerprints[mesh_path.relative_to(urdf.parent).as_posix()] = hashlib.sha256(mesh_path.read_bytes()).hexdigest()
    if not triangles:
        raise ValueError('Native X5 finger collision geometry is missing')
    tip = max(point[0] for triangle in triangles for point in triangle)
    faces: dict[float, list[Point]] = {}
    for triangle in triangles:
        # The gripping pad is a Y-normal planar surface in the distal 20 mm,
        # rather than the finger's complete, irregular supporting body.
        if min(point[0] for point in triangle) < tip - .02 - 1e-6:
            continue
        if max(point[1] for point in triangle) - min(point[1] for point in triangle) > 1e-6:
            continue
        key = round(sum(point[1] for point in triangle) / 3, 6)
        faces.setdefault(key, []).extend(triangle)
    faces = {key: points for key, points in faces.items()
             if max(point[0] for point in points) - min(point[0] for point in points) >= .005
             and max(point[2] for point in points) - min(point[2] for point in points) >= .003}
    if not faces:
        raise ValueError('Native X5 distal gripping face could not be identified')
    side = _transform((0., 0., 0.), origin)[1]
    if abs(side) < 1e-8:
        raise ValueError('Native X5 fingers must lie on opposite sides of flange Y')
    if side * direction[1] <= 0:
        raise ValueError('Native X5 jaws must open away from the flange Y centre line')
    points = faces[min(faces) if side > 0 else max(faces)]
    low = (min(point[0] for point in points), min(point[1] for point in points), min(point[2] for point in points))
    high = (max(point[0] for point in points), max(point[1] for point in points), max(point[2] for point in points))
    return low, high


def grasp_point_geometry(urdf_path: str | Path,
                         finger_joint_names: tuple[str, ...] = ('joint7', 'joint8')) -> dict[str, Any]:
    """Return a measured axis-centred TCP and auditable contact-face geometry."""
    urdf = Path(urdf_path).resolve(strict=True)
    tree = ET.fromstring(urdf.read_text())
    if len(finger_joint_names) != 2 or len(set(finger_joint_names)) != 2:
        raise ValueError('Native X5 TCP requires exactly two distinct finger joints')
    joints = [tree.find(f"joint[@name='{name}']") for name in finger_joint_names]
    if any(joint is None for joint in joints):
        raise ValueError('Native X5 finger joints are missing')
    parents = [joint.find('parent') for joint in joints if joint is not None]
    if len(parents) != 2:
        raise ValueError('Native X5 finger parent links are missing')
    first_parent, second_parent = parents
    if first_parent is None or second_parent is None:
        raise ValueError('Native X5 finger parent links are missing')
    if first_parent.attrib['link'] != second_parent.attrib['link']:
        raise ValueError('Native X5 fingers must share the same flange link')
    fingerprints = {urdf.name: hashlib.sha256(urdf.read_bytes()).hexdigest()}
    faces = [_contact_face(tree, joint, urdf, fingerprints) for joint in joints if joint is not None]
    faces.sort(key=lambda bounds: (bounds[0][1] + bounds[1][1]) / 2)
    low = max(bounds[0][0] for bounds in faces)
    high = min(bounds[1][0] for bounds in faces)
    if not 0 < low < high < .3:
        raise ValueError('Native X5 contact faces have no shared forward grasp span')
    centres = [[(bounds[0][index] + bounds[1][index]) / 2 for index in range(3)] for bounds in faces]
    if centres[0][1] > 1e-6 or centres[1][1] < -1e-6:
        raise ValueError('Native X5 inner gripping faces must straddle the flange Y centre line')
    return {
        'definition': 'Axis-centred midpoint of the shared distal inner gripping-face span; flange +X',
        'offset_m': (low + high) / 2,
        'flange_to_tcp_m': [(low + high) / 2, 0., 0.],
        'pad_x_bounds_m': [low, high],
        'pad_depth_m': high - low,
        'contact_face_bounds_m': [[list(point) for point in bounds] for bounds in faces],
        'contact_face_centres_m': centres,
        'contact_face_midpoint_m': [(centres[0][index] + centres[1][index]) / 2 for index in range(3)],
        'closed_pad_gap_m': faces[1][0][1] - faces[0][1][1],
        'source_files_sha256': fingerprints,
    }
