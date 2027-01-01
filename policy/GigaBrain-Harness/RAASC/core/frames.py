"""Rotations, poses and angles (numpy only)."""

from __future__ import annotations

import functools
import math

import numpy as np


def axis_rotation(axis: int, angle: float) -> np.ndarray:
    """3x3 matrix turning by ``angle`` radians around the x (0), y (1) or z (2) axis."""
    out = np.eye(3)
    nxt, after = (axis + 1) % 3, (axis + 2) % 3
    cos, sin = math.cos(angle), math.sin(angle)
    out[nxt, nxt] = out[after, after] = cos
    out[nxt, after], out[after, nxt] = -sin, sin
    return out


def fixed_axis_rotation(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Turn about the fixed x axis, then y, then z (the URDF convention)."""
    turns = [axis_rotation(axis, angle) for axis, angle in ((2, yaw), (1, pitch), (0, roll))]
    return functools.reduce(np.matmul, turns)  # (z @ y) @ x


def cross_matrix(vec) -> np.ndarray:
    """The matrix M with M @ u == cross(vec, u)."""
    a, b, c = vec
    out = np.zeros((3, 3))
    out[[1, 2, 0], [2, 0, 1]] = (-a, -b, -c)
    out[[2, 0, 1], [1, 2, 0]] = (a, b, c)
    return out


def _off_diagonal(rot: np.ndarray) -> np.ndarray:
    """Twice the axial vector of a matrix's antisymmetric part."""
    return rot[[2, 0, 1], [1, 2, 0]] - rot[[1, 2, 0], [2, 0, 1]]


def _angle_and_skew(vec) -> tuple[float | None, np.ndarray]:
    """(length, skew matrix of the direction) of a rotation vector; below 1e-12 rad (None, skew matrix of the vector itself)."""
    vec = np.asarray(vec, float)
    angle = float(np.linalg.norm(vec))
    if angle < 1e-12:
        return None, cross_matrix(vec)
    return angle, cross_matrix(vec / angle)


def rotation_from_vector(vec) -> np.ndarray:
    """Rotation about ``vec`` by its length in radians."""
    angle, skew = _angle_and_skew(vec)
    # identity + first-order term (+ second-order term), summed left to right
    terms = [skew] if angle is None else [math.sin(angle) * skew, (1.0 - math.cos(angle)) * (skew @ skew)]
    out = np.eye(3)
    for term in terms:
        out = out + term
    return out


def _turn_of(trace) -> float:
    """Radians turned by a rotation whose matrix has this trace (the cosine clipped to -1..1)."""
    return math.acos(max(-1.0, min(1.0, (trace - 1.0) / 2.0)))


def vector_from_rotation(rot: np.ndarray) -> np.ndarray:
    """Axis-angle vector (axis scaled by the angle in radians) of ``rot``, with its own branch near 180 degrees."""
    angle = _turn_of(float(np.trace(rot)))
    axial = _off_diagonal(rot)
    if angle < 1e-9:
        return axial / 2.0
    if math.pi - angle > 1e-4:
        return axial * (angle / (2.0 * math.sin(angle)))
    # about half a turn: (rot + 1) / 2 is the outer product of the axis with itself
    outer = (rot + np.eye(3)) / 2.0
    k = int(np.argmax(np.diag(outer)))
    axis = outer[:, k] / math.sqrt(max(outer[k, k], 1e-12))
    sign = -1.0 if float(axial @ axis) < 0 else 1.0
    return (sign * axis) * angle


def pose_offset(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    """(metres between the two positions, radians of the turn between the two rotations) of two 4x4 poses."""
    (turn_a, at_a), (turn_b, at_b) = _parts(first), _parts(second)
    return float(np.linalg.norm(at_a - at_b)), rotation_gap(turn_a, turn_b)


def rotation_gap(first: np.ndarray, second: np.ndarray) -> float:
    """Radians of the turn from ``first`` to ``second`` (3x3 rotations)."""
    relative = first.T @ second
    return _turn_of(float(np.trace(relative)))


def blend_rotations(first: np.ndarray, second: np.ndarray, share: float) -> np.ndarray:
    """The rotation ``share`` of the way (0..1) from ``first`` to ``second`` (3x3 rotations)."""
    whole = vector_from_rotation(np.matmul(first.T, second))
    return np.matmul(first, rotation_from_vector(whole * share))


def make_pose(rot: np.ndarray, position) -> np.ndarray:
    """The 4x4 matrix of a rotation and a position."""
    pose = np.eye(4)
    for columns, value in ((slice(0, 3), rot), (3, np.asarray(position, float))):
        pose[:3, columns] = value
    return pose


def _parts(pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Views of a 4x4 pose's rotation block and translation column."""
    return pose[:3, :3], pose[:3, 3]


def _turned_back(pose):
    """The transposed rotation block of a 4x4 pose and its translation column (views)."""
    turn, shift = _parts(pose)
    return turn.T, shift


def inverse_pose(pose: np.ndarray) -> np.ndarray:
    """The 4x4 pose that undoes ``pose``."""
    back, shift = _turned_back(pose)
    return make_pose(back, np.matmul(-back, shift))


def map_points(pose: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Rows of ``points`` (N x 3, or one point) rotated, then shifted, by the 4x4 ``pose``."""
    back, shift = _turned_back(pose)
    moved = np.matmul(points, back)
    moved += shift
    return moved



def quaternion_matrix(w, x, y, z) -> np.ndarray:
    """3x3 matrix of the quaternion (w, x, y, z), taken as given (not normalised): each entry from the pair products."""
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(((1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)),
                     (2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)),
                     (2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy))))


def rotation_from_quaternion(wxyz) -> np.ndarray:
    """Rotation of the quaternion (w, x, y, z) divided by its length (taken as it is when that is 0)."""
    values = [float(v) for v in wxyz]
    w, x, y, z = values
    size = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    return quaternion_matrix(w / size, x / size, y / size, z / size)


def pose_from_reading(values) -> np.ndarray:
    """4x4 pose of a seven-number RoboDojo reading: position x, y, z, then quaternion w, x, y, z."""
    numbers = list(map(float, values))
    where, quat = numbers[:3], numbers[3:7]
    return make_pose(rotation_from_quaternion(quat), where)


def principal_degrees(angle: float) -> float:
    """The same direction as ``angle`` degrees, written above -180 and at most 180."""
    angle = math.fmod(angle, 360.0)
    if angle > 180.0:
        return angle - 360.0
    return angle + 360.0 if angle <= -180.0 else angle


def angles_text(pitch, yaw, roll) -> str:
    """The words of a hand's angles as robot.move takes them: 'pitch P, yaw Y, roll R' (values already formatted)."""
    return ", ".join(f"{name} {value}" for name, value in zip(("pitch", "yaw", "roll"), (pitch, yaw, roll)))
