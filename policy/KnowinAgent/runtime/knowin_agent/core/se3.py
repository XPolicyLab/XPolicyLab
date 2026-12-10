"""Rigid-body SO(3) / SE(3) operations with singularity-free 180-degree handling.

Quaternion convention throughout KnowinAgent: scalar-first ``[w, x, y, z]``.
Angles in ``rot_x / rot_y / rot_z`` are in degrees; ``so3_log / so3_exp / rot_error_rad``
operate in radians.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


def wrap180(angle_deg: float) -> float:
    """Wrap an angle in degrees into ``(-180, 180]``."""
    v = (float(angle_deg) + 180.0) % 360.0 - 180.0
    return 180.0 if v == -180.0 else v


def finite_vector(values: Sequence[float] | np.ndarray, length: int, name: str = "vector") -> np.ndarray:
    """Convert ``values`` to a 1-D finite float64 array of exact ``length``."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.shape != (length,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite {length}-vector")
    return arr


def rot_x(deg: float) -> np.ndarray:
    a = math.radians(float(deg))
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y(deg: float) -> np.ndarray:
    a = math.radians(float(deg))
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z(deg: float) -> np.ndarray:
    a = math.radians(float(deg))
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def normalize_quat(q: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return a unit ``[w, x, y, z]`` quaternion with non-negative ``w`` when nonzero."""
    v = finite_vector(q, 4, "quaternion")
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("quaternion norm is zero")
    v = v / n
    if v[0] < 0.0:
        v = -v
    return v


def quat_multiply(q1: Sequence[float] | np.ndarray, q2: Sequence[float] | np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = finite_vector(q1, 4, "q1")
    w2, x2, y2, z2 = finite_vector(q2, 4, "q2")
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_to_rot(q: Sequence[float] | np.ndarray) -> np.ndarray:
    w, x, y, z = normalize_quat(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def quat_from_rot(rot: np.ndarray) -> np.ndarray:
    """Shepperd's branch-selected conversion from 3x3 rotation matrix to unit ``[w, x, y, z]``.

    Numerically stable across the entire SO(3) manifold including exact 180-degree half-turns.
    """
    r = np.asarray(rot, dtype=np.float64)
    if r.shape != (3, 3) or not np.all(np.isfinite(r)):
        raise ValueError("rotation must be a finite 3x3 matrix")
    tr = float(r[0, 0] + r[1, 1] + r[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] >= r[1, 1] and r[0, 0] >= r[2, 2]:
        s = math.sqrt(max(0.0, 1.0 + r[0, 0] - r[1, 1] - r[2, 2])) * 2.0
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] >= r[2, 2]:
        s = math.sqrt(max(0.0, 1.0 + r[1, 1] - r[0, 0] - r[2, 2])) * 2.0
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(max(0.0, 1.0 + r[2, 2] - r[0, 0] - r[1, 1])) * 2.0
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    q /= n
    if q[0] < 0.0:
        q = -q
    return q


def axis_angle_to_rot(axis: Sequence[float] | np.ndarray, angle_rad: float) -> np.ndarray:
    """Rodrigues rotation matrix about ``axis`` by ``angle_rad``."""
    u = finite_vector(axis, 3, "axis")
    n = float(np.linalg.norm(u))
    if n < 1e-12 or abs(float(angle_rad)) < 1e-15:
        return np.eye(3, dtype=np.float64)
    x, y, z = u / n
    c = math.cos(float(angle_rad))
    s = math.sin(float(angle_rad))
    v = 1.0 - c
    return np.array(
        [
            [v * x * x + c, v * x * y - s * z, v * x * z + s * y],
            [v * x * y + s * z, v * y * y + c, v * y * z - s * x],
            [v * x * z - s * y, v * y * z + s * x, v * z * z + c],
        ],
        dtype=np.float64,
    )


def so3_exp(omega: Sequence[float] | np.ndarray) -> np.ndarray:
    """Exponential map so(3) -> SO(3)."""
    w = finite_vector(omega, 3, "omega")
    angle = float(np.linalg.norm(w))
    if angle < 1e-12:
        wx, wy, wz = w
        return np.array(
            [[1.0, -wz, wy], [wz, 1.0, -wx], [-wy, wx, 1.0]],
            dtype=np.float64,
        )
    return axis_angle_to_rot(w / angle, angle)


def so3_log(rot: np.ndarray) -> np.ndarray:
    """Singularity-free logarithm SO(3) -> so(3) via Shepperd quaternion extraction.

    Preserves exact axis signs at angle == pi (where R - R^T == 0).
    """
    q = quat_from_rot(rot)
    w = float(np.clip(q[0], -1.0, 1.0))
    vec = q[1:4]
    vnorm = float(np.linalg.norm(vec))
    if vnorm < 1e-12:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * math.atan2(vnorm, w)
    return (angle / vnorm) * vec


def rot_error_rad(r_a: np.ndarray, r_b: np.ndarray) -> float:
    """Geodesic angle in ``[0, pi]`` between two 3x3 rotation matrices."""
    return float(np.linalg.norm(so3_log(np.asarray(r_a, dtype=np.float64).T @ np.asarray(r_b, dtype=np.float64))))


def quat_slerp(q0: Sequence[float] | np.ndarray, q1: Sequence[float] | np.ndarray, t: float) -> np.ndarray:
    """Shortest-arc spherical linear interpolation between unit ``[w, x, y, z]`` quaternions."""
    a = normalize_quat(q0)
    b = normalize_quat(q1)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    u = float(np.clip(t, 0.0, 1.0))
    if dot > 0.999999:
        out = (1.0 - u) * a + u * b
        return out / float(np.linalg.norm(out))
    theta = math.acos(min(1.0, dot))
    sin_theta = math.sin(theta)
    wa = math.sin((1.0 - u) * theta) / sin_theta
    wb = math.sin(u * theta) / sin_theta
    out = wa * a + wb * b
    return out / float(np.linalg.norm(out))


def rot_slerp(r0: np.ndarray, r1: np.ndarray, t: float) -> np.ndarray:
    """Shortest-arc geodesic interpolation on SO(3), exact even at 180 degrees."""
    q = quat_slerp(quat_from_rot(r0), quat_from_rot(r1), t)
    return quat_to_rot(q)


@dataclass(frozen=True)
class Pose:
    """Rigid 3D pose represented by position ``[x, y, z]`` (m) and unit quaternion ``[w, x, y, z]``."""

    position: np.ndarray
    quaternion: np.ndarray

    def __post_init__(self) -> None:
        pos = finite_vector(self.position, 3, "position")
        quat = normalize_quat(self.quaternion)
        pos.setflags(write=False)
        quat.setflags(write=False)
        object.__setattr__(self, "position", pos)
        object.__setattr__(self, "quaternion", quat)

    @classmethod
    def from_array(cls, values: Sequence[float] | np.ndarray) -> "Pose":
        arr = finite_vector(values, 7, "pose")
        return cls(arr[:3], arr[3:7])

    @classmethod
    def from_matrix(cls, mat: np.ndarray) -> "Pose":
        m = np.asarray(mat, dtype=np.float64)
        if m.shape != (4, 4) or not np.all(np.isfinite(m)):
            raise ValueError("pose matrix must be finite 4x4")
        return cls(m[:3, 3], quat_from_rot(m[:3, :3]))

    @classmethod
    def from_rot_pos(cls, rot: np.ndarray, pos: Sequence[float] | np.ndarray) -> "Pose":
        return cls(pos, quat_from_rot(rot))

    def rotation(self) -> np.ndarray:
        return quat_to_rot(self.quaternion)

    def matrix(self) -> np.ndarray:
        m = np.eye(4, dtype=np.float64)
        m[:3, :3] = self.rotation()
        m[:3, 3] = self.position
        return m

    def array(self) -> np.ndarray:
        return np.concatenate([self.position, self.quaternion])

    def transform_point(self, point_local: Sequence[float] | np.ndarray) -> np.ndarray:
        return self.position + self.rotation() @ finite_vector(point_local, 3, "point")

    def inverse(self) -> "Pose":
        rt = self.rotation().T
        return Pose.from_rot_pos(rt, -(rt @ self.position))

    def compose(self, other: "Pose") -> "Pose":
        return Pose.from_matrix(self.matrix() @ other.matrix())

    def errors_to(self, other: "Pose") -> tuple[float, float]:
        """Return ``(position_error_m, rotation_error_rad)`` to ``other``."""
        dp = float(np.linalg.norm(self.position - other.position))
        da = rot_error_rad(self.rotation(), other.rotation())
        return dp, da

    def interpolate(self, other: "Pose", t: float) -> "Pose":
        u = float(np.clip(t, 0.0, 1.0))
        pos = (1.0 - u) * self.position + u * other.position
        quat = quat_slerp(self.quaternion, other.quaternion, u)
        return Pose(pos, quat)

    def as_list(self, digits: int = 5) -> list[float]:
        return [round(float(v), digits) for v in self.array()]
