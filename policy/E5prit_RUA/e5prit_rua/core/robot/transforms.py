"""Rigid-body SO(3) and SE(3) math using unit scalar-first quaternions [w, x, y, z].

Elementary axis generators operate in degrees; exponential/logarithmic maps and
angular separation metrics operate in radians.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

_EPS_NORM = 1e-12
_EPS_ANGLE = 1e-15
_SLERP_LINEAR_COS = 0.999999


@dataclass(frozen=True)
class Pose:
    """Immutable 3D rigid frame holding position (m) and [w, x, y, z] quaternion."""

    position: np.ndarray
    quaternion: np.ndarray

    def __post_init__(self) -> None:
        locked_pos = _freeze_f64(
            finite_vector(self.position, 3, "position"),
        )
        locked_quat = _freeze_f64(
            normalize_quat(self.quaternion),
        )
        object.__setattr__(self, "position", locked_pos)
        object.__setattr__(self, "quaternion", locked_quat)

    @classmethod
    def from_array(cls, values: Sequence[float] | np.ndarray) -> Pose:
        packed = finite_vector(values, 7, "pose")
        return cls(position=packed[:3], quaternion=packed[3:7])

    @classmethod
    def from_rot_pos(
        cls,
        rot: np.ndarray,
        pos: Sequence[float] | np.ndarray,
    ) -> Pose:
        return cls(position=pos, quaternion=quat_from_rot(rot))

    @classmethod
    def from_matrix(cls, mat: np.ndarray) -> Pose:
        hom = _as_finite_matrix(mat, 4, "pose matrix")
        return cls(position=hom[:3, 3], quaternion=quat_from_rot(hom[:3, :3]))

    def rotation(self) -> np.ndarray:
        return quat_to_rot(self.quaternion)

    def matrix(self) -> np.ndarray:
        hom = np.identity(4, dtype=np.float64)
        hom[0:3, 0:3] = self.rotation()
        hom[0:3, 3] = self.position
        return hom

    def array(self) -> np.ndarray:
        return np.hstack((self.position, self.quaternion))

    def transform_point(self, point_local: Sequence[float] | np.ndarray) -> np.ndarray:
        local_xyz = finite_vector(point_local, 3, "point")
        return self.position + self.rotation() @ local_xyz

    def inverse(self) -> Pose:
        inv_rot = self.rotation().T
        inv_pos = -(inv_rot @ self.position)
        return Pose.from_rot_pos(inv_rot, inv_pos)

    def compose(self, other: Pose) -> Pose:
        left_rot = self.rotation()
        combined_rot = left_rot @ other.rotation()
        combined_pos = self.position + left_rot @ other.position
        return Pose.from_rot_pos(combined_rot, combined_pos)

    def errors_to(self, other: Pose) -> tuple[float, float]:
        """Return translational distance in meters and geodesic angle in radians."""
        delta_pos = float(np.linalg.norm(other.position - self.position))
        delta_ang = rot_error_rad(self.rotation(), other.rotation())
        return (delta_pos, delta_ang)

    def interpolate(self, other: Pose, t: float) -> Pose:
        alpha = float(np.clip(t, 0.0, 1.0))
        blended_pos = self.position + alpha * (other.position - self.position)
        blended_quat = quat_slerp(self.quaternion, other.quaternion, alpha)
        return Pose(position=blended_pos, quaternion=blended_quat)

    def as_list(self, digits: int = 5) -> list[float]:
        return [round(float(entry), digits) for entry in self.array().tolist()]


def rot_slerp(r0: np.ndarray, r1: np.ndarray, t: float) -> np.ndarray:
    """Blend between two 3x3 orientation matrices along the shortest geodesic."""
    q_start = quat_from_rot(r0)
    q_end = quat_from_rot(r1)
    return quat_to_rot(quat_slerp(q_start, q_end, t))


def quat_slerp(
    q0: Sequence[float] | np.ndarray,
    q1: Sequence[float] | np.ndarray,
    t: float,
) -> np.ndarray:
    """Spherical linear interpolation across the shorter great-circle arc."""
    start = normalize_quat(q0)
    target = normalize_quat(q1)
    alignment = float(np.dot(start, target))
    if alignment < 0.0:
        target = -target
        alignment = -alignment
    alpha = float(np.clip(t, 0.0, 1.0))
    if alignment >= _SLERP_LINEAR_COS:
        mixed = start + alpha * (target - start)
        return mixed / float(np.linalg.norm(mixed))
    half_arc = math.acos(min(1.0, alignment))
    denom = math.sin(half_arc)
    coeff_a = math.sin((1.0 - alpha) * half_arc) / denom
    coeff_b = math.sin(alpha * half_arc) / denom
    mixed = coeff_a * start + coeff_b * target
    return mixed / float(np.linalg.norm(mixed))


def rot_error_rad(r_a: np.ndarray, r_b: np.ndarray) -> float:
    """Shortest angular distance in radians between orientations r_a and r_b."""
    mat_a = _as_finite_matrix(r_a, 3, "r_a")
    mat_b = _as_finite_matrix(r_b, 3, "r_b")
    rel_vec = so3_log(mat_a.T @ mat_b)
    return float(np.linalg.norm(rel_vec))


def so3_log(rot: np.ndarray) -> np.ndarray:
    """Logarithmic map SO(3) -> R^3, robust near half-turn rotations."""
    unit_q = quat_from_rot(rot)
    scalar = float(np.clip(unit_q[0], -1.0, 1.0))
    imag = unit_q[1:4]
    imag_norm = float(np.linalg.norm(imag))
    if imag_norm < _EPS_NORM:
        return np.zeros((3,), dtype=np.float64)
    theta = 2.0 * math.atan2(imag_norm, scalar)
    return imag * (theta / imag_norm)


def so3_exp(omega: Sequence[float] | np.ndarray) -> np.ndarray:
    """Exponential map R^3 -> SO(3) from a radian rotation vector."""
    rot_vec = finite_vector(omega, 3, "omega")
    mag = float(np.linalg.norm(rot_vec))
    if mag < _EPS_NORM:
        return np.identity(3, dtype=np.float64) + _skew_symmetric(rot_vec)
    return axis_angle_to_rot(rot_vec / mag, mag)


def axis_angle_to_rot(
    axis: Sequence[float] | np.ndarray,
    angle_rad: float,
) -> np.ndarray:
    """Evaluate Rodrigues formula for turning about axis by angle_rad."""
    raw_axis = finite_vector(axis, 3, "axis")
    axis_norm = float(np.linalg.norm(raw_axis))
    theta = float(angle_rad)
    if axis_norm < _EPS_NORM or abs(theta) < _EPS_ANGLE:
        return np.identity(3, dtype=np.float64)
    unit_axis = raw_axis / axis_norm
    skew = _skew_symmetric(unit_axis)
    sin_t = math.sin(theta)
    versine = 1.0 - math.cos(theta)
    return np.identity(3, dtype=np.float64) + sin_t * skew + versine * (skew @ skew)


def quat_from_rot(rot: np.ndarray) -> np.ndarray:
    """Convert a 3x3 direction cosine matrix into canonical [w, x, y, z] form."""
    dcm = _as_finite_matrix(rot, 3, "rotation")
    pivot = _select_shepperd_pivot(dcm)
    raw_q = _extract_shepperd_quat(dcm, pivot)
    mag = float(np.linalg.norm(raw_q))
    if mag < _EPS_NORM:
        return np.asarray((1.0, 0.0, 0.0, 0.0), dtype=np.float64)
    return _canonical_hemisphere(raw_q / mag)


def quat_to_rot(q: Sequence[float] | np.ndarray) -> np.ndarray:
    """Build a 3x3 rotation matrix from a [w, x, y, z] quaternion."""
    unit_q = normalize_quat(q)
    scalar = float(unit_q[0])
    skew = _skew_symmetric(unit_q[1:4])
    return np.identity(3, dtype=np.float64) + (2.0 * scalar) * skew + 2.0 * (skew @ skew)


def quat_multiply(
    q1: Sequence[float] | np.ndarray,
    q2: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Hamilton product of two scalar-first quaternions."""
    lhs = finite_vector(q1, 4, "q1")
    rhs = finite_vector(q2, 4, "q2")
    s1, v1 = float(lhs[0]), lhs[1:4]
    s2, v2 = float(rhs[0]), rhs[1:4]
    scalar_part = s1 * s2 - float(np.dot(v1, v2))
    vector_part = s1 * v2 + s2 * v1 + np.cross(v1, v2)
    return np.asarray(
        (scalar_part, float(vector_part[0]), float(vector_part[1]), float(vector_part[2])),
        dtype=np.float64,
    )


def normalize_quat(q: Sequence[float] | np.ndarray) -> np.ndarray:
    """Normalize [w, x, y, z] to unit norm on the non-negative scalar hemisphere."""
    raw = finite_vector(q, 4, "quaternion")
    mag = float(np.linalg.norm(raw))
    if mag < _EPS_NORM:
        raise ValueError("quaternion norm is zero")
    return _canonical_hemisphere(raw / mag)


def rot_x(deg: float) -> np.ndarray:
    """Right-handed X-axis rotation specified in degrees."""
    return _cardinal_rotation(0, deg)


def rot_y(deg: float) -> np.ndarray:
    """Right-handed Y-axis rotation specified in degrees."""
    return _cardinal_rotation(1, deg)


def rot_z(deg: float) -> np.ndarray:
    """Right-handed Z-axis rotation specified in degrees."""
    return _cardinal_rotation(2, deg)


def finite_vector(
    values: Sequence[float] | np.ndarray,
    length: int,
    name: str = "vector",
) -> np.ndarray:
    """Coerce values to a contiguous 1-D finite float64 array of exact length."""
    vec = np.asarray(values, dtype=np.float64).ravel()
    if vec.size != length or not bool(np.isfinite(vec).all()):
        raise ValueError(f"{name} must be a finite {length}-vector")
    return vec


def wrap180(angle_deg: float) -> float:
    """Fold an angle in degrees onto the half-open interval (-180, 180]."""
    shifted = (float(angle_deg) + 180.0) % 360.0 - 180.0
    if shifted == -180.0:
        return 180.0
    return shifted


def _freeze_f64(vec: np.ndarray) -> np.ndarray:
    copy = np.array(vec, dtype=np.float64, copy=True)
    copy.setflags(write=False)
    return copy


def _canonical_hemisphere(unit_q: np.ndarray) -> np.ndarray:
    return -unit_q if float(unit_q[0]) < 0.0 else unit_q


def _as_finite_matrix(mat: np.ndarray, size: int, label: str) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape != (size, size) or not bool(np.isfinite(arr).all()):
        raise ValueError(f"{label} must be a finite {size}x{size} matrix")
    return arr


def _skew_symmetric(vec: np.ndarray) -> np.ndarray:
    vx, vy, vz = float(vec[0]), float(vec[1]), float(vec[2])
    return np.asarray(
        (
            (0.0, -vz, vy),
            (vz, 0.0, -vx),
            (-vy, vx, 0.0),
        ),
        dtype=np.float64,
    )


def _cardinal_rotation(axis_index: int, angle_deg: float) -> np.ndarray:
    radians = math.radians(float(angle_deg))
    cos_a = math.cos(radians)
    sin_a = math.sin(radians)
    mat = np.identity(3, dtype=np.float64)
    idx_a = (axis_index + 1) % 3
    idx_b = (axis_index + 2) % 3
    mat[idx_a, idx_a] = cos_a
    mat[idx_b, idx_b] = cos_a
    mat[idx_a, idx_b] = -sin_a
    mat[idx_b, idx_a] = sin_a
    return mat


def _select_shepperd_pivot(dcm: np.ndarray) -> int:
    diag_trace = float(np.trace(dcm))
    if diag_trace > 0.0:
        return 0
    return int(np.argmax(np.diag(dcm))) + 1


def _extract_shepperd_quat(dcm: np.ndarray, pivot: int) -> np.ndarray:
    d00, d11, d22 = float(dcm[0, 0]), float(dcm[1, 1]), float(dcm[2, 2])
    if pivot == 0:
        scale = 2.0 * math.sqrt(d00 + d11 + d22 + 1.0)
        return np.asarray(
            (
                0.25 * scale,
                (float(dcm[2, 1]) - float(dcm[1, 2])) / scale,
                (float(dcm[0, 2]) - float(dcm[2, 0])) / scale,
                (float(dcm[1, 0]) - float(dcm[0, 1])) / scale,
            ),
            dtype=np.float64,
        )
    if pivot == 1:
        scale = 2.0 * math.sqrt(max(0.0, 1.0 + d00 - d11 - d22))
        return np.asarray(
            (
                (float(dcm[2, 1]) - float(dcm[1, 2])) / scale,
                0.25 * scale,
                (float(dcm[0, 1]) + float(dcm[1, 0])) / scale,
                (float(dcm[0, 2]) + float(dcm[2, 0])) / scale,
            ),
            dtype=np.float64,
        )
    if pivot == 2:
        scale = 2.0 * math.sqrt(max(0.0, 1.0 + d11 - d00 - d22))
        return np.asarray(
            (
                (float(dcm[0, 2]) - float(dcm[2, 0])) / scale,
                (float(dcm[0, 1]) + float(dcm[1, 0])) / scale,
                0.25 * scale,
                (float(dcm[1, 2]) + float(dcm[2, 1])) / scale,
            ),
            dtype=np.float64,
        )
    scale = 2.0 * math.sqrt(max(0.0, 1.0 + d22 - d00 - d11))
    return np.asarray(
        (
            (float(dcm[1, 0]) - float(dcm[0, 1])) / scale,
            (float(dcm[0, 2]) + float(dcm[2, 0])) / scale,
            (float(dcm[1, 2]) + float(dcm[2, 1])) / scale,
            0.25 * scale,
        ),
        dtype=np.float64,
    )
