"""SO(3) and SE(3) Lie group & Lie algebra operations."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def hat(w: np.ndarray) -> np.ndarray:
    """Map R^3 angular vector to skew-symmetric matrix in so(3)."""
    wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
    return np.array(
        [[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]],
        dtype=np.float64,
    )


def vee(W: np.ndarray) -> np.ndarray:
    """Map skew-symmetric matrix in so(3) to R^3."""
    return np.array([W[2, 1], W[0, 2], W[1, 0]], dtype=np.float64)


def exp_so3(w: np.ndarray) -> np.ndarray:
    """Rodrigues exponential map so(3) -> SO(3) with small-angle stability."""
    w = np.asarray(w, dtype=np.float64)
    theta = float(np.linalg.norm(w))
    W = hat(w)
    if theta < 1e-6:
        t2 = theta * theta
        a = 1.0 - t2 / 6.0 + (t2 * t2) / 120.0
        b = 0.5 - t2 / 24.0 + (t2 * t2) / 720.0
        return np.eye(3, dtype=np.float64) + a * W + b * (W @ W)
    s = math.sin(theta) / theta
    c = (1.0 - math.cos(theta)) / (theta * theta)
    return np.eye(3, dtype=np.float64) + s * W + c * (W @ W)


def log_so3(R: np.ndarray) -> np.ndarray:
    """Logarithm map SO(3) -> so(3) vector w such that exp_so3(w) == R."""
    R = np.asarray(R, dtype=np.float64)
    cos_theta = max(-1.0, min(1.0, 0.5 * (float(np.trace(R)) - 1.0)))
    theta = math.acos(cos_theta)
    if theta < 1e-6:
        return 0.5 * vee(R - R.T)
    if math.pi - theta < 1e-4:
        # Near-pi rotation: extract unit axis from diagonal of (R + I) / 2
        diag = np.maximum(0.5 * (np.diag(R) + 1.0), 0.0)
        axis = np.sqrt(diag)
        idx = int(np.argmax(axis))
        for j in range(3):
            if j != idx and R[idx, j] + R[j, idx] < 0.0:
                axis[j] = -axis[j]
        norm = float(np.linalg.norm(axis))
        return (theta / max(norm, 1e-12)) * axis
    scale = theta / (2.0 * math.sin(theta))
    return scale * vee(R - R.T)


def slerp_so3(R0: np.ndarray, R1: np.ndarray, alpha: float) -> np.ndarray:
    """Geodesic SLERP on SO(3) between R0 (alpha=0) and R1 (alpha=1)."""
    s = max(0.0, min(1.0, float(alpha)))
    rel = log_so3(R0.T @ R1)
    return R0 @ exp_so3(s * rel)


def project_so3(M: np.ndarray) -> np.ndarray:
    """Project a near-orthogonal 3x3 matrix strictly onto SO(3)."""
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0.0:
        U[:, -1] *= -1.0
        R = U @ Vt
    return R


def rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Fixed-axis XYZ (URDF roll-pitch-yaw) rotation matrix Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def make_se3(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def invert_se3(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    p = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -(R.T @ p)
    return T_inv


def pose_error_6d(
    p_des: np.ndarray,
    R_des: np.ndarray,
    p_cur: np.ndarray,
    R_cur: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Base-frame linear & angular pose error (dp, domega) with R_des = exp(domega) @ R_cur."""
    dp = np.asarray(p_des, dtype=np.float64) - np.asarray(p_cur, dtype=np.float64)
    domega = log_so3(np.asarray(R_des, dtype=np.float64) @ np.asarray(R_cur, dtype=np.float64).T)
    return dp, domega
