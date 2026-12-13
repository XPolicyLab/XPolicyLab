"""Closed-form Kabsch SVD SE(3) registration and analytical capsule distance."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from tvwla.math_utils.lie import make_se3


def kabsch_se3(src_pts: np.ndarray, dst_pts: np.ndarray) -> Tuple[np.ndarray, float]:
    """Solve argmin_{T in SE(3)} sum ||R * src_i + t - dst_i||^2 via SVD.

    Args:
        src_pts: (N, 3) points in source frame (e.g. camera frame).
        dst_pts: (N, 3) corresponding points in target frame (e.g. robot base frame).

    Returns:
        T_dst_src: (4, 4) rigid transform in SE(3).
        rmse: Root-mean-square alignment error in meters.
    """
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3 or src.shape[0] < 3:
        raise ValueError(f"Expected matching (N>=3, 3) point sets, got {src.shape} vs {dst.shape}")

    c_src = src.mean(axis=0)
    c_dst = dst.mean(axis=0)
    X = src - c_src
    Y = dst - c_dst

    H = X.T @ Y
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0.0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = c_dst - R @ c_src
    T = make_se3(R, t)

    transformed = (R @ src.T).T + t
    rmse = float(np.sqrt(np.mean(np.sum((transformed - dst) ** 2, axis=1))))
    return T, rmse


def segment_segment_distance(
    p0: np.ndarray,
    p1: np.ndarray,
    q0: np.ndarray,
    q1: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Closest distance and witness points between two 3D line segments [p0,p1] and [q0,q1]."""
    u = p1 - p0
    v = q1 - q0
    w = p0 - q0
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    denom = a * c - b * b

    eps = 1e-10
    if denom < eps:
        s_n, s_d = 0.0, 1.0
        t_n, t_d = e, c
    else:
        s_n = b * e - c * d
        t_n = a * e - b * d
        s_d = t_d = denom
        if s_n < 0.0:
            s_n = 0.0
            t_n = e
            t_d = c
        elif s_n > s_d:
            s_n = s_d
            t_n = e + b
            t_d = c

    if t_n < 0.0:
        t_n = 0.0
        if -d < 0.0:
            s_n = 0.0
        elif -d > a:
            s_n = s_d
        else:
            s_n = -d
            s_d = a
    elif t_n > t_d:
        t_n = t_d
        if (-d + b) < 0.0:
            s_n = 0.0
        elif (-d + b) > a:
            s_n = s_d
        else:
            s_n = -d + b
            s_d = a

    sc = 0.0 if abs(s_n) < eps or abs(s_d) < eps else s_n / s_d
    tc = 0.0 if abs(t_n) < eps or abs(t_d) < eps else t_n / t_d
    cp = p0 + sc * u
    cq = q0 + tc * v
    dist = float(np.linalg.norm(cp - cq))
    return dist, cp, cq
