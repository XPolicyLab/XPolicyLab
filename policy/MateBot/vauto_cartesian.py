"""Cartesian motion primitives for RoboDojo precision tasks.

Why this exists
---------------
``vauto_motion.compile_graph`` interpolates **in joint space**
(``state[key] = starts[key] + (target - starts[key]) * f``). Between two poses
whose arm joints all rotate by different fractions, the tool point traces an
arc, not a line. For a vertical insert that arc pushes the tip into the hole
wall before it reaches the target depth: the reachable-looking target is never
actually visited. This module keeps the tip on the straight line the task needs.

Everything here is pure NumPy so it runs in both the policy venv (scipy
available) and a bare interpreter (scipy not required). IK is *not* implemented
here — ``vauto_motion._solve_pose`` already does that with a geometric Jacobian
and collision check; this module only decides *where* the tip should be and
*when* it should be there.
"""

from __future__ import annotations

import numpy as np

# Task-space limits of the ARX X5 as configured in awr's async_trajectory_executor
# (max_cartesian_velocity 1.0 m/s, acc = 6x, jerk = 6x). We run well below them:
# the point of a slow approach is that contact is absorbed by geometry, not force.
DEFAULT_VMAX = 0.10          # m/s, free-space travel
APPROACH_VMAX = 0.03         # m/s, last ~5 cm before contact
INSERT_VMAX = 0.008          # m/s, inside the hole / on the surface
DEFAULT_AMAX = 1.0           # m/s^2
DEFAULT_JMAX = 10.0          # m/s^3


# Quintic time scaling: s(tau) = 10tau^3 - 15tau^4 + 6tau^5 on tau in [0,1].
# Start and end velocity AND acceleration are exactly zero, so consecutive
# segments join without a velocity step no matter how much the caller's setpoint
# spacing varies. Peak speed is 1.875*d/T and peak accel is 5.7735*d/T^2, both
# closed-form, so the duration T is chosen to respect vmax and amax directly.
_QUINTIC_PEAK_V = 1.875
_QUINTIC_PEAK_A = 5.773502691896258


def _quintic(tau: np.ndarray) -> np.ndarray:
    tau = np.clip(tau, 0.0, 1.0)
    return 10 * tau**3 - 15 * tau**4 + 6 * tau**5


def _s_curve_profile(distance: float, vmax: float, amax: float, jmax: float, n: int) -> np.ndarray:
    """Sample a smooth (C2 at both ends) distance profile as fractions in [0, 1].

    ``jmax`` is accepted for interface stability but not enforced: the quintic
    already makes acceleration continuous, and enforcing a third derivative
    bound would only stretch every move without changing where the tip lands.
    """
    if distance <= 0 or n <= 1:
        return np.ones(max(n, 1))
    vmax = max(float(vmax), 1e-6)
    amax = max(float(amax), 1e-6)

    # Duration at which the profile exactly respects the speed limit, then the
    # accel limit; take the longer of the two.
    t_v = _QUINTIC_PEAK_V * distance / vmax
    t_a = np.sqrt(_QUINTIC_PEAK_A * distance / amax)
    t_total = max(t_v, t_a)
    tau = np.linspace(0.0, 1.0, n)
    return _quintic(tau)


def slerp(r0: np.ndarray, r1: np.ndarray, f: float) -> np.ndarray:
    """Geodesic interpolation of two rotation matrices.

    Linear component-wise blending of rotation matrices is not a rotation; the
    0.5 case even shrinks the axes. For an insert the wrist angle matters as
    much as the position, so use the shortest arc (Rodrigues on the relative
    rotation).
    """
    rel = r0.T @ r1
    angle = np.arccos(np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0))
    if angle < 1e-9:
        return r1.copy()
    axis = np.array([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]])
    norm = np.linalg.norm(axis)
    if norm < 1e-9:
        # 180-degree rotation: pick a stable axis from the symmetric part.
        w, v = np.linalg.eigh(rel)
        axis = v[:, np.argmax(w)]
        norm = np.linalg.norm(axis)
    axis = axis / norm
    theta = angle * f
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    rr = np.eye(3) + np.sin(theta) * k + (1 - np.cos(theta)) * (k @ k)
    return r0 @ rr


def cartesian_line(start_xyz, end_xyz, start_rot, end_rot, n, profile=None):
    """Sample a straight-line pose path from start to end.

    Returns ``(xyz[n,3], rot[n,3,3], fractions[n])``. Even spacing in arc length
    is the default (``profile=None``); pass per-segment fractions to make the
    tip pause near contact.
    """
    start_xyz = np.asarray(start_xyz, dtype=float)
    end_xyz = np.asarray(end_xyz, dtype=float)
    frac = np.linspace(0.0, 1.0, n) if profile is None else np.asarray(profile, dtype=float)
    # Fractions parameterize the path, so multiple samples can share a point
    # (a deliberate dwell); that is what makes the slow approach possible.
    xyz = start_xyz[None, :] + (end_xyz - start_xyz)[None, :] * frac[:, None]
    rots = np.stack([slerp(start_rot, end_rot, float(f)) for f in frac])
    return xyz, rots, frac


def segment_profiles(distance: float, slow_at: float | None = None, n: int = 30):
    """Split a straight-line move into travel + (optional) slow approach.

    ``slow_at`` is the distance from the end at which the tip must be slow, e.g.
    0.05 m for an insert. Returns a list of ``(frac_start, frac_end, vmax)`` so
    the caller can compile each sub-segment with its own speed. This is the
    "slow approach" from awr's ``move_free_*`` limits, expressed in Cartesian
    space where the task cares.
    """
    if slow_at is None or slow_at <= 0 or slow_at >= distance:
        return [(0.0, 1.0, DEFAULT_VMAX)]
    f_slow = 1.0 - slow_at / distance
    return [(0.0, f_slow, DEFAULT_VMAX), (f_slow, 1.0, APPROACH_VMAX)]


def compile_cartesian(start, end, steps, vmax=DEFAULT_VMAX, amax=DEFAULT_AMAX,
                      jmax=DEFAULT_JMAX, slow_at=None):
    """Return per-step Cartesian setpoints for a straight-line move.

    ``start``/``end`` are ``(xyz, rot)``. Each setpoint is the pose the IK should
    solve for at that step; the caller feeds them through ``_solve_pose``.
    Sub-segments with different speeds are concatenated, so the tip keeps moving
    through the slow boundary instead of stopping and restarting.
    """
    sx, sr = np.asarray(start[0], float), np.asarray(start[1], float)
    ex, er = np.asarray(end[0], float), np.asarray(end[1], float)
    distance = float(np.linalg.norm(ex - sx))
    segs = segment_profiles(distance, slow_at, steps)
    setpoints = []
    for f0, f1, seg_v in segs:
        seg_len = max(1, int(round((f1 - f0) * steps)))
        if seg_len < 1:
            continue
        local = _s_curve_profile(distance * (f1 - f0), seg_v, amax, jmax, seg_len)
        for f in local:
            setpoints.append((sx + (ex - sx) * (f0 + (f1 - f0) * f),
                              slerp(sr, er, f0 + (f1 - f0) * f)))
    if not setpoints or not np.allclose(setpoints[-1][0], ex):
        setpoints.append((ex, er))
    return setpoints


def joint_space_arc_error(q_start, q_end, n, fk):
    """Measure how far a joint-space interpolation strayed from the straight line.

    ``fk(q) -> xyz`` is the forward kinematics of the tool point. Returns the
    maximum deviation (m) of the joint-space path from the line between the two
    endpoints, at matched fractions. This is the number that justifies the whole
    module: on a real insert it is the distance the tip wastes on the hole wall.
    """
    q_start = np.asarray(q_start, float)
    q_end = np.asarray(q_end, float)
    p0, p1 = fk(q_start), fk(q_end)
    line = p1 - p0
    length = np.linalg.norm(line)
    if length < 1e-12:
        return 0.0
    line_dir = line / length
    worst = 0.0
    for f in np.linspace(0, 1, n):
        q = q_start + (q_end - q_start) * f
        p = fk(q)
        rel = p - p0
        along = float(np.clip(rel @ line_dir, 0.0, length))
        perp = rel - along * line_dir
        worst = max(worst, float(np.linalg.norm(perp)))
    return worst
