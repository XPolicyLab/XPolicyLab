"""SE(3) trajectory interpolation: cubic Hermite position + SO(3) SLERP."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from tvwla.math_utils.lie import slerp_so3
from tvwla.schemas.ipc import SE3Waypoint

_PHASE_INDEX = {
    "approach": 0,
    "pregrasp": 1,
    "grasp": 2,
    "lift": 3,
    "move": 4,
    "release": 5,
    "retract": 6,
    "push": 2,
}


@dataclass(frozen=True)
class InterpolatedTarget:
    position: np.ndarray  # (3,)
    rotation: np.ndarray  # (3, 3)
    grip_width: float
    nominal_force: float
    phase: str
    phase_encoding: np.ndarray  # (2,) -> [phase_norm, segment_progress]
    check_contact: bool
    finished: bool


class SE3TrajectoryInterpolator:
    """Piecewise cubic Hermite (R^3) + geodesic SLERP (SO(3)) waypoint interpolator."""

    def __init__(self, waypoints: List[SE3Waypoint]) -> None:
        if not waypoints:
            raise ValueError("Trajectory requires at least one waypoint.")
        self._wps = sorted(waypoints, key=lambda w: w.t_sec)
        self._tangents = self._compute_hermite_tangents(self._wps)

    @property
    def duration_s(self) -> float:
        return float(self._wps[-1].t_sec)

    @staticmethod
    def _compute_hermite_tangents(wps: List[SE3Waypoint]) -> List[np.ndarray]:
        """Catmull-Rom / zero-endpoint tangents for C1-smooth velocity profiles."""
        n = len(wps)
        tangents = [np.zeros(3, dtype=np.float64) for _ in range(n)]
        if n <= 2:
            return tangents
        for i in range(1, n - 1):
            dt = max(wps[i + 1].t_sec - wps[i - 1].t_sec, 1e-4)
            # Zero velocity at contact/grasp transitions to prevent overshoot impacts
            if wps[i].phase in ("grasp", "pregrasp", "release", "retract"):
                tangents[i] = np.zeros(3, dtype=np.float64)
            else:
                tangents[i] = (wps[i + 1].position - wps[i - 1].position) / dt
        return tangents

    def sample(self, t_elapsed: float) -> InterpolatedTarget:
        wps = self._wps
        if len(wps) == 1 or t_elapsed <= wps[0].t_sec:
            w0 = wps[0]
            return InterpolatedTarget(
                position=w0.position.copy(),
                rotation=w0.rotation.copy(),
                grip_width=w0.grip_width,
                nominal_force=w0.nominal_force,
                phase=w0.phase,
                phase_encoding=np.array([_PHASE_INDEX.get(w0.phase, 0) / 6.0, 0.0], dtype=np.float32),
                check_contact=w0.check_contact,
                finished=(len(wps) == 1 and t_elapsed >= w0.t_sec),
            )

        if t_elapsed >= wps[-1].t_sec:
            wn = wps[-1]
            return InterpolatedTarget(
                position=wn.position.copy(),
                rotation=wn.rotation.copy(),
                grip_width=wn.grip_width,
                nominal_force=wn.nominal_force,
                phase=wn.phase,
                phase_encoding=np.array([_PHASE_INDEX.get(wn.phase, 6) / 6.0, 1.0], dtype=np.float32),
                check_contact=wn.check_contact,
                finished=True,
            )

        # Locate active segment [i, i+1]
        idx = 0
        for i in range(len(wps) - 1):
            if wps[i].t_sec <= t_elapsed <= wps[i + 1].t_sec:
                idx = i
                break

        w0, w1 = wps[idx], wps[idx + 1]
        dt = max(w1.t_sec - w0.t_sec, 1e-6)
        u = max(0.0, min(1.0, (t_elapsed - w0.t_sec) / dt))
        u2, u3 = u * u, u * u * u

        # Cubic Hermite basis
        h00 = 2.0 * u3 - 3.0 * u2 + 1.0
        h10 = u3 - 2.0 * u2 + u
        h01 = -2.0 * u3 + 3.0 * u2
        h11 = u3 - u2
        m0 = self._tangents[idx] * dt
        m1 = self._tangents[idx + 1] * dt
        pos = h00 * w0.position + h10 * m0 + h01 * w1.position + h11 * m1

        rot = slerp_so3(w0.rotation, w1.rotation, u)
        grip = (1.0 - u) * w0.grip_width + u * w1.grip_width
        force = (1.0 - u) * w0.nominal_force + u * w1.nominal_force

        phase_norm = _PHASE_INDEX.get(w1.phase, 0) / 6.0
        return InterpolatedTarget(
            position=pos,
            rotation=rot,
            grip_width=float(grip),
            nominal_force=float(force),
            phase=w1.phase,
            phase_encoding=np.array([phase_norm, u], dtype=np.float32),
            check_contact=w1.check_contact or w0.check_contact,
            finished=False,
        )
