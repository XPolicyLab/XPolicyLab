"""General moving-target linear velocity estimation and intercept planning."""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np

from knowin_agent.core.se3 import finite_vector
from knowin_agent.runtime.engine import RobotRuntime


def build_tracking_ops(rt: RobotRuntime) -> dict[str, Callable[..., Any]]:
    """General timestamped moving-target tracking primitives (no task-specific assumptions)."""

    def kinematic_track(
        samples: Sequence[tuple[int, Sequence[float]]],
        *,
        lead_ticks: float = 0.0,
        closing_latency_ticks: float = 4.0,
    ) -> dict[str, Any]:
        """Estimate constant-velocity trajectory ``p(t) = p0 + v * (t - t0)`` from ``(tick, xyz)`` samples
        and predict the intercept position after ``lead_ticks + closing_latency_ticks``."""
        if len(samples) < 2:
            raise ValueError("kinematic_track requires at least 2 (tick, xyz) samples")
        ts = np.array([float(t) for t, _ in samples], dtype=np.float64)
        pts = np.vstack([finite_vector(p, 3, "sample_xyz") for _, p in samples])
        dt = ts - ts[0]
        if float(np.ptp(dt)) < 1e-6:
            raise ValueError("samples must have distinct timestamps")
        # Linear least-squares velocity per axis (m / tick).
        a_mat = np.column_stack([np.ones_like(dt), dt])
        coef, _, _, _ = np.linalg.lstsq(a_mat, pts, rcond=None)
        p0 = coef[0]
        vel = coef[1]
        resid = pts - (p0[None, :] + dt[:, None] * vel[None, :])
        rms_err = float(np.sqrt(np.mean(np.sum(resid * resid, axis=1))))

        t_now = float(rt.tick)
        t_pred = t_now + float(lead_ticks) + float(closing_latency_ticks)
        p_pred = p0 + (t_pred - ts[0]) * vel
        speed_m_per_tick = float(np.linalg.norm(vel))
        return {
            "status": "estimated",
            "velocity_m_per_tick": [round(float(v), 5) for v in vel],
            "speed_m_per_tick": round(speed_m_per_tick, 5),
            "rms_fit_error_m": round(rms_err, 5),
            "predicted_tick": round(t_pred, 2),
            "predicted_xyz": [round(float(v), 4) for v in p_pred],
        }

    def wait_for_intercept(
        target_ticks: float,
        *,
        max_wait_ticks: int = 80,
    ) -> dict[str, Any]:
        """Wait until ``rt.tick`` reaches ``round(target_ticks)`` (rounded, never truncated early)."""
        rem_ticks = int(round(float(target_ticks) - float(rt.tick)))
        if rem_ticks <= 0:
            return {"status": "ready", "waited_ticks": 0, "tick": rt.tick}
        wait_n = min(rem_ticks, max(1, int(max_wait_ticks)))
        rt.wait(ticks=wait_n)
        return {"status": "ready" if wait_n == rem_ticks else "capped", "waited_ticks": wait_n, "tick": rt.tick}

    return {
        "kinematic_track": kinematic_track,
        "wait_for_intercept": wait_for_intercept,
    }
