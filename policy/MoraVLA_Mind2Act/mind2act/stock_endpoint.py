"""Optional 30 Hz post-IK approximation of Endpoint for the stock 4x runner."""

from functools import lru_cache
import numpy as np

ARMS = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12])

VELOCITY_WEIGHT = 1.0
ACCEL_WEIGHT = 0.5
MAX_ADVANCE_MM = 8.0


def _tail_operators():
    """Rows 44..50. Fix 44 (incoming velocity), 45 (anchor) and 50 (goal)."""
    eye = np.eye(7)
    phase = np.arange(4)[None, :, None] / 4.0
    # Five intervals x four physics ticks. The four final hold samples are
    # fixed at the goal and contribute no free variables to the position loss.
    samples = (eye[1:-1, None] * (1.0 - phase) + eye[2:, None] * phase).reshape(20, 7)
    velocity = np.diff(eye, axis=0)
    # Penalize changes from the incoming slope, between intervals and into
    # the mandatory zero slope on the final held command.
    accel = np.diff(np.vstack([velocity, np.zeros(7)]), axis=0)
    v = velocity[1:]
    h = samples.T @ samples / 4.0 + VELOCITY_WEIGHT * (v.T @ v) + ACCEL_WEIGHT * (accel.T @ accel)
    return samples, v, h


_SAMPLES, _VELOCITY, _HESSIAN = _tail_operators()


@lru_cache(maxsize=1)
def _kinematics():
    from .mind2act_x5_kinematics import X5Kinematics
    from .public_memory import MOUNTS, URDF

    return X5Kinematics(URDF, MOUNTS, strict=True)


def _tcp_mm(q):
    """Vectorized X5 FK on the model side. Leading dimensions are arbitrary."""
    angles = q.reshape(-1, 2, 6)
    kin = _kinematics()
    mounts = np.stack([kin.mounts[s] for s in ("left", "right")])
    t = np.broadcast_to(mounts, (*angles.shape[:2], 4, 4))
    for j, (offset, axis) in enumerate(kin.joints):
        x, y, z = axis
        cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
        theta = angles[..., j, None, None]
        rot = np.eye(3) + np.sin(theta) * cross + (1 - np.cos(theta)) * (cross @ cross)
        t = t @ offset
        t[..., :3, :3] = t[..., :3, :3] @ rot
    tcp = t[..., :3, 3] * 1000.0 + t[..., :3, 0] * 145.0
    return tcp.reshape(*q.shape[:-1], 2, 3)


def _check_tcp(base, candidate, target, dtype):
    """Check both arms separately on the command sequence the runner will see."""

    def wire(knots):
        # Include the preceding tick for the initial velocity and two samples
        # of the terminal hold for the final deceleration.
        k = knots.astype(dtype).astype(np.float64)
        return np.vstack((0.25 * k[0] + 0.75 * k[1], _SAMPLES @ k, k[-1], k[-1]))

    def peak(x):
        return np.linalg.norm(x, axis=-1).max(axis=0)

    baseline, trial, ideal = _tcp_mm(
        np.stack(
            [
                wire(base),
                wire(candidate),
                np.vstack((target[-7, -1], target[-6:-1].reshape(20, 12), target[-1, :2])),
            ]
        )
    )
    shift = peak(trial - baseline)
    if np.any(shift > MAX_ADVANCE_MM):
        factor = MAX_ADVANCE_MM / np.maximum(MAX_ADVANCE_MM, shift)
        factor = np.where(shift > MAX_ADVANCE_MM, 0.99 * factor, 1.0)
        candidate = base + (candidate - base) * np.repeat(factor, 6)
        trial = _tcp_mm(wire(candidate))
    ok = peak(trial - baseline) <= MAX_ADVANCE_MM
    ok &= peak((trial - ideal)[1:]) <= peak((baseline - ideal)[1:]) + 1.0e-7
    vb, vt = np.diff(baseline, axis=0), np.diff(trial, axis=0)
    # The unmodified incoming interval is included only for differencing.
    ok &= peak(vt[1:]) <= peak(vb[1:]) + 1.0e-7
    ok &= peak(np.diff(vt, axis=0)) <= peak(np.diff(vb, axis=0)) + 1.0e-7
    ok &= np.linalg.norm(vt[-2], axis=-1) <= np.linalg.norm(vb[-2], axis=-1) + 1.0e-7
    return np.where(np.repeat(ok, 6)[None, :], candidate, base)


def _spread_tail(fit, q, target, dtype):
    """Bounded local refit of four knots. No lookahead outside this chunk."""
    if len(q) < 7:
        return fit
    base = fit[-7:]
    goal = q[-1] - q[-2]
    # Only advance a joint towards its own current target, never pull
    # motion back through a stationary section or a direction change.
    same = np.diff(q[-6:], axis=0) * goal > 0.0
    active = np.logical_and.accumulate(same[::-1], axis=0)[::-1][:-1]
    toward = np.where(active, q[-5:-1] - base[2:-1], 0.0)
    lo, hi = np.minimum(toward, 0.0), np.maximum(toward, 0.0)
    # Fit position at 120 Hz and match desired per-interval displacement
    # between the first ticks. Optimize offsets to avoid a large DC term.
    ideal = target[-6:-1].reshape(20, -1)
    desired_v = np.diff(target[-6:, 0, :], axis=0)
    rhs = _SAMPLES.T @ ideal / 4.0 + VELOCITY_WEIGHT * _VELOCITY.T @ desired_v
    residual = (rhs - _HESSIAN @ base)[2:-1]
    h = _HESSIAN[2:-1, 2:-1]
    offsets = np.zeros_like(residual)
    # Four scalar coordinates per joint, all twelve joints in parallel.
    for _ in range(16):
        for j in range(4):
            step = (residual[j] - h[j] @ offsets) / h[j, j]
            offsets[j] = np.clip(offsets[j] + step, lo[j], hi[j])
    candidate = base.copy()
    candidate[2:-1] += offsets

    # Never trade the terminal jump for a higher peak elsewhere in the
    # adjusted intervals. Use the original fit on any offending joint.
    def peaks(knots):
        speed = np.diff(knots, axis=0)
        change = np.diff(speed, axis=0, append=np.zeros((1, knots.shape[1])))
        return np.max(abs(speed[1:]), axis=0), np.max(abs(change), axis=0)

    orig_v, orig_a = peaks(base)
    new_v, new_a = peaks(candidate)
    keep = (new_v <= orig_v) & (new_a <= orig_a)
    candidate[:, ~keep] = base[:, ~keep]
    if np.array_equal(base, candidate):
        return fit
    result = fit.copy()
    result[-5:-1] = _check_tcp(base, candidate, target, dtype)[2:-1]
    return result


def adapt_chunk(actions, previous, method="fit"):
    """Return joint14 commands. Input is already IK-converted, with V3 grips.

    previous is the preceding *unfiltered* final arm target (12 radians), or
    measured arm position at the first observation. No future chunk is used.
    """
    src = np.asarray(actions)
    start = np.asarray(previous, np.float64)
    if src.ndim != 2 or src.shape[1] != 14 or len(src) < 3 or start.shape != (12,):
        raise ValueError("Expected [N>=3,14] and [12]")
    if (
        not np.issubdtype(src.dtype, np.floating)
        or not np.isfinite(src).all()
        or not np.isfinite(start).all()
    ):
        raise ValueError("Expected finite floating joint commands")
    q = src[:, ARMS].astype(np.float64)
    p = np.vstack((start, q[:-1]))
    out = src.copy()
    # At t = 0, 4, 8, ... the stock runner uses each command directly.
    z = p + 0.25 * (q - p)
    if method in ("fit", "fit_tail"):
        # Project the desired 120 Hz commands onto the stock piecewise linear
        # basis. Pin the first sample and, in fit mode, the final target.
        # Each fit is bounded by its two neighboring unfiltered targets.
        f = np.arange(4, dtype=np.float64)[:, None] / 4.0
        target = p[:, None, :] + (q - p)[:, None, :] * (f + 0.25)
        rhs = np.sum((1.0 - f) * target, axis=1)
        rhs[1:] += np.sum(f * target[:-1], axis=1)
        rhs[-1] += np.sum(f * target[-1], axis=0)
        lo, hi = np.minimum(p, q), np.maximum(p, q)
        lo[0] = hi[0] = z[0]
        lo[-1] = hi[-1] = q[-1]
        diag = np.full((len(q), 1), 2.75)
        diag[0], diag[-1] = 1.875, 4.875
        z = np.clip(z, lo, hi)
        for _ in range(20):
            b = rhs.copy()
            b[1:] -= 0.625 * z[:-1]
            b[:-1] -= 0.625 * z[1:]
            z = np.clip(b / diag, lo, hi)
        if method == "fit_tail":
            z = _spread_tail(z, q, target, src.dtype)
    else:
        raise ValueError("Unknown approximation")
    out[:, ARMS] = z
    return out


class StockEndpoint:
    """One instance per episode, one call for each fully consumed chunk."""

    def __init__(self, method="fit"):
        self.method = method
        self.reset()

    def reset(self):
        self.previous = None

    def convert(self, actions, observed_left, observed_right):
        start = self.previous
        if start is None:
            start = np.r_[observed_left, observed_right]
        out = adapt_chunk(actions, start, self.method)
        self.previous = np.asarray(actions)[-1, ARMS].copy()
        return out
