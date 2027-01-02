"""Allow space for a closed hand to descend before a horizontal push.

Uses the current opening and the predicted chunk only. No prompts, task names,
reference solutions, contact sensor, scene geometry or evaluator inputs.
"""

import numpy as np
from .stock_endpoint import _tcp_mm, ARMS

CLEARANCE_MM = 5.0


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x**3 * (10.0 - 15.0 * x + 6.0 * x * x)


def approach(xyz, margin=CLEARANCE_MM):
    # Require a low, straight sweep bracketed by a descent and a lift.
    z = xyz[:, 2]
    idx = np.flatnonzero(z <= np.min(z) + 4.0)
    if len(idx) < 6 or np.any(np.diff(idx) != 1):
        return None
    a, b = int(idx[0]), int(idx[-1])
    if a < 5 or b >= len(z) - 1 or z[:a].max() < z.min() + 25.0 or z[b + 1 :].max() < z.min() + 10.0:
        return None
    delta = xyz[b, :2] - xyz[a, :2]
    length = np.linalg.norm(delta)
    if not 20.0 <= length <= 150.0:
        return None
    direction = delta / length
    motion = xyz[a : b + 1, :2] - xyz[a, :2]
    proj = motion @ direction
    if (
        np.max(np.linalg.norm(motion - proj[:, None] * direction, axis=1)) > 3.0
        or np.min(np.diff(proj)) < -1.5
    ):
        return None
    # Approach from behind the start of the stroke. Restore the original
    # path smoothly by the end of the horizontal motion.
    start = int(np.argmax(z[:a]))
    if a - start < 4 or np.linalg.norm(xyz[start, :2] - xyz[a, :2]) > 10.0:
        return None
    t = np.arange(len(z))
    ramp = smooth((t - start) / (a - start))
    ramp[a : b + 1] = 1.0 - smooth(np.maximum.accumulate(proj) / length)
    ramp[b + 1 :] = 0.0
    return -min(margin, 0.15 * length) * ramp[:, None] * direction


def offsets(native, measured):
    # All 50 rows must keep the hand closed. Measured opening guards
    # against displacing an object already held between the fingers.
    shift = np.zeros((len(native), 2, 2))
    for j, g in enumerate((6, 13)):
        if measured[j] * 44.0 > 1.5 or np.max(native[:, g]) * 44.0 > 1.5:
            continue
        xy = approach(_tcp_mm(native[:, ARMS].astype(float))[:, j])
        if xy is not None:
            shift[:, j] = xy
    return shift


def refine(ik, tcp, state, mounts, native, initial):
    openings = [float(state[arm + "_ee_joint_state"][0]) for arm in ("left", "right")]
    shift = np.zeros((len(native), 2, 3))
    shift[:, :, :2] = offsets(native, openings)
    shift[:, :, 2] = grasp_z(native, openings)
    active = np.max(abs(shift), axis=(0, 2)) > 0
    report = dict(
        detected=active.tolist(),
        applied=[False, False],
        margin_mm=CLEARANCE_MM,
        depth_mm=np.min(shift[:, :, 2], axis=0).tolist(),
    )
    if not np.any(active):
        return native, initial, report
    goal = np.asarray(tcp, dtype=float).copy()
    for j in range(2):
        goal[:, 10 * j : 10 * j + 3] += shift[:, j] * 0.001
    y, diag = ik.convert(goal, state, mounts)
    out = native.copy()
    stats = initial.copy()
    for j, arm in enumerate(("left", "right")):
        if not active[j] or initial[arm]["held_rows"] or diag[arm]["held_rows"]:
            continue
        cols = slice(7 * j, 7 * j + 6)
        mask = np.any(shift[:, j] != 0, axis=1)
        delta = y[mask, cols] - native[mask, cols]
        if (
            np.max(abs(delta)) > 0.08
            or diag[arm]["max_position_error_m"] > 0.00025
            or diag[arm]["max_rotation_error_rad"] > 0.003
        ):
            continue
        out[mask, cols] = y[mask, cols]
        stats[arm] = diag[arm]
        report["applied"][j] = True
    np.testing.assert_array_equal(out[0], native[0])
    np.testing.assert_array_equal(out[:, [6, 13]], native[:, [6, 13]])
    return out, stats, report


def grasp_z(native, openings):
    """Small vertical approach correction for a wide, already closing hand.

    Full open approaches, narrow grasps, lateral transport and static holds
    are excluded. The next relative prediction starts at the measured pose.
    """
    dz = np.zeros((len(native), 2))
    for j, g in enumerate((6, 13)):
        mm = native[:, g] * 44.0
        if not 28.0 < openings[j] * 44.0 < 43.0 or mm.max() > 43.0 or mm.min() < 22.0:
            continue
        if mm[0] - mm.min() < 3.5 or mm[-1] > mm.min() + 3.0:
            continue
        p = _tcp_mm(native[:, ARMS].astype(float))[:, j]
        z = p[:, 2]
        if z[0] - z.min() < 60.0 or np.linalg.norm(p[z.argmin(), :2] - p[0, :2]) > 100.0:
            continue
        dz[:, j] = -6.0 * smooth(1.0 - (z - z.min()) / 45.0)
    return dz
