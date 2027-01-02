"""Optional release timing after a flat, straight drag. Pure policy postprocessing."""

import numpy as np
from .stock_endpoint import _tcp_mm, ARMS


def release(native, wire):
    """Use the previous two already proposed openings for a short release buffer.

    Match only an opening event within a controlled slide. A final open
    command and every arm command are always preserved. No cross-packet state.
    """
    y = wire.copy()
    if len(wire) < 14:
        return y
    xyz = None
    for arm, j in enumerate((6, 13)):
        bias = np.clip(native[:, j], 0.0, 1.0) * 44.0 - (54.0 * wire[:, j] - 10.0) > 0.05
        for k in np.flatnonzero(bias[:-1] & ~bias[1:]) + 1:
            if k < 10 or k + 2 >= len(wire) or wire[k, j] <= wire[k - 1, j]:
                continue
            if xyz is None:
                xyz = _tcp_mm(native[:, ARMS].astype(float))
            p = xyz[k - 10 : k + 1, arm, :]
            d = np.linalg.norm(p[-1, :2] - p[0, :2])
            path = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum()
            # If the hand is still travelling, preserve the predicted
            # release rather than abruptly arresting the moving object.
            if np.linalg.norm(p[-1, :2] - p[-3, :2]) > 4.0:
                continue
            if d < 25.0 or np.ptp(p[:, 2]) > 3.0 or path > 1.08 * d:
                continue
            # Shift the beginning of opening only, at most 2/30 seconds.
            for i in range(k, k + 2):
                y[i, j] = np.min(wire[i - 2 : i + 1, j])
    return y
