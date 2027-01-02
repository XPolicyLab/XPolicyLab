"""Estimate the head mount once from a public Clean reset image."""

import numpy as np


def infer_head_pitch(rgb_chw):
    """The two dark shoulder assemblies project at different reset heights.

    Both regions are fixed on the robot, outside the work surface. Nominal
    transition rows are from public train RGB. Do not read task, episode ID,
    simulator state or test assets. Use an explicit fallback on ambiguous input.
    """
    image = np.asarray(rgb_chw)
    if image.shape != (3, 480, 640) or image.dtype != np.uint8:
        raise ValueError("Expected uint8 CHW 640x480 RGB for camera calibration")

    def edges(row):
        def contrast(left, right):
            strip = image[:, row - 12 : row + 12, left:right].astype(np.float32)
            return float(np.median(strip[:, :8] - strip[:, -8:]))

        return [contrast(77, 114), contrast(526, 563)]

    lo, hi = edges(400), edges(435)

    def vote(a, b):
        if max(a, b) < 25.0 or abs(a - b) < 20.0:
            return None
        return 30 if a > b else 35

    votes = {v for a, b in zip(lo, hi) if (v := vote(a, b)) is not None}
    uncertain = len(votes) != 1
    pitch = 30 if uncertain else votes.pop()
    return pitch, dict(edge30=lo, edge35=hi, fallback=uncertain)
