"""Is anything between the fingertips?  A gripper reads closed fully both when it is empty and when it holds something
thin (cloth, a coin, a card).  Its own wrist picture tells the two apart: camera and fingers are one rigid body, so the
closed, empty fingers always cover the same pixels (those the robot mask draws, vision/robotmask.py), with the scene
showing round them and through the slit between them.  Something held covers the tips, fills the slit or sticks out
above it.

On wrist pictures recorded in RoboDojo episodes, of grippers that read closed fully (which also set the numbers
below): of 144 empty ones 103 were called empty and 2 something; of 257 with a coin 210 were called something, none
empty; of 257 with cloth 211 something and 4 empty, which show it just lost.  The rest were unclear."""

from __future__ import annotations

import numpy as np

from ..state import ArmReading
from .cameras import Camera
from .robotmask import fingers_mask

EMPTY, SOMETHING, UNCLEAR = "empty", "something", "unclear"

#: rows below the topmost row of the fingers (640 x 480 pictures): the tips, and the part no thin thing covers
TIPS = range(2, 28)
LOWER = range(32, 80)
#: grey levels: an outer edge of a finger stands out from what is beside it; the slit from the fingers; two places on one
#: finger are alike; the slit shows what lies around the tips; the strip above the slit differs from both sides
EDGE, SLIT, ALIKE, THROUGH, STRIP = 12.0, 8.0, 30.0, 28.0, 25.0
#: Something first seen between the fingertips after a move counts as held once it shows with the hand this far (m) from
#: there.
ELSEWHERE_M = 0.02


def read(image: np.ndarray, cam: Camera, arm: str, reading: ArmReading) -> str:
    """What ``arm``'s wrist picture shows between its fingertips, for a gripper that reads closed fully."""
    fingers = fingers_mask(cam, {arm: reading}, {arm: 0.0}, arm=arm, margin_px=0)
    rows = np.nonzero(fingers.any(axis=1))[0]
    if image.shape[:2] != fingers.shape or not len(rows):
        return UNCLEAR
    top = int(rows[0])
    h, w = fingers.shape
    if top < 24 or top + LOWER.stop > h:
        return UNCLEAR
    im = image[..., :3].astype(np.float32)

    def mean(y: int, a: int, b: int) -> np.ndarray:
        return im[y, a:b].mean(axis=0)

    def off(u, v) -> float:
        return float(np.abs(u - v).max())

    def spans(y: int) -> tuple[int, int, int, int]:
        """Row ``y``: the left finger's first and last column, the right one's."""
        xs = np.nonzero(fingers[y])[0]
        cut = int(np.argmax(np.diff(xs))) if len(xs) > 1 else 0
        return int(xs[0]), int(xs[cut]), int(xs[min(cut + 1, len(xs) - 1)]), int(xs[-1])

    def edges(y: int, left: int, right: int) -> bool:
        return off(mean(y, left - 6, left - 2), mean(y, left + 3, left + 7)) > EDGE \
            and off(mean(y, right - 6, right - 2), mean(y, right + 3, right + 7)) > EDGE

    left, inner, other, right = spans(top + TIPS.start)
    if left < 60 or right > w - 60 or not 1 <= other - inner - 1 <= 8:
        return UNCLEAR
    mid = (inner + other + 1) // 2  # the slit
    bare = 0
    for k in TIPS:
        y = top + k
        left, _, _, right = spans(y)
        one, two = mean(y, mid - 7, mid - 3), mean(y, mid + 4, mid + 8)  # each finger beside the slit
        out_one = mean(y, min(left + 3, mid - 8), min(left + 7, mid - 4))  # ... and at its outer edge
        out_two = mean(y, max(right - 7, mid + 5), max(right - 3, mid + 9))
        gap = mean(y, mid - 1, mid + 1)
        bare += edges(y, left, right) and min(off(gap, one), off(gap, two)) > SLIT \
            and off(one, out_one) < ALIKE and off(two, out_two) < ALIKE
    bare /= len(TIPS)
    lower = float(np.mean([edges(top + k, *spans(top + k)[::3]) for k in LOWER]))
    # the slit against what lies above and beside the tips
    around = np.concatenate([im[top - 19:top - 3, mid - 24:mid + 24].reshape(-1, 3),
                             im[top + 5:top + 43, mid - 58:mid - 44].reshape(-1, 3),
                             im[top + 5:top + 43, mid + 44:mid + 58].reshape(-1, 3)])[::3]
    near = len(around) // 40
    through = float(np.mean([np.sort(np.abs(around - im[y, mid]).max(axis=1))[near] < THROUGH
                             for y in range(top + 3, top + 35)]))
    # something narrow sticking out above the slit: a strip unlike both its sides
    strip = 0
    for y in range(top - 22, top - 3):
        a = mean(y, mid - 4, mid + 4)
        l, r = a - mean(y, mid - 26, mid - 16), a - mean(y, mid + 16, mid + 26)
        strip += np.abs(l).max() > STRIP and np.abs(r).max() > STRIP and float(l @ r) > 0
    strip /= 19
    if min(bare, through) >= 0.9 and strip <= 0.3:
        return EMPTY
    # with a clear slit, what stands above it may be behind the fingers; cloth held by its very edge looks the same
    clear = bare >= 0.9 and through >= 0.5
    if not clear and lower >= 0.6 and (bare <= 0.3 or strip >= 0.8):
        return SOMETHING
    return UNCLEAR


class Watch:
    """What a gripper that reads closed fully has been seen to hold since it closed.

    One picture can mislead: what stands behind the slit (a button's edge, the slot of a money box) looks like something
    between the fingertips.  But what they hold moves with them, and closed fingers take hold of nothing new.  So
    something counts when it shows where they closed, or from two places after that; and never once they were seen
    empty."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """The gripper is open, or closed on something thick."""
        self.held: bool | None = None  # None: not seen clearly
        self.looks = 0
        self.first: np.ndarray | None = None  # where the hand was when something first showed

    def take(self, seen: str, at: np.ndarray, closing: bool = False) -> tuple[str, bool]:
        """One look (``seen``, by :func:`read`) with the grasp point at ``at``; ``closing``: at the end of a close there,
        not of a move (they may have closed on its way).  Returns what to say about the fingertips, and whether what they
        held is gone."""
        self.looks += 1
        if seen == EMPTY:
            gone, self.held = self.held is True, False
            return EMPTY, gone
        if seen == SOMETHING and self.held is None:
            if self.first is None:
                self.first = np.array(at, float)
            here = closing and self.looks == 1
            self.held = here or float(np.linalg.norm(at - self.first)) > ELSEWHERE_M or None
        return (SOMETHING if seen == SOMETHING and self.held else UNCLEAR), False
