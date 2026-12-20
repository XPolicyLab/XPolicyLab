"""Continuous timestamped Observation Ring + Target-ROI Change Gate.

Unlike Freefall's CUA ChangeGate (which ignores <2% screen area and uses a 1.0s
blind window), robotics manipulation requires:
1. Unconditional capture into the ring (safety & proprio evidence is NEVER dropped).
2. Target-ROI + wrist-cam sensitivity so small grasp slips (<1% frame area) are caught.
3. Zero-ms deterministic proprioceptive fault detection (slip, empty_grasp).
"""

from __future__ import annotations

import asyncio
import io
from collections import deque
from typing import Sequence

from PIL import Image, ImageChops, ImageStat

from ..types import Frame, ProprioState

THUMB = (64, 64)


def _thumb(png_bytes: bytes) -> Image.Image:
    with Image.open(io.BytesIO(png_bytes)) as im:
        return im.convert("L").resize(THUMB, Image.Resampling.BILINEAR)


def _diff_gray(a: Image.Image | None, b: Image.Image) -> float:
    if a is None:
        return 255.0
    return float(ImageStat.Stat(ImageChops.difference(a, b)).mean[0])


def _roi_diff(
    png_a: bytes,
    png_b: bytes,
    bbox_px: tuple[int, int, int, int],
) -> float:
    """Mean pixel difference restricted to a target object's bounding box."""
    with Image.open(io.BytesIO(png_a)) as ia, Image.open(io.BytesIO(png_b)) as ib:
        x1, y1, x2, y2 = bbox_px
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(ia.width, max(x1 + 2, x2)), min(ia.height, max(y1 + 2, y2))
        ca = ia.crop((x1, y1, x2, y2)).convert("L")
        cb = ib.crop((x1, y1, x2, y2)).convert("L")
        return float(ImageStat.Stat(ImageChops.difference(ca, cb)).mean[0])


class TargetROIChangeGate:
    """Change gate sensitive to global motion, wrist camera, and active target ROIs."""

    def __init__(self, global_thresh: float = 2.0, roi_thresh: float = 4.5, heartbeat_s: float = 0.5) -> None:
        self.global_thresh = global_thresh
        self.roi_thresh = roi_thresh
        self.heartbeat_s = heartbeat_s
        self._last_av_thumb: Image.Image | None = None
        self._last_wr_thumb: Image.Image | None = None
        self._last_av_png: bytes | None = None
        self._last_t: float | None = None

    def evaluate(
        self,
        av_png: bytes,
        wr_png: bytes | None,
        t: float,
        rois: Sequence[tuple[int, int, int, int]] = (),
    ) -> tuple[bool, float, float]:
        """Return (changed, global_score, max_roi_score)."""
        av_th = _thumb(av_png)
        g_score = _diff_gray(self._last_av_thumb, av_th)
        wr_score = 0.0
        if wr_png is not None:
            wr_th = _thumb(wr_png)
            wr_score = _diff_gray(self._last_wr_thumb, wr_th)
            self._last_wr_thumb = wr_th
        roi_score = 0.0
        if self._last_av_png is not None and rois:
            for box in rois:
                roi_score = max(roi_score, _roi_diff(self._last_av_png, av_png, box))
        heartbeat = self._last_t is None or (t - self._last_t) >= self.heartbeat_s
        changed = (
            g_score >= self.global_thresh
            or wr_score >= self.global_thresh * 1.5
            or roi_score >= self.roi_thresh
            or heartbeat
        )
        self._last_av_thumb = av_th
        self._last_av_png = av_png
        if changed:
            self._last_t = t
        return changed, max(g_score, wr_score), roi_score


class ObservationRing:
    """Bounded timestamped ring buffer of (Frame, ProprioState) supporting async waiters."""

    def __init__(self, maxlen: int = 64, gate: TargetROIChangeGate | None = None) -> None:
        self._frames: deque[Frame] = deque(maxlen=maxlen)
        self._gate = gate or TargetROIChangeGate()
        self._seq: int = 0
        self.changes: int = 0
        self._event: asyncio.Event | None = None

    def _ev(self) -> asyncio.Event:
        if self._event is None:
            self._event = asyncio.Event()
        return self._event

    def push(
        self,
        *,
        t: float,
        sim_step: int,
        agentview_png: bytes,
        wrist_png: bytes | None = None,
        proprio: ProprioState | None = None,
        width: int = 256,
        height: int = 256,
        rois: Sequence[tuple[int, int, int, int]] = (),
        meta: dict | None = None,
        extra_pngs: Sequence[bytes] = (),
    ) -> Frame:
        self._seq += 1
        changed, score, roi_score = self._gate.evaluate(agentview_png, wrist_png, t, rois=rois)
        if changed:
            self.changes += 1
        m = dict(meta or {})
        m["roi_score"] = round(roi_score, 2)
        frame = Frame(
            seq=self._seq,
            t=t,
            sim_step=sim_step,
            agentview_png=agentview_png,
            wrist_png=wrist_png,
            width=width,
            height=height,
            changed=changed,
            change_score=round(score, 2),
            proprio=proprio,
            meta=m,
            extra_pngs=tuple(extra_pngs),
        )
        self._frames.append(frame)
        if self._event is not None:
            self._event.set()
            self._event.clear()
        return frame

    def newest(self) -> Frame | None:
        return self._frames[-1] if self._frames else None

    def latest(self, n: int = 1) -> list[Frame]:
        if not self._frames:
            return []
        return list(self._frames)[-n:]

    async def wait_first(self, timeout: float = 5.0) -> Frame | None:
        if self._frames:
            return self._frames[-1]
        try:
            await asyncio.wait_for(self._ev().wait(), timeout=timeout)
        except asyncio.TimeoutError:
            return self.newest()
        return self.newest()

    async def wait_change_after(self, t_after: float, timeout: float = 0.5) -> Frame | None:
        f = self.newest()
        if f is not None and f.changed and f.t > t_after:
            return f
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            left = deadline - loop.time()
            if left <= 0:
                return self.newest()
            try:
                await asyncio.wait_for(self._ev().wait(), timeout=min(0.05, left))
            except asyncio.TimeoutError:
                pass
            f = self.newest()
            if f is not None and f.changed and f.t > t_after:
                return f
