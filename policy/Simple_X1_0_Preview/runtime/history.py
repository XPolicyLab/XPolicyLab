from __future__ import annotations

from collections import deque
import numpy as np

OPENING_IMAGE_RECENT = "opening_and_recent"
RECENT_PHASES = (0, 17, 33)


def history_indices(anchor, *, slots, stride, sampling):
    if sampling != OPENING_IMAGE_RECENT or slots != 30 or stride is not None:
        raise ValueError("expected opening image plus 30 recent video slots")
    if type(anchor) is not int or anchor < 0:
        raise ValueError("invalid history index")
    start = max(0, anchor - 500)
    frames = [
        base + phase
        for base in range(start // 50 * 50, anchor, 50)
        for phase in RECENT_PHASES
        if start <= base + phase < anchor
    ]
    return np.asarray([-1] * (slots - len(frames)) + frames, dtype=np.int64)


class CausalHeadHistory:
    def __init__(self, *, slots, stride, source_fps, sampling):
        history_indices(0, slots=slots, stride=stride, sampling=sampling)
        self.sampling = sampling
        if sampling is not None and source_fps != 25:
            raise ValueError("opening + recent history needs the native 25 Hz control clock")
        if not np.isfinite(source_fps) or source_fps <= 0:
            raise ValueError("source_fps must be positive and finite")
        self.slots, self.stride, self.source_fps = (slots, stride, source_fps)
        self.reset()

    def reset(self):
        self.frames = deque(maxlen=self.slots + 1)
        self.opening = {}
        self.step = -1
        self.image_shape = None

    def observe(self, step, image):
        if type(step) is not int or step != self.step + 1:
            raise ValueError("observe every control step once; reset before a new episode")
        frame = np.asarray(image)
        if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
            raise ValueError("history expects already-decoded HWC uint8 RGB")
        if self.image_shape is not None and frame.shape != self.image_shape:
            raise ValueError("history frame shape changed within an episode")
        self.image_shape, self.step = (frame.shape, step)
        if step == 0:
            self.opening[step] = frame.copy()
        elif step % 50 in RECENT_PHASES:
            self.frames.append((step, frame.copy()))

    def sample(self):
        if self.step < 0:
            raise RuntimeError("history has no current observation")
        indices = history_indices(
            self.step, slots=self.slots, stride=self.stride, sampling=self.sampling
        )
        frames = np.zeros((self.slots, *self.image_shape), dtype=np.uint8)
        valid = indices >= 0
        stored = dict(self.frames)
        stored.update(self.opening)
        for row, index in enumerate(indices):
            if valid[row]:
                if int(index) not in stored:
                    raise RuntimeError("missing observed history frame")
                frames[row] = stored[int(index)]
        timestamps = np.where(valid, indices / self.source_fps, 0).astype(np.float32)
        result = {
            "images": frames,
            "valid": valid,
            "frame_indices": indices,
            "timestamps": timestamps,
        }
        if self.sampling == OPENING_IMAGE_RECENT:
            result["opening_image"] = self.opening[0].copy()
        return result
