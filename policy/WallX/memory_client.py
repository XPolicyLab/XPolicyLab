"""Client-owned frame history for a Wall-X unified keyframe-memory episode.

Zero ``task_id`` branching: the first request (``t=0``) sends the full ring
``[0]``; the server runs its read-only unified VQA bootstrap, determines
``stm_frames`` (``0`` for ``current`` or ``2`` for ``recent``), and returns a
dynamic ``ring_plan`` together with ``stm_frames`` and ``mem_boxes``. On all
subsequent steps (``t > 0``) the client echoes ``stm_frames`` and ``mem_boxes``
and sends ``ring_sparse: True`` with only ``needed_ring_frames(ring_plan, now,
last_sel_frame)`` and no ``kfmem_history``.
"""

from __future__ import annotations

import re

import numpy as np

#: Default sliding-window span retained before the server sends its ring_plan.
RING_FRAMES = 60
#: Upper safety cap on a server-declared ring_plan["span"].
MAX_RING_SPAN = 4096


def needed_ring_frames(plan, now, last_select_frame):
    """Ring frames the server reads at ``now`` (mirrors the server's arithmetic).

    The current frame, the selection candidates when a selection is due, and
    the short-term taps; ``plan`` is the ``ring_plan`` returned by the server.
    """
    oldest = max(0, now - int(plan["span"]))
    needed = {now}
    if plan["selection"] and now - last_select_frame >= int(plan["select_stride"]):
        start = max(0, now - int(plan["window"]))
        span = max(1, now - start)
        count = int(plan["num_candidates"])
        needed.update(
            min(max(start + int((i + 0.5) * span / count), oldest), now)
            for i in range(count)
        )
    taps, stride = (int(v) for v in plan["short_term"])
    needed.update(max(oldest, now - k * stride) for k in range(taps, 0, -1))
    return sorted(needed)


def _ring_plan(value):
    keys = {"span", "window", "num_candidates", "select_stride", "short_term", "selection"}
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError("invalid ring plan")
    if not isinstance(value["selection"], bool) or not (
        isinstance(value["short_term"], (list, tuple)) and len(value["short_term"]) == 2
    ):
        raise ValueError("invalid ring plan")
    numbers = [value[k] for k in ("span", "window", "num_candidates", "select_stride")]
    numbers += list(value["short_term"])
    if any(type(v) is not int or v < 0 for v in numbers) or value["span"] > MAX_RING_SPAN:
        raise ValueError("invalid ring plan")
    return dict(value)


def normalized_box(value):
    """Validate one memory box (four integers in 0-1000, top-left/bottom-right)."""
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError("box must contain four normalized coordinates")
    if any(type(x) is not int or not 0 <= x <= 1000 for x in value):
        raise ValueError("box coordinates must be integers in 0-1000")
    if value[0] >= value[2] or value[1] >= value[3]:
        raise ValueError("box must have positive width and height")
    return list(value)


class KFMemClientState:
    """Raw frames plus the unified memory state returned by the server, for one episode."""

    def __init__(self, context_key, *, capacity=22):
        if not isinstance(context_key, str) or not re.fullmatch(
            r"[A-Za-z0-9_-]{1,128}", context_key
        ):
            raise ValueError("invalid context key")
        if capacity is not None and (type(capacity) is not int or capacity < 0):
            raise ValueError("capacity must be None or a nonnegative integer")
        self.context_key = context_key
        self.capacity = capacity
        self.reset(
            {
                "version": 1,
                "prev_sim_frame": None,
                "mem_frame_ids": [],
                "stm_frames": 0,
                "rng_state": None,
            }
        )

    def reset(self, state):
        if (
            not isinstance(state, dict)
            or state.get("version") != 1
            or state.get("prev_sim_frame") is not None
            or state.get("mem_frame_ids") != []
        ):
            raise ValueError("invalid KFMem reset state")
        self.frames = {}
        self.states = {}
        self.mem_frame_ids = []
        self.mem_boxes = {}
        self.stm_frames = int(state.get("stm_frames", 0) or 0)
        self.obs_horizon = int(state.get("obs_horizon", 1) or 1)
        self._server_supports_obs_horizon = "obs_horizon" in state
        self.prev_sim_frame = None
        self.last_sel_frame = self.consec_skip = self.dump_count = 0
        self.rng_state = state.get("rng_state")
        # Set from the t=0 bootstrap response and updated on every response.
        self.ring_plan = None

    def record_frame(self, frame, image, state=None):
        if type(frame) is not int or frame < 0:
            raise ValueError("frame must be a nonnegative integer")
        image = np.asarray(image)
        if (
            image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or min(image.shape[:2]) <= 0
        ):
            raise ValueError("frame image must be uint8 HWC3")
        self.frames[frame] = np.ascontiguousarray(image).copy()
        if state is not None:
            self.states[frame] = state

    def request_state(self, now):
        """Everything the server needs to answer the request at ``now``."""
        if (
            type(now) is not int
            or now < 0
            or (self.prev_sim_frame is not None and now <= self.prev_sim_frame)
        ):
            raise ValueError("request frame must advance")
        sparse = self.ring_plan is not None
        if sparse:
            ring = needed_ring_frames(self.ring_plan, now, self.last_sel_frame)
        else:
            ring = list(range(max(0, now - RING_FRAMES), now + 1))
        if any(f not in self.frames for f in ring + self.mem_frame_ids):
            raise ValueError("dense raw frames or memory frames are missing")
        state = {
            "version": 1,
            "prev_sim_frame": self.prev_sim_frame,
            "ring": [{"sim_frame": f, "face_view": self.frames[f]} for f in ring],
            "mem": [
                {"sim_frame": f, "face_view": self.frames[f]}
                for f in self.mem_frame_ids
            ],
            "mem_boxes": {str(f): list(box) for f, box in self.mem_boxes.items()},
            "stm_frames": int(self.stm_frames),
            "last_sel_frame": self.last_sel_frame,
            "consec_skip": self.consec_skip,
            "dump_count": self.dump_count,
            "rng_state": self.rng_state,
            "context_key": self.context_key,
        }
        selection_due = self.ring_plan is None or (
            bool(self.ring_plan.get("selection"))
            and now - self.last_sel_frame >= int(self.ring_plan["select_stride"])
        )
        if self._server_supports_obs_horizon or self.obs_horizon > 1:
            state["obs_horizon"] = int(self.obs_horizon)
        if self.states and (
            self.obs_horizon > 1
            or (self._server_supports_obs_horizon and selection_due)
        ):
            max_span = (
                int(self.ring_plan["span"]) + 1
                if self.ring_plan is not None
                else RING_FRAMES + 1
            )
            hist_len = min(max(int(self.obs_horizon), 16), max_span)
            start_f = max(0, now - hist_len + 1)
            state["state_ring"] = [
                {"sim_frame": f, "state": self.states[f]}
                for f in range(start_f, now + 1)
                if f in self.states
            ]
        if sparse:
            state["ring_sparse"] = True
        return state

    def history(self, now):
        """Frames recorded since the last request (empty in sparse-ring mode)."""
        if self.ring_plan is not None:
            return []
        first = 1 if self.prev_sim_frame is None else self.prev_sim_frame + 1
        return [
            {"sim_frame": frame, "face_view": self.frames[frame]}
            for frame in range(first, now + 1)
        ]

    def _ring_span(self):
        if self.ring_plan is not None:
            return max(RING_FRAMES, int(self.ring_plan["span"]))
        return RING_FRAMES

    def accept_result(self, state):
        """Adopt the unified memory state the server reports after answering at ``now``."""
        if not isinstance(state, dict) or state.get("version") != 1:
            raise ValueError("invalid KFMem state version")
        now = state.get("prev_sim_frame")
        ids = state.get("mem_frame_ids")
        if (
            type(now) is not int
            or now not in self.frames
            or (self.prev_sim_frame is not None and now <= self.prev_sim_frame)
        ):
            raise ValueError("invalid response anchor")
        if (
            not isinstance(ids, list)
            or (self.capacity is not None and len(ids) > self.capacity)
            or any(type(f) is not int or f not in self.frames or f >= now for f in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("invalid causal memory frame IDs")
        raw_boxes = state.get("mem_boxes", {})
        if not isinstance(raw_boxes, dict):
            raise ValueError("invalid memory box map")
        boxes = {}
        for key, value in raw_boxes.items():
            if (
                not isinstance(key, str)
                or not key.isdecimal()
                or str(int(key)) != key
                or int(key) not in ids
            ):
                raise ValueError("box must reference a retained memory frame")
            boxes[int(key)] = normalized_box(value)
        stm_raw = state.get("stm_frames", self.stm_frames)
        if type(stm_raw) is not int or stm_raw < 0:
            raise ValueError("invalid KFMem stm_frames")
        obs_h_raw = state.get("obs_horizon")
        if obs_h_raw is not None:
            if type(obs_h_raw) is not int or obs_h_raw < 1:
                raise ValueError("invalid KFMem obs_horizon")
            self._server_supports_obs_horizon = True
        counters = {}
        for name in ("last_sel_frame", "consec_skip", "dump_count"):
            value = state.get(name)
            if (
                type(value) is not int
                or value < 0
                or (name == "last_sel_frame" and value > now)
            ):
                raise ValueError("invalid KFMem counter: " + name)
            counters[name] = value
        rng = state.get("rng_state")
        if rng is not None and (
            not isinstance(rng, bytes) or not 0 < len(rng) <= 1 << 20
        ):
            raise ValueError("invalid CUDA RNG state")
        plan = state.get("ring_plan")
        if plan is not None:
            self.ring_plan = _ring_plan(plan)
        self.prev_sim_frame = now
        self.mem_frame_ids = list(ids)
        self.mem_boxes = boxes
        self.stm_frames = stm_raw
        if obs_h_raw is not None:
            self.obs_horizon = obs_h_raw
        for name, value in counters.items():
            setattr(self, name, value)
        self.rng_state = rng
        span = self._ring_span()
        keep = set(ids) | set(range(max(0, now - span), now + 1))
        self.frames = {f: image for f, image in self.frames.items() if f in keep}
        keep_states = set(range(max(0, now - span), now + 1))
        self.states = {f: st for f, st in self.states.items() if f in keep_states}
