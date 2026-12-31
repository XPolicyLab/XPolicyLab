"""Robot observation, history and action adapters for GigaBrain-0.8-WAM."""

from dataclasses import dataclass, field

import numpy as np
from PIL import Image


def slot_indices(spec, width):
    indices = []
    for value in spec:
        if isinstance(value, str) and "-" in value:
            lo, hi = map(int, value.split("-"))
            if hi < lo:
                raise ValueError("Slot ranges must be ascending")
            indices.extend(range(lo, hi + 1))
        else:
            indices.append(int(value))
    if not indices or len(set(indices)) != len(indices) or min(indices) < 0 or max(indices) >= width:
        raise ValueError("Action/state slots must be nonempty, unique and within the model width")
    return np.asarray(indices, dtype=np.int64)


class ActionCodec:
    """Normalize raw proprioception and scatter/gather the action slots."""

    def __init__(self, directory, data, width=80):
        self.width = width
        self.mode = data.get("normalize_mode")
        aliases = {"min_max": "min-max", "mean_std": "z-score", "q99": "quantile"}
        self.mode = aliases.get(self.mode, self.mode)
        if self.mode not in (None, "", "none", "null", "min-max", "z-score", "quantile"):
            raise ValueError(f"Unsupported normalization mode: {self.mode}")
        self.action_stats = self.state_stats = None
        if self.mode not in (None, "", "none", "null"):
            stats = np.load(directory / "normalization_stats.npy", allow_pickle=True).item()
            key = data.get("action_mode", "eef")
            self.action_stats = stats[key]
            state_key = "eef_base_pose_proprio" if data.get("base_proprio") == "global_pose" else key + "_state"
            self.state_stats = stats.get(state_key, self.action_stats)
        if data.get("unify_action", False):
            spec = data.get("unify_action_map")
            if spec is None:
                if self.action_stats is None:
                    raise ValueError("Unified actions need a slot map or saved statistics")
                spec = list(range(len(self.action_stats["mean"])))
            self.action_slots = slot_indices(spec, width)
            self.state_slots = slot_indices(data.get("unify_state_map") or spec, width)
        else:
            self.action_slots = self.state_slots = np.arange(width)
        self.active_mask = np.zeros(width, dtype=bool)
        self.active_mask[self.action_slots] = True
        self.binary_dims = tuple(data.get("binary_action_dims") or ())
        if any(d < 0 or d >= len(self.action_slots) or d >= len(self.state_slots) for d in self.binary_dims):
            raise ValueError("Binary dimensions must be valid raw action/state indices")
        for stats, size in ((self.action_stats, len(self.action_slots)), (self.state_stats, len(self.state_slots))):
            if stats is not None:
                for key in self._fields():
                    vector = np.asarray(stats[key], dtype=np.float32)
                    if vector.shape != (size,) or not np.isfinite(vector).all():
                        raise ValueError(f"Invalid {key} statistics: expected finite [{size}]")

    def _fields(self):
        return {"min-max": ("min", "max"), "quantile": ("q01", "q99"),
                "z-score": ("mean", "std")}.get(self.mode, ())

    def _parameters(self, stats):
        first, second = (np.asarray(stats[k], dtype=np.float32) for k in self._fields())
        if self.mode == "z-score":
            return first, np.maximum(second, 1e-6)
        span = np.maximum(second - first, 1e-6)
        return first, span

    def encode_state(self, raw):
        raw = np.asarray(raw, dtype=np.float32)
        if raw.shape != (len(self.state_slots),) or not np.isfinite(raw).all():
            raise ValueError(f"state must be a finite raw vector [{len(self.state_slots)}]")
        if self.state_stats is not None:
            offset, scale = self._parameters(self.state_stats)
            state = (raw - offset) / scale
            if self.mode != "z-score":
                state = np.clip(2 * state - 1, -1, 1)
        else:
            state = raw.copy()
        if self.binary_dims:
            state[list(self.binary_dims)] = raw[list(self.binary_dims)]
        unified = np.zeros((1, self.width), dtype=np.float32)
        unified[0, self.state_slots] = state
        return unified

    def decode_actions(self, unified):
        raw = np.asarray(unified, dtype=np.float32)[..., self.action_slots].copy()
        binary = raw[..., list(self.binary_dims)].copy()
        if self.action_stats is not None:
            offset, scale = self._parameters(self.action_stats)
            if self.mode == "z-score":
                raw = raw * scale + offset
            else:
                # Inverse affine in the same operation order as training.
                raw = raw / (2 / scale) + (offset + scale / 2)
        if self.binary_dims:
            raw[..., list(self.binary_dims)] = np.where(binary > 0.5, 1., -1.)
        return raw


def rgb_image(value):
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, np.ndarray) and value.dtype == np.uint8 and value.ndim == 3 and value.shape[-1] == 3:
        return Image.fromarray(value)
    raise ValueError("Camera images must be decoded RGB PIL images or uint8 HxWx3 arrays")


CAMERAS = ("head_camera", "left_wrist_camera", "right_wrist_camera")


def compose_observation(images, *, height, width, multiview, view_layout=None):
    """Compose the model canvas. Multi-view layouts place cameras in fixed rectangles;
    missing wrist cameras and layout padding stay black."""
    if not isinstance(images, dict) or images.get("head_camera") is None:
        raise ValueError("images.head_camera is required")
    head = rgb_image(images["head_camera"])
    if not multiview:
        scale = max(width / head.width, height / head.height)
        resized = head.resize((int(head.width * scale), int(head.height * scale)), Image.Resampling.LANCZOS)
        left, top = (resized.width - width) // 2, (resized.height - height) // 2
        return resized.crop((left, top, left + width, top + height))
    from .gwp_views import view_slots
    canvas = Image.new("RGB", (width, height))
    for key, (y0, x0, h, w) in zip(CAMERAS, view_slots(height, width, view_layout)):
        if images.get(key) is not None:
            image = head if key == "head_camera" else rgb_image(images[key])
            canvas.paste(image.resize((w, h), Image.Resampling.BILINEAR), (x0, y0))
    return canvas


@dataclass
class HistoryWindow:
    """Bounded native-control-step history for one environment."""

    frames: int = 1
    stride: int = 1
    anchor: bool = False
    episode: object = None
    last_step: int | None = None
    images: dict = field(default_factory=dict)

    def indices(self, step):
        recent = [max(0, step - age * self.stride) for age in reversed(range(self.frames))]
        return ([0] if self.anchor else []) + recent

    def append(self, image, step, episode, explicit=None, indices=None):
        if isinstance(step, bool) or not isinstance(step, (int, np.integer)) or step < 0:
            raise ValueError("control_step must be a nonnegative integer")
        fresh = self.last_step is None or episode != self.episode
        if not fresh and step <= self.last_step:
            raise ValueError("control_step must increase within an episode")
        history = {} if fresh else dict(self.images)
        expected = self.indices(step)
        if explicit is not None:
            if indices != expected or len(explicit) != len(expected):
                raise ValueError(f"Expected history_frame_indices={expected}")
            for index, frame in zip(expected, explicit):
                if frame.size != image.size:
                    raise ValueError("History frames must match the observation canvas")
                if index in history and not np.array_equal(frame, history[index]):
                    raise ValueError("Repeated history indices must identify the same observation")
                history[index] = frame.copy()
            if not np.array_equal(explicit[-1], image):
                raise ValueError("The last history frame must equal the current observation")
        history[step] = image.copy()
        missing = sorted(set(expected) - history.keys())
        if missing:
            raise ValueError(f"Missing history observations {missing}; submit each control step or explicit history")
        result = [history[index].copy() for index in expected]
        discontinuity = fresh or step != self.last_step + 1
        cutoff = step - (self.frames - 1) * self.stride
        self.images = {index: frame for index, frame in history.items() if index >= cutoff or (index == 0 and self.anchor)}
        self.episode, self.last_step = episode, int(step)
        return result, discontinuity
