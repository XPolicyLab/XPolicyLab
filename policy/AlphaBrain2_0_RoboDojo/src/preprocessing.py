"""Observation preprocessing, ARX-X5 slot mapping, quantile normalization, and dual-scale raw-step history buffering."""

from __future__ import annotations

import json
import math
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resize as tv_resize

from .vlm import OWN_SIZE_KEY, VIDEO_FPS_KEY

ARX_X5_SLOT_MAP = (0, 1, 2, 3, 4, 5, 16, 29, 30, 31, 32, 33, 34, 45)
FIRST_FRAME_LABEL = "First frame:"
PAST_FRAMES_LABEL = "Past frames:"

CAMERA_ALIASES: dict[str, tuple[str, ...]] = {
    "cam_high": ("cam_high", "cam_head", "head_camera", "top_camera"),
    "cam_left_wrist": ("cam_left_wrist", "left_camera", "left_wrist", "wrist_left"),
    "cam_right_wrist": ("cam_right_wrist", "right_camera", "right_wrist", "wrist_right"),
}

RGB_KEYS = ("color", "colors", "rgb", "image")


def validate_robot_joint_schema(
    robot_action_dim_info: Mapping[str, Any],
    action_type: str = "joint",
    expected_dim: int = len(ARX_X5_SLOT_MAP),
) -> dict[str, int]:
    """Validate robot joint schema strictly via XPolicyLab.utils.process_data.get_robot_state_schema."""
    from XPolicyLab.utils.process_data import get_robot_state_schema

    schema = dict(get_robot_state_schema(action_type, dict(robot_action_dim_info), source_type="obs"))
    total_dim = sum(int(v) for v in schema.values())
    if total_dim != int(expected_dim):
        raise ValueError(f"Checkpoint expects {expected_dim}-DoF joint schema, got {total_dim} from {schema}")
    return schema


def bounded_image_size(height: int, width: int, max_pixels: int) -> tuple[int, int]:
    """Shrink (H, W) isotropically so output area stays strictly below max_pixels."""
    if height <= 0 or width <= 0:
        raise ValueError(f"Image dimensions must be positive, got {(height, width)}")
    if type(max_pixels) is not int or max_pixels <= 1:
        raise ValueError(f"max_pixels must be an integer > 1, got {max_pixels!r}")
    if height * width < max_pixels:
        return height, width
    scale = math.sqrt((max_pixels - 1) / (height * width))
    out_h = max(1, math.floor(height * scale))
    out_w = max(1, math.floor(width * scale))
    if out_h * out_w >= max_pixels:
        if out_h >= out_w:
            out_h = (max_pixels - 1) // out_w
        else:
            out_w = (max_pixels - 1) // out_h
    return out_h, out_w


def _to_rgb_uint8_hwc(frame: Any) -> np.ndarray:
    """Validate and extract an RGB uint8 [H, W, 3] numpy array without image decoding or channel swaps."""
    if isinstance(frame, Mapping):
        frame = next((frame[k] for k in RGB_KEYS if frame.get(k) is not None), None)
    if frame is None:
        raise ValueError("Camera observation contains no RGB image array")
    if isinstance(frame, Image.Image):
        arr = np.asarray(frame.convert("RGB"), dtype=np.uint8)
    else:
        if hasattr(frame, "detach") and hasattr(frame, "cpu"):
            frame = frame.detach().cpu().numpy()
        arr = np.asarray(frame)
        if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
            arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[-1] != 3 or min(arr.shape[:2]) < 1:
        raise ValueError(f"Expected uint8 RGB HWC image, got shape={arr.shape}, dtype={arr.dtype}")
    return np.ascontiguousarray(arr)


def extract_camera_frames(vision: Mapping[str, Any], cameras: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Extract copied RGB uint8 [H, W, 3] frames in model camera order."""
    if not isinstance(vision, Mapping):
        raise ValueError("Observation 'vision' must be a mapping")
    extracted: dict[str, np.ndarray] = {}
    for cam in cameras:
        canonical = cam.removeprefix("observation.images.")
        aliases = CAMERA_ALIASES.get(canonical, (canonical,))
        found = None
        for key in (cam, *aliases):
            if key in vision and vision[key] is not None:
                found = vision[key]
                break
        if found is None:
            raise ValueError(f"Missing camera {cam!r} in observation vision keys {sorted(vision.keys())}")
        extracted[cam] = np.array(_to_rgb_uint8_hwc(found), copy=True, order="C")
    return extracted


def resize_frames_to_pil(frames_hwc: list[np.ndarray], max_pixels: int | None) -> list[Image.Image]:
    """Resize uint8 RGB HWC frames with isotropic bilinear antialias resize and return PIL RGB images."""
    chw_tensors = [torch.from_numpy(f).permute(2, 0, 1).contiguous() for f in frames_hwc]
    if max_pixels is None:
        return [Image.fromarray(t.permute(1, 2, 0).contiguous().numpy()) for t in chw_tensors]

    output_sizes = [bounded_image_size(int(t.shape[-2]), int(t.shape[-1]), max_pixels) for t in chw_tensors]
    resized: list[torch.Tensor | None] = [None] * len(chw_tensors)
    groups: dict[tuple[tuple[int, ...], tuple[int, int]], list[int]] = defaultdict(list)
    for idx, (tensor, out_hw) in enumerate(zip(chw_tensors, output_sizes, strict=True)):
        if out_hw == (int(tensor.shape[-2]), int(tensor.shape[-1])):
            resized[idx] = tensor
        else:
            groups[(tuple(tensor.shape), out_hw)].append(idx)

    for (_, out_hw), indices in groups.items():
        stacked = torch.stack([chw_tensors[i] for i in indices], dim=0)
        batch_out = tv_resize(stacked, list(out_hw), interpolation=InterpolationMode.BILINEAR, antialias=True)
        for pos, orig_idx in enumerate(indices):
            resized[orig_idx] = batch_out[pos]

    return [Image.fromarray(t.permute(1, 2, 0).contiguous().numpy()) for t in resized]  # type: ignore[union-attr]


def compute_sparse_step_indices(
    step: int,
    num_past_short: int,
    short_interval: int,
    sparse_num_frames: int,
    sparse_interval: int,
    offsets: Sequence[int] | None = None,
) -> tuple[int, ...]:
    """Compute strictly ascending unique mid-range sparse frame indices in [0, max(0, step - num_past_short*short_interval))."""
    if step < 0:
        raise ValueError(f"Control step must be >= 0, got {step}")
    if sparse_num_frames <= 0 or sparse_interval <= 0:
        return ()
    if offsets is None:
        slot_offsets = (0,) * sparse_num_frames
    else:
        slot_offsets = tuple(int(o) for o in offsets)
        if len(slot_offsets) != sparse_num_frames:
            raise ValueError(f"Expected {sparse_num_frames} sparse jitter offsets, got {len(slot_offsets)}")
    short_earliest = max(0, step - num_past_short * short_interval)
    candidates: list[int] = []
    for k, off in zip(range(sparse_num_frames, 0, -1), slot_offsets, strict=True):
        frame = step - k * sparse_interval + off
        if 0 <= frame < short_earliest:
            candidates.append(frame)
    return tuple(sorted(set(candidates)))


def build_observation_turn_items(
    *,
    cameras: tuple[str, ...],
    video_clips_pil: Mapping[str, list[Image.Image]],
    video_fps: float,
    prompt: str,
    include_first_frame: bool = False,
    first_frame_pil: Image.Image | None = None,
    has_sparse: bool = False,
    sparse_frames_pil: Sequence[Image.Image] = (),
) -> list[dict[str, Any]]:
    """Assemble multimodal user-turn items in canonical First frame -> Past frames -> 3x <video> -> prompt order."""
    items: list[dict[str, Any]] = []
    if include_first_frame:
        if first_frame_pil is None:
            items.extend([{"type": "text", "text": f"{FIRST_FRAME_LABEL} null"}, {"type": "text", "text": "\n"}])
        else:
            items.extend(
                [
                    {"type": "text", "text": FIRST_FRAME_LABEL},
                    {"type": "image", "image": first_frame_pil},
                    {"type": "text", "text": "\n"},
                ]
            )
    if has_sparse:
        sparse_list = list(sparse_frames_pil)
        if sparse_list:
            items.append({"type": "text", "text": PAST_FRAMES_LABEL})
            items.extend({"type": "image", "image": img, OWN_SIZE_KEY: True} for img in sparse_list)
            items.append({"type": "text", "text": "\n"})
        else:
            items.extend([{"type": "text", "text": f"{PAST_FRAMES_LABEL} null"}, {"type": "text", "text": "\n"}])

    for cam in cameras:
        items.append({"type": "video", "video": video_clips_pil[cam], VIDEO_FPS_KEY: video_fps})
    items.append({"type": "text", "text": prompt})
    return items


def pack_arx_x5_state(
    state: Mapping[str, Any],
    robot_action_dim_info: Mapping[str, Any],
    action_type: str = "joint",
) -> np.ndarray:
    """Pack XPolicyLab dual-arm robot joint state dict into a 1D float32 vector via XPolicyLab.utils.process_data."""
    from XPolicyLab.utils.process_data import pack_robot_state

    packed = pack_robot_state({"state": dict(state)}, action_type, dict(robot_action_dim_info), source_type="obs")
    return np.asarray(packed, dtype=np.float32).reshape(-1)


def unpack_arx_x5_action_chunk(
    native_chunk: np.ndarray,
    robot_action_dim_info: Mapping[str, Any],
    action_type: str = "joint",
) -> list[dict[str, np.ndarray]]:
    """Unpack [H, D] float32 action chunk into XPolicyLab action dicts via XPolicyLab.utils.process_data."""
    from XPolicyLab.utils.process_data import unpack_robot_state

    chunk = np.asarray(native_chunk, dtype=np.float32)
    unpacked = unpack_robot_state(chunk, action_type, dict(robot_action_dim_info), source_type="obs")
    rows = [unpacked] if isinstance(unpacked, dict) else list(unpacked)
    return [{k: np.asarray(v, dtype=np.float32).copy() for k, v in row.items()} for row in rows]


class ARXX5SlotNormalizer:
    """Reversible native-joint <-> 80D slot projection paired with q01/q99 quantile normalization."""

    def __init__(
        self,
        stats_path: str | Path,
        action_dim: int = 80,
        clip: bool = False,
        robot_action_dim_info: Mapping[str, Any] | None = None,
        action_type: str = "joint",
    ) -> None:
        self.action_dim = int(action_dim)
        self.clip = bool(clip)
        self.action_type = str(action_type)
        self.robot_action_dim_info = dict(robot_action_dim_info) if robot_action_dim_info is not None else None
        self.slots = ARX_X5_SLOT_MAP
        if self.robot_action_dim_info is not None:
            validate_robot_joint_schema(self.robot_action_dim_info, self.action_type, expected_dim=len(self.slots))
        raw = json.loads(Path(stats_path).read_text(encoding="utf-8"))

        self.state_low, self.state_high = self._load_lifted_bounds(raw, "state")
        self.action_low, self.action_high = self._load_lifted_bounds(raw, "action")

        self.action_dim_mask = np.zeros(self.action_dim, dtype=bool)
        for target in self.slots:
            self.action_dim_mask[target] = True

    def _load_lifted_bounds(self, raw: dict[str, Any], kind: str) -> tuple[np.ndarray, np.ndarray]:
        section = raw.get(kind)
        if not isinstance(section, dict):
            raise ValueError(f"norm_stats.json missing '{kind}' section")
        low_native = np.asarray(section["q01"], dtype=np.float32)
        high_native = np.asarray(section["q99"], dtype=np.float32)
        if low_native.shape != (len(self.slots),) or high_native.shape != (len(self.slots),):
            raise ValueError(
                f"Expected {len(self.slots)}D {kind} q01/q99, got {low_native.shape} / {high_native.shape}"
            )
        if (
            not np.isfinite(low_native).all()
            or not np.isfinite(high_native).all()
            or not (high_native >= low_native).all()
        ):
            raise ValueError(f"Invalid non-finite or inverted {kind} quantile bounds")

        if self.action_dim == len(self.slots):
            return low_native, high_native
        low = np.zeros(self.action_dim, dtype=np.float32)
        high = np.zeros(self.action_dim, dtype=np.float32)
        for src, dst in enumerate(self.slots):
            low[dst] = low_native[src]
            high[dst] = high_native[src]
        return low, high

    def normalize_and_lift_state_vector(self, native_vec: np.ndarray) -> tuple[np.ndarray, bool]:
        """Normalize and lift a native joint state vector into an 80D float32 vector and validity flag."""
        native = np.asarray(native_vec, dtype=np.float32).reshape(-1)
        if native.shape != (len(self.slots),):
            raise ValueError(f"Expected {len(self.slots)}D state vector, got shape {native.shape}")
        native_mask = np.isfinite(native)
        native = np.where(native_mask, native, 0.0)

        if self.action_dim == len(self.slots):
            values, mask = native, native_mask
        else:
            values = np.zeros(self.action_dim, dtype=np.float32)
            mask = np.zeros(self.action_dim, dtype=bool)
            for src, dst in enumerate(self.slots):
                if native_mask[src]:
                    values[dst] = native[src]
                    mask[dst] = True

        clean = np.where(mask, values, self.state_low)
        spread = self.state_high - self.state_low
        varying = spread > 0
        scaled = 2.0 * (clean - self.state_low) / np.where(varying, spread, 1.0) - 1.0
        if self.clip:
            scaled = np.clip(scaled, -1.0, 1.0)
        normalized = np.where(varying, scaled, 0.0)
        normalized = np.where(mask, normalized, 0.0).astype(np.float32)
        return normalized, bool(mask.any())

    def lift_and_normalize_state(self, state_dict: Mapping[str, Any] | None) -> tuple[np.ndarray, bool]:
        """Convert XPolicyLab state dict to normalized 80D float32 vector and validity flag."""
        if state_dict is None:
            return np.zeros(self.action_dim, dtype=np.float32), False
        if self.robot_action_dim_info is None:
            raise RuntimeError("robot_action_dim_info is required to pack XPolicyLab observation state dicts")
        native = pack_arx_x5_state(state_dict, self.robot_action_dim_info, action_type=self.action_type)
        return self.normalize_and_lift_state_vector(native)

    def normalize_and_lift_actions(
        self,
        native_actions: np.ndarray,
        valid_steps: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert native [..., D] actions into normalized [..., 80] actions and bool [..., 80] mask."""
        native = np.asarray(native_actions, dtype=np.float32)
        if native.shape[-1] != len(self.slots):
            raise ValueError(f"Expected [..., {len(self.slots)}] native actions, got {native.shape}")
        finite = np.isfinite(native)
        if valid_steps is not None:
            step_mask = np.asarray(valid_steps, dtype=bool)[..., None]
            finite = finite & step_mask
        native = np.where(finite, native, 0.0)

        prefix_shape = native.shape[:-1]
        if self.action_dim == len(self.slots):
            values = native.copy()
            mask = finite.copy()
        else:
            values = np.zeros(prefix_shape + (self.action_dim,), dtype=np.float32)
            mask = np.zeros(prefix_shape + (self.action_dim,), dtype=bool)
            for src, dst in enumerate(self.slots):
                values[..., dst] = native[..., src]
                mask[..., dst] = finite[..., src]

        clean = np.where(mask, values, self.action_low)
        spread = self.action_high - self.action_low
        varying = spread > 0
        scaled = 2.0 * (clean - self.action_low) / np.where(varying, spread, 1.0) - 1.0
        if self.clip:
            scaled = np.clip(scaled, -1.0, 1.0)
        normalized = np.where(varying, scaled, 0.0)
        normalized = np.where(mask, normalized, 0.0).astype(np.float32)
        return normalized, mask

    def denormalize_and_lower_actions(self, actions_80: np.ndarray) -> np.ndarray:
        """Convert normalized [B, H, 80] predictions back to native [B, H, D] joint targets."""
        values = np.asarray(actions_80, dtype=np.float32)
        if values.shape[-1] != self.action_dim or not np.isfinite(values).all():
            raise ValueError(f"Expected finite [..., {self.action_dim}] predictions, got {values.shape}")
        if self.clip:
            values = np.clip(values, -1.0, 1.0)
        denorm = ((values + 1.0) * 0.5 * (self.action_high - self.action_low) + self.action_low).astype(np.float32)
        if self.action_dim == len(self.slots):
            return denorm
        native = np.empty(denorm.shape[:-1] + (len(self.slots),), dtype=np.float32)
        for src, dst in enumerate(self.slots):
            native[..., src] = denorm[..., dst]
        return native


@dataclass
class _EnvHistoryState:
    step: int = -1
    short_window: deque[tuple[int, dict[str, np.ndarray]]] = field(default_factory=deque)
    first_frame_pil: Image.Image | None = None
    sparse_cache: dict[int, Image.Image] = field(default_factory=dict)


class RawHistoryBuffer:
    """Per-environment causal dual-scale history buffer (episode t=0 anchor + mid-range sparse + short video clips)."""

    def __init__(
        self,
        cameras: tuple[str, ...],
        num_frames: int = 4,
        interval_steps: int = 2,
        *,
        include_first_frame: bool = True,
        first_frame_camera: str = "cam_high",
        first_frame_max_pixels: int = 65537,
        sparse_camera: str | None = "cam_high",
        sparse_num_frames: int = 16,
        sparse_interval_steps: int = 25,
        sparse_max_image_pixels: int = 16385,
    ) -> None:
        self.cameras = tuple(c.removeprefix("observation.images.") for c in cameras)
        self.num_frames = int(num_frames)
        self.interval_steps = int(interval_steps)
        self.capacity = (self.num_frames - 1) * self.interval_steps + 1

        self.include_first_frame = bool(include_first_frame)
        self.first_frame_camera = str(first_frame_camera).removeprefix("observation.images.")
        self.first_frame_max_pixels = int(first_frame_max_pixels)

        self.sparse_camera = None if sparse_camera is None else str(sparse_camera).removeprefix("observation.images.")
        self.sparse_num_frames = int(sparse_num_frames) if self.sparse_camera is not None else 0
        self.sparse_interval_steps = int(sparse_interval_steps)
        self.sparse_max_image_pixels = int(sparse_max_image_pixels)
        self.sparse_horizon = self.sparse_num_frames * self.sparse_interval_steps

        if self.include_first_frame and self.first_frame_camera not in self.cameras:
            raise ValueError(f"first_frame_camera={self.first_frame_camera!r} not in cameras={self.cameras}")
        if self.sparse_num_frames > 0 and self.sparse_camera not in self.cameras:
            raise ValueError(f"sparse_camera={self.sparse_camera!r} not in cameras={self.cameras}")

        self._states: dict[int, _EnvHistoryState] = {}

    def reset(self, env_idx: int | None = None) -> None:
        if env_idx is None:
            self._states.clear()
        else:
            self._states.pop(int(env_idx), None)

    def push(
        self,
        env_idx: int,
        frames_by_cam: dict[str, np.ndarray],
    ) -> int:
        key = int(env_idx)
        state = self._states.get(key)
        if state is None:
            state = _EnvHistoryState(short_window=deque(maxlen=self.capacity))
            self._states[key] = state

        step = state.step + 1

        state.step = step
        state.short_window.append((step, frames_by_cam))

        if self.include_first_frame and step == 0:
            state.first_frame_pil = resize_frames_to_pil(
                [frames_by_cam[self.first_frame_camera]],
                self.first_frame_max_pixels,
            )[0]

        if self.sparse_num_frames > 0 and self.sparse_camera is not None:
            state.sparse_cache[step] = resize_frames_to_pil(
                [frames_by_cam[self.sparse_camera]],
                self.sparse_max_image_pixels,
            )[0]
            min_keep = step - self.sparse_horizon - 2
            if min_keep > 0 and len(state.sparse_cache) > self.sparse_horizon + 32:
                state.sparse_cache = {s: img for s, img in state.sparse_cache.items() if s >= min_keep}

        return step

    def get_clips(self, env_idx: int) -> dict[str, list[np.ndarray]]:
        """Return oldest-to-newest raw clip of length `num_frames` per camera, repeating frame 0 when short."""
        _, _, _, clips = self.get_observation_bundle(env_idx)
        return clips

    def get_observation_bundle(
        self,
        env_idx: int,
    ) -> tuple[int, Image.Image | None, list[Image.Image], dict[str, list[np.ndarray]]]:
        """Return (step, first_frame_pil_or_None, sparse_pils, short_raw_clips_by_cam) for `env_idx`."""
        key = int(env_idx)
        state = self._states.get(key)
        if state is None or state.step < 0 or not state.short_window:
            raise RuntimeError(f"No observations recorded for env_idx={key}; call update_obs before get_action")

        step = state.step
        first_pil = state.first_frame_pil if (self.include_first_frame and step > 0) else None

        sparse_steps = compute_sparse_step_indices(
            step=step,
            num_past_short=self.num_frames - 1,
            short_interval=self.interval_steps,
            sparse_num_frames=self.sparse_num_frames,
            sparse_interval=self.sparse_interval_steps,
        )
        sparse_pils = [state.sparse_cache[s] for s in sparse_steps]

        short_steps = [max(0, step - (self.num_frames - 1 - i) * self.interval_steps) for i in range(self.num_frames)]
        short_map = dict(state.short_window)
        clips = {cam: [short_map[s][cam] for s in short_steps] for cam in self.cameras}
        return step, first_pil, sparse_pils, clips
