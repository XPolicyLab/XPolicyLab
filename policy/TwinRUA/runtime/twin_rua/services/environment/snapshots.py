"""Frozen sensor frames shared by capture, action records, and observers."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import threading
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from types import MappingProxyType

import numpy as np
from PIL import Image

from twin_rua.artifacts.store import ArtifactStore


@dataclass(frozen=True)
class CameraFrame:
    rgb: np.ndarray
    depth_m: np.ndarray | None = None
    intrinsic_K: np.ndarray | None = None
    T_world_from_optical: np.ndarray | None = None
    calibration: Mapping[str, Any] | None = None

    def freeze(self) -> CameraFrame:
        rgb = np.array(self.rgb, dtype=np.uint8, copy=True)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("RGB must have shape [height, width, 3]")
        depth = _array(self.depth_m, np.float32)
        intrinsic = _array(self.intrinsic_K, np.float64)
        extrinsic = _array(self.T_world_from_optical, np.float64)
        if depth is not None and depth.shape != rgb.shape[:2]:
            raise ValueError("Depth and RGB must have the same dimensions")
        if (intrinsic is None) != (extrinsic is None):
            raise ValueError("Camera calibration requires both K and optical-to-world")
        if intrinsic is not None:
            if intrinsic.shape != (3, 3) or extrinsic.shape != (4, 4):
                raise ValueError("Camera calibration must have shapes [3,3] and [4,4]")
            if not np.isfinite(intrinsic).all() or not np.isfinite(extrinsic).all():
                raise ValueError("Camera calibration must be finite")
        for value in (rgb, depth, intrinsic, extrinsic):
            if value is not None:
                value.setflags(write=False)
        return CameraFrame(rgb, depth, intrinsic, extrinsic, _metadata(self.calibration, freeze=True))


@dataclass(frozen=True)
class CapturedHistoryFrame:
    """One real native capture; model padding and sampling belong to backends."""
    frame_id: str
    captured_at: float
    simulation_time_s: float
    state_version: int
    frame: CameraFrame

    def freeze(self) -> CapturedHistoryFrame:
        if not self.frame_id or self.state_version < 0:
            raise ValueError("History requires a frame ID and nonnegative state version")
        if any(not math.isfinite(value) or value < 0 for value in (self.captured_at, self.simulation_time_s)):
            raise ValueError("History timestamps must be finite and nonnegative")
        return CapturedHistoryFrame(self.frame_id, self.captured_at, self.simulation_time_s,
                                    self.state_version, self.frame.freeze())


@dataclass(frozen=True)
class CapturedObservation:
    episode_id: str
    state_version: int
    captured_at: float
    state: Mapping[str, Any]
    cameras: Mapping[str, CameraFrame]
    terminated: bool = False
    truncated: bool = False
    history: Mapping[str, tuple[CapturedHistoryFrame, ...]] = field(default_factory=dict)

    def freeze(self) -> CapturedObservation:
        return CapturedObservation(
            self.episode_id, self.state_version, self.captured_at,
            copy.deepcopy(dict(self.state)),
            {name: frame.freeze() for name, frame in self.cameras.items()},
            self.terminated, self.truncated,
            {name: tuple(sample.freeze() for sample in samples) for name, samples in self.history.items()},
        )


class SnapshotStore:
    """Publish immutable snapshots without holding an environment execution lock."""

    def __init__(self, artifacts: ArtifactStore):
        self.artifacts = artifacts
        self._lock = threading.RLock()
        self._latest: str | None = None
        self._records: list[str] = []
        self._records_at_step: dict[int, int] = {}
        self._rgb_ids: OrderedDict[tuple, str] = OrderedDict()

    def _encode_rgb(self, rgb: np.ndarray) -> dict:
        # Frozen frames are uint8. A state version alone never identifies pixels.
        key = rgb.shape, hashlib.sha256(np.ascontiguousarray(rgb)).digest()
        with self._lock:
            if key in self._rgb_ids:
                self._rgb_ids.move_to_end(key)
                return self.artifacts.describe(self._rgb_ids[key])
        stream = io.BytesIO()
        Image.fromarray(rgb).save(stream, format="PNG")
        ref = self.artifacts.put_bytes(stream.getvalue(), "image/png")
        with self._lock:
            self._rgb_ids[key] = ref["artifact_id"]
            if len(self._rgb_ids) > 64:
                self._rgb_ids.popitem(last=False)
        return ref

    def publish(self, observation: CapturedObservation, *, record: bool = False,
                _frozen: bool = False, _selected: tuple[str, ...] | None = None) -> dict:
        if not _frozen:
            observation = observation.freeze()
        cameras = {}
        # Encoding and persistence run after copying; native buffers are no longer accessed.
        for name, frame in observation.cameras.items():
            cameras[name] = {
                "rgb": self._encode_rgb(frame.rgb),
                "image_size": list(frame.rgb.shape[:2]),
                "depth_m": None if frame.depth_m is None else self.artifacts.put_array(frame.depth_m),
                "intrinsic_K": None if frame.intrinsic_K is None else frame.intrinsic_K.tolist(),
                "T_world_from_optical": (
                    None if frame.T_world_from_optical is None else frame.T_world_from_optical.tolist()
                ),
            }
            if frame.calibration is not None:
                cameras[name]["calibration"] = _metadata(frame.calibration)
        manifest = {
            "artifact_type": "environment_snapshot", "schema_version": 2,
            "episode_id": observation.episode_id,
            "state_version": observation.state_version,
            "captured_at": observation.captured_at,
            "state": dict(observation.state), "cameras": cameras,
            "terminated": observation.terminated, "truncated": observation.truncated,
        }
        if observation.history:
            history = {}
            for name, samples in observation.history.items():
                if name not in cameras or not 1 <= len(samples) <= 4096:
                    raise ValueError("History requires a declared camera and 1..4096 real frames")
                entries, seen, previous = [], set(), None
                for sample in samples:
                    if sample.frame_id in seen or sample.state_version > observation.state_version:
                        raise ValueError("History contains duplicate IDs or a future state")
                    if previous is not None and (sample.simulation_time_s <= previous.simulation_time_s
                                                 or sample.state_version < previous.state_version):
                        raise ValueError("History must follow simulation time and state ordering")
                    entries.append({"frame_id": sample.frame_id, "captured_at": sample.captured_at,
                                    "simulation_time_s": sample.simulation_time_s,
                                    "state_version": sample.state_version,
                                    "rgb": self._encode_rgb(sample.frame.rgb)})
                    seen.add(sample.frame_id)
                    previous = sample
                history[name] = entries
            manifest["history"] = history
        # Persist the entire exposure first. The requested view reuses the same
        # encoded images, calibration, depth and history, without another record.
        if _selected:
            full_id = self.artifacts.put_json(manifest)["artifact_id"]
            manifest["cameras"] = {name: cameras[name] for name in _selected}
            if "history" in manifest:
                history = manifest.pop("history")
                subset = {name: history[name] for name in _selected if name in history}
                if subset:
                    manifest["history"] = subset
        ref = self.artifacts.put_json(manifest)
        snapshot_id = ref["artifact_id"]
        if _selected and self.artifacts.root is not None:
            with (self.artifacts.root / "recorded-camera-sets.jsonl").open("a") as stream:
                print(json.dumps({"sid": snapshot_id, "all_views_sid": full_id}), file=stream)
        with self._lock:
            self._latest = snapshot_id
            if record:
                step = manifest["state"].get("native_steps")
                if type(step) is int:
                    self._records_at_step[step] = len(self._records)
                self._records.append(snapshot_id)
        return dict(manifest, snapshot_id=snapshot_id, manifest=ref)

    def get(self, snapshot_id: str) -> dict:
        try:
            manifest = self.artifacts.read_json(snapshot_id)
        except (ValueError, UnicodeError) as error:
            raise LookupError(f"Artifact is not a snapshot: {snapshot_id}") from error
        if not isinstance(manifest, dict) or manifest.get("artifact_type") != "environment_snapshot":
            raise LookupError(f"Artifact is not a snapshot: {snapshot_id}")
        if manifest.get("schema_version") != 2:
            raise LookupError(f"Unsupported snapshot schema: {snapshot_id}")
        return dict(manifest, snapshot_id=snapshot_id, manifest=self.artifacts.describe(snapshot_id))

    def latest(self) -> dict:
        with self._lock:
            snapshot_id = self._latest
        if snapshot_id is None:
            raise LookupError("No observation has been published")
        return self.get(snapshot_id)

    def record(self, index: int = -1, *, step: int | None = None) -> dict:
        with self._lock:
            if not self._records:
                raise LookupError("No completed records are available")
            if step is not None:
                if step not in self._records_at_step:
                    from bisect import bisect_left
                    steps = sorted(self._records_at_step)
                    anchor = bisect_left(steps, step)
                    neighbors = steps[max(0, anchor - 1):anchor + 1]
                    hints = ", ".join(f"step {n} (record_index {self._records_at_step[n]})" for n in neighbors)
                    detail = f"Nearest recorded: {hints}." if hints else "No native steps are recorded."
                    raise LookupError(f"No saved snapshot at native step {step}. {detail} Use step=-1 for latest.")
                actual_index = self._records_at_step[step]
            else:
                if index < -1 or index >= len(self._records):
                    raise LookupError(f"Unknown completed record: {index}. "
                                      f"Valid record indices are 0 through {len(self._records)-1}, or -1 for latest.")
                actual_index = len(self._records) - 1 if index == -1 else index
            snapshot_id = self._records[actual_index]
        return dict(self.get(snapshot_id), record_index=actual_index)

    def frame(self, snapshot_id: str, camera: str) -> CameraFrame:
        payload = self.get(snapshot_id)["cameras"][camera]
        rgb = np.asarray(Image.open(io.BytesIO(self.artifacts.read_bytes(payload["rgb"]["artifact_id"]))))
        depth = payload["depth_m"]
        return CameraFrame(
            rgb, None if depth is None else self.artifacts.read_array(depth["artifact_id"]),
            payload["intrinsic_K"], payload["T_world_from_optical"], payload.get("calibration"),
        ).freeze()


def _array(value, dtype):
    return None if value is None else np.array(value, dtype=dtype, copy=True)


def _metadata(value, *, freeze=False):
    if isinstance(value, Mapping):
        result = {key: _metadata(item, freeze=freeze) for key, item in value.items()}
        return MappingProxyType(result) if freeze else result
    if isinstance(value, (list, tuple)):
        result = [_metadata(item, freeze=freeze) for item in value]
        return tuple(result) if freeze else result
    return copy.deepcopy(value)
