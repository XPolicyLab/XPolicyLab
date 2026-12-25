"""Per-rollout spatial index, yaw-aligned obstacle bounds, pacing tracker, and guard checks.

Every container defined here holds only in-memory geometry and proprioception gathered
during the active episode; nothing persists beyond cleanup.
"""

from __future__ import annotations

import dataclasses as dc
import math
import re
import statistics as stats
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from e5prit_rua.core.robot.transforms import Pose, finite_vector


@dc.dataclass(frozen=True)
class _HomingParameters:
    reserve_ticks: int = 8
    step_linear_m: float = 0.028
    step_angular_rad: float = 0.16
    settle_cycles: int = 3
    jaw_open_cycles: int = 4
    lift_min_cycles: int = 5
    nominal_lift_m: float = 0.06
    transit_clearance_m: float = 0.14
    origin_pos_tol_m: float = 0.015
    origin_rot_tol_rad: float = 0.05
    jaw_open_cmd: float = 1.0
    jaw_open_margin: float = 0.10
    clip_factor: float = 1.2
    clip_pad_s: float = 4.0


_HOMING = _HomingParameters()
_LABEL_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,40}")
_DICT_COORD_KEYS = ("xyz", "center_xyz", "midpoint_xyz", "position")
_VALID_MONITOR_MODES = frozenset({"off", "panel", "enforce"})


def _rounded_coords(values: Sequence[float] | np.ndarray, places: int = 4) -> list[float]:
    return [round(float(coord), places) for coord in values]


def _planar_gap(first_xy: np.ndarray, second_xy: np.ndarray) -> float:
    return float(np.linalg.norm(first_xy - second_xy))


def _require_finite_scalar(mapping: Mapping[str, Any], key: str) -> float:
    if key not in mapping:
        raise ValueError(f"object_pose missing required field {key!r}")
    raw = mapping[key]
    if isinstance(raw, (bool, np.bool_)):
        raise ValueError(f"object_pose.{key} must be a finite number")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"object_pose.{key} must be a finite number") from exc
    if not math.isfinite(val):
        raise ValueError(f"object_pose.{key} must be finite")
    return val


def _snapshot_dedup_key(record: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        int(record["tick"]),
        str(record["obs_id"]),
        str(record["ref"]),
        str(record["camera"]),
        tuple(float(v) for v in record["center_xyz"]),
    )


class MilestoneError(RuntimeError):
    """Signaled when an inline rollout milestone check does not pass."""


class MilestoneTracker:
    """Runs synchronous rollout assertions covering marks, reserve probes, and pose checks."""

    KINDS = ("mark", "native_reserve", "pose")

    def __init__(self, coordinator: Any) -> None:
        self._coord = coordinator
        self.marks = {}  # type: dict[str, dict[str, Any]]
        self.log = []  # type: list[dict[str, Any]]
        self._handlers = {
            "mark": self._capture_mark,
            "native_reserve": self._check_native_reserve,
            "pose": self._check_arm_pose,
        }

    def begin_program(self) -> None:
        """Reset recorded marks and milestone entries for a fresh snippet."""
        self.marks.clear(), self.log.clear()

    def _capture_mark(self, label: str, **_: Any) -> tuple[bool, dict[str, Any]]:
        if label in self.marks:
            raise ValueError(f"mark {label!r} already exists in this program")
        current_obs = self._coord.obs
        self.marks[label] = {
            "tick": self._coord.tick,
            "poses": {side: arm_st.ee_pose for side, arm_st in current_obs.arms.items()},
            "openings": {side: arm_st.gripper_opening for side, arm_st in current_obs.arms.items()},
        }
        return True, {}

    def _check_native_reserve(
        self,
        _label: str,
        *,
        min_remaining: int,
    ) -> tuple[bool, dict[str, Any]]:
        _ = min_remaining
        used_ticks = int(self._coord.backend.budget().ticks_used)
        return True, {"native_steps_used": used_ticks}

    def _check_arm_pose(self, _label: str, *, arm: str, xyz: Any, tolerance: float, frame: str = "flange") -> tuple[bool, dict[str, Any]]:
        arm_map = self._coord.obs.arms
        if arm not in arm_map:
            raise ValueError(f"unrecognized arm identifier {arm!r}")
        target_vec = np.asarray(xyz, dtype=np.float64).reshape(3)
        measured = self._coord.frame_pose(arm, frame).position
        err_m = float(np.linalg.norm(measured - target_vec))
        info = dict(actual_xyz=_rounded_coords(measured), error_m=round(err_m, 4))
        return err_m <= float(tolerance), info

    def run(self, name: str, kind: str, **params: Any) -> dict[str, Any]:
        """Validate and evaluate one milestone assertion, raising MilestoneError on failure."""
        if not isinstance(name, str) or not _LABEL_PATTERN.fullmatch(name):
            raise ValueError("invalid milestone identifier; expected 1-40 chars of [A-Za-z0-9_-]")
        handler = self._handlers.get(kind)
        if handler is None:
            raise ValueError(f"unsupported milestone kind {kind!r}; expected {self.KINDS}")
        try:
            ok, payload = handler(name, **params)
        except (KeyError, TypeError, ValueError) as problem:
            ok, payload = False, dict(error=str(problem))
        record = dict(name=name, kind=kind, native_steps=self._coord.backend.budget().ticks_used, passed=bool(ok), detail=payload)
        self.log.append(record)
        if not ok:
            raise MilestoneError(f"checkpoint_failed: {name} ({kind}) {payload}")
        return record


@dc.dataclass
class ObstacleRecord:
    """Yaw-aligned tabletop box footprint spanning vertical bounds ``[min_z, top_z]``."""

    label: str
    xy_center: np.ndarray
    half_extents: np.ndarray
    min_z: float
    top_z: float
    yaw_deg: float = 0.0
    tick: int = 0

    def local_offsets(self, pts_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Rotate world XY positions into the obstacle's heading-aligned frame."""
        reshaped = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2)
        shifted = reshaped - self.xy_center[None, :]
        angle_rad = math.radians(self.yaw_deg)
        c_val, s_val = math.cos(angle_rad), math.sin(angle_rad)
        rot_mat = np.array([[c_val, s_val], [-s_val, c_val]], dtype=np.float64)
        local = shifted @ rot_mat.T
        return local[:, 0], local[:, 1]

    def to_summary(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "xy": _rounded_coords(self.xy_center, 3),
            "half_extents": _rounded_coords(self.half_extents, 3),
            "min_z": round(self.min_z, 4),
            "top_z": round(self.top_z, 4),
            "yaw_deg": round(self.yaw_deg, 1),
        }


class World4D:
    """In-memory World4D registry of obstacle boxes and explicit object state history."""

    _MERGE_RADIUS_M = 0.035
    _MIN_BOX_SPAN_M = 0.004
    _MIN_HALF_EXTENT_M = 0.014
    _CLEARANCE_FLOOR_M = 0.012
    _SEGMENT_STEP_M = 0.015
    _MAX_HISTORY_PER_ID = 16

    def __init__(self, *, max_object_span_m: float = 0.45, clearance_margin_m: float = 0.032) -> None:
        self.max_object_span_m, self.clearance_margin_m = float(max_object_span_m), float(clearance_margin_m)
        self._boxes: dict[str, ObstacleRecord] = {}
        self._history: dict[str, list[dict[str, Any]]] = {}

    def clear(self) -> None:
        """Drop every tracked obstacle footprint and object history record from memory."""
        self._boxes.clear()
        self._history.clear()

    def bind_object(self, object_id: str, observation: Mapping[str, Any]) -> dict[str, Any]:
        """Append one explicitly bound object observation without altering obstacle boxes."""
        clean_id = str(object_id).strip()
        if not clean_id:
            raise ValueError("object_id must be non-empty")
        if not isinstance(observation, Mapping):
            raise ValueError("observation must be a single object localization dict")
        if "instances" in observation:
            raise ValueError("cannot bind a batch result; pass one element of instances")
        pose = observation.get("object_pose")
        if not isinstance(pose, Mapping):
            raise ValueError("observation missing object_pose mapping")

        center = finite_vector(pose.get("center_xyz"), 3, "object_pose.center_xyz")
        length_m = _require_finite_scalar(pose, "length_m")
        width_m = _require_finite_scalar(pose, "width_m")
        height_m = _require_finite_scalar(pose, "height_m")
        long_axis_deg = _require_finite_scalar(pose, "long_axis_deg")

        raw_tick = observation["tick"] if "tick" in observation else pose.get("tick")
        if not isinstance(raw_tick, (int, np.integer)) or isinstance(raw_tick, (bool, np.bool_)):
            raise ValueError("observation must include integer tick")
        tick_val = int(raw_tick)

        raw_obs_id = observation["obs_id"] if "obs_id" in observation else pose.get("obs_id")
        if not isinstance(raw_obs_id, str) or not raw_obs_id.strip():
            raise ValueError("observation must include non-empty obs_id")
        obs_id = raw_obs_id.strip()

        ref = str(observation.get("ref") or pose.get("ref") or "").strip()
        camera = str(observation.get("camera") or pose.get("camera") or "").strip()
        record: dict[str, Any] = {
            "object_id": clean_id,
            "tick": tick_val,
            "obs_id": obs_id,
            "ref": ref,
            "camera": camera,
            "center_xyz": _rounded_coords(center, 4),
            "length_m": round(length_m, 4),
            "width_m": round(width_m, 4),
            "height_m": round(height_m, 4),
            "long_axis_deg": round(long_axis_deg, 2),
        }

        bucket = list(self._history.get(clean_id, ()))
        new_key = _snapshot_dedup_key(record)
        if not any(_snapshot_dedup_key(item) == new_key for item in bucket):
            insert_at = len(bucket)
            for idx, existing in enumerate(bucket):
                if int(existing["tick"]) > tick_val:
                    insert_at = idx
                    break
            bucket.insert(insert_at, record)
            if len(bucket) > self._MAX_HISTORY_PER_ID:
                bucket = bucket[-self._MAX_HISTORY_PER_ID :]
            self._history[clean_id] = bucket
        return {"object_id": clean_id, "tick": tick_val, "count": len(bucket)}

    def object_history(self, object_id: str, limit: int = 4) -> dict[str, Any]:
        """Return detached copies of up to ``limit`` latest snapshots ordered oldest to newest."""
        clean_id = str(object_id).strip()
        if not clean_id:
            raise ValueError("object_id must be non-empty")
        bucket = self._history.get(clean_id)
        if not bucket:
            return {"object_id": clean_id, "history": []}
        keep = max(0, int(limit))
        subset = bucket[-keep:] if keep > 0 else []
        copies = [{**item, "center_xyz": list(item["center_xyz"])} for item in subset]
        return {"object_id": clean_id, "history": copies}

    def _evict_within(self, query_xy: np.ndarray, threshold_m: float, *, strict: bool) -> None:
        doomed = [
            key
            for key, item in self._boxes.items()
            if (_planar_gap(item.xy_center, query_xy) < threshold_m if strict else _planar_gap(item.xy_center, query_xy) <= threshold_m)
        ]
        for key in doomed:
            self._boxes.pop(key, None)

    def record(self, label: str, center_xyz: np.ndarray, *, length_m: float, width_m: float, top_z: float, min_z: float | None = None, yaw_deg: float = 0.0, tick: int = 0) -> None:
        """Insert or refresh an oriented bounding box if its span falls within bounds."""
        len_f, wid_f = float(length_m), float(width_m)
        largest = max(len_f, wid_f)
        if largest <= self._MIN_BOX_SPAN_M or largest > self.max_object_span_m:
            return
        center_xy = np.asarray(center_xyz[:2], dtype=np.float64).copy()
        half_dims = np.array([max(self._MIN_HALF_EXTENT_M, 0.5 * len_f), max(self._MIN_HALF_EXTENT_M, 0.5 * wid_f)], dtype=np.float64)
        # Drop any earlier box centered inside the merge radius so updates stay deduplicated.
        self._evict_within(center_xy, self._MERGE_RADIUS_M, strict=True)
        top_f = float(top_z)
        base_z = float(min_z) if min_z is not None else float(min(top_f, max(0.0, 2.0 * float(center_xyz[2]) - top_f)))
        tag = str(label).strip().lower()
        slot = f"{tag}@{round(center_xy[0], 2)},{round(center_xy[1], 2)}"
        self._boxes[slot] = ObstacleRecord(label=tag, xy_center=center_xy, half_extents=half_dims, min_z=base_z, top_z=top_f, yaw_deg=float(yaw_deg), tick=int(tick))

    def nearest_entry(self, xy: np.ndarray, radius_m: float = 0.065) -> ObstacleRecord | None:
        target_xy = np.asarray(xy[:2], dtype=np.float64)
        limit = float(radius_m)
        best_dist = math.inf
        best_box: ObstacleRecord | None = None
        for box in self._boxes.values():
            d_xy = _planar_gap(box.xy_center, target_xy)
            if d_xy <= limit and d_xy < best_dist:
                best_dist, best_box = d_xy, box
        return best_box

    def remove_near(self, xy: np.ndarray, radius_m: float = 0.05) -> None:
        """Delete obstacles centered within ``radius_m`` of the supplied XY location."""
        self._evict_within(np.asarray(xy[:2], dtype=np.float64), float(radius_m), strict=False)

    def _evaluate_box_conflict(
        self,
        box: ObstacleRecord,
        path_pts: np.ndarray,
        origin_xy: np.ndarray,
        dest_xy: np.ndarray,
        *,
        pad_xy: float,
        hang_m: float,
        exempt_m: float,
    ) -> tuple[dict[str, Any], float] | None:
        if _planar_gap(box.xy_center, origin_xy) < exempt_m:
            return None
        if _planar_gap(box.xy_center, dest_xy) < exempt_m:
            return None
        u_local, v_local = box.local_offsets(path_pts[:, :2])
        hits_x = np.abs(u_local) <= float(box.half_extents[0]) + pad_xy
        hits_y = np.abs(v_local) <= float(box.half_extents[1]) + pad_xy
        overlap = hits_x & hits_y
        if not np.any(overlap):
            return None
        bottom_clearance = float(np.min(path_pts[overlap, 2]) - hang_m)
        margin_m = bottom_clearance - float(box.top_z)
        if margin_m >= self._CLEARANCE_FLOOR_M:
            return None
        safe_z = float(box.top_z) + self.clearance_margin_m + hang_m
        issue = {
            "label": box.label,
            "xy": _rounded_coords(box.xy_center, 3),
            "top_z": round(float(box.top_z), 4),
            "clearance_mm": round(margin_m * 1000.0, 1),
            "recommended_z": round(safe_z, 4),
        }
        return issue, safe_z

    def check_swept_path(self, points_xyz: Sequence[np.ndarray | Sequence[float]], *, held_hang_m: float = 0.0, held_radius_m: float = 0.0, exempt_endpoints_m: float = 0.052, pad_xy_m: float = 0.018) -> dict[str, Any]:
        """Verify whether sampled 3D points plus a carried envelope clear stored obstacles."""
        samples = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
        if samples.shape[0] == 0 or not self._boxes:
            return dict(clear=True, conflicts=[], recommended_transit_z=None)
        pad_total = float(pad_xy_m) + max(0.0, float(held_radius_m))
        hang_total = max(0.0, float(held_hang_m))
        exempt_m = float(exempt_endpoints_m)
        issues: list[dict[str, Any]] = []
        peak_z: float | None = None
        for box in self._boxes.values():
            verdict = self._evaluate_box_conflict(box, samples, samples[0, :2], samples[-1, :2], pad_xy=pad_total, hang_m=hang_total, exempt_m=exempt_m)
            if verdict is None:
                continue
            detail, required_z = verdict
            issues.append(detail)
            peak_z = required_z if peak_z is None else max(peak_z, required_z)
        return dict(clear=(not issues), conflicts=issues, recommended_transit_z=(None if peak_z is None else round(peak_z, 4)))

    def required_transit_z(self, start_xyz: np.ndarray, end_xyz: np.ndarray, *, held_hang_m: float = 0.0, held_radius_m: float = 0.0, exempt_endpoints_m: float = 0.048, pad_xy_m: float = 0.025) -> float | None:
        """Return a safe transit height if the direct line segment intersects an obstacle."""
        first, last = np.asarray(start_xyz, dtype=np.float64), np.asarray(end_xyz, dtype=np.float64)
        span_xy = _planar_gap(last[:2], first[:2])
        if span_xy < self._SEGMENT_STEP_M or not self._boxes:
            return None
        num_pts = max(8, int(math.ceil(span_xy / self._SEGMENT_STEP_M)) + 1)
        weights = np.linspace(0.0, 1.0, num_pts, dtype=np.float64)[:, None]
        chord_pts = first[None, :] + weights * (last - first)[None, :]
        kwargs = dict(held_hang_m=held_hang_m, held_radius_m=held_radius_m, exempt_endpoints_m=exempt_endpoints_m, pad_xy_m=pad_xy_m)
        return self.check_swept_path(chord_pts, **kwargs)["recommended_transit_z"]

    def summary(self) -> list[dict[str, Any]]:
        """Serialize every stored obstacle record into a JSON-friendly list."""
        return [box.to_summary() for box in self._boxes.values()]


@dc.dataclass
class CachedPoint:
    """Labeled 3D reference coordinate valid for the current episode."""

    name: str
    xyz: np.ndarray
    kind: str = dc.field(default="point")
    meta: dict[str, Any] = dc.field(default_factory=dict)
    tick: int = 0
    obs_id: str = ""

    @property
    def position(self) -> np.ndarray:
        """Return a detached copy of the cached 3D vector."""
        return self.xyz.copy()

    def as_dict(self) -> dict[str, Any]:
        record = dict(name=self.name, xyz=_rounded_coords(self.xyz), kind=self.kind, tick=int(self.tick), obs_id=self.obs_id)
        if self.meta:
            record["meta"] = dict(self.meta)
        return record


class SpatialCache:
    """Ephemeral name-to-landmark mapping reset at the end of every episode."""

    def __init__(self) -> None:
        self._table = {}  # type: dict[str, CachedPoint]
        self._counter = 0

    def next_id(self, prefix: str = "r") -> str:
        """Generate a monotonically numbered reference key."""
        self._counter += 1
        return f"{prefix}{self._counter}"

    def remember(self, name: str, xyz: Any, *, kind: str = "point", meta: dict[str, Any] | None = None, tick: int = 0, obs_id: str = "") -> CachedPoint:
        cleaned = str(name).strip()
        if not cleaned:
            raise ValueError("landmark label must be non-empty")
        coords = finite_vector(xyz, 3, f"landmark {cleaned!r}")
        entry = CachedPoint(name=cleaned, xyz=coords.copy(), kind=str(kind), meta=dict(meta) if meta else {}, tick=int(tick), obs_id=str(obs_id))
        self._table[cleaned] = entry
        return entry

    def get(self, name: str) -> CachedPoint | None:
        return self._table.get(str(name).strip())

    def resolve_xyz(self, value: Any) -> np.ndarray:
        """Resolve a label, CachedPoint, mapping, or sequence into a finite 3-vector."""
        if isinstance(value, CachedPoint):
            return value.position
        if isinstance(value, dict):
            for field_key in _DICT_COORD_KEYS:
                candidate = value.get(field_key)
                if candidate is not None:
                    return finite_vector(candidate, 3, field_key)
        if isinstance(value, str):
            entry = self.get(value)
            if entry is None:
                raise KeyError(f"unknown cached landmark {value!r}")
            return entry.position
        return finite_vector(value, 3, "xyz")

    def invalidate(self, name: str | None = None) -> None:
        if name is None:
            self._table.clear()
        else:
            self._table.pop(str(name).strip(), None)

    def summary(self) -> dict[str, dict[str, Any]]:
        """Export every stored landmark as a plain dictionary keyed by label."""
        return {label: entry.as_dict() for label, entry in self._table.items()}

    def clear(self) -> None:
        """Remove all landmarks and reset the identifier sequence."""
        self._table.clear(), setattr(self, "_counter", 0)


class PaceMonitor:
    """Monitors return displacement, subgoal durations, and advisory video-derived pacing."""

    def __init__(self, coordinator: Any, *, mode: str = "enforce", reserve: int = _HOMING.reserve_ticks) -> None:
        if mode not in _VALID_MONITOR_MODES:
            raise ValueError(f"monitor mode must be one of {sorted(_VALID_MONITOR_MODES)}, got {mode!r}")
        self._coord = coordinator
        self.mode, self.reserve = mode, int(reserve)
        self.return_required = True
        live_arms = coordinator.obs.arms
        self.origin = {side: st.ee_pose for side, st in live_arms.items()}
        self.origin_joints = {side: st.joints.copy() for side, st in live_arms.items()}
        self.subgoals = []  # type: list[dict[str, Any]]
        self.attempt_start = coordinator.backend.budget().ticks_used
        self.refusals = 0

    def set_return_required(self, required: bool = True) -> dict[str, Any]:
        """Toggle whether homing is expected when assembling pacing advisories."""
        if not isinstance(required, (np.bool_, bool)):
            raise ValueError("return_required flag must be a boolean")
        self.return_required = True if required else False
        return self.panel()

    def remaining(self) -> int | None:
        """External execution caps are intentionally never read or surfaced."""
        return None

    def origin_distance(
        self,
        poses: Mapping[str, Pose] | None = None,
    ) -> dict[str, dict[str, float]]:
        live_poses = poses or {side: st.ee_pose for side, st in self._coord.obs.arms.items()}
        metrics: dict[str, dict[str, float]] = {}
        for side, start_pose in self.origin.items():
            cur_pose = live_poses[side]
            pos_err, rot_err = cur_pose.errors_to(start_pose)
            max_comp = float(np.max(np.abs(cur_pose.position - start_pose.position)))
            metrics[side] = {
                "position_m": float(pos_err),
                "max_axis_m": max_comp,
                "angle_rad": float(rot_err),
            }
        return metrics

    def _estimate_arm_return_ticks(
        self,
        side: str,
        dist_row: Mapping[str, float],
        *,
        with_overhead: bool,
        poses: Mapping[str, Pose] | None,
    ) -> int:
        pos_m = float(dist_row["position_m"])
        rot_rad = float(dist_row["angle_rad"])
        if pos_m <= _HOMING.origin_pos_tol_m and rot_rad <= _HOMING.origin_rot_tol_rad:
            return 0
        travel = math.ceil(max(pos_m / _HOMING.step_linear_m, rot_rad / _HOMING.step_angular_rad) - 1e-9)
        extra = 0
        arm_states = self._coord.obs.arms
        if with_overhead and side in arm_states:
            if not self.gripper_fully_open(side):
                extra += _HOMING.jaw_open_cycles
            cur_pose = arm_states[side].ee_pose if poses is None else poses[side]
            rise_m = self.support_clearance_lift_m(cur_pose)
            if rise_m > 0.01:
                rise_ticks = math.ceil(rise_m / _HOMING.step_linear_m - 1e-9)
                extra += max(_HOMING.lift_min_cycles, rise_ticks)
        return travel + extra

    def home_actions(self, rows: Mapping[str, Mapping[str, float]] | None = None, *, include_release_and_lift: bool = True, poses: Mapping[str, Pose] | None = None) -> int:
        """Estimate parallel homing cycles including jaw release and lift clearance."""
        distances = rows if rows is not None else self.origin_distance(poses)
        per_arm = [self._estimate_arm_return_ticks(side, metrics, with_overhead=include_release_and_lift, poses=poses) for side, metrics in distances.items()]
        peak = max(per_arm, default=0)
        return (peak + _HOMING.settle_cycles) if peak > 0 else 0

    def support_clearance_lift_m(self, pose: Pose, *, clear_lift_m: float = _HOMING.nominal_lift_m) -> float:
        """Compute upward flange shift needed to raise the grasp center to homing height."""
        table_z = self._coord.support_z
        if clear_lift_m <= 0.0 or table_z is None:
            return 0.0
        tcp_z = float(self._coord.planner.model.grasp_pose_from_flange(pose).position[2])
        needed = float(table_z) + _HOMING.transit_clearance_m - tcp_z
        if needed <= 0.0:
            return 0.0
        max_flange_z = float(self._coord.profile.workspace_max[2]) - 0.03
        desired = max(float(clear_lift_m), needed)
        headroom = max_flange_z - float(pose.position[2])
        return max(0.0, min(desired, headroom))

    def gripper_fully_open(self, arm: str) -> bool:
        """Check whether commanded and measured jaw openings both read wide open."""
        arm_st = self._coord.obs.arms[arm]
        cmd_ok = float(arm_st.gripper_command) >= _HOMING.jaw_open_cmd - 1e-6
        width_ok = float(arm_st.gripper_opening) >= _HOMING.jaw_open_cmd - _HOMING.jaw_open_margin
        return cmd_ok and width_ok

    def at_origin(self, rows: Mapping[str, Mapping[str, float]] | None = None) -> bool:
        distances = rows if rows is not None else self.origin_distance()
        return all(float(item["position_m"]) <= _HOMING.origin_pos_tol_m and float(item["angle_rad"]) <= _HOMING.origin_rot_tol_rad for item in distances.values())

    def check_move(self, arm: str, target: Pose, planned: int, *, final: bool = False) -> dict[str, Any] | None:
        """Advisory single-arm hook; always allows execution."""
        _ = (arm, target, planned, final)
        return None

    def check_bimanual_move(self, targets: Mapping[str, Pose], planned: int, *, final: bool = False) -> dict[str, Any] | None:
        """Advisory dual-arm hook; always allows execution."""
        _ = (targets, planned, final)
        return None

    def subgoal_done(self, name: str) -> dict[str, Any]:
        """Log completion of a rollout milestone and report elapsed native ticks."""
        tag = str(name).strip()[:120]
        if not tag:
            raise ValueError("subgoal label must be non-empty")
        now_ticks = self._coord.backend.budget().ticks_used
        base_ticks = self.subgoals[-1]["native_steps"] if self.subgoals else self.attempt_start
        delta = max(0, now_ticks - base_ticks)
        self.subgoals.append(dict(name=tag, native_steps=now_ticks, spent=delta))
        return dict(status="recorded", subgoals_done=len(self.subgoals), native_steps_spent=delta)

    def demo_pacing(self) -> tuple[int | None, int | None]:
        """Compute ``(reference_ticks, advisory_target_ticks)`` from clip duration."""
        clip_tool = getattr(self._coord, "clip_analyzer", None)
        getter = getattr(clip_tool, "reference_ticks", None)
        ref_raw = getter() if callable(getter) else None
        if ref_raw is None or int(ref_raw) <= 0:
            return None, None
        ref_val = int(ref_raw)
        prof = getattr(self._coord, "profile", None)
        rate_hz = float(getattr(prof, "control_hz", 25.0) or 25.0)
        goal_ticks = int(round(_HOMING.clip_factor * ref_val + _HOMING.clip_pad_s * rate_hz))
        return ref_val, goal_ticks

    def _build_pace_fields(self, used: int, home_est: int) -> dict[str, Any]:
        ref_ticks, goal_ticks = self.demo_pacing()
        if ref_ticks is None or goal_ticks is None:
            return {}
        slack = int(goal_ticks - used)
        margin = slack - home_est - self.reserve if self.return_required else slack
        fields = dict(demo_reference_ticks=ref_ticks, demo_pace_ratio=round(float(used) / float(ref_ticks), 2), pace_target_ticks=goal_ticks, pace_margin_ticks=int(margin))
        if margin <= 0 and self.return_required:
            fields["pace_note"] = (
                "Approaching or past advisory pace target (1.2x clip length + 4s); "
                "avoid extra retries or waits, invoke home_arms(), and verify completion if satisfied."
            )
        return fields

    def panel(self) -> dict[str, Any]:
        """Assemble the current homing, subgoal, and advisory pacing status dictionary."""
        used_ticks = int(self._coord.backend.budget().ticks_used)
        dist_rows = self.origin_distance()
        est_return = self.home_actions(dist_rows)
        is_home = self.at_origin(dist_rows)
        rounded_dist = {side: {metric: round(val, 4) for metric, val in vals.items()} for side, vals in dist_rows.items()}
        report = dict(
            native_steps_used=used_ticks,
            return_required=self.return_required,
            return_to_origin_estimate=est_return,
            at_initial_pose=is_home,
            at_start_pose=is_home,
            mode=self.mode,
            origin_distance=rounded_dist,
        )
        report.update(self._build_pace_fields(used_ticks, est_return))
        if self.subgoals:
            step_list = [row["spent"] for row in self.subgoals]
            report["subgoals"] = dict(done=[row["name"] for row in self.subgoals], native_steps_each=step_list, median_native_steps=stats.median(step_list))
        wall_bounds = getattr(self._coord, "wall_window", None)
        if wall_bounds:
            secs_left = max(0.0, wall_bounds[0] + wall_bounds[1] - time.time())
            report["wall_seconds_left"] = int(secs_left)
        return report
