"""Persistent episode-local 3D static obstacle ledger for collision-free transit corridors.

Tracks measured object oriented bounding envelopes (OBB in XY + [min_z, top_z]) so free-space
arm transfers and carried objects automatically clear previously placed or static tabletop
structures without knocking adjacent items over.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence

import numpy as np


@dataclass
class ObstacleEntry:
    label: str
    xy_center: np.ndarray
    half_extents: np.ndarray  # [hx_along_yaw, hy_perp_yaw]
    min_z: float
    top_z: float
    yaw_deg: float = 0.0
    tick: int = 0

    def local_offsets(self, pts_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project 2D world points into this obstacle's oriented frame."""
        d = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 2) - self.xy_center[None, :]
        rad = math.radians(self.yaw_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        along = d[:, 0] * ca + d[:, 1] * sa
        across = -d[:, 0] * sa + d[:, 1] * ca
        return along, across

    def corners_3d(self) -> np.ndarray:
        """Return ``(8, 3)`` world-frame 3D OBB vertices (0..3 bottom quad, 4..7 top quad)."""
        hx, hy = float(self.half_extents[0]), float(self.half_extents[1])
        rad = math.radians(self.yaw_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        ax = np.array([ca, sa], dtype=np.float64)
        ay = np.array([-sa, ca], dtype=np.float64)
        local_xy = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
        xy4 = np.vstack([self.xy_center + dx * ax + dy * ay for dx, dy in local_xy])
        bot = np.column_stack([xy4, np.full(4, float(self.min_z), dtype=np.float64)])
        top = np.column_stack([xy4, np.full(4, float(self.top_z), dtype=np.float64)])
        return np.vstack([bot, top])


class SceneLedger:
    """Episode-local 3D occupancy ledger over measured tabletop objects."""

    def __init__(self, *, max_object_span_m: float = 0.45, clearance_margin_m: float = 0.032) -> None:
        self.max_object_span_m = float(max_object_span_m)
        self.clearance_margin_m = float(clearance_margin_m)
        self._entries: dict[str, ObstacleEntry] = {}

    def clear(self) -> None:
        self._entries.clear()

    def record(
        self,
        label: str,
        center_xyz: np.ndarray,
        *,
        length_m: float,
        width_m: float,
        top_z: float,
        min_z: Optional[float] = None,
        yaw_deg: float = 0.0,
        tick: int = 0,
    ) -> None:
        span = max(float(length_m), float(width_m))
        if span <= 0.004 or span > self.max_object_span_m:
            return
        xy = np.asarray(center_xyz[:2], dtype=np.float64).copy()
        half = np.array([max(0.014, 0.5 * float(length_m)), max(0.014, 0.5 * float(width_m))], dtype=np.float64)
        key = str(label).strip().lower()
        # Deduplicate spatially overlapping measurements.
        for existing_key, entry in list(self._entries.items()):
            if float(np.linalg.norm(entry.xy_center - xy)) < 0.035:
                del self._entries[existing_key]
        z_bot = float(min_z) if min_z is not None else float(min(top_z, max(0.0, 2.0 * float(center_xyz[2]) - float(top_z))))
        self._entries[f"{key}@{round(xy[0], 2)},{round(xy[1], 2)}"] = ObstacleEntry(
            label=key,
            xy_center=xy,
            half_extents=half,
            min_z=z_bot,
            top_z=float(top_z),
            yaw_deg=float(yaw_deg),
            tick=int(tick),
        )

    def nearest_entry(self, xy: np.ndarray, radius_m: float = 0.065) -> Optional[ObstacleEntry]:
        p = np.asarray(xy[:2], dtype=np.float64)
        best: Optional[tuple[float, ObstacleEntry]] = None
        for entry in self._entries.values():
            dist = float(np.linalg.norm(entry.xy_center - p))
            if dist <= float(radius_m) and (best is None or dist < best[0]):
                best = (dist, entry)
        return None if best is None else best[1]

    def support_below(self, xy: Sequence[float] | np.ndarray, pad_xy_m: float = 0.045) -> Optional[ObstacleEntry]:
        """Return the tallest recorded container/support/object whose padded XY footprint covers ``xy``."""
        if not self._entries:
            return None
        pt = np.asarray(xy[:2], dtype=np.float64).reshape(1, 2)
        pad = max(0.0, float(pad_xy_m))
        best: Optional[ObstacleEntry] = None
        for entry in self._entries.values():
            along, across = entry.local_offsets(pt)
            if (
                abs(float(along[0])) <= float(entry.half_extents[0]) + pad
                and abs(float(across[0])) <= float(entry.half_extents[1]) + pad
            ):
                if best is None or float(entry.top_z) > float(best.top_z):
                    best = entry
        return best

    def remove_near(self, xy: np.ndarray, radius_m: float = 0.05) -> None:
        p = np.asarray(xy[:2], dtype=np.float64)
        for key, entry in list(self._entries.items()):
            if float(np.linalg.norm(entry.xy_center - p)) <= float(radius_m):
                del self._entries[key]

    def check_swept_path(
        self,
        points_xyz: Sequence[np.ndarray | Sequence[float]],
        *,
        held_hang_m: float = 0.0,
        held_radius_m: float = 0.0,
        exempt_endpoints_m: float = 0.052,
        pad_xy_m: float = 0.018,
    ) -> dict[str, Any]:
        """Check whether a sampled 3D grasp trajectory (plus carried-object hang) clips any obstacle."""
        pts = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
        if len(pts) == 0 or not self._entries:
            return {"clear": True, "conflicts": [], "recommended_transit_z": None}
        p0_xy = pts[0, :2]
        p1_xy = pts[-1, :2]
        eff_pad = float(pad_xy_m) + max(0.0, float(held_radius_m))
        eff_hang = max(0.0, float(held_hang_m))

        conflicts: list[dict[str, Any]] = []
        rec_z: Optional[float] = None
        for entry in self._entries.values():
            if (
                float(np.linalg.norm(entry.xy_center - p0_xy)) < float(exempt_endpoints_m)
                or float(np.linalg.norm(entry.xy_center - p1_xy)) < float(exempt_endpoints_m)
            ):
                continue
            along, across = entry.local_offsets(pts[:, :2])
            inside_xy = (np.abs(along) <= float(entry.half_extents[0]) + eff_pad) & (
                np.abs(across) <= float(entry.half_extents[1]) + eff_pad
            )
            if not np.any(inside_xy):
                continue
            lowest_swept_z = float(np.min(pts[inside_xy, 2]) - eff_hang)
            clearance = lowest_swept_z - float(entry.top_z)
            if clearance < 0.012:
                need_z = float(entry.top_z) + self.clearance_margin_m + eff_hang
                conflicts.append(
                    {
                        "label": entry.label,
                        "xy": [round(float(entry.xy_center[0]), 3), round(float(entry.xy_center[1]), 3)],
                        "top_z": round(float(entry.top_z), 4),
                        "clearance_mm": round(clearance * 1000.0, 1),
                        "recommended_z": round(need_z, 4),
                    }
                )
                if rec_z is None or need_z > rec_z:
                    rec_z = need_z
        return {
            "clear": len(conflicts) == 0,
            "conflicts": conflicts,
            "recommended_transit_z": None if rec_z is None else round(rec_z, 4),
        }

    def required_transit_z(
        self,
        start_xyz: np.ndarray,
        end_xyz: np.ndarray,
        *,
        held_hang_m: float = 0.0,
        held_radius_m: float = 0.0,
        exempt_endpoints_m: float = 0.048,
        pad_xy_m: float = 0.025,
    ) -> Optional[float]:
        """Return safe transit Z if the horizontal chord ``start -> end`` crosses a tall obstacle."""
        p0 = np.asarray(start_xyz, dtype=np.float64)
        p1 = np.asarray(end_xyz, dtype=np.float64)
        d_xy = p1[:2] - p0[:2]
        chord_len = float(np.linalg.norm(d_xy))
        if chord_len < 0.015 or not self._entries:
            return None

        n_samp = max(8, int(math.ceil(chord_len / 0.015)) + 1)
        ts = np.linspace(0.0, 1.0, n_samp, dtype=np.float64)
        pts = p0[None, :] + ts[:, None] * (p1 - p0)[None, :]
        report = self.check_swept_path(
            pts,
            held_hang_m=held_hang_m,
            held_radius_m=held_radius_m,
            exempt_endpoints_m=exempt_endpoints_m,
            pad_xy_m=pad_xy_m,
        )
        return report["recommended_transit_z"]

    def summary(self) -> list[dict[str, Any]]:
        return [
            {
                "label": e.label,
                "xy": [round(float(e.xy_center[0]), 3), round(float(e.xy_center[1]), 3)],
                "half_extents": [round(float(e.half_extents[0]), 3), round(float(e.half_extents[1]), 3)],
                "min_z": round(e.min_z, 4),
                "top_z": round(e.top_z, 4),
                "yaw_deg": round(e.yaw_deg, 1),
            }
            for e in self._entries.values()
        ]
