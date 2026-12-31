"""Contact and swept hand clearance for a joint return, in world metres."""
from __future__ import annotations

import re
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from twin_rua.services.twin.grasp import distal_hand_envelope_in_site
from twin_rua.services.twin.store import wrist
from twin_rua.services.twin.validation import object_kind, unverified_pose
from twin_rua.tools.gripper.contracts import HOME_TOLERANCE_RAD



def away_from_home(arms, initial) -> list[str]:
    """Prioritize the hand farther from the midline, then the higher hand."""
    away = [name for name, arm in arms.items()
            if any(abs(q - q0) > HOME_TOLERANCE_RAD
                   for q, q0 in zip(arm.joints, initial[name].joints, strict=True))]

    def priority(name):
        x, _, z = arms[name].control_pose.position
        return abs(x), z

    return sorted(away, key=priority, reverse=True)


@dataclass
class TrackedBox:
    center: np.ndarray
    axes: np.ndarray
    half: np.ndarray
    support: bool = False

    @classmethod
    def from_row(cls, row):
        if unverified_pose(row):
            return None
        try:
            center, size = (np.asarray(row.get(k), float) for k in ("xyz_m", "size_m"))
        except (TypeError, ValueError):
            return None
        if (center.shape != (3,) or size.shape != (3,) or not np.isfinite([center, size]).all()
                or min(size) <= 0):
            return None

        footprint = row.get("footprint")
        if (isinstance(footprint, dict) and footprint.get("valid") and not footprint.get("clipped")
                and footprint.get("pose_reliable", True)
                and "major_yaw_deg" in footprint and "obb_extent_xy_m" in footprint):
            try:
                xy = np.asarray(footprint.get("centroid_xy_m", center[:2]), float)
                extent = np.asarray(footprint["obb_extent_xy_m"], float)
                yaw = float(footprint["major_yaw_deg"])
                if (xy.shape == extent.shape == (2,) and np.isfinite([*xy, *extent, yaw]).all()
                        and min(extent) > 0):
                    axes = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
                    return cls(np.r_[xy, center[2]], axes, np.r_[extent, size[2]] / 2)
            except (TypeError, ValueError):
                pass
        try:
            q = np.asarray(row.get("quaternion_wxyz"), float)
            if q.shape == (4,) and np.isfinite(q).all() and np.linalg.norm(q) > 0:
                return cls(center, Rotation.from_quat(q, scalar_first=True).as_matrix(), size / 2)
        except (TypeError, ValueError):
            pass
        return cls(center, np.eye(3), size / 2)

    def overlap_interval(self, parts, frame, direction, *, padding=.014) -> tuple[float, float] | None:
        """First and last axial distances where a translating hand overlaps this box."""
        rotation = frame[:3, :3]
        cross = np.cross(rotation.T[:, None], self.axes.T).reshape(-1, 3)
        axes = np.vstack((rotation.T, self.axes.T, cross))
        if isinstance(padding, np.ndarray):
            axes = np.vstack((axes, np.eye(3)))
        # Project both boxes on all face normals and pairwise edge cross products.
        lo, hi = parts.min(axis=1), parts.max(axis=1)
        centers = (lo + hi) / 2 @ rotation.T + frame[:3, 3]
        offsets = (centers - self.center) @ axes.T
        limits = (hi - lo) / 2 @ abs(rotation.T @ axes.T) + self.half @ abs(self.axes.T @ axes.T)
        # Scalar tolerance is local to the object. Routing margins are world XYZ.
        limits += (padding @ abs(axes.T) if isinstance(padding, np.ndarray)
                   else padding * abs(self.axes.T @ axes.T).sum(axis=0))
        speed = axes @ direction
        moving = abs(speed) > 1e-9
        aligned = (abs(offsets[:, ~moving]) <= limits[:, ~moving] + 1e-12).all(axis=1)
        a = (-limits[:, moving] - offsets[:, moving]) / speed[moving]
        b = (limits[:, moving] - offsets[:, moving]) / speed[moving]
        entry = np.minimum(a, b).max(axis=1, initial=-np.inf)
        exit_at = np.maximum(a, b).min(axis=1, initial=np.inf)
        hit = aligned & (entry <= exit_at) & (exit_at >= -1e-12)
        if not hit.any():
            return None
        return float(entry[hit].min()), float(exit_at[hit].max())


def tracked_scene(twin):
    boxes, held = {}, {}
    with getattr(twin, "cv", nullcontext()):
        for uid, row in getattr(twin, "rows", {}).items():
            label = row.get("label") or ""
            if row.get("merged_into") or unverified_pose(row) or object_kind(label) == "robot":
                continue
            binding = row.get("attachment") or {}
            conflict = binding.get("contact_conflict") or row.get("contact_conflict")
            if (row.get("held_by") and conflict not in ("closed_empty", "open_without_pressure", "wedged_zero_travel",
                                                       "opening_drift", "relative_pose_drift", "slip_detected")
                    and not any(binding.get(k) or row.get(k) for k in ("slip_detected", "release_requested"))):
                held.setdefault(row["held_by"], []).append(uid)
            if box := TrackedBox.from_row(row):
                flat = abs(box.axes[2, 2]) > .99 and box.half[2] < min(box.half[:2])
                low = 2 * box.half[2] <= .035 or box.center[2] + box.half[2] <= .785
                box.support = flat and low and bool(re.search(
                    r"\b(?:(?:table|desk)(?: ?top)?|surface|support|mat|pad|tray|board)s?$", label.strip(), re.I))
                boxes[uid] = box
    return boxes, held


def hand_geometry(twin, name, arm, gap, control_frame):
    pose = arm.control_pose
    frame = wrist(dict(control_pose=dict(position=pose.position, quaternion=pose.quaternion)))
    points, fixed = distal_hand_envelope_in_site(
        getattr(twin, "robot", None), name, gap, fallback_x5=control_frame == "x5_grasp_site")
    if len(points) == len(fixed):
        # Without finger meshes the measured pad span still locates the grasp site.
        span = (gap or 0.) / 2
        points = np.vstack((points, [[0, -span, 0], [0, span, 0]] * 4))
    return frame, points.reshape(-1, 8, 3)


def contact_intervals(boxes, parts, frame):
    axis = -frame[:3, 0]
    return {uid: span[1] for uid, box in boxes.items()
            if (span := box.overlap_interval(parts, frame, axis, padding=.003)) is not None and span[0] <= 0.0}


def obstruction_distance(boxes, parts, frame, direction, contacts):
    """Keep swept clearance, without mistaking a nearby surface behind the hand for a stop."""
    limit = np.inf
    for uid, box in boxes.items():
        if uid in contacts:
            continue
        span = box.overlap_interval(parts, frame, direction)
        if span and span[0] <= 0:
            # Already inside the margin. Limit travel only if it approaches real contact.
            span = box.overlap_interval(parts, frame, direction, padding=.003)
        if span:
            limit = min(limit, max(0., span[0]))
    return limit


class HandSweep:
    """Check each part in its own orientation along the estimated route to home."""

    def __init__(self, boxes, parts, frame, home):
        self.boxes = boxes
        self.parts = parts
        self.home = np.asarray(home.position, float)
        start = Rotation.from_matrix(frame[:3, :3])
        end = Rotation.from_quat(home.quaternion, scalar_first=True)
        turn = (end * start.inv()).as_rotvec()
        angle = np.linalg.norm(turn)
        count = max(1, int(np.ceil(angle / np.deg2rad(4))))
        # Every pose is at most half a sample interval from its nearest orientation.
        self.turn_padding = 2 * np.linalg.norm(parts, axis=2).max() * np.sin(angle / (4 * count))
        self.rotations = (Rotation.from_rotvec(np.linspace(0., 1., count + 1)[:, None] * turn) * start).as_matrix()
        self.below = max(0., -float((self.rotations[:, 2] @ parts.reshape(-1, 3).T).min()))
        home_frame = np.eye(4)
        home_frame[:3, :3], home_frame[:3, 3] = end.as_matrix(), self.home
        self.home_contacts = contact_intervals(boxes, parts, home_frame)

    def lift_height(self, hits):
        return max(self.boxes[uid].center[2] + abs(self.boxes[uid].axes[2]) @ self.boxes[uid].half
                   for uid in hits) + self.below + .055

    def blockers(self, start, end, *, turn=False, at_home=False, top_margin=.045):
        """Sweep translations continuously, updating hand orientation throughout a turn."""
        delta = end - start
        rotations = self.rotations if turn else self.rotations[-1:] if at_home else self.rotations[:1]
        steps = max(1, len(rotations) - 1)
        frame = np.eye(4)
        extra = self.turn_padding if turn else 0.
        margin = np.array([.045, .045, top_margin]) + extra
        final = np.array_equal(end, self.home) and (at_home or turn)
        # Only waive the routing margin in the last few cm of a physically clear arrival.
        terminal = max(0., 1. - .06 / max(np.linalg.norm(delta), .06)) if final else 1.
        hits = set()
        for i, rotation in enumerate(rotations):
            # Split at the midpoints between successive orientation samples.
            lo = max(0., (i - .5) / steps)
            hi = min(1., (i + .5) / steps) if turn else 1.
            frame[:3, :3], frame[:3, 3] = rotation, start + lo * delta
            for uid, box in self.boxes.items():
                if uid in hits:
                    continue
                span = box.overlap_interval(self.parts, frame, delta, padding=margin)
                if not span or span[0] > hi - lo:
                    continue
                if box.support or (final and uid not in self.home_contacts and lo + max(span[0], 0.) >= terminal):
                    span = box.overlap_interval(self.parts, frame, delta, padding=.003 + extra)
                    if not span or span[0] > hi - lo:
                        continue
                hits.add(uid)
        return hits

    def detours(self, start, workspace):
        """Try progressively wider turns on both sides, preferring near-side and outer routes."""
        end = self.home
        if self.home_contacts or self.blockers(start, start):
            return []
        mid = (start + end) / 2
        mid[2] = max(start[2], end[2])
        outer = -1 if end[0] < 0 else 1
        directions = [(0, -1), (outer, 0), (-outer, 0), (0, 1)]
        normal = np.array([end[1] - start[1], start[0] - end[0]])
        if np.linalg.norm(normal) > 1e-6:
            normal /= np.linalg.norm(normal)
            directions.extend((normal, -normal))
        candidates = []
        for offset in (.12, .20, .30, .42, .55, .70):
            for dx, dy in directions:
                point = mid + [dx * offset, dy * offset, 0]
                if (workspace is not None and (np.any(point < workspace[0]) or np.any(point > workspace[1]))
                        or any(np.linalg.norm(point - p) < .01 for p in candidates)):
                    continue
                if not self.blockers(start, point) and not self.blockers(point, end, turn=True):
                    candidates.append(point)
        return candidates
