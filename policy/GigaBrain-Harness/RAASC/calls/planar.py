"""Planar measurement of flat objects, and slots.

Numbers come from core/spec.py and core/scene_facts.py.  Whether a shape looks the same turned (its symmetry) is the model's
call: planar_pose reports how well the footprint overlaps itself turned and mirrored, not a verdict.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .faults import RobotFault
from .flat_shape import FlatFootprint, way_of
from .hand_math import (TABLE_HEIGHT, Footprint, camera_points, closing_direction, floats, heading_of, joined_pixels, mod_180,
                                    notes_text, pixel_rays, point_text, wrist_camera)
from .sight_reports import Located, Outline
from .slots import SlotCheck, SlotChecks, SlotLattice, fit_lattice
from ..core import spec
from ..core.scene_facts import TABLE

#: an outline wider than the table's narrower side is the table (or something as big), not an object on it
TABLE_SPAN_M = min(TABLE.span_x[1] - TABLE.span_x[0], TABLE.span_y[1] - TABLE.span_y[0])
_SYMMETRIES = (360, 180, 90, 0)


def least_turn(degrees: float, symmetry: int) -> float:
    """Smallest turn equivalent to ``degrees`` for a shape that looks the same every ``symmetry`` degrees (0: round)."""
    if not symmetry:
        return 0.0
    period = float(symmetry)
    return (float(degrees) + 0.5 * period) % period - 0.5 * period


def _closing_yaw(heading: float) -> float:
    """Yaw of down-pointing fingers whose closing line has this heading."""
    return mod_180(heading - heading_of(closing_direction(0.0)))


def _smooth_lookup(picture, columns, rows, usable) -> np.ndarray:
    """Bilinear values of a picture; 0 outside."""
    height, width = picture.shape
    values = np.zeros(np.shape(columns), float)
    columns, rows = np.where(usable, columns, -10.0), np.where(usable, rows, -10.0)
    left, upper = np.floor(columns), np.floor(rows)
    on = usable & (left >= 0) & (upper >= 0) & (left < width - 1) & (upper < height - 1)
    x, y = left[on].astype(int), upper[on].astype(int)
    fx, fy = columns[on] - x, rows[on] - y
    values[on] = (picture[y, x] * (1 - fx) * (1 - fy) + picture[y, x + 1] * fx * (1 - fy)
                  + picture[y + 1, x] * (1 - fx) * fy + picture[y + 1, x + 1] * fx * fy)
    return values


# -- results -----------------------------------------------------------------------------------------
@dataclass
class PlanarPose:
    """Planar pose of a flat object from its own outline."""
    cam: str
    center: tuple  #: (x, y, top z): the middle of its footprint (area centroid)
    heading_deg: float  #: the long side's heading, degrees from +x counter-clockwise seen from above, mod 180
    pointing_deg: float  #: along the best mirror axis (it may lie across the long side), toward the side that reaches farther: a one-way direction
    skew: float  #: how lopsided the footprint is along pointing_deg (0: balanced, the direction then means little)
    length: float  #: along heading_deg (m)
    width: float  #: across it (m)
    area: float  #: footprint (m^2)
    grip_yaw: float  #: pitch-90 yaw that closes the fingers across the narrower extent
    z_top: float
    bottom: float
    gsd_mm: float  #: one camera pixel at the object, mm
    view_deg: float  #: the camera's view direction from straight down
    scores: dict = field(default_factory=dict)  #: share of the footprint on itself turned by 180 and 90 degrees, at the worst turn ('least'), and mirrored
    robot_share: float = 0.0  #: share of the outline on the robot
    notes: list = field(default_factory=list)
    outline: np.ndarray = field(default=None, repr=False)  #: boundary points (N, 2), world xy
    cells: np.ndarray = field(default=None, repr=False)  #: footprint points (N, 2), world xy (subsampled)

    @property
    def xy(self):
        x, y, _ = self.center
        return float(x), float(y)

    @property
    def direction(self):
        """Unit xy along pointing_deg."""
        return floats(way_of(self.pointing_deg))

    def _heading_for(self, symmetry: int) -> float:
        if symmetry not in _SYMMETRIES:
            raise ValueError(f"symmetry is one of {_SYMMETRIES}: 360 one direction (pointing_deg), 180 or 90 the same turned "
                             "that far (heading_deg), 0 round - judge it from .scores")
        return self.pointing_deg if symmetry == 360 else self.heading_deg

    def turn_to(self, heading_deg, symmetry) -> float:
        """Smallest turn (degrees, + counter-clockwise) that brings this object to ``heading_deg`` for a shape that looks the
        same every ``symmetry`` degrees (your call from .scores): 360 turns pointing_deg there, 180 or 90 heading_deg (a
        mod-180 shape never needs more than 90), 0 (round) none."""
        return least_turn(float(heading_deg) - self._heading_for(int(symmetry)), int(symmetry))

    def error_to(self, xy, heading_deg=None, symmetry=None):
        """(distance mm, heading error degrees or None) from this pose to a target pose; a heading needs ``symmetry``."""
        away = 1000.0 * math.hypot(self.center[0] - xy[0], self.center[1] - xy[1])
        if heading_deg is None:
            return away, None
        if symmetry is None:
            raise ValueError("error_to: a heading error needs symmetry= (360, 180, 90 or 0)")
        return away, abs(self.turn_to(heading_deg, symmetry))

    def extent_along(self, direction):
        """(min, max) of the outline along a unit xy direction, measured from the centre (m)."""
        way = np.asarray(direction, float)[:2]
        way = way / np.linalg.norm(way)
        along = (np.asarray(self.outline) - np.asarray(self.center[:2])) @ way
        return float(along.min()), float(along.max())

    @property
    def marks(self):
        """World points for robot.view(world=...): the centre, the end of the long side along heading_deg ('h') and of the
        footprint along pointing_deg ('p')."""
        middle = np.asarray(self.center, float)
        out = [(tuple(middle), "c")]
        for label, degrees in (("h", self.heading_deg), ("p", self.pointing_deg)):
            end = middle.copy()
            end[:2] += self.extent_along(way_of(degrees))[1] * way_of(degrees)
            out.append((tuple(end), label))
        return out

    def __repr__(self):
        turned = ", ".join(f"{k}° {v:.3f}" for k, v in self.scores.items() if k not in ("mirror", "least"))
        turned += f", worst over all turns {self.scores['least']:.3f}" if "least" in self.scores else ""
        mirror = f"; mirrored about pointing {self.scores['mirror']:.3f}" if "mirror" in self.scores else ""
        robot = f"  the robot covers {100 * self.robot_share:.0f}% of it" if self.robot_share else ""
        return (f"FlatPose ({self.cam}): center {point_text(self.center)}  long side {self.heading_deg:.1f}° (mod 180)  pointing "
                f"{self.pointing_deg:.1f}° (skew {self.skew:.2f})  {1000 * self.length:.1f} × {1000 * self.width:.1f} mm  "
                f"overlap with itself turned {turned}{mirror}  grip_yaw {self.grip_yaw:.1f}  view {self.view_deg:.0f}° from "
                f"vertical, ~{self.gsd_mm:.1f} mm/px{robot}{notes_text(self.notes)}")

    __str__ = __repr__


# -- the calls ---------------------------------------------------------------------------------------
class Planar:
    """planar_pose, fit_slots, check_slots"""

    # -- flat objects --------------------------------------------------------------------------------
    def planar_pose(self, target, cam=None, *, z=None, bottom=None, res=None):
        """Planar pose of a flat object (tile, block, card, plate, T- or L-shaped piece) from its own outline.
        No steps.

        target: a Located (re-measured where it is now; robot.locate is free), words, or an Outline (its top from
        robot.locate(outline) unless ``z=`` is given).  cam: which camera's outline to use (default: among the
        Located's outlines those with no pixel on the robot first, then the steepest view; a camera it has no outline
        in is outlined at the object's pixel).  The outline is carried onto the plane of the object's top and, for
        an object taller than one camera pixel at it, also onto the plane it stands on (``bottom``, default its
        measured .on_z); only what lies inside both is kept, which cancels the side walls a slanted view adds.
        Returns PlanarPose (printed as FlatPose): .center (area centroid, at the top), .heading_deg (the long side, mod 180),
        .pointing_deg (along the best mirror axis, toward the side that reaches farther: a T's stem, a teardrop's tip; for a shape with no such axis it may lie across the long side; .skew says how lopsided),
        .scores (how much of the footprint lies on itself turned 180° and 90°, at the worst turn ('least': round when
        that is high too) and mirrored about pointing_deg: 1 is a perfect match - decide the symmetry from them), .length/.width (along/across heading_deg),
        .grip_yaw (pitch-90 yaw closing across the narrower extent), .gsd_mm (one pixel at the object),
        .robot_share, .turn_to(h, symmetry), .error_to(xy, h, symmetry), .extent_along(dir), .marks.  A steep,
        close view (a wrist camera above it, robot.look_down_at) measures best; a hand over the object cuts its
        outline."""
        outline, located = self._flat_outline(target, cam, z, bottom)
        top = float(located.top if z is None else z)
        if bottom is None:
            bottom = TABLE_HEIGHT if located is None or located.on_z is None else located.on_z
        bottom = float(bottom)
        info = self.camera_info(outline.cam)
        pixel_m = self._pixel_size(info, outline, top)
        cell = spec.PLANAR_CELL_M if res is None else float(res)
        footprint = self._flat_footprint(outline, info, [top, bottom] if top - bottom > pixel_m else [top], cell)  # one pixel
        notes = self._compare_rays(outline.cam, info)
        shape = footprint.shape()
        pixels = np.asarray(outline.pixels, bool)
        if any(edge.any() for edge in (pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1])):
            notes.append("the outline touches the picture's edge: part of the object may be cut off")
        middle = np.array([shape.center[0], shape.center[1], top])
        down = float((-np.asarray(info.R, float)[:, 2])[2])
        view = math.degrees(math.acos(max(-1.0, min(1.0, -down))))
        pixel_mm = 1000.0 * float(np.linalg.norm(middle - np.asarray(info.position, float))) / float(info.K[0][0])
        return PlanarPose(outline.cam, floats(middle), float(shape.heading), float(shape.pointing), float(shape.skew), shape.length,
                          shape.width, shape.area, float(_closing_yaw(shape.grip_heading)), top, bottom, pixel_mm, view, shape.scores,
                          float(getattr(outline, "robot_share", 0.0) or 0.0), notes, shape.outline, shape.cells)

    @staticmethod
    def _pixel_size(info, outline, z: float) -> float:
        """one camera pixel at the outline's middle on the plane z (m): the ground sampling distance there."""
        rows, columns = np.nonzero(np.asarray(outline.pixels, bool))
        if not len(columns):
            return 0.0
        ray = pixel_rays(info, float(columns.mean()), float(rows.mean()))
        start = np.asarray(info.position, float)
        along = (z - start[2]) / ray[2] if abs(float(ray[2])) > 1e-12 else math.inf
        if not math.isfinite(along) or along <= 0:
            return 0.0
        return float(along * np.linalg.norm(ray)) / float(info.K[0][0])

    def _flat_outline(self, target, cam, z, bottom):
        """(outline to use, measurement or None)."""
        if isinstance(target, Outline):
            if z is not None and bottom is not None:
                return target, None
            located = self.locate(target)
            if z is None and (not located.found or located.top is None):
                raise RobotFault(f"planar_pose: could not measure the object's top ({located}); pass z=")
            return target, located
        located = self.locate(target)
        if not located.found:
            raise RobotFault(f"planar_pose: {located}")
        outlines = dict(located.masks)
        if cam is not None:
            cam = wrist_camera(cam)
            if cam not in outlines:
                seen = self.point_to_pixel(cam, tuple(located.center))
                found = list(self.outline(cam, (float(seen.xy[0]), float(seen.xy[1])))) if seen.inside else []
                if not found:
                    raise RobotFault(f"planar_pose: no outline of it in {cam}")
                outlines[cam] = found[0]
            outlines = {cam: outlines[cam]}
        if not outlines:
            raise RobotFault("planar_pose: the measurement has no outline")

        def preference(name):
            """outlines with no pixel on the robot first, then the steepest view."""
            down = -np.asarray(self.camera_info(name).R, float)[:, 2]
            return not getattr(outlines[name], "robot_share", 0.0), -down[2]
        return outlines[max(outlines, key=preference)], located

    def _flat_footprint(self, outline, info, levels, cell):
        """What lies inside the outline on each level."""
        pixels = np.asarray(outline.pixels, bool)
        rows, columns = np.nonzero(pixels)
        if len(columns) < spec.MIN_POINTS:
            raise RobotFault(f"planar_pose: only {len(columns)} mask pixels")
        start, rays = np.asarray(info.position, float), pixel_rays(info, columns, rows)
        spots = []
        for z in levels:
            with np.errstate(divide="ignore", invalid="ignore"):
                along = (z - start[2]) / rays[:, 2]
            ahead = np.isfinite(along) & (along > 0)
            spots.append(start[:2] + along[ahead, None] * rays[ahead, :2])
        spots = np.vstack(spots)
        if len(spots) == 0:
            raise RobotFault("planar_pose: no ray through the outline meets the table plane")
        low, high = spots.min(0) - spec.PLANAR_PAD_M, spots.max(0) + spec.PLANAR_PAD_M
        if (high - low).max() > TABLE_SPAN_M:
            raise RobotFault(f"planar_pose: the outline spans over {100 * TABLE_SPAN_M:.0f} cm, the table's narrower side: not one "
                             "object (the table or a mat?) - outline it again")
        while np.prod((high - low) / cell) > spec.PLANAR_MOST_CELLS:
            cell *= 1.5
        xs, ys = (np.arange(a, b, cell) for a, b in zip(low, high))
        grid_x, grid_y = np.meshgrid(xs, ys)
        picture, inside = pixels.astype(np.float32), np.ones(grid_x.shape, bool)
        for z in levels:
            column, row, depth = camera_points(info, np.stack([grid_x, grid_y, np.full(grid_x.shape, z)], -1))
            inside &= _smooth_lookup(picture, column, row, depth > 1e-6) >= spec.INSIDE_SHARE
        if inside.any():
            labels, pieces = joined_pixels(inside)
            if len(pieces) > 1:
                inside = labels == max(pieces, key=lambda piece: piece[1])[0]
        if inside.sum() < spec.MIN_POINTS:
            raise RobotFault("planar_pose: the outline leaves almost nothing on the plane (wrong z?)")
        return FlatFootprint(inside, float(xs[0]), float(ys[0]), cell)

    # -- slots -----------------------------------------------------------------------------------------
    def _positions(self, items) -> np.ndarray:
        """World points (N, 3) of measured things or bare points; z nan when not given."""
        points = []
        for item in items:
            if isinstance(item, Outline):
                item = self.locate(item)
            if isinstance(item, Located) or getattr(item, "center", None) is not None:
                item = item.center
            elif hasattr(item, "xyz"):
                item = item.xyz
            point = [float(v) for v in item]
            points.append(point[:3] if len(point) >= 3 else point[:2] + [float("nan")])
        return np.asarray(points, float).reshape(-1, 3)

    def fit_slots(self, items, *, rows=None):
        """Fit a row or a grid of equally spaced slots (holes, cups, pads, pegs, cells) to measured positions.
        No steps.  items: Located, Outlines (measured, free), PlanarPoses, PointFixes or (x, y[, z]) points - one per
        slot you can see; missing slots in between are filled in.  The spacing and direction come from the
        points themselves: links between nearest neighbours (shorter than sqrt(2) x the median spacing) are
        split into those nearer the main direction and those nearer across it (a second direction makes it a
        grid); rows=1 forces a single row.  Returns SlotLattice (printed as SlotGrid): .slots (each .i, .j, .xyz, .observed),
        .at(i, j) (also beyond the observed ones), .nearest(xy), .pitch, .rms_mm, .off_mm (each given point's
        distance from its fitted slot)."""
        lattice = fit_lattice(self._positions(items), rows)
        return lattice

    def check_slots(self, slots, *, cam="head", radius=None, floor=None, samples=1):
        """Per slot the top found there and how far it rises over the floor (rise_mm).  No steps.

        slots: a SlotLattice or a list of slot positions (as fit_slots takes).  Each slot's top is the highest
        of: the top of a measured object standing on it (robot.known_objects(); measure what is in the slots first) and
        the surface robot.pixel_to_point finds at the slot's pixel in ``cam`` (``samples`` 1 = the centre; 5, or any
        number above 1, = also four points ``radius``/2 around it; a reading that fell back to the bare table plane counts only when
        nothing else is there).  radius: default half the slot pitch.  floor: the height of an empty slot
        (default: the lowest slot reading - needs one empty slot).  Compare each rise_mm with what you expect
        (0 for empty, the measured height of what goes in for seated).  Returns SlotChecks (printed as SlotStates; .floor, .of('unknown'))."""
        cam = wrist_camera(cam)
        if isinstance(slots, SlotLattice):
            places = [((s.i, s.j), np.asarray(s.xyz, float)) for s in slots.slots]
            pitch = min(p for p in slots.pitch if p)
        else:
            points = self._positions(slots)
            points[:, 2] = np.where(np.isfinite(points[:, 2]), points[:, 2], TABLE_HEIGHT)
            places = [((k,), p) for k, p in enumerate(points)]
            pitch = _spacing(points[:, :2])
        if radius is None:
            if pitch is None:
                raise ValueError("check_slots: one slot has no pitch - pass radius=")
            radius = 0.5 * pitch  # half the pitch reaches no neighbouring slot
        known = [t for t in self._located_by_number().values()
                 if not str(getattr(t, "on", "")).startswith("held") and t.top is not None]
        readings = [(index, place, *self._slot_top(place, known, cam, float(radius), samples)) for index, place in places]
        checks = SlotChecks()
        checks.notes = []
        tops = [top for _, _, top, _ in readings if top is not None]
        if floor is None and tops:
            floor = min(tops)
            checks.notes.append("floor = the lowest slot reading (assumes at least one slot is empty)")
        checks.floor = floor
        for index, place, top, source in readings:
            if top is None or floor is None:
                checks.append(SlotCheck(index, floats(place), "unknown", None, None, source))
                continue
            checks.append(SlotCheck(index, floats(place), "measured", float(top), 1000 * (top - floor), source))
        return checks

    def _slot_top(self, place, known, cam, radius, samples):
        """(the highest reading, where it is from); a bare table plane counts only when nothing else is there."""
        good, table = [], []
        for t in known:
            inside = t.size is not None and Footprint(t).distance(place[:2])[0] == 0.0
            if inside or math.hypot(t.center_xyz[0] - place[0], t.center_xyz[1] - place[1]) < radius:
                good.append((float(t.top), f"Located#{t.id} '{t.label}'"))
        around = [(0.0, 0.0)]
        if samples > 1:
            around += [(0.5 * radius * math.cos(a), 0.5 * radius * math.sin(a)) for a in (0, math.pi / 2, math.pi, 1.5 * math.pi)]
        for dx, dy in around:
            seen = self.point_to_pixel(cam, (float(place[0] + dx), float(place[1] + dy), float(place[2])))
            if not seen.inside:
                continue
            fix = self.pixel_to_point(cam, (float(seen.xy[0]), float(seen.xy[1])))
            if fix is None or getattr(fix, "xyz", None) is None:
                continue
            source = str(getattr(fix, "source", ""))
            (table if "table top" in source else good).append((float(fix.xyz[2]), f"{cam} picture ({source[:40]})"))
        return max(good or table) if good or table else (None, "no reading: out of view?")


def _spacing(points) -> float | None:
    """The median nearest-neighbour distance of xy points; None for fewer than two."""
    if len(points) < 2:
        return None
    apart = np.hypot(*(points[:, None, :] - points[None, :, :]).transpose(2, 0, 1))
    np.fill_diagonal(apart, np.inf)
    return float(np.median(apart.min(1)))
