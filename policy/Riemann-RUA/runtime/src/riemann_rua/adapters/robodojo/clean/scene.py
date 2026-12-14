# SPDX-License-Identifier: Apache-2.0
# Compliance lineage and changes: docs/submission_compliance.md.
"""Pure-RGB 3-D perception for one episode: outlines (``find``), multi-view 3-D
measurement (``measure``), surface projection (``to_world`` without z/pair), and
episode-local tracking of measured objects.

Outlines are produced by the local pure-RGB colorimetric/contrast segmenter.
A measurement starts from one outline, finds corresponding outlines in other
calibrated cameras (:mod:`.matching`), and intersects their visual cones
(:mod:`.hull`, with multi-view ray triangulation fallback in :mod:`.triangulation`).
Measured objects are tracked by episode-local id across observations.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from riemann_rua.robot.control.rig import ARMS, ROBODOJO, TABLE_Z
from riemann_rua.robot.errors import Refused
from riemann_rua.robot.perception.cameras import Camera, cameras_for, check_cam
from riemann_rua.robot.perception.rgb import hull
from riemann_rua.robot.perception.rgb.level_depth import level_depth
from riemann_rua.robot.perception.rgb.matching import (
    MAX_PICTURE_SHARE,
    MIN_PIXELS,
    Matcher,
    colour_gap,
    colour_of,
    iou,
    parts,
)
from riemann_rua.adapters.robodojo.clean.segmenter import (
    LocalRGBSegmenter,
    SegmentationError,
    SegmentationUnavailable,
)
from riemann_rua.robot.perception.robotmask import (
    fingers_mask,
    label_name,
    robot_labels,
    robot_mask,
)
from riemann_rua.robot.perception.spots import ON_ROBOT_PATCH, on_plane, pixel_of
from riemann_rua.robot.results import Mask, MaskList, Spot, Thing
from riemann_rua.adapters.robodojo.clean.state import ArmReading, Snapshot

#: Text prompts: outlines scoring below this are dropped.
TEXT_MIN_SCORE = 0.25
#: Candidate outlines in secondary cameras down to this score.
CANDIDATE_MIN_SCORE = 0.10
#: At most this many outlines per text prompt.
TEXT_MAX = 8
#: Secondary matches listed when they score at least OTHER_SCORE or OTHER_SHARE of the chosen score.
OTHER_SCORE = 0.4
OTHER_SHARE = 0.8
OTHER_MAX = 4
#: Two outlines overlapping more than this IoU are deduplicated.
SAME_OUTLINE_IOU = 0.85
#: Maximum outlines retained in episode-local cache.
KEEP_MASKS = 400
#: Number of top outlines logged per segmenter call.
LOG_TOP = 3
#: Outline overlap fraction with robot mask below ROBOT_SCORE considered robot self-detection.
ON_ROBOT = 0.5
ROBOT_SCORE = 0.5
#: Multi-view consistency threshold for dropping an outlier view (3 views) or flagging disagreement (2 views).
DISAGREE = 0.75
#: Episode-local re-identification thresholds.
SAME_THING_IOU = 0.5
SAME_THING_COLOUR = 25.0
REFIND_IOU = 0.25
REFIND_COVER = 0.6
#: Distance threshold (m) for noting that a re-measured object changed position.
MOVED = 0.015
#: Maximum horizontal extent (m) treated as a manipulable object rather than a background surface.
MAX_OBJECT = 0.5
THIN = 0.005
#: Disagreement tolerance (m) between surface patch matching and outline ray entry.
SPOT_AGREE = 0.005
#: Query label and thresholds for bare tabletop detection.
TABLE_WORDS = "floor"
TABLE_MIN_SCORE = 0.3
RAISED = 0.005
#: Geometric tolerances (m) for support-surface reporting.
ON_TABLE = 0.006
STACK_GAP = 0.012
HELD_GAP = 0.02
#: Maximum fraction of a wrist image accepted as a held-object mask.
HELD_MAX_SHARE = 0.4
HELD_PAD_PX = 3
#: Unobserved-side reach thresholds (m) for factual occlusion notes/warnings.
HIDDEN_NOTE = 0.01
HIDDEN_WARN = 0.02
#: Gripper opening lag tolerance (0..1 scale) from RoboDojo actuator reporting.
SQUEEZE_LAG = 0.2
ORDER = ("head", "left_wrist", "right_wrist")


@dataclass
class View:
    """One camera picture with calibration and robot kinematics for 3-D reasoning."""

    cam: str
    seq: int
    camera: Camera
    image: np.ndarray
    arms: dict[str, ArmReading]
    openings: dict[str, float] | None = None
    outline_held: Callable[["View"], np.ndarray] | None = field(default=None, repr=False)
    _robot: np.ndarray | None = field(default=None, repr=False)
    _held: np.ndarray | None = field(default=None, repr=False)
    _blind: np.ndarray | None = field(default=None, repr=False)
    _lab: np.ndarray | None = field(default=None, repr=False)
    _table: np.ndarray | None = field(default=None, repr=False)

    @property
    def robot(self) -> np.ndarray:
        """Pixels showing the robot itself (bool H x W)."""
        if self._robot is None:
            self._robot = robot_mask(self.camera, self.arms, self.openings)
        return self._robot

    @property
    def held(self) -> np.ndarray | None:
        """Pixels showing what this wrist camera's own gripper holds (None when not holding)."""
        if self.outline_held is None or getattr(self, "_computing_held", False):
            return None
        if self._held is None:
            self._computing_held = True
            try:
                self._held = self.outline_held(self)
            finally:
                self._computing_held = False
        return self._held

    @property
    def blind(self) -> np.ndarray:
        """Pixels occluded by the robot itself and any held object."""
        if self._blind is None:
            held = self.held
            self._blind = self.robot if held is None else self.robot | held
        return self._blind

    @property
    def lab(self) -> np.ndarray:
        if self._lab is None:
            self._lab = cv2.cvtColor(self.image, cv2.COLOR_RGB2LAB)
        return self._lab

    def labels(self) -> np.ndarray:
        """Per-part robot label image (uint8 H x W, 0 elsewhere)."""
        return robot_labels(self.camera, self.arms, self.openings)

    @staticmethod
    def arm_of(label: int) -> str:
        return label_name(label).split()[0]

    def arm_mask(self, arm: str) -> np.ndarray:
        """Pixels showing that arm (bool H x W)."""
        return robot_mask(self.camera, {arm: self.arms[arm]}, self.openings)

    def fingers(self, arm: str) -> np.ndarray:
        """Pixels showing that arm's fingers (bool H x W)."""
        return fingers_mask(self.camera, self.arms, self.openings, arm=arm)


def views_of(snap: Snapshot, openings: dict[str, float] | None = None) -> dict[str, View]:
    cams = cameras_for(snap)
    return {
        name: View(name, snap.seq, cams[name], snap.images[name], snap.arms_in_pictures, openings)
        for name in cams if snap.images.get(name) is not None
    }


def _box_of(pixels: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(pixels)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def solid_points(center, size, yaw, is_round: bool, bottom: float, top: float) -> np.ndarray:
    """Corners of an object's bounding solid (box, or cylinder for a round object)."""
    cx, cy = float(center[0]), float(center[1])
    length, width = float(size[0]), float(size[1])
    if is_round:
        a = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
        ring = np.stack([cx + 0.5 * length * np.cos(a), cy + 0.5 * length * np.sin(a)], axis=1)
    else:
        t = math.radians(yaw or 0.0)
        u = np.array([math.cos(t), math.sin(t)]) * 0.5 * length
        v = np.array([-math.sin(t), math.cos(t)]) * 0.5 * width
        ring = np.array([[cx, cy]]) + np.array([u + v, u - v, -u - v, -u + v])
    return np.concatenate([
        np.column_stack([ring, np.full(len(ring), bottom)]),
        np.column_stack([ring, np.full(len(ring), top)]),
    ])


def silhouette(camera: Camera, points: np.ndarray) -> tuple[np.ndarray | None, float]:
    """Projected convex hull of 3-D points in a camera image, and fraction inside bounds."""
    px, depth = camera.project(points)
    ahead = depth > 0.02
    if np.count_nonzero(ahead) < 3:
        return None, 0.0
    inside = (
        ahead
        & (px[:, 0] >= -0.5) & (px[:, 0] <= camera.width - 0.5)
        & (px[:, 1] >= -0.5) & (px[:, 1] <= camera.height - 0.5)
    )
    region = np.zeros((camera.height, camera.width), np.uint8)
    poly = cv2.convexHull(np.round(px[ahead] * 16).astype(np.int32))
    cv2.fillConvexPoly(region, poly, 1, cv2.LINE_8, 4)
    return region > 0, float(inside.mean())


def _box_gap(point, center, size, yaw) -> float:
    """Euclidean distance (m) from a point to an oriented bounding box (0 inside)."""
    d = np.asarray(point, float) - np.asarray(center, float)
    t = math.radians(yaw or 0.0)
    u = d[0] * math.cos(t) + d[1] * math.sin(t)
    v = -d[0] * math.sin(t) + d[1] * math.cos(t)
    out = np.maximum(np.abs([u, v, d[2]]) - 0.5 * np.asarray(size, float), 0.0)
    return float(np.linalg.norm(out))


@dataclass
class _Target:
    mask: Mask
    view: View
    label: str
    text: str | None = None
    given: list[tuple[Mask, View]] | None = None
    text_found: dict[str, list] = field(default_factory=dict)
    clicks: list[np.ndarray] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    click: tuple[float, float] | None = None
    place: np.ndarray | None = None


@dataclass
class _Record:
    thing: Thing
    text: str | None
    solid: np.ndarray
    bottom: float
    height: float | None
    colour: np.ndarray | None
    yaw: float = 0.0
    held_by: str | None = None
    set_down: bool = False


class Scene:
    table_words = TABLE_WORDS

    def __init__(
        self,
        url: str = "local",
        *,
        log: Callable[[dict], None] | None = None,
        client: LocalRGBSegmenter | None = None,
    ):
        self.log = log or (lambda event: None)
        self.sam = client or LocalRGBSegmenter()
        try:
            health = self.sam.health()
        except SegmentationUnavailable as exc:
            raise RuntimeError(f"the segmenter at {url} is not answering ({exc})") from None
        if not health.get("ok"):
            raise RuntimeError(f"the segmenter at {url} is not ready: {health}")
        self.host = None
        self.masks: OrderedDict[int, tuple[Mask, View]] = OrderedDict()
        self._views: tuple[int, dict[str, View]] | None = None
        self.next_mask = 1
        self.next_thing = 1
        self.records: dict[int, _Record] = {}
        self.carried: dict[str, dict[int, np.ndarray]] = {arm: {} for arm in ARMS}
        self._pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="seg")
        self.rig = ROBODOJO

    def bind(self, host) -> None:
        self.host = host
        self.rig = getattr(host, "rig", None) or self.rig

    def close(self) -> None:
        self._pool.shutdown(wait=False)
        self.sam.close()

    # -- pictures ----------------------------------------------------------------------------------
    def views(self) -> dict[str, View]:
        """Current camera views (cached per observation sequence number)."""
        snap = self.host.snap
        if self._views is None or self._views[0] != snap.seq:
            views = self._pictures(snap)
            for arm in ARMS:
                view = views.get(f"{arm}_wrist")
                if view is not None and self._holding(arm):
                    view.outline_held = lambda v, arm=arm: self._held_region(arm, v)
            self._views = (snap.seq, views)
        return self._views[1]

    def _pictures(self, snap: Snapshot) -> dict[str, View]:
        return views_of(snap, self._openings(snap))

    def _held_region(self, arm: str, view: View) -> np.ndarray:
        """Mask of the object currently held by this arm in its own wrist camera."""
        from riemann_rua.robot.control.chain import slide

        w, h = view.camera.width, view.camera.height
        reading = view.arms.get(arm)
        if reading is None:
            return np.zeros((h, w), bool)
        best, how = None, "fingers"
        px = view.camera.pixel(slide(reading.flange, self.rig.grasp_reach)[:3, 3])
        if px is not None:
            xi, yi = min(max(int(round(px[0])), 0), w - 1), min(max(int(round(px[1])), 0), h - 1)
            try:
                segments = self.segment(view, points=[px])
            except Refused:
                segments = []
            for seg in segments:
                if (
                    seg.mask[yi, xi]
                    and np.count_nonzero(seg.mask) <= HELD_MAX_SHARE * seg.mask.size
                    and (best is None or seg.score > best[1])
                ):
                    best = (seg.mask, float(seg.score))
        if best is not None:
            region, how = best[0].astype(np.uint8), "seg"
        else:
            region = np.zeros((h, w), np.uint8)
            ys, xs = np.nonzero(view.fingers(arm))
            if len(xs) >= 3:
                cv2.fillConvexPoly(region, cv2.convexHull(np.stack([xs, ys], axis=1).astype(np.int32)), 1)
        if HELD_PAD_PX:
            region = cv2.dilate(region, np.ones((2 * HELD_PAD_PX + 1,) * 2, np.uint8))
        region = region > 0
        self.log({"kind": "held", "cam": view.cam, "by": how, "share": round(float(region.mean()), 3)})
        return region

    def view(self, cam: str) -> View:
        view = self.views().get(cam)
        if view is None:
            raise Refused(f"no {cam} picture in the latest observation")
        return view

    def _openings(self, snap: Snapshot) -> dict[str, float] | None:
        """Adjusted finger openings for squeezing grippers."""
        driver = getattr(self.host, "driver", None)
        if driver is None:
            return None
        arms = snap.arms_in_pictures
        out = {arm: min(1.0, float(arms[arm].gripper) + SQUEEZE_LAG) for arm in ARMS if driver.squeezing(arm)}
        return out or None

    # -- outlines ----------------------------------------------------------------------------------
    def segment(self, view: View, **prompt) -> list:
        t0 = time.monotonic()
        if prompt.get("points"):
            w, h = view.camera.width - 1, view.camera.height - 1
            prompt["points"] = [
                (min(max(float(x), 0.0), w), min(max(float(y), 0.0), h))
                for x, y in prompt["points"]
            ]
        try:
            if getattr(self.sam, "accepts_view", False):
                found = self.sam.segment(view.image, view=view, **prompt)
            else:
                found = self.sam.segment(view.image, **prompt)
        except SegmentationUnavailable as exc:
            raise Refused(f"the segmenter is unavailable ({exc})") from None
        except SegmentationError as exc:
            raise Refused(f"segmenter refused the request: {exc}") from None
        top = sorted(found, key=lambda s: -s.score)[:LOG_TOP]
        self.log({
            "kind": "seg",
            "cam": view.cam,
            "prompt": {k: v for k, v in prompt.items() if v is not None},
            "found": len(found),
            "s": round(time.monotonic() - t0, 3),
            "top": [[round(float(s.score), 3), [int(v) for v in s.box], int(s.area)] for s in top],
        })
        return found

    def _segment_each(self, views: list[View], **prompt) -> dict[str, list]:
        jobs = {v.cam: self._pool.submit(self.segment, v, **prompt) for v in views}
        return {cam: job.result() for cam, job in jobs.items()}

    def register(self, view: View, pixels: np.ndarray, label: str, score: float, prompt: dict) -> Mask:
        area = int(np.count_nonzero(pixels))
        ys, xs = np.nonzero(pixels)
        share = float(np.count_nonzero(pixels & view.robot)) / max(area, 1)
        mask = Mask(
            id=self.next_mask,
            cam=view.cam,
            label=label,
            score=round(float(score), 3),
            pixels=pixels,
            box=_box_of(pixels),
            centroid=(round(float(xs.mean()), 1), round(float(ys.mean()), 1)),
            area=area,
            seq=view.seq,
            robot_share=round(share, 3),
            prompt=prompt,
        )
        self.next_mask += 1
        self.masks[mask.id] = (mask, view)
        while len(self.masks) > KEEP_MASKS:
            self.masks.popitem(last=False)
        return mask

    def find(self, cam: str, text=None, *, at=None, points=None, labels=None, box=None) -> MaskList:
        prompt, label = _prompt(text, at, points, labels, box)
        view = self.view(cam)
        found = self.segment(view, **prompt)
        if "text" in prompt:
            found = [s for s in found if s.score >= TEXT_MIN_SCORE]
        kept: list = []
        for seg in sorted(found, key=lambda s: -s.score):
            if seg.area < MIN_PIXELS or any(iou(seg.mask, k.mask) > SAME_OUTLINE_IOU for k in kept):
                continue
            kept.append(seg)
        if "text" in prompt:
            kept = kept[:TEXT_MAX]
        shown = {k: v for k, v in prompt.items() if v is not None}
        return MaskList(self.register(view, seg.mask.astype(bool), label, seg.score, shown) for seg in kept)

    def mask_and_view(self, mask: Mask) -> tuple[Mask, View]:
        entry = self.masks.get(getattr(mask, "id", None))
        if entry is None:
            raise Refused(f"Mask#{getattr(mask, 'id', '?')} is not known (too old, or not from find)")
        known, view = entry
        pixels = getattr(mask, "pixels", None)
        if (
            isinstance(pixels, np.ndarray)
            and pixels.shape == known.pixels.shape
            and pixels.dtype == bool
            and pixels.any()
            and not np.array_equal(pixels, known.pixels)
        ):
            known = Mask(
                **{
                    **known.__dict__,
                    "pixels": pixels,
                    "area": int(np.count_nonzero(pixels)),
                    "box": _box_of(pixels),
                }
            )
        return known, view

    # -- measuring ---------------------------------------------------------------------------------
    def measure(self, target, *, cams="auto") -> Thing:
        allowed = _cams(cams)
        t0 = time.monotonic()
        if isinstance(target, Thing):
            thing = self._again(target, allowed)
        else:
            start = self._target(target, allowed)
            thing = start if isinstance(start, Thing) else self._measure(start, allowed)[0]
        self.log({
            "kind": "measure",
            "target": _describe(target),
            "id": thing.id,
            "found": thing.found,
            "views": thing.views,
            "center": thing.center_xyz,
            "size": thing.size,
            "warning": thing.warning,
            "s": round(time.monotonic() - t0, 3),
        })
        return thing

    def things(self) -> list[Thing]:
        return [self.records[i].thing for i in sorted(self.records)]

    # -- rigid carry tracking ----------------------------------------------------------------------
    def grasped(self, tcp, hand: str, thing: int | None = None) -> None:
        """Associate the nearest measured Thing within HELD_GAP of grasp pose ``tcp`` with ``hand``."""
        tcp = np.asarray(tcp, float)
        self.released(tcp, hand)
        best = None
        for thing_id, rec in self.records.items():
            pts = self._solid_now(thing_id, rec)
            center = pts.mean(axis=0)
            gap = _box_gap(tcp[:3, 3], center, rec.thing.size, rec.yaw)
            if gap <= HELD_GAP and (best is None or (thing_id != thing, gap) < best[0]):
                best = ((thing_id != thing, gap), thing_id)
        if best is None:
            return
        caught = best[1]
        for arm, held in self.carried.items():
            if arm != hand and caught in held:
                self._set_down(caught, self._grasp_pose(arm) @ np.linalg.inv(held.pop(caught)))
        self.carried[hand][caught] = tcp.copy()
        self.log({"kind": "carry", "arm": hand, "held": [caught], "pick": thing})

    def released(self, tcp, hand: str) -> None:
        """Transform carried Thing records to where ``hand`` opened."""
        held = self.carried.get(hand)
        if not held:
            return
        tcp = np.asarray(tcp, float)
        for thing_id, grasp in held.items():
            self._set_down(thing_id, tcp @ np.linalg.inv(grasp))
        self.log({"kind": "carry", "arm": hand, "set": sorted(held)})
        self.carried[hand] = {}

    def _set_down(self, thing_id: int, move: np.ndarray) -> None:
        rec = self.records.get(thing_id)
        if rec is None:
            return
        rec.solid = rec.solid @ move[:3, :3].T + move[:3, 3]
        rec.bottom = float(rec.solid[:, 2].min())
        rec.yaw = float(rec.yaw + math.degrees(math.atan2(move[1, 0], move[0, 0])))
        rec.held_by = None
        rec.set_down = True

    def _carrier(self, thing_id: int) -> str | None:
        return next((arm for arm, held in self.carried.items() if thing_id in held and self._holding(arm)), None)

    def _solid_now(self, thing_id: int, rec: _Record) -> np.ndarray:
        arm = self._carrier(thing_id)
        if arm is None:
            return rec.solid
        move = self._grasp_pose(arm) @ np.linalg.inv(self.carried[arm][thing_id])
        return rec.solid @ move[:3, :3].T + move[:3, 3]

    def _target(self, target, allowed: list[str]):
        if isinstance(target, str):
            return self._by_words(target, allowed)
        if isinstance(target, Mask):
            mask, view = self.mask_and_view(target)
            return _Target(mask, view, mask.label, text=mask.prompt.get("text"), click=_clicked(mask.prompt))
        if isinstance(target, (tuple, list)) and len(target) == 2 and isinstance(target[0], str):
            return self._by_pixel(check_cam(target[0]), target[1])
        if isinstance(target, (tuple, list)) and target and all(isinstance(m, Mask) for m in target):
            pairs = [self.mask_and_view(m) for m in target]
            cams = [m.cam for m, _ in pairs]
            if len(set(cams)) != len(cams):
                raise Refused("measure: give at most one Mask per camera (all of the same object)")
            first, view = pairs[0]
            return _Target(
                first, view, first.label, text=first.prompt.get("text"), given=pairs[1:],
                click=_clicked(first.prompt),
            )
        raise Refused(
            "measure: target is a text query (e.g. 'red object'), a Mask, (cam, (x, y)), "
            "a list of Masks across cameras, or a previously measured Thing"
        )

    def _by_words(self, text: str, allowed: list[str], near: np.ndarray | None = None, me: int | None = None):
        text = text.strip()
        if not text:
            raise Refused("measure: provide a non-empty description, e.g. 'red object'")
        views = self.views()
        present = [views[c] for c in allowed if c in views]
        if not present:
            raise Refused("no pictures from those cameras in the latest observation")
        answers = self._segment_each(present, text=text, min_score=CANDIDATE_MIN_SCORE, max_masks=TEXT_MAX)
        instances = {v.cam: self._instances(v, answers[v.cam]) for v in present}
        cams = [v.cam for v in present if instances[v.cam]]
        if not cams:
            candidates = []
            for v in present:
                for seg in sorted(answers[v.cam], key=lambda s: -s.score)[:2]:
                    m = parts(seg.mask)
                    if np.count_nonzero(m) >= MIN_PIXELS:
                        mask = self.register(v, m, text, seg.score, {"text": text})
                        candidates.append(
                            f"Mask#{mask.id} {v.cam} score {mask.score:.2f} at "
                            f"({mask.centroid[0]:.0f}, {mask.centroid[1]:.0f})"
                        )
            return Thing(
                id=0,
                label=text,
                found=False,
                candidates=candidates,
                why_missing=(
                    f"no '{text}' outlined in {', '.join(v.cam for v in present)}"
                    + (" (only weak matches, listed below)" if candidates else "")
                ),
                notes=["try naming its color or pointing at it with robot.find(cam, at=(x, y))"],
            )
        cam = cams[0] if cams[0] == "head" else max(cams, key=lambda c: instances[c][0][1])
        view = views[cam]
        masks = [self.register(view, m, text, s, {"text": text}) for m, s in instances[cam]]
        pick = 0
        if near is not None:
            px = view.camera.pixel(near)
            if px is not None:
                order = sorted(
                    range(len(masks)),
                    key=lambda i: math.hypot(masks[i].centroid[0] - px[0], masks[i].centroid[1] - px[1]),
                )
                claims = {i: self._claimed(view, masks[i], me) for i in order}
                free = [i for i in order if claims[i] is None]
                if not free:
                    taken = ", ".join(f"Mask#{masks[i].id} (Thing#{claims[i]})" for i in order[:OTHER_MAX])
                    more = f" and {len(order) - OTHER_MAX} more" if len(order) > OTHER_MAX else ""
                    return Thing(
                        id=0,
                        label=text,
                        found=False,
                        why_missing=f"each '{text}' outlined in {cam} matches another Thing: {taken}{more}",
                        notes=["measure one of those Masks directly if intended"],
                    )
                pick = free[0]
        chosen = masks[pick]
        notes = []
        floor = min(OTHER_SCORE, OTHER_SHARE * chosen.score)
        others = [m for m in masks if m is not chosen and m.score >= floor]
        if others:
            listed = ", ".join(
                f"Mask#{m.id} at ({m.centroid[0]:.0f}, {m.centroid[1]:.0f}) score {m.score:.2f}"
                for m in others[:OTHER_MAX]
            )
            more = f" and {len(others) - OTHER_MAX} more" if len(others) > OTHER_MAX else ""
            notes.append(
                f"measured Mask#{chosen.id} (score {chosen.score:.2f}); other '{text}' in {cam}: {listed}{more}"
            )
        return _Target(
            chosen, view, text, text=text,
            text_found={c: answers[c] for c in answers if c != cam},
            notes=notes,
        )

    def _instances(self, view: View, segments) -> list[tuple[np.ndarray, float]]:
        kept: list[tuple[np.ndarray, float]] = []
        for seg in sorted(segments, key=lambda s: -s.score):
            if seg.score < TEXT_MIN_SCORE:
                continue
            m = parts(seg.mask)
            area = int(np.count_nonzero(m))
            if area < MIN_PIXELS or area > MAX_PICTURE_SHARE * m.size:
                continue
            if any(iou(m, k) > SAME_OUTLINE_IOU for k, _ in kept):
                continue
            if np.count_nonzero(m & view.robot) >= ON_ROBOT * area and seg.score < ROBOT_SCORE:
                continue
            kept.append((m, float(seg.score)))
        return kept[:TEXT_MAX]

    def _by_pixel(self, cam: str, xy):
        view = self.view(cam)
        x, y = pixel_of(xy, view.camera)
        xi, yi = int(round(x)), int(round(y))
        best = None
        for seg in self.segment(view, points=[(x, y)]):
            m = parts(seg.mask)
            area = int(np.count_nonzero(m))
            if area < MIN_PIXELS or area > MAX_PICTURE_SHARE * m.size or not seg.mask[yi, xi]:
                continue
            if best is None or seg.score > best[1]:
                best = (m, float(seg.score))
        if best is None:
            return Thing(
                id=0,
                label=f"at ({x:.0f}, {y:.0f})",
                found=False,
                why_missing=(
                    self._covered(view, (x, y))
                    or f"segmenter outlines no object at ({x:.0f}, {y:.0f}) in {cam}"
                ),
            )
        mask = self.register(view, best[0], f"at ({x:.0f}, {y:.0f})", best[1], {"points": [(x, y)], "labels": [1]})
        return _Target(mask, view, mask.label, click=(x, y))

    def _measure(
        self,
        target: _Target,
        allowed: list[str],
        *,
        prior: _Record | None = None,
        remember: bool = True,
    ) -> tuple[Thing, hull.Shape | None, list[hull.Sight]]:
        view = target.view
        first_mask = parts(target.mask.pixels)
        area = int(np.count_nonzero(first_mask))
        if area < MIN_PIXELS:
            return self._missing(target, prior, f"Mask#{target.mask.id} is too small to measure"), None, []
        if view.held is not None and np.count_nonzero(first_mask & view.held) >= ON_ROBOT * area:
            arm = view.cam.removesuffix("_wrist")
            return (
                self._missing(
                    target, prior,
                    f"Mask#{target.mask.id} shows what the {arm} gripper holds, too close to {view.cam} to measure",
                    covered=False,
                ),
                None,
                [],
            )
        if np.count_nonzero(first_mask & view.robot) >= ON_ROBOT * area and target.mask.score < ROBOT_SCORE:
            return self._missing(target, prior, f"Mask#{target.mask.id} lies on the robot's own arm or gripper"), None, []
        table = (self.rig.table_x, self.rig.table_y)
        first = hull.Sight(view.cam, view.camera, first_mask, view.blind, table)
        colour = colour_of(view.lab, first_mask, view.blind)
        used: dict[str, tuple[Mask, hull.Sight]] = {view.cam: (target.mask, first)}
        notes = list(target.notes)
        if view.seq != self.host.snap.seq:
            notes.append(f"Mask#{target.mask.id} is from an earlier observation")
        if target.given is not None:
            for m, v in target.given:
                used[m.cam] = (m, hull.Sight(v.cam, v.camera, parts(m.pixels), v.blind, table))
        else:
            views = self.views()
            matcher = Matcher(
                self.segment, first, colour, text=target.text, floor=self.rig.table_z,
                text_min_score=CANDIDATE_MIN_SCORE,
            )
            for cam in allowed:
                other = views.get(cam)
                if cam in used or other is None:
                    continue
                cand = matcher.find_in(other, text_found=target.text_found.get(cam), clicks=target.clicks)
                if cand is not None:
                    m = self.register(
                        other, cand.mask, target.label, cand.score,
                        {"same as": f"Mask#{target.mask.id}", "by": cand.how},
                    )
                    used[cam] = (m, hull.Sight(cam, other.camera, cand.mask, other.blind, table))
        sights = [s for _, s in used.values()]
        height = prior.height if prior is not None else None
        floor = self.rig.table_z
        if (
            prior is not None
            and prior.held_by is None
            and not prior.set_down
            and prior.height is not None
            and target.clicks
        ):
            floor = prior.bottom
        shape, sights = self._solve(sights, height, floor, notes)
        if not shape.ok:
            why = shape.notes[-1] if shape.notes else "no solid fits the outlines"
            return self._missing(target, prior, why), shape, sights
        thing = self._thing(
            target, shape, sights, {s.cam: used[s.cam][0] for s in sights}, colour, prior, notes,
            remember=remember, floor=floor, height_known=height is not None,
        )
        return thing, shape, sights

    def _solve(
        self,
        sights: list[hull.Sight],
        height: float | None,
        floor: float,
        notes: list[str],
    ) -> tuple[hull.Shape, list[hull.Sight]]:
        if len(sights) >= 2:
            shape = hull.shape(sights, self.rig.table_z)
            while shape.ok and len(sights) >= 3:
                worst = min(sights[1:], key=lambda s: shape.explained.get(s.cam, 0.0))
                if shape.explained.get(worst.cam, 0.0) >= DISAGREE:
                    break
                notes.append(f"left out the {worst.cam} outline: it does not fit the others")
                sights = [s for s in sights if s is not worst]
                shape = hull.shape(sights, self.rig.table_z)
            if not shape.ok and len(sights) >= 2:
                from riemann_rua.robot.perception.rgb.triangulation import triangulate_shape

                sh_tri = triangulate_shape(sights, self.rig.table_z, max_reprojection_error_px=6.5)
                if sh_tri.ok:
                    return sh_tri, sights
            if shape.ok:
                return shape, sights
            notes.append(
                f"the {', '.join(s.cam for s in sights[1:])} outline does not fit {sights[0].cam}: "
                f"measured from {sights[0].cam} alone"
            )
            sights = sights[:1]
        return hull.single(sights[0], floor, height=height), sights

    def _thing(
        self,
        target: _Target,
        shape: hull.Shape,
        sights: list[hull.Sight],
        masks: dict[str, Mask],
        colour,
        prior: _Record | None,
        notes: list[str],
        *,
        remember: bool,
        floor: float,
        height_known: bool,
    ) -> Thing:
        snap = self.host.snap
        center = tuple(round(float(v), 4) for v in shape.center)
        size = tuple(round(float(v), 4) for v in shape.size)
        top = round(float(shape.top), 4)
        rec = prior
        if rec is None:
            rec = self._identify(target.view, masks[target.view.cam].pixels, colour)
        thing_id = rec.thing.id if rec is not None else 0
        on, on_z, held_by = self._support(shape, thing_id)
        warnings = []
        hull_notes = [n for n in shape.notes if not n.startswith(("seen by one camera", "seen only from above"))]
        if shape.single:
            cam = shape.views[0]
            above = any(n.startswith("seen only from above") for n in shape.notes)
            blocker = self._hiding_from_head(center) if cam != "head" else None
            if height_known:
                warnings.append(f"1 view ({cam}): height carried from earlier multi-view measurement")
            elif blocker is not None:
                warnings.append(
                    f"1 view ({cam}{', from above' if above else ''}): height is estimated from a single camera; "
                    f"the {blocker} arm occludes it from the head camera"
                )
            elif above:
                warnings.append(f"1 view ({cam}, steep top-down angle): height cannot be observed from this view alone")
            else:
                warnings.append(f"1 view ({cam}): height is an estimate from a single camera")
        else:
            worst = min(shape.explained.get(c, 0.0) for c in shape.views)
            if worst < DISAGREE:
                warnings.append(
                    f"multi-view outlines agree only partially ({100 * worst:.0f}% explained)"
                )
        if held_by is not None:
            warnings.insert(0, f"held by {held_by}: gripper fingers partially occlude the object")
        else:
            hidden, more = self._hidden(sights, shape)
            warnings += hidden
            notes += more
        warning = "; ".join(warnings) or None
        notes.extend(hull_notes)
        if prior is not None and prior.thing.found and prior.thing.center_xyz is not None:
            moved = math.dist(center[:2], prior.thing.center_xyz[:2])
            if moved > MOVED and prior.height is not None:
                notes.append(f"moved {100 * moved:.1f} cm since last measurement")
            elif moved > MOVED:
                notes.append(f"{100 * moved:.1f} cm from previous single-camera estimate")
        if not remember:
            return Thing(
                id=thing_id,
                label=target.label,
                found=True,
                center_xyz=center,
                top=top,
                size=size,
                grip_yaw=None if shape.round else round(float(shape.grip_yaw), 1),
                on=on,
                on_z=on_z,
                views=list(shape.views),
                err_mm=_round_err(shape.err_mm),
                warning=warning,
                masks=masks,
                seq=snap.seq,
                round=shape.round,
                notes=notes,
                step=snap.step,
            )
        if thing_id == 0:
            thing_id = self.next_thing
            self.next_thing += 1
        label = target.label
        if rec is not None and target.text is None and rec.text is not None:
            label = rec.thing.label
        thing = Thing(
            id=thing_id,
            label=label,
            found=True,
            center_xyz=center,
            top=top,
            size=size,
            grip_yaw=None if shape.round else round(float(shape.grip_yaw), 1),
            on=on,
            on_z=on_z,
            views=list(shape.views),
            err_mm=_round_err(shape.err_mm),
            warning=warning,
            masks=masks,
            seq=snap.seq,
            round=shape.round,
            notes=notes,
            step=snap.step,
        )
        bottom = float(shape.bottom)
        if not shape.single:
            height = float(shape.top - shape.bottom)
        elif height_known and prior is not None:
            height = prior.height
        else:
            height = None
        text = target.text or (rec.text if rec is not None else None)
        self.records[thing_id] = _Record(
            thing=thing,
            text=text,
            solid=solid_points(center, size, shape.yaw, shape.round, bottom, top),
            bottom=bottom,
            height=height,
            colour=colour,
            yaw=float(shape.yaw or 0.0),
            held_by=held_by,
        )
        for arm, held in self.carried.items():
            if arm == held_by or (
                held_by is None
                and thing_id in held
                and self._holding(arm)
                and _box_gap(self._grasp_pose(arm)[:3, 3], center, size, shape.yaw) <= HELD_GAP
            ):
                held[thing_id] = self._grasp_pose(arm)
            else:
                held.pop(thing_id, None)
        return thing

    def _missing(self, target: _Target, prior: _Record | None, why: str, *, covered: bool = True) -> Thing:
        if covered and target.click is not None:
            why = self._covered(target.view, target.click) or why
        return Thing(
            id=prior.thing.id if prior is not None else 0,
            label=target.label,
            found=False,
            why_missing=why,
            notes=list(target.notes),
            masks={target.view.cam: target.mask},
            seq=self.host.snap.seq,
            step=self.host.snap.step,
        )

    @staticmethod
    def _covered(view: View, xy) -> str | None:
        """Report if the clicked pixel falls on the rendered robot model."""
        labels = view.labels()
        h, w = labels.shape
        x, y = min(max(int(round(xy[0])), 0), w - 1), min(max(int(round(xy[1])), 0), h - 1)
        value = int(labels[y, x])
        if value == 0:
            patch = labels[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
            if np.count_nonzero(patch) <= ON_ROBOT_PATCH * patch.size:
                return None
            values, counts = np.unique(patch[patch > 0], return_counts=True)
            value = int(values[np.argmax(counts)])
        arm = view.arm_of(value)
        return _covering(arm, view.cam, f"({xy[0]:.0f}, {xy[1]:.0f})")

    def _identify(self, view: View, pixels: np.ndarray, colour) -> _Record | None:
        best = None
        for thing_id, rec in self.records.items():
            region, share = silhouette(view.camera, self._solid_now(thing_id, rec))
            if region is None or share < 0.5:
                continue
            overlap = iou(region, pixels)
            if overlap < SAME_THING_IOU:
                continue
            gap = colour_gap(rec.colour, colour)
            if math.isfinite(gap) and gap > SAME_THING_COLOUR:
                continue
            if best is None or overlap > best[0]:
                best = (overlap, rec)
        return best[1] if best is not None else None

    def _claimed(self, view: View, mask: Mask, me: int | None) -> int | None:
        pixels = parts(mask.pixels)
        rec = self._identify(view, pixels, colour_of(view.lab, pixels, view.blind))
        return rec.thing.id if rec is not None and rec.thing.id != me else None

    def _grasp_pose(self, arm: str) -> np.ndarray:
        from riemann_rua.robot.control.chain import slide

        return slide(self.host.snap.arms[arm].flange, self.rig.grasp_reach)

    def _holding(self, arm: str) -> bool:
        driver = getattr(self.host, "driver", None)
        return bool(driver is not None and driver.holding(arm))

    def _support(self, shape: hull.Shape, me: int) -> tuple[str, float | None, str | None]:
        for arm in self.rig.arms:
            if self._holding(arm):
                grip = self._grasp_pose(arm)[:3, 3]
                if _box_gap(grip, shape.center, shape.size, shape.yaw) <= HELD_GAP:
                    return f"held by {arm}", None, arm
        bottom = float(shape.bottom)
        if bottom <= self.rig.table_z + ON_TABLE:
            return "table", self.rig.table_z, None
        best = None
        for rec in self.records.values():
            t = rec.thing
            if (
                t.id == me
                or not t.found
                or t.top is None
                or rec.held_by is not None
                or rec.set_down
                or any(t.id in held for held in self.carried.values())
            ):
                continue
            if abs(t.top - bottom) > STACK_GAP:
                continue
            gap = _box_gap(
                (shape.center[0], shape.center[1], t.top - 0.5 * t.size[2]),
                t.center_xyz,
                t.size,
                rec.yaw,
            )
            if gap > 0.01:
                continue
            if best is None or abs(t.top - bottom) < abs(best.top - bottom):
                best = t
        if best is not None:
            return f"Thing#{best.id}", best.top, None
        return f"something at z {bottom:.3f}", round(bottom, 4), None

    def _arm_hiding(self, view: View, points: np.ndarray) -> str | None:
        px, depth = view.camera.project(points)
        ok = (
            (depth > 0.02)
            & (px[:, 0] >= 0) & (px[:, 0] <= view.camera.width - 1)
            & (px[:, 1] >= 0) & (px[:, 1] <= view.camera.height - 1)
        )
        if not ok.any():
            return None
        xi, yi = np.round(px[ok, 0]).astype(int), np.round(px[ok, 1]).astype(int)
        best = None
        for arm in self.rig.arms:
            if arm not in view.arms:
                continue
            m = view.arm_mask(arm)
            if view.held is not None and view.cam == f"{arm}_wrist":
                m = m | view.held
            share = float(m[yi, xi].mean())
            if share >= 0.3 and (best is None or share > best[1]):
                best = (arm, share)
        return best[0] if best else None

    def _hiding_from_head(self, center) -> str | None:
        head = self.views().get("head")
        if head is None:
            return None
        c = np.asarray(center, float)
        ring = np.array([c + [dx, dy, 0.0] for dx in (-0.01, 0.0, 0.01) for dy in (-0.01, 0.0, 0.01)])
        return self._arm_hiding(head, ring)

    def _hidden(self, sights: list[hull.Sight], shape: hull.Shape) -> tuple[list[str], list[str]]:
        views = self.views()
        sides: dict[str, tuple[float, list[str]]] = {}
        for h in hull.hidden_reach(sights, shape):
            if h.reach < HIDDEN_NOTE:
                continue
            reasons = []
            for cam, why in h.why.items():
                if why == "robot":
                    view = views.get(cam)
                    arm = self._arm_hiding(view, h.points) if view is not None else None
                    reasons.append(f"behind the {arm + ' arm' if arm else 'robot'} in {cam}")
                elif why == "edge":
                    reasons.append(f"outside the {cam} frame")
            if not reasons:
                continue
            side = _side(h.normal)
            reach, why0 = sides.get(side, (0.0, []))
            sides[side] = (max(reach, h.reach), list(dict.fromkeys(why0 + reasons)))
        ranked = sorted(sides.items(), key=lambda kv: -kv[1][0])
        notes = [
            f"may extend up to {1000 * reach:.0f} mm further on its {side} side ({', '.join(why)})"
            for side, (reach, why) in ranked if reach < HIDDEN_WARN
        ]
        warned = [(side, entry) for side, entry in ranked if entry[0] >= HIDDEN_WARN]
        if not warned:
            return [], notes
        reach_text = " and ".join(
            f"{1000 * reach:.0f} mm further on its {side} side ({', '.join(why)})"
            for side, (reach, why) in warned
        )
        return [f"partly occluded: may extend up to {reach_text}; center and size may be underestimated"], notes

    # -- re-measuring a tracked object -------------------------------------------------------------
    def _again(self, thing: Thing, allowed: list[str]) -> Thing:
        rec = self.records.get(thing.id)
        if rec is None:
            raise Refused(
                f"Thing#{thing.id} is not tracked in this episode: measure by text, Mask, or pixel"
            )
        views = self.views()
        held = self._carrier(thing.id) is not None
        points = self._solid_now(thing.id, rec)
        middle = points.mean(axis=0)
        present = [views[c] for c in allowed if c in views]
        place = None if held else points
        text_found = (
            self._segment_each(present, text=rec.text, min_score=CANDIDATE_MIN_SCORE, max_masks=TEXT_MAX)
            if rec.text else {}
        )
        best: dict[str, tuple[float, np.ndarray, float]] = {}
        guessed = rec.height is None
        loose: dict[str, tuple[float, np.ndarray, float]] = {}
        for view in present:
            region, share = silhouette(view.camera, points)
            if region is None or share < 0.5:
                continue
            segments = list(text_found.get(view.cam, []))
            click = self._click_for(view, region, middle)
            if click is not None:
                segments += self.segment(view, points=[click])
            for seg in segments:
                m = parts(seg.mask)
                area = int(np.count_nonzero(m))
                if area < MIN_PIXELS or area > MAX_PICTURE_SHARE * m.size:
                    continue
                if view.held is not None and np.count_nonzero(m & view.held) >= ON_ROBOT * area:
                    continue
                overlap = iou(m, region)
                if overlap >= REFIND_IOU:
                    if view.cam not in best or overlap > best[view.cam][0]:
                        best[view.cam] = (overlap, m, float(seg.score))
                    continue
                if not guessed:
                    continue
                cover = np.count_nonzero(m & region) / max(1, min(area, int(np.count_nonzero(region))))
                gap = colour_gap(rec.colour, colour_of(view.lab, m, view.blind))
                if cover < REFIND_COVER or not math.isfinite(gap) or gap > SAME_THING_COLOUR:
                    continue
                rank = cover * float(seg.score)
                if view.cam not in loose or rank > loose[view.cam][0]:
                    loose[view.cam] = (rank, m, float(seg.score))
        label = rec.thing.label
        if not best and loose:
            best = loose
        if best:
            top_iou = max(b[0] for b in best.values())
            cam = next(c for c in ORDER if c in best)
            if best[cam][0] < top_iou - 0.15:
                cam = max(best, key=lambda c: best[c][0])
            view = views[cam]
            _, m, score = best[cam]
            mask = self.register(view, m, label, score, {"again": f"Thing#{thing.id}"})
            target = _Target(
                mask, view, label, text=rec.text,
                text_found={c: a for c, a in text_found.items() if c != cam},
                clicks=[middle], place=place,
            )
            return self._measure(target, allowed, prior=rec)[0]
        there = "where the hand released it" if rec.set_down else "where it was last measured"
        if rec.text:
            start = self._by_words(rec.text, allowed, near=middle, me=thing.id)
            if isinstance(start, Thing):
                start.id = thing.id
                start.why_missing = f"not {there}, and {start.why_missing}"
                return start
            start.notes.insert(0, f"not found {there}: measured nearest '{rec.text}'")
            return self._measure(start, allowed, prior=rec)[0]
        return Thing(
            id=thing.id,
            label=label,
            found=False,
            why_missing=f"nothing is outlined {there}",
            seq=self.host.snap.seq,
            step=self.host.snap.step,
        )

    @staticmethod
    def _click_for(view: View, region: np.ndarray, middle: np.ndarray) -> tuple[float, float] | None:
        free = region & ~view.blind
        if not free.any():
            return None
        px = view.camera.pixel(middle)
        if px is not None:
            xi, yi = int(round(px[0])), int(round(px[1]))
            if 0 <= xi < view.camera.width and 0 <= yi < view.camera.height and free[yi, xi]:
                return float(xi), float(yi)
        ys, xs = np.nonzero(free)
        cx, cy = (xs.mean(), ys.mean()) if px is None else px
        i = int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))
        return float(xs[i]), float(ys[i])

    # -- surface projection ------------------------------------------------------------------------
    def surface_spot(self, cam: str, xy) -> Spot:
        view = self.view(cam)
        camera = view.camera
        x, y = pixel_of(xy, camera)
        top = self.rig.table_z
        match = level_depth(self.views(), cam, (x, y), floor=top)
        if self._bare_table(view, (x, y)) and (match.point is None or match.point[2] <= top + RAISED):
            return on_plane(camera, (x, y), top, "the table top (bare table)", table_z=top, area=self._area())
        on_object, why = self._spot_on_object(view, (x, y))
        if match.point is None:
            return on_object if on_object is not None else _on_table(camera, (x, y), why, top, self._area())
        dist = float(np.linalg.norm(match.point - camera.position))
        spot = Spot(
            tuple(round(float(v), 4) for v in match.point),
            cam,
            (x, y),
            f"matched surface across {' and '.join(match.cams)}",
            mm_per_px=round(1000.0 * dist / camera.focal, 1),
        )
        if on_object is not None:
            gap = float(np.linalg.norm(np.array(on_object.xyz) - match.point))
            if gap > SPOT_AGREE:
                spot.warning = f"the outline ({on_object.source}) puts the point {1000 * gap:.0f} mm away"
                spot.others.append(f"{on_object.source}: ({', '.join(f'{v:.3f}' for v in on_object.xyz)})")
            else:
                spot.source += f", on {on_object.source}"
        return spot

    def _area(self) -> tuple | None:
        return None

    def _bare_table(self, view: View, xy) -> bool:
        if view._table is None:
            try:
                found = self.segment(view, text=self.table_words, min_score=TABLE_MIN_SCORE, max_masks=8)
            except Refused:
                return False
            table = np.zeros((view.camera.height, view.camera.width), bool)
            for seg in found:
                table |= np.asarray(seg.mask, bool)
            view._table = table
        xi = min(max(int(round(xy[0])), 0), view.camera.width - 1)
        yi = min(max(int(round(xy[1])), 0), view.camera.height - 1)
        return bool(view._table[yi, xi]) and not view.blind[yi, xi]

    def _spot_on_object(self, view: View, xy) -> tuple[Spot | None, str]:
        camera = view.camera
        start = self._by_pixel(view.cam, xy)
        if isinstance(start, Thing):
            return None, "nothing is outlined there"
        thing, shape, sights = self._measure(start, list(ORDER), remember=False)
        if not thing.found or shape is None:
            return None, f"the object there could not be measured ({thing.why_missing})"
        if max(shape.size[:2]) > MAX_OBJECT:
            return None, "the outline is larger than a single object"
        if shape.single and min(shape.size[:2]) < THIN:
            return None, "the outline is too thin for single-view depth estimation"
        point = None
        if len(sights) >= 2:
            point, _ = hull.surface_along(sights, 0, xy, self.rig.table_z, top=shape.top)
        if point is None:
            point = _ray_into_box(camera, xy, shape)
        if point is None:
            return None, "the pixel ray misses the measured volume"
        name = f"Thing#{thing.id} '{thing.label}'" if thing.id else f"outlined object ({start.mask.label})"
        dist = float(np.linalg.norm(point - camera.position))
        return (
            Spot(
                tuple(round(float(v), 4) for v in point),
                view.cam,
                xy,
                f"{name}, {len(thing.views)} view{'s' if len(thing.views) != 1 else ''}",
                warning=thing.warning or None,
                mm_per_px=round(1000.0 * dist / camera.focal, 1),
            ),
            "",
        )


def _ray_into_box(camera: Camera, xy, shape: hull.Shape) -> np.ndarray | None:
    origin, d = camera.ray(xy)
    t = math.radians(shape.yaw or 0.0)
    rot = np.array([[math.cos(t), math.sin(t), 0.0], [-math.sin(t), math.cos(t), 0.0], [0.0, 0.0, 1.0]])
    c = np.array([shape.center[0], shape.center[1], 0.5 * (shape.top + shape.bottom)])
    o = rot @ (origin - c)
    v = rot @ d
    half = 0.5 * np.array([shape.size[0], shape.size[1], shape.top - shape.bottom])
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-half - o) / v
        t2 = (half - o) / v
    near = np.nanmax(np.minimum(t1, t2))
    far = np.nanmin(np.maximum(t1, t2))
    if not (far >= near > 0):
        return None
    return origin + near * d


def _on_table(camera: Camera, xy, why: str, top: float = TABLE_Z, area: tuple | None = None) -> Spot:
    spot = on_plane(camera, xy, top, "the table top", table_z=top, area=area)
    note = f"{why}: projected onto the table plane; pass z= or pair= for another height"
    spot.warning = note if spot.warning is None else f"{note}; {spot.warning}"
    return spot


def _side(normal) -> str:
    x, y = float(normal[0]), float(normal[1])
    if abs(x) >= abs(y):
        return "+x (right)" if x > 0 else "-x (left)"
    return "+y (far)" if y > 0 else "-y (near)"


def _round_err(err) -> float | None:
    if err is None or not math.isfinite(err):
        return None
    return round(float(err), 1)


def _covering(arm: str, cam: str, what: str) -> str:
    if cam == f"{arm}_wrist":
        return f"the {arm} gripper covers {what} in {cam}"
    return f"the {arm} arm covers {what} in {cam}"


def _clicked(prompt: dict) -> tuple[float, float] | None:
    points = prompt.get("points") or []
    if len(points) != 1 or list(prompt.get("labels") or [1]) != [1] or prompt.get("box") is not None:
        return None
    return float(points[0][0]), float(points[0][1])


def _cams(cams) -> list[str]:
    if cams is None or cams in ("auto", "all"):
        return list(ORDER)
    names = [cams] if isinstance(cams, str) else list(cams)
    out: list[str] = []
    for c in names:
        name = check_cam(c)
        if name not in out:
            out.append(name)
    if not out:
        raise Refused("measure: cams must be 'auto' or a list of camera names")
    return out


def _describe(target) -> str:
    if isinstance(target, str):
        return repr(target)
    if isinstance(target, Thing):
        return f"Thing#{target.id}"
    if isinstance(target, Mask):
        return f"Mask#{target.id}"
    if isinstance(target, (list, tuple)) and target and all(isinstance(m, Mask) for m in target):
        return "[" + ", ".join(f"Mask#{m.id}" for m in target) + "]"
    return repr(target)[:80]


def _prompt(text, at, points, labels, box) -> tuple[dict, str]:
    if text is not None and any(v is not None for v in (at, points, box)):
        raise Refused("find: provide either text or at=/points=/box=, not both")
    if at is not None:
        if points is not None:
            raise Refused("find: provide at= or points=, not both")
        points, labels = [at], [1]
    if text is not None:
        if not isinstance(text, str) or not text.strip():
            raise Refused("find: text must be a non-empty string")
        return {"text": text.strip()}, text.strip()
    if points is None and box is None:
        raise Refused("find: provide text, at=(x, y), points=[(x, y), ...], or box=(x0, y0, x1, y1)")
    out: dict = {}
    parts_ = []
    if points is not None:
        pts = np.asarray(points, float).reshape(-1, 2) if np.size(points) else np.zeros((0, 2))
        if not len(pts) or not np.all(np.isfinite(pts)):
            raise Refused("find: points must be [(x, y), ...] pixel coordinates")
        labs = [1] * len(pts) if labels is None else [int(v) for v in labels]
        if len(labs) != len(pts) or any(v not in (0, 1) for v in labs):
            raise Refused("find: labels must be 1 (foreground) or 0 (background) per point")
        out["points"] = [(float(x), float(y)) for x, y in pts]
        out["labels"] = labs
        on = [p for p, v in zip(out["points"], labs) if v == 1]
        parts_.append(
            f"at ({on[0][0]:.0f}, {on[0][1]:.0f})"
            if len(pts) == 1
            else f"{len(on)}+/{len(pts) - len(on)}- points"
        )
    if box is not None:
        b = np.asarray(box, float).reshape(-1)
        if b.size != 4 or not np.all(np.isfinite(b)) or b[2] <= b[0] or b[3] <= b[1]:
            raise Refused("find: box must be (x0, y0, x1, y1) with x1 > x0 and y1 > y0")
        out["box"] = tuple(int(round(v)) for v in b)
        parts_.append("box ({}, {})-({}, {})".format(*out["box"]))
    return out, " + ".join(parts_)
