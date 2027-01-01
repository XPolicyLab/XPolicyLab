"""Per-episode vision: segmenting, measuring objects in 3-D, finding the surface under a pixel, and remembering what was measured.

Measuring begins with a single outline; pairing.py looks for that object in the other cameras and solids.py intersects their views.
Outlines keep their picture, so one that comes back from a cell can be used after the robot has moved.
"""

from __future__ import annotations

import itertools
import math
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from typing import Callable

import cv2
import numpy as np

from ..arms.kinematics import advance
from ..arms.workcell import DOJO
from ..calls.arguments import is_number
from ..calls.sight_reports import Located, Outline, OutlineList, PointFix, ViewSet
from ..core.faults import BadRequest
from ..core import spec
from ..core.observation import Frame
from ..core.scene_facts import SIDES
from .cameras import known_camera
from .levels import level_at
from .lookout import Lookout, clear_view, covers_text
from .memory import ObjectMemory, Remembered
from .one_view import GUESSED, measure_from_one
from .openspace import Sighting
from .outline_checks import hidden_sides, surface_on_ray
from .pairing import LEAST_PIXELS, Pairing, colour_distance, is_background, overlap, typical_colour, without_specks
from .picture import Picture, bounding_solid, bounds, box_distance, hidden_shares, pictures_of, ray_into_box, region_of
from .points import picture_pixel, plane_point
from .segmenter import SegmentClient, SegmentError, SegmentUnavailable
from .solids import SolidFit, measure_solid

# words
PRESENT = spec.SAM3_PRESENT  #: an instance is present above the SAM3 publisher's default confidence (0.5)
#: outlines asked for by words: no cap (None: every instance the segmenter returns at or above min_score)
WORDS_MOST = None
SAME_OUTLINE = spec.SAME_OUTLINE_IOU  #: two outlines are one above this IoU (the NMS convention)
KEPT_OUTLINES = 400
LOGGED = 3  #: log only: how many of the best instances go into the run log (never shown to the model, no decision)
# views that disagree
EXPLAINED = spec.MAJORITY  #: an outline the solid explains no more than half of is left out
# the same object again
#: majority rule: an outline shows a remembered object when more than half of it lies on the object's place (a cover share)
AGAIN = spec.MAJORITY
# limits of objects
LARGEST_M = spec.ARM_SPAN_M  #: wider than ARM_SPAN_M: the table, or a mat on it
THIN_SPOT = spec.HEAD_FAR_PIXEL_M  #: narrower than one head pixel at the farthest table corner: a line
# surfaces
TABLE_WORDS = "table"  #: the spec's noun for what the objects stand on
# support
HELD_M = spec.CARRY_REACH_M  #: a held object's box is within the pads' reach and the fingertips of the grasp point
HELD_PAD_PX = spec.ROBOT_PAD_PX  #: the space between the fingers grown by a pixel
SQUEEZE_LAG = spec.GRIP_LEAD  #: a squeezing gripper's reading lags its fingers by the controller's lead
#: the cameras "all" measures with (a listing only: where a place is known they are taken finest first, finest_first)
CAMERAS = ("head", "left_wrist", "right_wrist")


class _Start(SimpleNamespace):
    """The outline a measurement begins with, its picture and label, and any hints given by keyword.

    The hints: text (words that find it), given ((outline, picture) in other cameras, chosen by the
    caller), text_found (cam -> what the words gave), clicks (world points to click at in other cameras), notes, click (the
    pixel the outline was clicked at) and place (a remembered object's solid)."""

    outline: Outline
    picture: Picture
    label: str
    text: str | None
    given: list | None
    text_found: dict
    clicks: list
    notes: list
    click: tuple | None
    place: np.ndarray | None

    def __init__(self, outline: Outline, picture: Picture, label: str, **hints):
        found = dict(text=None, given=None, text_found={}, clicks=[], notes=[], click=None, place=None)
        found.update(hints)
        super().__init__(outline=outline, picture=picture, label=label, **found)

    @property
    def name(self) -> str:  # how reports name the first outline
        return f"Outline#{self.outline.id}"


def _sized(picture: Picture, mask: np.ndarray) -> bool:
    """Not a speck (LEAST_PIXELS), and not background (at least LARGEST_M wide wherever it lies over the table)."""
    return np.count_nonzero(mask) >= LEAST_PIXELS and not is_background(picture.camera, mask)


def _mostly(part: np.ndarray, mask: np.ndarray) -> bool:
    """most of the outline's pixels lie in ``part``."""
    return np.count_nonzero(mask & part) > spec.MAJORITY * np.count_nonzero(mask)


def _by_score(segments) -> list:
    return sorted(segments, key=lambda s: -s.score)


def _at(outline: Outline) -> str:
    return f"at ({outline.centroid[0]:.0f}, {outline.centroid[1]:.0f})"


class Perception:
    table_words = TABLE_WORDS

    def __init__(self, url: str, *, log: Callable[[dict], None] | None = None, client: SegmentClient | None = None):
        self.log = log or (lambda event: None)
        self.client = client or SegmentClient(url)
        try:
            health = self.client.health()
        except SegmentUnavailable as exc:
            raise RuntimeError(f"no answer from SAM3 at {url} ({exc})") from None
        if not health.get("ok"):
            raise RuntimeError(f"SAM3 ({url}) is reachable but not yet ready: {health}")
        self.software, self.rig = None, DOJO
        self.memory, self.lookout = ObjectMemory(self.holding, self.grasp_frame, lambda event: self.log(event)), Lookout(self)
        self._outlines, self._next_outline, self._seen = OrderedDict(), 1, None  #: number -> (outline, picture); (seq, pictures)
        self._pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="sam3")

    def bind(self, software) -> None:
        rig = getattr(software, "rig", None)
        self.software = software
        if rig:
            self.rig = rig

    def close(self) -> None:
        for stop in (lambda: self._pool.shutdown(wait=False), lambda: self.client.close()):  # the threads first, not waited for
            stop()

    # -- robot -------------------------------------------------------------------------------------
    @property
    def frame(self) -> Frame | None:
        return getattr(self.software, "snap", None)

    @property
    def _operator(self):
        return getattr(self.software, "operator", None)

    def holding(self, arm: str) -> bool:
        operator = self._operator
        held = False if operator is None else operator.holding(arm)
        return bool(held)

    #: (arm) -> the grasp pose of that arm in the latest frame (np.ndarray)
    grasp_frame = lambda self, arm: _grasp_pose(self.frame.arms[arm], self.rig)  # noqa: E731

    def grasped(self, pose, hand: str, pick: int | None = None) -> None:
        self.memory.grasped(pose, hand, pick)

    def released(self, pose, hand: str) -> None:
        """The hand let go at that grasp pose (ObjectMemory.released)."""
        memory = self.memory
        memory.released(pose, hand)

    # -- pictures ----------------------------------------------------------------------------------
    def pictures(self) -> dict[str, Picture]:
        """Latest observation's pictures, rebuilt only when a new observation arrives so the robot masks are rendered once."""
        frame = self.frame
        seq, kept = self._seen or (None, None)
        if kept is None or seq != frame.seq:
            # a new observation: draw its pictures (and the robot in them) afresh
            openings = self.openings(frame)
            kept = pictures_of(frame, openings)
            self._watch_held(kept)
            self._seen = frame.seq, kept
        return kept

    def picture(self, cam: str) -> Picture:
        for found in self._in_order([cam]):
            return found
        raise BadRequest(f"the latest observation carries no {cam} picture")

    def _in_order(self, cams, place=None) -> list[Picture]:
        pictures = self.pictures()
        present = [pictures[c] for c in cams if c in pictures]
        return present if place is None else finest_first(present, place)

    def openings(self, frame: Frame) -> dict[str, float] | None:
        """Opening to draw for each gripper that is squeezing, its reading advanced by SQUEEZE_LAG (capped at 1), or None if no gripper squeezes."""
        operator = self._operator
        if operator is None:
            return None
        squeezing = [arm for arm in SIDES if operator.squeezing(arm)]
        drawn = {}
        for arm in squeezing:
            drawn[arm] = min(1.0, float(frame.arms_in_pictures[arm].gripper) + SQUEEZE_LAG)
        return drawn if drawn else None

    def _held_in(self, picture: Picture, arm: str) -> np.ndarray:
        """Mask of the held object in the holding arm's wrist picture: the segmenter's answer to a click at the grasp point if it
        gives one, otherwise the hull between the fingers, grown by HELD_PAD_PX."""
        camera, state = picture.camera, picture.arms.get(arm)
        region, how = np.zeros((camera.height, camera.width), np.uint8), "fingers"
        if state is None:
            return region > 0
        between = np.zeros_like(region)
        rows, columns = np.nonzero(picture.fingers(arm))
        if len(columns) >= 3:
            cv2.fillConvexPoly(between, cv2.convexHull(np.stack([columns, rows], axis=1).astype(np.int32)), 1)
        outlined = self._outline_at(picture, camera.pixel(_grasp_pose(state, self.rig)[:3, 3]), between > 0)
        if outlined is not None:
            region, how = outlined.astype(np.uint8), "sam3"
        else:
            region = between
        if HELD_PAD_PX:
            region = cv2.dilate(region, np.ones((2 * HELD_PAD_PX + 1,) * 2, np.uint8))
        self.log({"kind": "held", "cam": picture.cam, "by": how, "share": round(float((region > 0).mean()), 3)})
        return region > 0

    def _outline_at(self, picture: Picture, pixel, between: np.ndarray) -> np.ndarray | None:
        """Of the outlines a click at the grasp pixel gives that contain it, the one overlapping the fingers' hull most."""
        if pixel is None:
            return None
        try:
            segments = self.segment(picture, points=[pixel])
        except BadRequest:
            return None
        at = picture.nearest(pixel)
        fitting = [s for s in segments if s.mask[at]]
        return max(fitting, key=lambda s: (overlap(np.asarray(s.mask, bool), between), s.score)).mask if fitting else None

    # -- outlines ----------------------------------------------------------------------------------
    def segment(self, picture: Picture, **prompt) -> list:
        begin = time.monotonic()
        if prompt.get("points"):  # a pixel may lie half a pixel past the edge; the service takes only 0..size-1
            prompt["points"] = _within(picture.camera, prompt["points"])
        found = self._ask(picture.image, prompt)
        top = _best_logged(found)
        self.log(_sam3_event(picture.cam, prompt, found, round(time.monotonic() - begin, 3), top))
        return found

    def _ask(self, image, prompt: dict) -> list:
        """The segmenter's reply, its failures turned into BadRequest."""
        try:
            return self.client.segment(image, **prompt)
        except SegmentUnavailable as exc:
            raise BadRequest(f"SAM3 did not answer this time ({exc}); retry shortly") from None
        except SegmentError as exc:
            raise BadRequest(f"the request was rejected by SAM3: {exc}") from None

    def _segment_all(self, pictures: list[Picture], **prompt) -> dict[str, list]:
        submit = partial(self._pool.submit, self.segment, **prompt)
        futures = list(map(submit, pictures))
        return dict(zip((p.cam for p in pictures), map(Future.result, futures)))

    def register(self, picture: Picture, pixels: np.ndarray, label: str, score: float, prompt: dict) -> Outline:
        area, share, sure, box, middle = _outline_facts(pixels, picture, score)
        number = self._next_outline
        self._next_outline = number + 1
        made = Outline(number, picture.cam, label, sure, pixels, box, middle, area, seq=picture.seq, robot_share=share, prompt=prompt)
        self._keep(made, picture)
        return made

    def outline(self, cam: str, query=None, *, box=None) -> OutlineList:
        prompt, label = _prompt(query, box)
        picture = self.picture(cam)
        chosen = _distinct(self.segment(picture, **prompt), "text" in prompt)
        return OutlineList(self.register(picture, s.mask.astype(bool), label, s.score, dict(prompt)) for s in chosen)

    def known_outline(self, outline) -> tuple[Outline, Picture]:
        """Look up the stored outline (and its picture) for an Outline handed back by a cell; edited pixels from the cell replace
        the stored ones if they have the same shape."""
        number = getattr(outline, "id", None)
        if number in self._outlines:  # on record first; only then are the cell's pixels read
            known, picture = self._outlines[number]
            return _edited(known, getattr(outline, "pixels", None)), picture
        raise BadRequest(f"no Outline#{getattr(outline, 'id', '?')} is on record: either it expired or outline never made it")

    # -- measuring ---------------------------------------------------------------------------------
    def locate(self, target, *, cams="all") -> Located:
        allowed, begin = _camera_list(cams), time.monotonic()
        again = isinstance(target, Located)
        located = (self._locate_again if again else self._locate_new)(target, allowed)
        event = {"kind": "measure", "target": _described(target)}
        event.update((key, getattr(located, name)) for key, name in _LOGGED_FIELDS)
        event["s"] = round(time.monotonic() - begin, 3)
        self.log(event)
        return located

    def located(self) -> list[Located]:
        ordered = sorted(self.memory.objects.items())
        return [known.located for _, known in ordered]

    def known(self) -> list[Located]:
        """known_objects: copies of the latest measurements (their lists and dicts too, so the memory's stay as they are), each
        with its age in steps, the hands that carried it since (the memory's close and let-go records) and the hand holding it."""
        now = None if self.frame is None else self.frame.step
        out = []
        for number, known in sorted(self.memory.objects.items()):
            located = known.located
            ago = None if now is None or located.step is None else int(now) - int(located.step)
            moved = self.memory.moved_m(number)
            out.append(replace(located, steps_ago=ago, carried_since=tuple(known.set_down_by), in_hand=self.memory.carrier(number),
                               moved_mm=None if moved is None else round(1000.0 * moved, 1),
                               views=list(located.views), candidates=list(located.candidates), masks=ViewSet(located.masks),
                               notes=list(located.notes), frame_ids=dict(located.frame_ids), explained=dict(located.explained)))
        return out

    def _start(self, target, allowed: list[str]) -> _Start | Located:
        if isinstance(target, str):
            return self._start_from_words(target, allowed)
        if isinstance(target, Outline):
            return self._start_from_outlines([target])
        if isinstance(target, (tuple, list)) and target:
            if len(target) == 2 and isinstance(target[0], str):
                return self._start_from_pixel(known_camera(target[0]), target[1])
            if all(isinstance(t, Outline) for t in target):
                return self._start_from_outlines(target, chosen=True)
        raise BadRequest("locate: what to measure - words ('red cup'), an Outline, a pixel (cam, (x, y)), a Located measured earlier, "
                         "or a list [m1, m2] of Outlines of one object seen by different cameras")

    def _start_from_outlines(self, outlines, *, chosen: bool = False) -> _Start:
        pairs = [self.known_outline(o) for o in outlines]
        if len({o.cam for o, _ in pairs}) != len(pairs):
            raise BadRequest("locate: the Outlines must all show one object, with no camera used twice")
        first, picture = pairs[0]
        return _Start(first, picture, first.label, text=first.prompt.get("text"), given=pairs[1:] if chosen else None,
                      click=_clicked_at(first.prompt))

    def _start_from_words(self, text: str, allowed: list[str], near: np.ndarray | None = None, me: int | None = None):
        text = text.strip()
        if not text:
            raise BadRequest("locate: give the object's name in words, for example 'red cup'")
        present = self._in_order(allowed)
        if not present:
            raise BadRequest("the latest observation has no picture from any of those cameras")
        answers = self._segment_all(present, text=text, min_score=0.0, max_masks=WORDS_MOST)
        instances = {p.cam: found for p in present if (found := self._instances(p, answers[p.cam]))}
        if not instances:
            return self._nothing_for_words(text, present, answers)
        # the head sees the whole table: start there when it shows the object, else in the best-scoring camera
        cam = "head" if "head" in instances else max(instances, key=lambda c: instances[c][0][1])
        picture = self.pictures()[cam]
        outlines = [self.register(picture, mask, text, score, {"text": text}) for mask, score in instances[cam]]
        chosen = outlines[0]
        pixel = picture.camera.pixel(near) if near is not None else None
        if pixel is not None:
            chosen = self._nearest_unclaimed(picture, outlines, pixel, text, me)
            if isinstance(chosen, Located):
                return chosen
        others = [o for o in outlines if o is not chosen]  # every other instance, with its score
        notes = []
        if others:
            listed = ", ".join(f"Outline#{o.id} {_at(o)} score {o.score:.2f}" for o in others)
            notes.append(f"Outline#{chosen.id} (score {chosen.score:.2f}) is the one measured; {cam} also outlines '{text}': {listed}"
                         " - pass one of those Outlines to measure that object instead")
        return _Start(chosen, picture, text, text=text, text_found={c: a for c, a in answers.items() if c != cam}, notes=notes)

    def _nothing_for_words(self, text, present, answers) -> Located:
        weak = []
        for picture in present:
            for segment in _by_score(answers[picture.cam])[:2]:
                mask = without_specks(segment.mask)
                if np.count_nonzero(mask) >= LEAST_PIXELS:
                    outline = self.register(picture, mask, text, segment.score, {"text": text})
                    weak.append(f"{picture.cam} has Outline#{outline.id} scoring {outline.score:.2f} {_at(outline)}")
        why = (f"no '{text}' scores above {PRESENT:g} (SAM3's default presence cut) in {', '.join(p.cam for p in present)}"
               + (" (the best scores are listed below)" if weak else ""))
        return Located(0, text, False, candidates=weak, why_missing=why, notes=[
            "SAM3 goes by looks, not by names: say its colour and shape, or give a pixel on it: robot.outline(cam, (x, y))"])

    def _nearest_unclaimed(self, picture, outlines, pixel, text, me) -> Outline | Located:
        """Closest outline to ``pixel`` not already owned by another remembered object, else a not-found Located naming the owners."""
        order = sorted(outlines, key=lambda o: math.hypot(o.centroid[0] - pixel[0], o.centroid[1] - pixel[1]))
        owners = []
        for outline in order:  # the first whose look-up finds no other remembered object
            pixels = without_specks(outline.pixels)
            known = self._recognise(picture, pixels, typical_colour(picture.lab, pixels, picture.blind))
            if known is None or known.located.id == me:
                return outline
            owners.append(known.located.id)
        taken = ", ".join(f"Outline#{o.id} (Located#{n})" for o, n in zip(order, owners))
        return Located(0, text, False, why_missing=f"in {picture.cam}, each outline of '{text}' already belongs to a measured object: {taken}",
                       notes=["pass one of those Outlines to measure that object instead"])

    @staticmethod
    def _instances(picture: Picture, segments) -> list[tuple[np.ndarray, float]]:
        """From the segmenter's reply to words: confident, non-overlapping, object-sized outlines not mostly on the robot, highest
        score first."""
        kept: list[tuple[np.ndarray, float]] = []
        masks = ((without_specks(s.mask), s.score) for s in itertools.takewhile(_present, _by_score(segments)))
        for mask, score in masks:
            # an outline mostly on the robot shows the robot, whatever its score
            if _sized(picture, mask) and _apart(mask, [k for k, _ in kept]) and not _mostly(picture.robot, mask):
                kept.append((mask, float(score)))
        return kept[:WORDS_MOST]

    def _start_from_pixel(self, cam: str, xy) -> _Start | Located:
        picture = self.picture(cam)
        x, y = picture_pixel(xy, picture.camera)
        label, at = f"at ({x:.0f}, {y:.0f})", (int(round(y)), int(round(x)))
        found = [(without_specks(s.mask), float(s.score), s) for s in self.segment(picture, points=[(x, y)])]
        found = [f for f in found if _sized(picture, f[0]) and f[2].mask[at]]
        if not found:
            why = self._covered(picture, (x, y)) or f"in {cam}, SAM3 sees only table or nothing {label}"
            return Located(0, label, False, why_missing=why)
        mask, score, _ = max(found, key=lambda f: f[1])
        outline = self.register(picture, mask, label, score, {"points": [(x, y)], "labels": [1]})
        return _Start(outline, picture, label, click=(x, y))

    @staticmethod
    def _covered(picture: Picture, xy) -> str | None:
        return Lookout.covered_pixel(picture, xy)

    def _unmeasurable(self, start: _Start, mask: np.ndarray) -> tuple[str, bool] | None:
        """(why an outline cannot be measured, whether an arm covering it may be named instead)."""
        picture, name = start.picture, start.name
        area = int(np.count_nonzero(mask))
        if area < LEAST_PIXELS:
            return f"{name} has too few pixels for a measurement", True
        if picture.held is not None and _mostly(picture.held, mask):
            arm = picture.cam.removesuffix("_wrist")
            return (f"too close to the {arm} wrist camera to measure: {name} is in that gripper. "
                    "Measure it in the head camera, or infer its place from the gripper."), False
        if _mostly(picture.robot, mask):
            return f"{name} shows mostly robot (arm or gripper), not an object", True
        return None

    def _sighting(self, picture: Picture, mask: np.ndarray) -> Sighting:
        table = self.rig.table_x, self.rig.table_y
        return Sighting(picture.cam, picture.camera, mask, robot=picture.blind, table=table)

    def _measure(self, start: _Start, allowed: list[str], *, prior: Remembered | None = None,
                 remember: bool = True) -> tuple[Located, SolidFit | None, list[Sighting]]:
        picture, mask = start.picture, without_specks(start.outline.pixels)
        fault = self._unmeasurable(start, mask)
        if fault is not None:
            return self._not_found(start, prior, fault[0], covered=fault[1]), None, []
        first = self._sighting(picture, mask)
        colour = typical_colour(picture.lab, mask, picture.blind)
        notes = list(start.notes)
        if picture.seq != self.frame.seq:
            notes.append(f"{start.name} was outlined in an older picture: outline the object again if it may have moved")
        used = {picture.cam: (start.outline, first)}
        if start.given is None:
            self._pair(start, allowed, first, colour, used, notes)
        else:
            used.update({o.cam: (o, self._sighting(p, without_specks(o.pixels))) for o, p in start.given})
        height, floor = (None if prior is None else prior.height), self.rig.table_z
        if height is not None and prior.held_by is None and not prior.set_down and start.clicks:
            floor = prior.bottom  # found where it was: still on the same support
        fit, sightings = self._solve([s for _, s in used.values()], height, floor, notes, None if prior is None else prior.located.id)
        if not fit.ok:
            why = fit.notes[-1] if fit.notes else "the outlines contradict each other: no solid shape fits them all"
            return self._not_found(start, prior, why), fit, sightings
        outlines = {s.cam: used[s.cam][0] for s in sightings}
        return self._report(start, fit, sightings, outlines, colour, prior, notes, remember, floor), fit, sightings

    def _pair(self, start: _Start, allowed, first: Sighting, colour, used: dict, notes: list[str]) -> None:
        """Adds to ``used`` the object's outline in each further allowed camera where pairing finds one, finest view first."""
        pictures = self.pictures()
        allowed = [p.cam for p in finest_first([pictures[c] for c in allowed if c in pictures], _on_floor(first, self.rig.table_z))]
        pairing = Pairing(self.segment, first, colour, text=start.text, floor=self.rig.table_z, text_min_score=0.0,
                          most=WORDS_MOST)
        for cam in allowed:
            other = pictures.get(cam)
            if cam in used or other is None:
                continue
            match = pairing.find_in(other, text_found=start.text_found.get(cam), clicks=start.clicks)
            if match is not None:
                prompt = {"same as": start.name, "by": match.how}
                used[cam] = self.register(other, match.mask, start.label, match.score, prompt), self._sighting(other, match.mask)
                note = pairing.note(cam)
                if note is not None:
                    notes.append(f"paired {note}")

    def _supports(self, me: int | None) -> Callable:
        """xy -> the tops of remembered objects still where they were measured whose box holds xy (for stacking), and of what a hand
        carries its own bottom there: it does not stand on the table."""
        carried = me is not None and me in self.memory.objects and self.memory.carrier(me) is not None

        def under(xy) -> list[float]:
            tops = [float(self.memory.solid_now(me)[:, 2].min())] if carried else []
            for known in self.memory.objects.values():
                it = known.located
                moved = known.held_by is not None or known.set_down or self.memory.in_any_hand(it.id)
                if it.id == me or not it.found or it.top is None or moved:
                    continue
                if box_distance((float(xy[0]), float(xy[1]), it.center_xyz[2]), it.center_xyz, it.size, known.yaw) <= 0.0:
                    tops.append(float(it.top))
            return tops
        return under

    def _solve(self, sightings: list[Sighting], height, floor, notes: list[str], me: int | None = None
               ) -> tuple[SolidFit, list[Sighting]]:
        if len(sightings) < 2:
            return measure_from_one(sightings[0], floor, height=height), sightings[:1]
        fit, sightings = self._several(sightings, notes, self._supports(me))
        if not fit.ok:
            first, *others = (s.cam for s in sightings)
            notes.append(f"the {', '.join(others)} outline disagrees with the {first} outline, so only {first} was used for the measurement")
            fit, sightings = measure_from_one(sightings[0], floor, height=height), sightings[:1]
        return fit, sightings

    def _several(self, sightings: list[Sighting], notes: list[str], supports: Callable) -> tuple[SolidFit, list[Sighting]]:
        """measure_solid, again without the further outline it explains least as long as that is no more than EXPLAINED and three
        or more are left."""
        fit = measure_solid(sightings, self.rig.table_z, supports=supports)
        while (worst := _least_explained(fit, sightings)) is not None:
            notes.append(f"left out the {worst.cam} outline: the solid explains only {fit.explained.get(worst.cam, 0.0):.2f} of it")
            sightings = [s for s in sightings if s is not worst]
            fit = measure_solid(sightings, self.rig.table_z, supports=supports)
        return fit, sightings

    def _not_found(self, start: _Start, prior: Remembered | None, why: str, *, covered: bool = True) -> Located:
        if covered:
            why = self._with_cover(start, why)
        number = prior.located.id if prior is not None else 0
        shown = {start.picture.cam: start.outline}
        return Located(number, start.label, False, why_missing=why, notes=list(start.notes), masks=shown, seq=self.frame.seq,
                       step=self.frame.step)

    def _with_cover(self, start: _Start, why: str) -> str:
        """``why``, or what covers the clicked pixel instead, or ``why`` followed by the arms in front of a remembered place."""
        if start.click is not None:
            return self._covered(start.picture, start.click) or why
        return why if start.place is None else why + self._arm_there(CAMERAS, start.place)

    def _arm_there(self, cams, place, then: str = "", otherwise: str = "") -> str:
        """' - in the head picture the left arm is in front of N% of that place: take the left arm out of the head camera's
        view before measuring again<then>', when an arm hides it."""
        pairs = [] if place is None else self.lookout.covering(self._in_order(cams, np.asarray(place, float).reshape(-1, 3).mean(axis=0)), place)
        if not pairs:
            return otherwise
        over = "; ".join(covers_text(arm, cam, f"{percent:.0f}% of that place") for arm, cam, percent in pairs)
        return f" - {over}: {clear_view([(arm, cam) for arm, cam, _ in pairs])}{then}"

    # -- reporting a measurement ---------------------------------------------------------------------
    def _report(self, start: _Start, fit: SolidFit, sightings, outlines, colour, prior: Remembered | None, notes: list[str],
                remember: bool, floor: float) -> Located:
        frame, first = self.frame, outlines[start.picture.cam]
        known_height = prior is not None and prior.height is not None
        known = prior if prior is not None else self._recognise(start.picture, first.pixels, colour)
        located = Located(
            0 if known is None else known.located.id, start.label, True, _rounded(fit.center), round(float(fit.top), 4), _rounded(fit.size),
            None if fit.round else round(float(fit.grip_yaw), 1), views=list(fit.views), err_mm=_rounded_error(fit.err_mm), masks=outlines,
            top_err_mm=_rounded_error(fit.top_err_mm),
            top_clear=None if getattr(fit, "top_clear", None) is None else round(float(fit.top_clear), 4), shape_mm=round(float(getattr(fit, "shape_mm", 0.0) or 0.0), 1), edge_mm=_rounded_error(fit.edge_mm),
            seq=frame.seq, round=fit.round, notes=notes, step=frame.step,
            explained={} if fit.single else {c: round(float(fit.explained.get(c, 0.0)), 2) for c in fit.views})
        located.on, located.on_z, held_by = self._support(fit, located.id)
        located.seen = self._view_shares(sightings, fit, located)
        warnings, advised = self._one_view_doubts(fit, located, held_by, known_height) if fit.single else \
            self._several_view_doubts(fit)
        warnings += self._size_doubts(sightings, fit)
        if held_by is not None:
            warnings.insert(0, f"held in the {held_by} gripper, partly behind its fingers")
        else:
            hidden, more = self._hidden(sightings, fit, advised)
            warnings += hidden
            notes += more
        located.warning = "; ".join(warnings) or None
        notes += self._shape_notes(fit) + self._moved_notes(located, prior)
        if not remember:
            return located
        if located.id == 0:
            located.id = self.memory.new_number()
        words = None if known is None else known.text
        if start.text is None and words is not None:
            located.label = known.located.label  # keep the words over a pixel label
        bottom = float(fit.bottom)
        height = float(fit.top - fit.bottom) if not fit.single else prior.height if known_height else None
        solid = bounding_solid(located.center_xyz, located.size, fit.yaw, fit.round, bottom, located.top)
        self.memory.remember(Remembered(located, start.text or words, solid, bottom, height, colour, float(fit.yaw or 0.0), held_by))
        return located

    def _view_shares(self, sightings, fit: SolidFit, located: Located) -> dict[str, dict[str, float]]:
        """Per view, how much of its bounding solid the picture shows and what hides the rest (picture.hidden_shares).  Other
        objects count when they were measured in the same pictures and are nearer the camera."""
        if located.center_xyz is None or located.size is None:
            return {}
        bottom = float(fit.bottom) if fit.bottom is not None else float(located.top) - float(located.size[2])
        solid = bounding_solid(located.center_xyz, located.size, fit.yaw, fit.round, bottom, located.top)
        middle = np.asarray(located.center_xyz, float)
        others = [k for number, k in self.memory.objects.items() if number != located.id and k.held_by is None
                  and k.located.step == located.step and k.located.center_xyz is not None]
        out = {}
        for s in sightings:
            near = float(np.linalg.norm(middle - s.camera.position))
            nearer = [k.solid for k in others if float(np.linalg.norm(np.asarray(k.located.center_xyz) - s.camera.position)) < near]
            out[s.cam] = hidden_shares(s.camera, solid, s.robot, nearer)
        return out

    def _one_view_doubts(self, fit: SolidFit, located: Located, held_by, known_height: bool) -> tuple[list[str], bool]:
        """(warnings, whether they say where to look from)."""
        cam = fit.views[0]
        blocker = self.lookout.hiding_from_head(located.center_xyz, located.size) if cam != "head" else None
        if known_height:
            return [f"1 view ({cam}): reusing the height measured before"], False
        heights = sorted(fit.heights) if fit.heights else [fit.size[2], fit.size[2]]
        # the isotropic prior's height and the other prior's, both raw
        guess = (f"1 view ({cam}): height guessed {1000 * fit.size[2]:.0f} mm (as tall as wide; read as deep as wide along the view it would be "
                 f"{1000 * (heights[1] if heights[0] == fit.size[2] else heights[0]):.0f} mm)")
        cause = f"the head camera cannot see it past the {blocker} arm; " if blocker is not None else ""
        return [f"{guess} - {cause}{self.lookout.advice(fit, held_by)}"], True

    @staticmethod
    def _several_view_doubts(fit: SolidFit) -> tuple[list[str], bool]:
        worst = min(fit.explained.get(c, 0.0) for c in fit.views)
        if worst < EXPLAINED:  # the solid explains less than half of an outline it kept (two views: none to leave out)
            return [f"the outlines may show different objects: only {100 * worst:.0f}% of one is explained by the shape; "
                    "to see them side by side, robot.view('all', outlines=[thing], tile=True)"], False
        return [], False

    @staticmethod
    def _shape_notes(fit: SolidFit) -> list[str]:
        return [n for n in fit.notes if n != GUESSED]

    @staticmethod
    def _size_doubts(sightings, fit: SolidFit) -> list[str]:
        """Each of its two edges is read to half a pixel: an object no wider than a pixel is there too small to measure."""
        pixel = min(s.mm_per_pixel(fit.center) for s in sightings)
        if 1000.0 * fit.size[1] > pixel:
            return []
        return [f"too small to measure: {1000 * fit.size[1]:.0f} mm wide, read to ±{pixel:.0f} mm"]

    @staticmethod
    def _moved_notes(located: Located, prior: Remembered | None) -> list[str]:
        """how far it is from the earlier measurement, always; flagged beyond the two measurements' errors together."""
        before = prior.located if prior is not None else None
        if before is None or not before.found or before.center_xyz is None:
            return []
        moved = math.dist(located.center_xyz[:2], before.center_xyz[:2])
        errors = [e for e in (located.err_mm, before.err_mm) if e is not None]
        beyond = len(errors) == 2 and 1000.0 * moved > sum(errors)
        what = "since the measurement before" if prior.height is not None else "from the spot the one-camera result gave before"
        text = f"{1000 * moved:.0f} mm {what}"
        return [f"moved {text} (more than the two measurements' errors, {sum(errors):.0f} mm)" if beyond else text]

    def _recognise(self, picture: Picture, pixels: np.ndarray, colour) -> Remembered | None:
        """The remembered object whose place overlaps the outline most, when most of the outline lies on that place; colour
        only breaks ties."""
        chosen, rank = None, None
        for number, known in self.memory.objects.items():
            region = self._place_shown(picture, number)
            if region is not None and _mostly(region, pixels):
                here = _likeness(region, pixels, colour_distance(known.colour, colour))
                if chosen is None or here > rank:
                    chosen, rank = known, here
        return chosen

    def _place_shown(self, picture: Picture, number: int) -> np.ndarray | None:
        """Where a remembered object's place covers the picture, when most of the place is in it."""
        region, share = region_of(picture.camera, self.memory.solid_now(number))
        return None if region is None or share <= spec.MAJORITY else region

    def _support(self, fit: SolidFit, me: int) -> tuple[str, float | None, str | None]:
        """(support text, support height, holding arm) for a fit.

        A hand that carries it holds it; a new one is held when a holding hand's grasp point is within CARRY_REACH_M (the pads' reach and
        the fingertips) of its box.  Else it rests on the table or the remembered top nearest its bottom, the gap printed.
        """
        carrier = self.memory.carrier(me) if me else None
        for arm in ([carrier] if carrier else []) + [a for a in self.rig.arms if a != carrier]:
            if self.holding(arm) and (arm == carrier or box_distance(self.grasp_frame(arm)[:3, 3], fit.center, fit.size, fit.yaw) <= HELD_M):
                return f"held by {arm}", None, arm
        bottom = float(fit.bottom)
        candidates = [("table", self.rig.table_z)]
        for known in self.memory.objects.values():
            if self._under(known, fit, me):
                candidates.append((f"Located#{known.located.id}", float(known.located.top)))
        name, z = min(candidates, key=lambda c: (abs(bottom - c[1]), c[1]))
        gap = 1000.0 * (bottom - z)
        return f"{name} (bottom {gap:+.0f} mm)", round(z, 4), None

    def _under(self, known: Remembered, fit: SolidFit, me: int) -> bool:
        """True for an undisturbed remembered object whose footprint contains the fit's centre."""
        it = known.located
        elsewhere = known.held_by is not None or known.set_down or self.memory.in_any_hand(it.id)  # not where it was measured
        if it.id == me or not it.found or it.top is None or elsewhere:
            return False
        point = (fit.center[0], fit.center[1], it.center_xyz[2])
        return box_distance(point, it.center_xyz, it.size, known.yaw) <= 0.0

    def _hidden(self, sightings, fit: SolidFit, advised: bool) -> tuple[list[str], list[str]]:
        """Returns (warnings, notes) about sides no camera can see beyond.  ``advised`` means the warnings already carry a
        where-to-look hint.

        Each side's reach is reported when at least a pixel there; a warning when it exceeds the measurement's own error,
        else a note.  A side no picture shows past (Hidden.unbounded) has no reach to report: a warning that it may go on
        past the picture edge, how far unknown.
        """
        pictures = self.pictures()
        center = np.asarray(fit.center, float)
        pixel = min((s.mm_per_pixel(center) for s in sightings), default=0.0) / 1000.0
        error = (fit.err_mm or 0.0) / 1000.0
        sides: dict[str, tuple[float, list[str], list[tuple[str, str]], bool]] = {}  # side -> (reach, reasons, (arm, camera)s, unbounded)
        for hidden in hidden_sides(sightings, fit):
            if hidden.unbounded or not hidden.reach < pixel:
                blockers = {cam: _arm_in(self.lookout, pictures, cam, hidden.points) for cam, why in hidden.why.items() if why == "robot"}
                reasons = [_REASONS[why].format(cam=cam, what=f"{blockers.get(cam)} arm" if blockers.get(cam) else "robot")
                           for cam, why in hidden.why.items() if why in _REASONS]
                if reasons:
                    _merge_side(sides, hidden, reasons, [(arm, cam) for cam, arm in blockers.items() if arm])
        bounded, edges = _side_texts(sides)
        notes = [text for text, reach, _ in bounded if reach <= error]
        far = [(text, those) for text, reach, those in bounded if reach > error]
        if not far and not edges:
            return [], notes
        return [_hidden_warning(far, edges, error, _cure(self.lookout, far + edges, advised, fit))], notes

    # -- measuring a remembered object again -----------------------------------------------------------
    def _locate_again(self, located: Located, allowed: list[str]) -> Located:
        number = located.id
        known = self.memory.objects.get(number)
        if known is None:
            raise BadRequest(f"Located#{number}: no such Located was measured in this episode; words, an Outline or a pixel can start a new measurement")
        solid = self.memory.solid_now(number)
        place = None if self.memory.carrier(number) is not None else solid  # (a held one is in the fingers)
        middle, present = solid.mean(axis=0), self._in_order(allowed)
        answers = self._segment_all(present, text=known.text, min_score=0.0, max_masks=WORDS_MOST) if known.text else {}
        found = self._found_there(known, solid, middle, present, answers)
        if found is not None:
            picture, mask, score = found
            outline = self.register(picture, mask, known.located.label, score, {"again": f"Located#{number}"})
            start = _Start(outline, picture, known.located.label, text=known.text, clicks=[middle], place=place,
                           text_found={c: a for c, a in answers.items() if c != picture.cam})
            return self._measure(start, allowed, prior=known)[0]
        there = "where the gripper released it" if known.set_down else "at its most recent measured position"
        if known.text:
            return self._nearest_by_words(known, allowed, middle, place, there)
        why = f"no outline shows up {there} any more; it may have moved" + self._arm_there(
            allowed, place, ", or search the pictures for it again", ": search the pictures for it again")
        return Located(number, known.located.label, False, why_missing=why, seq=self.frame.seq, step=self.frame.step)

    def _nearest_by_words(self, known: Remembered, allowed, middle, place, there: str) -> Located:
        number = known.located.id
        start = self._start_from_words(known.text, allowed, near=middle, me=number)
        if isinstance(start, Located):
            start.id = number
            start.why_missing = f"not {there if known.set_down else 'where it was'}, and {start.why_missing}" + self._arm_there(
                allowed, place)
            return start
        start.notes.insert(0, f"missing {there}; the closest '{known.text}' to that place was measured instead")
        return self._measure(start, allowed, prior=known)[0]

    def _found_there(self, known: Remembered, solid, middle, present, answers) -> tuple[Picture, np.ndarray, float] | None:
        """(picture, mask, score) of the best outline at the remembered object's expected place, or None.

        An outline counts when most of it, or most of the object's place, lies on the other.  It is ranked by its overlap with
        the place (IoU); a one-camera measurement's place is a guess, so for one the cover times the segmenter's score ranks it.
        The camera with the best rank wins, the finer view at the object on a tie.
        """
        best: dict[str, tuple[float, float, np.ndarray, float]] = {}  # cam -> (rank, -mm per pixel, mask, score)
        for picture in present:
            region, share = region_of(picture.camera, solid)
            if region is None or share <= spec.MAJORITY:
                continue
            fine = -1000.0 * spec.pixel_size(float(np.linalg.norm(middle - picture.camera.position)), picture.camera.focal)
            for mask, score in self._outlines_near(picture, region, middle, answers):
                cover = _cover(mask, region)
                if not cover > AGAIN:
                    continue
                rank = overlap(mask, region) if known.height is not None else cover * score
                if rank > (best[picture.cam][0] if picture.cam in best else -1.0):
                    best[picture.cam] = rank, fine, mask, score
        if not best:
            return None
        cam = max(best, key=lambda c: best[c][:2])
        return self.pictures()[cam], best[cam][2], best[cam][3]

    def _outlines_near(self, picture: Picture, region, middle, answers):
        """(outline, score) of what the words gave and of a click at the place."""
        segments = list(answers.get(picture.cam, []))
        click = _click_on(picture, region, middle)
        if click is not None:
            segments += self.segment(picture, points=[click])
        for segment in segments:
            mask = without_specks(segment.mask)
            in_gripper = picture.held is not None and _mostly(picture.held, mask)
            if _sized(picture, mask) and not in_gripper:
                yield mask, float(segment.score)

    # -- the surface under a pixel -----------------------------------------------------------------------
    def surface_point(self, cam: str, xy) -> PointFix:
        """Tries in turn: the table top if the pixel shows bare table, a level surface matched in other cameras, the ray's entry
        into the object outlined at the pixel, and finally the table top.  If both the matched surface and the object entry
        exist, the second is listed too and a gap beyond a pixel warns."""
        picture = self.picture(cam)
        top = self.rig.table_z
        xy = picture_pixel(xy, picture.camera)
        level = level_at(self.pictures(), cam, xy, floor=top)
        if self._shows_table(picture, xy) and _not_above(level.point, picture.camera, top):
            return plane_point(picture.camera, xy, top, "the table top, which is what the pixel shows", table_z=top)
        on_object, why = self._point_on_object(picture, xy)
        if level.point is not None:
            return _matched(level, cam, xy, picture.camera, on_object)
        if on_object is None:
            on_object = plane_point(picture.camera, xy, top, "the table top", table_z=top)
            on_object._add_warning(f"{why}: table top assumed. For a point on an object, pass on= its height, or on=(cam2, (x2, y2)) for a second view.")
        return on_object

    def _shows_table(self, picture: Picture, xy) -> bool:
        """The pixel is on the best-scoring 'table' outline, within the table's own rectangle, clear of the robot."""
        table = picture.bare_table if picture.bare_table is not None else self._outline_table(picture)
        if table is None:
            return False
        at = picture.nearest(xy)
        return bool(table[at]) and not picture.blind[at]

    def _outline_table(self, picture: Picture) -> np.ndarray | None:
        """The best 'table' outline within the table's rectangle, kept with the picture (None: the segmenter failed)."""
        try:
            found = self.segment(picture, text=self.table_words, min_score=0.0, max_masks=WORDS_MOST)
        except BadRequest:
            return None
        if found:
            picture.bare_table = np.asarray(max(found, key=lambda s: s.score).mask, bool) & self._table_region(picture)
        else:
            picture.bare_table = np.zeros((picture.camera.height, picture.camera.width), bool)
        return picture.bare_table

    def _table_region(self, picture: Picture) -> np.ndarray:
        """Where the table top's rectangle appears in the picture."""
        (x0, x1), (y0, y1), z = self.rig.table_x, self.rig.table_y, self.rig.table_z
        corners = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], float)
        region, _ = region_of(picture.camera, corners)
        return np.ones((picture.camera.height, picture.camera.width), bool) if region is None else region

    def _point_on_object(self, picture: Picture, xy) -> tuple[PointFix | None, str]:
        """(PointFix at the ray's entry into the object segmented at this pixel, '') or (None, reason)."""
        start = self._start_from_pixel(picture.cam, xy)
        if isinstance(start, Located):
            return None, "nothing is outlined there"
        located, fit, sightings = self._measure(start, list(CAMERAS), remember=False)
        why = _not_one_object(located, fit)
        if why is None:
            point = self._entry(picture.camera, xy, fit, sightings)
            if point is not None:
                return _entry_fix(picture, xy, point, located, start.outline.label), ""
            why = "the measured object is not on this pixel's ray"
        return None, why

    def _entry(self, camera, xy, fit: SolidFit, sightings: list[Sighting]) -> np.ndarray | None:
        """Where the pixel's ray enters what the outlines leave open (two views or more), else the fit's box."""
        found = surface_on_ray(sightings, 0, xy, self.rig.table_z, top=fit.top)[0] if len(sightings) >= 2 else None
        return ray_into_box(camera, xy, fit) if found is None else found

    # -- helpers of the calls above ------------------------------------------------------------------
    def _watch_held(self, pictures: dict[str, Picture]) -> None:
        # a holding hand's own wrist picture outlines what it holds, when first asked
        for arm in SIDES:
            wrist = pictures.get(f"{arm}_wrist")
            if wrist is not None and self.holding(arm):
                wrist.outline_held = lambda picture, arm=arm: self._held_in(picture, arm)

    def _keep(self, outline: Outline, picture: Picture) -> None:
        kept = self._outlines
        kept[outline.id] = outline, picture
        while len(kept) > KEPT_OUTLINES:  # the oldest go first
            del kept[next(iter(kept))]

    def _locate_new(self, target, allowed: list[str]) -> Located:
        start = self._start(target, allowed)
        return start if isinstance(start, Located) else self._measure(start, allowed)[0]


#: what the run log keeps of a measurement: (key, Located field)
_LOGGED_FIELDS = (("id", "id"), ("found", "found"), ("views", "views"), ("center", "center_xyz"), ("size", "size"),
                  ("warning", "warning"))


def _grasp_pose(state, rig):
    """The grasp pose of an arm reading: its flange advanced by the rig's grasp reach."""
    return advance(state.flange, rig.grasp_reach)


def _rounded(values) -> tuple:
    return tuple(round(float(v), 4) for v in values)


def _rounded_error(value) -> float | None:
    return round(float(value), 1) if value is not None and math.isfinite(value) else None


def _mm_per_pixel(camera, point) -> float:
    return round(1000.0 * float(np.linalg.norm(point - camera.position)) / camera.focal, 1)


def _height_per_pixel(camera, point) -> float:
    """one pixel's height equivalent at a point (m): how far up it moves before its pixel moves by one."""
    way = np.asarray(point, float) - camera.position
    distance = float(np.linalg.norm(way))
    return spec.height_step(distance, camera.focal, way / max(distance, 1e-12))


def _cover(mask: np.ndarray, region: np.ndarray) -> float:
    """Share of the smaller of an outline and a place that lies on the other."""
    counts = [np.count_nonzero(m) for m in (mask, region)]
    shared = np.count_nonzero(mask & region)
    return shared / max(1, int(min(counts)))


def _unique(items) -> list:
    return list(dict.fromkeys(items))


def _within(camera, points) -> list[tuple]:
    """Clicks moved into the picture's pixel range 0..size-1."""
    last = camera.width - 1, camera.height - 1
    return [tuple(min(max(float(v), 0.0), m) for v, m in zip(p, last)) for p in points]


def _best_logged(found) -> list:
    """[score, box, area] of the LOGGED highest-scoring segments."""
    return [[round(float(s.score), 3), [int(v) for v in s.box], int(s.area)] for s in _by_score(found)[:LOGGED]]


def _sam3_event(cam: str, prompt: dict, found: list, seconds: float, top: list) -> dict:
    asked = {k: v for k, v in prompt.items() if v is not None}
    return {"kind": "sam3", "cam": cam, "prompt": asked, "found": len(found), "s": seconds, "top": top}


def _outline_facts(pixels: np.ndarray, picture: Picture, score) -> tuple[int, float, float, tuple, tuple]:
    """(area, share on the robot, score, box, middle) of an outline's pixels."""
    count = np.count_nonzero(pixels)
    area = int(count)
    rows, columns = np.nonzero(pixels)
    share = round(float(np.count_nonzero(pixels & picture.robot)) / max(area, 1), 3)
    sure, box = round(float(score), 3), bounds(pixels)
    return area, share, sure, box, tuple(round(float(v.mean()), 1) for v in (columns, rows))


def _distinct(segments, by_words: bool) -> list:
    """Best first, the segments outline() registers: big enough, not overlapping a better one, above PRESENT when asked by words."""
    kept: list = []
    for segment in _by_score(segments):
        if not (segment.score > PRESENT or not by_words):
            continue
        if segment.area >= LEAST_PIXELS and _apart(segment.mask, [k.mask for k in kept]):
            kept.append(segment)
    return kept[:WORDS_MOST] if by_words else kept


def _apart(mask: np.ndarray, others: list) -> bool:
    return not any(overlap(mask, other) > SAME_OUTLINE for other in others)


def _present(segment) -> bool:
    return segment.score > PRESENT


def _edited(known: Outline, pixels) -> Outline:
    """The stored outline, or a copy with a cell's pixels when they differ and are a non-empty boolean mask of its shape."""
    if not (isinstance(pixels, np.ndarray) and pixels.shape == known.pixels.shape and pixels.dtype == bool and pixels.any()):
        return known
    if np.array_equal(pixels, known.pixels):
        return known
    return replace(known, pixels=pixels, area=int(np.count_nonzero(pixels)), box=bounds(pixels))


def _least_explained(fit: SolidFit, sightings: list[Sighting]) -> Sighting | None:
    """Of three or more outlines, the further one the fit explains least, when it explains no more than EXPLAINED of it."""
    if fit.ok and len(sightings) >= 3:
        worst = min(sightings[1:], key=lambda s: fit.explained.get(s.cam, 0.0))
        return None if fit.explained.get(worst.cam, 0.0) >= EXPLAINED else worst
    return None


def _likeness(region: np.ndarray, pixels: np.ndarray, gap: float) -> tuple[float, float]:
    """How well a remembered place matches an outline: their IoU, then the nearer colour."""
    colour = gap if math.isfinite(gap) else math.inf
    return overlap(region, pixels), -colour


#: why a hidden side's camera cannot tell, by Hidden.why ('outline' says nothing)
_REASONS = {"robot": "in {cam} it is behind the {what}", "edge": "outside the {cam} picture"}


def _merge_side(sides: dict, hidden, reasons: list[str], arms: list) -> None:
    """Fold one hidden side into what is known of its table direction: the farthest reach, every reason and arm."""
    side = _side_name(hidden.normal)
    reach, why, those, unbounded = sides.get(side, (0.0, [], [], False))
    sides[side] = (max(reach, hidden.reach), _unique(why + reasons), _unique(those + arms), unbounded or hidden.unbounded)


def _side_texts(sides: dict) -> tuple[list, list]:
    """(text, reach, arms) of the sides with a reach and (text, arms) of those going on past a picture edge, farthest first."""
    bounded, edges = [], []
    for side, (reach, why, those, unbounded) in sorted(sides.items(), key=lambda item: -item[1][0]):
        listed = ", ".join(why)
        if unbounded:
            edges.append((f"its {side} side ({listed})", those))
        else:
            bounded.append((f"its {side} side may extend {1000 * reach:.0f} mm out of sight ({listed})", reach, those))
    return bounded, edges


def _arm_in(lookout, pictures: dict, cam: str, points: np.ndarray) -> str | None:
    return lookout.arm_hiding(pictures[cam], points) if cam in pictures else None


def _cure(lookout, listed: list, advised: bool, fit: SolidFit) -> str:
    """What to do about the hidden sides: move the arms in front of them, else (unless advised already) where to look from."""
    arms = _unique(arm for _, those in listed for arm in those)
    if arms:
        return f" - {clear_view(arms)}"
    return "" if advised else f" - {lookout.advice(fit, None)}"


def _hidden_warning(far: list, edges: list, error: float, cure: str) -> str:
    parts = []
    if far:
        parts.append(f"{' and '.join(text for text, _ in far)}, more than its ±{1000 * error:.0f} mm error")
    if edges:
        parts.append(f"may go on past the picture edge on {' and '.join(text for text, _ in edges)}, how far is unknown")
    return f"the center and size may be off, as part of it is hidden: {', and '.join(parts)}{cure}"


def _not_above(point, camera, top: float) -> bool:
    """No matched level, or one no higher than a pixel's height equivalent over the table top."""
    return point is None or point[2] <= top + _height_per_pixel(camera, point)


def _matched(level, cam: str, xy, camera, on_object: PointFix | None) -> PointFix:
    """The level surface's point; the object's entry is listed too, with a warning when they are more than a pixel apart."""
    fix = PointFix(_rounded(level.point), cam, xy, f"a surface matched across {' and '.join(level.cams)}",
                   mm_per_px=_mm_per_pixel(camera, level.point))
    if on_object is None:
        return fix
    apart = float(np.linalg.norm(np.array(on_object.xyz) - level.point))
    shown = ", ".join(f"{v:.3f}" for v in on_object.xyz)
    fix.others.append(f"{on_object.source}: ({shown}), {1000 * apart:.0f} mm away")
    if 1000.0 * apart > fix.mm_per_px:
        fix.warning = (f"{1000 * apart:.0f} mm separates the point from the one given by that pixel's outline ({on_object.source}), "
                       f"more than a pixel spans there ({fix.mm_per_px:.1f} mm); compare both with robot.view(marks=...)")
    return fix


def _not_one_object(located: Located, fit: SolidFit | None) -> str | None:
    """Why a measurement at a pixel gives no object to put the point on, or None."""
    if not located.found or fit is None:
        return f"measuring the object at that pixel failed ({located.why_missing})"
    across = fit.size[:2]
    if max(across) > LARGEST_M:
        return "an area too wide for one object (the table or a mat on it, most likely) is outlined at that pixel"
    if fit.single and min(across) < THIN_SPOT:
        return "only a narrow strip (an edge or a line on the table, most likely) is outlined at that pixel"
    return None


def _entry_fix(picture: Picture, xy, point: np.ndarray, located: Located, outlined: str) -> PointFix:
    name = f"Located#{located.id} '{located.label}'" if located.id else f"whatever is outlined at that pixel ({outlined})"
    count = len(located.views)
    views = f"{count} view" + ("" if count == 1 else "s")
    return PointFix(_rounded(point), picture.cam, xy, f"{name}, {views}", warning=located.warning or None,
                    mm_per_px=_mm_per_pixel(picture.camera, point))


_X_NAMES, _Y_NAMES = ("-x (left)", "+x (right)"), ("-y (near)", "+y (far)")  #: [points the positive way]


def _side_name(normal) -> str:
    """Which of the four table directions (+-x, +-y) best matches an outward (x, y) normal, as a label."""
    values = float(normal[0]), float(normal[1])
    axis = int(abs(values[0]) < abs(values[1]))  # 0: x, 1: y (x wins a tie)
    return (_X_NAMES, _Y_NAMES)[axis][values[axis] > 0]


def _click_on(picture: Picture, region: np.ndarray, middle: np.ndarray) -> tuple[float, float] | None:
    """The remembered middle, or the pixel of its region nearest it that nothing hides."""
    free = region & ~picture.blind
    rows, columns = np.nonzero(free)
    if not len(rows):
        return None
    pixel = picture.camera.pixel(middle)
    if pixel is not None:
        own = _free_pixel(free, picture.camera, *pixel)
        return own if own is not None else _closest(columns, rows, *pixel)
    return _closest(columns, rows, columns.mean(), rows.mean())


def _free_pixel(free: np.ndarray, camera, x, y) -> tuple[float, float] | None:
    column, row = int(round(x)), int(round(y))
    inside = 0 <= column < camera.width and 0 <= row < camera.height
    return (float(column), float(row)) if inside and free[row, column] else None


def _closest(columns: np.ndarray, rows: np.ndarray, x, y) -> tuple[float, float]:
    k = int(np.argmin((columns - x) ** 2 + (rows - y) ** 2))
    return float(columns[k]), float(rows[k])


def finest_first(pictures: list, place) -> list:
    """pictures by the height a pixel is worth at ``place`` (core/spec.py height_step), the finest first; the listing order
    on a tie (the rule solids uses for the top)."""
    place = np.asarray(place, float)

    def step(picture) -> float:
        way = place - picture.camera.position
        distance = float(np.linalg.norm(way))
        return spec.height_step(distance, picture.camera.focal, way / max(distance, 1e-12))

    return [p for _, _, p in sorted((step(p), k, p) for k, p in enumerate(pictures))]


def _on_floor(sighting: Sighting, floor: float) -> np.ndarray:
    """Where the middle pixel of an outline meets the floor (its camera's position when the ray misses it)."""
    rows, columns = np.nonzero(sighting.mask)
    point = sighting.camera.on_plane(np.array([[columns.mean(), rows.mean()]]), floor)[0]
    return point if np.isfinite(point).all() else np.asarray(sighting.camera.position, float)


def _clicked_at(prompt: dict) -> tuple[float, float] | None:
    """The click position, when the prompt was exactly one positive point and no box."""
    clicks = prompt.get("points") or []
    return _xy(clicks[0]) if len(clicks) == 1 and _unboxed_positive(prompt) else None


def _unboxed_positive(prompt: dict) -> bool:
    """One label, positive (none given counts as that), and no box."""
    return list(prompt.get("labels") or [1]) == [1] and prompt.get("box") is None


def _xy(point) -> tuple[float, float]:
    return float(point[0]), float(point[1])


def _camera_list(cams) -> list[str]:
    if isinstance(cams, str) and cams == "all":
        return list(CAMERAS)
    names = _unique(known_camera(c) for c in ([cams] if isinstance(cams, str) or not hasattr(cams, "__iter__") else cams))
    if not names:
        raise BadRequest("locate: cams= is 'all', the name of one camera, or a list of names such as ['head', 'left_wrist']")
    return names


_TAGS = ((Located, "Located#"), (Outline, "Outline#"))  #: how the run log names a measured object and an outline


def _described(target) -> str:
    for kind, tag in _TAGS:
        if isinstance(target, kind):
            return tag + str(target.id)
    if _outline_list(target):
        return "[" + ", ".join(_described(t) for t in target) + "]"
    text = repr(target)
    return text if isinstance(target, str) else text[:80]


def _outline_list(target) -> bool:
    return isinstance(target, (list, tuple)) and bool(target) and all(isinstance(t, Outline) for t in target)


_CLICKS = "outline: clicks come as [(x, y, 1), (x, y, 0), ...], 1 for a pixel on the object and 0 for one off it"


def _prompt(query, box) -> tuple[dict, str]:
    """Validated segmenter keyword arguments together with a brief human-readable label.  The query is words, one pixel
    (x, y) (a click on the object) or clicks [(x, y, 1 | 0), ...]; the segmenter gets the points and their labels."""
    if isinstance(query, str):
        if box is not None:
            raise BadRequest("outline: words cannot be combined with box=; give the box with a pixel or clicks, or alone")
        words = query.strip()
        if not words:
            raise BadRequest("outline: the text should be a brief noun phrase ('red cup')")
        return {"text": words}, words
    if query is None and box is None:
        raise BadRequest("outline: say what to outline - words, a pixel (x, y), clicks [(x, y, 1), ...] or box=(x0, y0, x1, y1)")
    prompt: dict = {}
    names = []
    if query is not None:
        prompt["points"], prompt["labels"] = _point_prompt(*_clicks(query))
        names.append(_points_label(prompt["points"], prompt["labels"]))
    if box is not None:
        prompt["box"] = _box_prompt(box)
        names.append("box ({}, {})-({}, {})".format(*prompt["box"]))
    return prompt, " + ".join(names)


def _points_label(points: list, labels: list) -> str:
    on = [p for p, label in zip(points, labels) if label == 1]
    if len(points) == 1 and on:  # (a single click off the object is counted below, as 0+/1-)
        return f"at ({on[0][0]:.0f}, {on[0][1]:.0f})"
    return f"{len(on)}+/{len(points) - len(on)}- points"


def _box_prompt(box) -> tuple[int, int, int, int]:
    edges = np.asarray(box, float).reshape(-1)
    wrong = edges.size != 4 or not np.isfinite(edges).all() or edges[2] <= edges[0] or edges[3] <= edges[1]
    if wrong:
        raise BadRequest("outline: in box=(x0, y0, x1, y1) the right edge x1 must exceed x0 and the bottom y1 must exceed y0")
    return tuple(int(round(v)) for v in edges)


def _clicks(query) -> tuple[list, list]:
    """(pixels, labels) of a query that is one pixel (x, y), labelled 1, or a list of clicks (x, y) or (x, y, 1 | 0)."""
    if isinstance(query, (list, tuple, np.ndarray)):
        items = list(query)
        if len(items) == 2 and all(map(is_number, items)):
            return [tuple(items)], [1]
        click = lambda c: isinstance(c, (list, tuple, np.ndarray)) and len(c) in (2, 3) and all(map(is_number, c)) and (len(c) == 2 or c[2] in (0, 1))  # noqa: E731
        if items and all(map(click, items)):
            return [tuple(c[:2]) for c in items], [int(c[2]) if len(c) == 3 else 1 for c in items]
    raise BadRequest(_CLICKS)


def _point_prompt(points, labels) -> tuple[list, list]:
    pairs = np.asarray(points, float).reshape(-1, 2)
    if not np.isfinite(pairs).all():
        raise BadRequest(_CLICKS)
    return [(float(x), float(y)) for x, y in pairs], labels
