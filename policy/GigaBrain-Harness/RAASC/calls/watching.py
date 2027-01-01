"""Reading calls: the task and the steps used, where the arms are, changes between pictures, and the log of objects.

Numbers come from core/spec.py.  Change thresholds come from this episode's own picture noise; shares and distances the
model judges are reported, not cut off.
"""

from __future__ import annotations

import math

import numpy as np

from .hand_math import TABLE_HEIGHT, error_m, floats, mod_180, numbered, point_text, wrist_camera
from . import natives
from .object_log import ListedObject, ObjectList, ObjectLog, ObjectMerger, match_log, overlapping_groups
from .view_changes import (SavedView, StayReport, StillReport, ViewDifference, ViewRegion, camera_moved, change_limit,
                                       changed_pixels, channel_noise, hand_envelopes, hand_moved, kind_of_change, regions_of, table_disc,
                                       widened)
from ..core import spec


def _camera_names(cams) -> list[str]:
    if cams is None:
        return ["head"]
    if cams == "all":
        return ["head", "left_wrist", "right_wrist"]
    return [wrist_camera(c) for c in ([cams] if isinstance(cams, str) else cams)]


def _poses(arms: dict, names=None) -> dict:
    return {arm: arms[arm][:2] for arm in (arms if names is None else names)}


class Watching:
    """job, status, known_objects | save_view, compare_views, wait_until_still, check_stayed, list_objects, object_log, update_log,
    log_state"""

    # -- reading ---------------------------------------------------------------------------------
    @natives.sends(natives.JOB)
    def job(self):
        """This episode's task as a JobInfo: the instruction and each arm's starting pose (.start['left'].at
        and .angles). The steps used so far are in status()."""
        return locals()

    @natives.sends(natives.STATUS)
    def status(self, arm=None):
        """Both arms at this moment and the steps used so far, as a RobotReport; status('left') or status('right') gives one arm's
        ArmReport: .at, .angles, .R, .gripper (0..1) and .width_m, .holding, .joints, .home_off_mm and .home_off_deg."""
        return locals()

    @natives.sends(natives.KNOWN_OBJECTS)
    def known_objects(self):
        """Each object this episode has measured, with its newest measurement, its age in steps and the hands that carried it
        since: a list of Located."""
        return locals()

    # -- pictures and change -----------------------------------------------------------------------
    def _hands_now(self) -> dict:
        now = self.status()
        return {arm: (tuple(now[arm].at), tuple(now[arm].angles), float(now[arm].gripper)) for arm in ("left", "right")}

    def _pictures(self, cams) -> dict:
        shots = {}
        for cam in cams:
            shots[cam] = np.array(self.frame(cam))
        return shots

    def _noise(self, cam) -> float:
        """this episode's noise of a camera between two still frames: measured once (holding still NOISE_HOLD_ACTIONS steps
        between the frames), then kept unless two later frames show less (_quieter)."""
        known = self.__dict__.setdefault("_picture_noise", {})
        if cam not in known:
            first = np.array(self.frame(cam))
            self.hold_still(spec.NOISE_HOLD_ACTIONS)
            known[cam] = channel_noise(first, np.array(self.frame(cam)))
        return known[cam]

    def _quieter(self, cam, one, two) -> float:
        """the camera's noise after two more frames: the least seen, as anything that moves between two frames only adds to it."""
        self._picture_noise[cam] = min(self._noise(cam), channel_noise(one, two))
        return self._picture_noise[cam]

    def _limit(self, cam, thr) -> float:
        return change_limit(self._noise(cam)) if thr is None else float(thr)

    def _limits_note(self, cams, thr) -> str:
        if thr is not None:
            return f"change threshold {float(thr):g} (given)"
        each = ", ".join(f"{cam}: noise {self._noise(cam):.2f}, change limit {change_limit(self._noise(cam)):.2f}" for cam in cams)
        return f"change threshold what the camera's noise between two still frames explains, at least {spec.GREY_LEVEL:g} grey level ({each})"

    @numbered
    def save_view(self, cams="head"):
        """Keep the current pictures of these cameras ('head', a list, or 'all'), with the camera and hand
        poses, to compare against later with robot.compare_views(since=...) or robot.check_stayed(..., since=...).
        The first time a camera is used in an episode, its picture noise is measured from two frames {noise_hold}
        step apart (that step is held still); otherwise no steps.  Returns a SavedView (printed as Snapshot#N): keep it
        in a variable (the latest one is also the default for compare_views())."""
        last, cams = self.__dict__.get("_saved_view"), _camera_names(cams)
        for cam in cams:
            self._noise(cam)
        view = SavedView(1 if last is None else last.id + 1, self.status().step, self._pictures(cams), {cam: self.camera_info(cam) for cam in cams},
                         self._hands_now())
        self._saved_view = view
        return view

    def _view_to_compare(self, since):
        if since is not None:
            return since
        saved = self.__dict__.get("_saved_view")
        if saved is None:
            raise ValueError("no snapshot yet: take one with robot.save_view(cams) before the change")
        return saved

    def _surface_at(self, cam, pixel, z):
        """World point under a pixel; on the table plane when nothing else is known."""
        for height in (z, TABLE_HEIGHT):
            try:
                fix = self.pixel_to_point(cam, pixel) if height is None else self.pixel_to_point(cam, pixel, on=height)
                if fix is not None and fix.xyz is not None:
                    return floats(fix.xyz)
            except Exception:  # noqa: BLE001
                pass
        return None

    def _changed_region(self, cam, region, kind, by_hand, z) -> ViewRegion:
        rows, columns = np.nonzero(region)
        middle = float(columns.mean()), float(rows.mean())
        # a pixel of the region nearest its centroid, which may lie outside it
        nearest = int(np.argmin((columns - middle[0]) ** 2 + (rows - middle[1]) ** 2))
        place = self._surface_at(cam, (float(columns[nearest]), float(rows[nearest])), z)
        box = int(columns.min()), int(rows.min()), int(columns.max()) + 1, int(rows.max()) + 1
        return ViewRegion(cam, kind[0], box, int(region.sum()), middle, place, by_hand, was_off=kind[1], now_off=kind[2])

    @staticmethod
    def _disc(near, radius):
        if near is not None and radius is None:
            raise ValueError("near= needs radius= (m): how much of the table around it to watch")
        return near is not None

    @numbered
    def compare_views(self, since=None, cams=None, *, min_px=None, thr=None, near=None, radius=None, z=None):
        """What changed in the pictures since a snapshot (default the latest), without outlines.  No steps:
        it looks only at cameras the snapshot holds, and save_view has already measured their noise.

        A pixel changed when a colour channel differs by more than ``thr`` (default: what that
        camera's noise between two still frames explains, measured in this episode); changed pixels are grouped into regions,
        and a region counts when it covers at least ``min_px`` pixels (default: the pixels a {change_side_mm} mm square -
        half the pads' length - covers at the region's depth); the envelope of each hand, where it was and where it is
        now, is left out, and a region touching it while that hand moved is flagged (the arm, or what it carried).
        Each region says whether it differs more from its surroundings now ('arrived') or before ('left'), or neither
        ('changed', also when it has no surroundings),
        with both differences, and gives the world point under it (the surface seen there now; ``z=``: on that
        plane instead).  near=(x, y) with radius= (m): only that disc of the table.  A wrist camera that moved
        is skipped.  Returns ViewDifference (a list of ViewRegion, largest first; .marks for robot.view(world=...))."""
        saved = self._view_to_compare(since)
        cams = list(saved.images) if cams is None else _camera_names(cams)
        watch_disc = self._disc(near, radius)
        hands, regions, notes = self._hands_now(), [], []
        moved = [arm for arm, now in hands.items() if hand_moved(saved.arms[arm], now)]
        plane = TABLE_HEIGHT if z is None else z
        compared = []
        for cam in cams:
            if cam not in saved.images:
                notes.append(f"Snapshot#{saved.id} has no picture from {cam}")
                continue
            info = self.camera_info(cam)
            if camera_moved(info, saved.infos[cam]):
                notes.append(f"{cam} moved since Snapshot#{saved.id} (its arm moved): pictures not comparable")
                continue
            compared.append(cam)
            before, after = saved.images[cam], np.array(self.frame(cam))
            changed = changed_pixels(before, after, self._limit(cam, thr))
            on_hands = np.zeros(changed.shape, bool)
            by_moved = on_hands.copy()
            for arms in (saved.arms, hands):
                on_hands |= hand_envelopes(info, _poses(arms), changed.shape)
                by_moved |= hand_envelopes(info, _poses(arms, moved), changed.shape)
            if watch_disc:
                changed &= table_disc(info, near, radius, plane, changed.shape)
            left_out, by_moved = int((changed & on_hands).sum()), widened(by_moved, 2 * spec.GROWTH_PX + 1)
            for region, _ in regions_of(changed & ~on_hands, info, plane, min_px):
                kind = kind_of_change(before, after, region, changed)
                regions.append(self._changed_region(cam, region, kind, bool((region & by_moved).any()), z))
            if left_out:
                notes.append(f"{cam}: {left_out} changed px inside the hands' envelope left out")
        if compared:
            notes.append(self._limits_note(compared, thr))
        regions.sort(key=lambda r: (r.by_hand, -r.area))
        return ViewDifference(regions, notes, caption=f"Changed since Snapshot#{saved.id}")

    @numbered
    def wait_until_still(self, cams="head", max_wait_steps=None, *, every=None, quiet=None, thr=None, min_px=None, near=None, radius=None):
        """Wait (robot.hold_still, uses steps) in chunks of ``every`` steps until ``quiet`` reads in a
        row show no changed region between consecutive pictures, at most ``max_wait_steps`` steps
        (all three yours to give).  Changed pixels and regions as in compare_views (thr, min_px).  near=(x, y) with radius= (m):
        watch only that disc of the table.  Instead of a fixed wait after a drop, a release, or while something
        else acts.  Returns StillReport (.still, .steps, .changed_px per read)."""
        if None in (max_wait_steps, every, quiet) or min(int(every), int(quiet)) < 1:
            raise ValueError("wait_until_still: give max_wait_steps (the most steps to wait), every (steps between two reads) and quiet "
                             "(unchanged reads in a row that count as still)")
        every, quiet = int(every), int(quiet)
        cams = _camera_names(cams)
        watch_disc = self._disc(near, radius)
        limits = {cam: self._limit(cam, thr) for cam in cams}
        infos = {cam: self.camera_info(cam) for cam in cams}
        last, watched = self._pictures(cams), {}
        if watch_disc:
            watched = {cam: table_disc(infos[cam], near, radius, TABLE_HEIGHT, last[cam].shape[:2]) for cam in cams}
        used, quiet_reads, counts = 0, 0, []
        while used < max_wait_steps and (quiet_reads < quiet or not counts):
            chunk = int(min(every, max_wait_steps - used))
            self.hold_still(chunk)
            used += chunk
            now, count, regions = self._pictures(cams), 0, 0
            for cam in cams:
                if thr is None:
                    limits[cam] = change_limit(self._quieter(cam, last[cam], now[cam]))
                changed = changed_pixels(last[cam], now[cam], limits[cam])
                if cam in watched:
                    changed &= watched[cam]
                count += int(changed.sum())
                regions += len(regions_of(changed, infos[cam], TABLE_HEIGHT, min_px))
            counts.append(count)
            quiet_reads = quiet_reads + 1 if regions == 0 else 0
            last = now
        return StillReport(quiet_reads >= quiet, used, counts, [self._limits_note(cams, thr)])

    def check_stayed(self, thing, *, since=None, margin=None):
        """Measure ``thing`` (a Located) again and say whether it stayed where it was measured.  No steps (its picture
        check looks only at cameras the snapshot holds, like compare_views).  It stayed when its centre shifted horizontally by no more than ``margin`` m
        (default: the two measurements' own reported errors added - each is within its error of the true centre);
        when either measurement has no reported error and no margin is given, the verdict is UNKNOWN (.stayed None).
        since=SavedView taken when it was measured: also the share of its outline's pixels that changed in that
        camera (hands left out), reported for you to judge.  The height change does not count; it is reported in .dz_m.  Returns StayReport (.stayed, .shift_m, .dz_m,
        .changed_share, .after: the new Located)."""
        notes, share = [], None
        if since is not None and getattr(thing, "masks", None):
            shares = [s for cam, outline in thing.masks.items() if (s := self._changed_share(cam, outline, since, notes)) is not None]
            share = max(shares, default=None)
        after = self.locate(thing)
        if not getattr(after, "found", False) or not getattr(thing, "found", False):
            return StayReport(False, None, None, None, thing, after, share, notes=notes)
        was, now = np.asarray(thing.center_xyz, float), np.asarray(after.center_xyz, float)
        if margin is None:
            errors = error_m(thing), error_m(after)
            margin = None if None in errors else errors[0] + errors[1]  # two bounded errors add
        shift = float(np.linalg.norm(now[:2] - was[:2]))
        turned = None
        if thing.grip_yaw is not None and after.grip_yaw is not None:
            turned = abs(mod_180(float(after.grip_yaw) - float(thing.grip_yaw)))
        stayed = None if margin is None else shift <= float(margin)
        return StayReport(stayed, shift, float(now[2] - was[2]), None if margin is None else float(margin), thing, after, share, turned,
                          notes)

    def _changed_share(self, cam, outline, since, notes) -> float | None:
        """share of an outline's pixels (hands left out) that changed since a saved view."""
        if cam not in since.images:
            return None
        info = self.camera_info(cam)
        if camera_moved(info, since.infos[cam]):
            notes.append(f"{cam} moved since the snapshot: no picture check there")
            return None
        pixels = np.asarray(outline.pixels, bool)
        picture = np.array(self.frame(cam))
        used = pixels & ~hand_envelopes(info, _poses(self._hands_now()), pixels.shape)
        covered = 1.0 - float(used.sum()) / float(max(1, pixels.sum()))
        if covered > 0.0:
            notes.append(f"{cam}: a hand covers {100 * covered:.0f}% of its outline (left out)")
        if not used.any():
            return None
        return float((changed_pixels(since.images[cam], picture, self._limit(cam, None)) & used).sum()) / float(used.sum())

    # -- objects -----------------------------------------------------------------------------------
    def list_objects(self, phrases, cams="head", *, max_each=None, min_score=0.0, remember=True):
        """Every object any of the ``phrases`` finds, one entry per physical object.  No steps.

        Each phrase is searched in each camera (robot.outline, at most ``max_each`` outlines when given); outlines of one
        object in one camera (sharing most of the smaller one) are grouped, each group is measured once
        (robot.locate), and measurements from all phrases and cameras are merged in world coordinates (two
        distinct objects cannot overlap: centres closer than half their two narrow sides added, and heights closer
        than half their two heights added - at least the two measurements' errors - are one object).  The label is
        the phrase with the highest summed score (.votes has them all).  Each entry gives the share of its outline
        on the robot (.robot_share; nothing is skipped for it).  remember=True: the entries go into
        robot.object_log (robot.update_log) and get its ids and states.  Park the arms out of view first for a full
        count.  Returns ObjectList (printed as Census; a list of ListedObject: .id, .label, .votes, .thing, .center, .state)."""
        phrases, notes, groups = [phrases] if isinstance(phrases, str) else phrases, [], []
        for cam in _camera_names(cams):
            found = [(phrase, outline) for phrase in phrases for outline in list(self.outline(cam, phrase) or [])[:max_each]
                     if outline.score >= min_score]
            masks = [np.asarray(outline.pixels, bool) for _, outline in found]
            groups += [(cam, [found[k] for k in group]) for group in overlapping_groups(masks)]
        merger = ObjectMerger()
        for cam, group in groups:
            votes = {}
            for phrase, outline in group:
                votes[phrase] = max(votes.get(phrase, 0.0), float(outline.score))
            best = max((outline for _, outline in group), key=lambda o: o.score)
            name = f"{cam} '{best.label}' at ({best.centroid[0]:.0f}, {best.centroid[1]:.0f}): not measured"
            try:
                located = self.locate(best)
            except Exception as exc:  # noqa: BLE001
                notes.append(f"{name} ({exc})")
                continue
            if getattr(located, "found", False):
                merger.add(located, votes, cam, float(getattr(best, "robot_share", 0.0) or 0.0))
            else:
                notes.append(name)
        listed = ObjectList(merger.listed(), notes)
        if remember and listed:
            self.update_log(listed)
        return listed

    @property
    def object_log(self):
        """Per-episode object memory (ObjectLog, printed as Memo: id -> LogEntry with .label, .xyz, .state, .fails, .history);
        filled by robot.list_objects / robot.update_log, states set by robot.log_state.  object_log.by_state('failed') lists."""
        return self.__dict__.setdefault("_object_log", ObjectLog())

    def update_log(self, entries, *, max_move=None):
        """Update robot.object_log with a new list_objects result or Located objects.  No steps.  An entry at a
        remembered object's place (as list_objects merges: they cannot be two objects) is that object ('seen');
        else the nearest unmatched remembered object with the same label (within ``max_move`` m when given)
        becomes 'moved'; the rest are 'new'; remembered objects not seen get 'missing'.  States set by
        robot.log_state stay while the object is seen in place.  Sets each entry's .id/.state/.fails and returns
        the entries."""
        log, step, seen, owners = self.object_log, self.status().step, [], []
        for entry in entries:
            listed = entry if isinstance(entry, ListedObject) else None
            located = entry.thing if listed else entry
            if getattr(located, "found", False):
                seen.append((located, (listed or located).label))
                owners.append(listed)
        matched, unseen = match_log(log, seen, max_move)
        for k, (located, label) in enumerate(seen):
            if k not in matched:
                known = log._add(label, located, step)
            else:
                number, how = matched[k]
                known = log[number]
                if how == "moved":
                    away = 100 * math.dist(known.xyz[:2], located.center_xyz[:2])
                    known._note(step, f"moved {away:.0f} cm from {point_text(known.xyz)} (was {known.state})")
                    known.state = "moved"
                elif known.state in ("new", "missing", "moved"):
                    known.state = "seen"
                known._see(located, step)
            if owners[k]:
                owners[k].id, owners[k].state, owners[k].fails = known.id, known.state, known.fails
        for number in unseen:
            if log[number].state != "missing":
                log[number]._note(step, f"missing (was {log[number].state})")
                log[number].state = "missing"
        return entries

    def log_state(self, id, state, *, at=None, note=None):
        """Set a remembered object's state in robot.object_log ('placed', 'failed', 'done', 'skip', ...): 'failed'
        also counts a failure.  at=: where it is now (a Located or (x, y, z)), e.g. after placing it, so the next
        census finds it in place.  No steps.  Returns the LogEntry."""
        log = self.object_log
        if id not in log:
            raise ValueError(f"no object #{id} in robot.object_log (ids: {sorted(log)})")
        entry = log[id]
        entry.state = str(state)
        entry.fails += state == "failed"
        if hasattr(at, "center_xyz"):
            entry.xyz, entry.size, entry.thing = tuple(at.center_xyz), at.size or entry.size, at
        elif at is not None:
            entry.xyz = floats(at)
        entry.step = self.status().step
        entry._note(entry.step, state + (f": {note}" if note else ""))
        return entry
