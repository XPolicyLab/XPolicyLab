"""Advisory action effects from acknowledged public observations."""
from collections import Counter, deque
from dataclasses import dataclass
from math import degrees, dist, isfinite

from scipy.spatial.transform import Rotation

from .attachment import gap, contact_conflict
from .validation import usable

def identity_visible(row, snapshot):
    return (row.get('last_seen_snapshot') == snapshot and bool(row.get('visible_cameras'))
            and row.get('identity_state') in (None, 'observed'))

def observed(row, snapshot):
    return (identity_visible(row, snapshot) and row.get('pose_valid', True)
            and row.get('measurement_snapshot', snapshot) == snapshot
            and row.get('pose_source') not in ('kinematic', 'last_observation', 'attachment_hypothesis', 'release_prediction', 'slip_loss')
            and row.get('quality') in ('conditional', 'fit'))

def _center(row):
    xyz = row.get('center_m', row.get('xyz_m'))
    try:
        return xyz if len(xyz) == 3 and all(map(isfinite, xyz)) else None
    except (TypeError, ValueError, OverflowError):
        return None

def _release_arm(action):
    feedback = action.get('feedback') or action
    if action.get('action', feedback.get('action')) == 'release':
        arms = feedback.get('arms') or {}
        return action.get('arm') or feedback.get('arm') or (next(iter(arms)) if len(arms) == 1 else None)

def _release_uid(side, prior, frame, previous, current):
    arm = prior['public']['arms'].get(side)
    held, bound, candidates = [], [], []
    for uid, old in previous.items():
        if old.get('held_by') == side and not old.get('merged_into'):
            held.append(uid)
            continue
        row = current.get(uid, {})
        before, after = old.get('attachment', {}), row.get('attachment', {})
        if (old.get('held_by') or row.get('held_by') or old.get('merged_into') or row.get('merged_into')
                or any(a.get('arm') not in (None, side) for a in (before, after))
                or not after.get('release_snapshot')
                or frame['sid'] not in (after['release_snapshot'], after.get('reacquired_snapshot'))):
            continue
        # A confirmed binding survives the gap between opening and visual reacquisition.
        if before.get('arm') == side and before.get('confirmed_snapshot'):
            bound.append(uid)
        elif arm and observed(old, prior['sid']) and observed(row, frame['sid']):
            start, end = _center(old), _center(row)
            if start is not None and end is not None and dist(start, end) >= .005:
                candidates.append((dist(start, arm['control_pose']['position']), uid))
    matches = held or bound
    if matches:
        return matches[0] if len(matches) == 1 else None
    candidates.sort()
    if candidates and (len(candidates) == 1 or candidates[0][0] < candidates[1][0]):
        return candidates[0][1]

def _rotation_change(old, row):
    try:
        a, b = Rotation.from_quat([old['quaternion_wxyz'], row['quaternion_wxyz']], scalar_first=True)
        return round(degrees((a.inv() * b).magnitude()), 10)
    except (KeyError, TypeError, ValueError):
        return None

def _inside_xy(uid, xyz, current, sid):
    matches = []
    for other, row in current.items():
        if other == uid or not observed(row, sid) or not usable(row):
            continue
        try:
            rotation = Rotation.from_quat(row.get('quaternion_wxyz', [1, 0, 0, 0]), scalar_first=True)
            half = abs(rotation.as_matrix()) @ row['size_m'] / 2
            center = row['xyz_m']
            if all(abs(xyz[i] - center[i]) <= half[i] for i in (0, 1)):
                matches.append((dist(xyz, center), other))
        except (KeyError, TypeError, ValueError, IndexError):
            continue
    return min(matches)[1] if matches else None

@dataclass
class Contact:
    uid: str | None
    start: int
    attempt_snapshot: str
    start_position: tuple[float, ...]
    confirmed: bool = False
    ended: int | None = None

class ActionEffects:
    """Collect one attempt per continuous contact and at most one effect per attempt."""

    def __init__(self):
        self.active, self.recent = {}, {}
        self.attempted, self.confirmed = Counter(), Counter()
        self.observed_releases = set()
        self._last_observed = {}
        self.frames = deque(maxlen=256)

    def _proximity(self, arm, before, previous, prior_snapshot, prior_step=None):
        pos = arm['control_pose']['position']
        old_pos = before['control_pose']['position']
        opening = arm.get('gripper_opening_m')
        old_opening = before.get('gripper_opening_m')
        target = arm.get('gripper_target_opening_m')
        old_target = before.get('gripper_target_opening_m')
        if opening is not None and old_opening is not None:
            command_closed = target is not None and old_target is not None and target < old_target - .002
            closes = command_closed or opening < old_opening - .002
            opens = opening > old_opening + .003
        elif target is None or old_target is None:
            closes = False
            opens = False
        else:
            closes = target < old_target - .002
            opens = target > old_target + .003
        if not opens and not closes and dist(pos, old_pos) < .002:
            return [], {}, False
        candidates, distances = [], {}
        for uid, row in previous.items():
            if row.get('merged_into') or row.get('held_by') or row.get('identity_state') == 'unresolved':
                continue
            visible_now = bool(row.get('visible_cameras')) and row.get('last_seen_snapshot') == prior_snapshot
            last_step = row.get('last_seen_step')
            has_fresh_step = (
                prior_step is not None
                and isinstance(last_step, (int, float))
                and 0 <= prior_step - last_step <= 64
            )
            recent_occluded = (
                not visible_now
                and row.get('pose_valid', True)
                and row.get('tracking') not in ('lost', 'historical', 'merged', 'uncertain')
                and (has_fresh_step or (row.get('tracking') == 'occluded' and prior_step is None))
            )
            if not (visible_now or recent_occluded):
                continue
            if 'xyz_m' not in row or 'size_m' not in row or _center(row) is None:
                continue
            distances[uid] = gap(row, arm)
            if distances[uid] > .012:
                continue
            approach = gap(row, before) - distances[uid]
            if closes or (not opens and approach > .002):
                # If the object moved during the tick, also require proximity
                # to the last observed pose. The distance is a proxy only.
                candidates.append((distances[uid], uid))
        return sorted(candidates), distances, opens

    def _remember(self, frame, rows):
        for uid, row in rows.items():
            if not row.get('merged_into') and observed(row, frame['sid']) and (xyz := _center(row)) is not None:
                support = row.get('support_z_m')
                self._last_observed[uid] = (xyz[2], support if support is not None else frame.get('table_support_z_m'))

    def update(self, prior, frame, previous, current):
        if prior and not self._last_observed:
            self._remember(prior, previous)
        action = frame.get('action') or {}
        if (prior is None or not action or action['execution_status'] not in ('completed', 'partial')
                or frame['step'] is None or prior['step'] is None or frame['step'] <= prior['step']):
            self._remember(frame, current)
            return
        step, sid = frame['step'], frame['sid']
        events = []
        affected = set()
        arms = frame['public']['arms']
        single = _release_arm(action)
        sides = action.get('arms') if action.get('action') == 'release' else None
        released = {side: _release_uid(side, prior, frame, previous, current) for side in ((single,) if single else sides or ())}
        def conflict(binding):
            side = binding.get('arm')
            return contact_conflict(arms.get(side, {}), binding, side in released)
        for side, arm in arms.items():
            before = prior['public']['arms'].get(side)
            if before is None:
                continue
            candidates, distances, opens = self._proximity(arm, before, previous, prior['sid'], prior.get('step'))
            old_pos = before['control_pose']['position']
            pos = arm['control_pose']['position']
            active = self.active.get(side)
            held = any(row.get('held_by') == side for row in current.values())
            same_target = (bool(candidates) if (active is not None and active.uid is None)
                           else (active is not None and any(uid == active.uid for _, uid in candidates)))
            retracted, sep = False, None
            if active is not None and active.uid in distances and active.uid in previous:
                sep = distances[active.uid] - gap(previous[active.uid], before)
                retracted = distances[active.uid] >= .006 and (
                    sep >= .005 or (sep >= .002 and dist(pos, active.start_position) >= .008)
                )
            if active is not None and (opens or (
                    not held and not same_target and dist(pos, old_pos) >= .004
                    and (retracted or distances.get(active.uid, 0.) > .026 or dist(pos, active.start_position) > .045))):
                active.ended = step
                self.recent[side] = self.active.pop(side)
                active = None
            if active is None and candidates and not opens:
                uid = candidates[0][1] if (len(candidates) == 1 or candidates[1][0] - candidates[0][0] >= .008) else None
                self.active[side] = Contact(uid, step, sid, tuple(pos))
                self.recent.pop(side, None)
                if uid:
                    self.attempted[uid] += 1
                    affected.add(uid)
                events.append(dict(kind='contact_attempt', uid=uid, arm=side, evidence='proximity_and_motion',
                                   endpoint_z_m=round(pos[2], 4), surface_gap_m=round(candidates[0][0], 4)))
            elif (active is not None and not opens and not held and dist(pos, old_pos) >= .003
                  and (sep is None or sep <= .002)
                  and (same_target or (active.uid in distances and distances[active.uid] <= .026))):
                uid = active.uid
                if uid:
                    affected.add(uid)
                gap_m = distances.get(uid, candidates[0][0] if candidates else None)
                events.append(dict(kind='contact_attempt', uid=uid, arm=side, evidence='continued_contact',
                                   endpoint_z_m=round(pos[2], 4),
                                   surface_gap_m=round(gap_m, 4) if gap_m is not None else None))

        contacts = {side: c for side, c in {**self.recent, **self.active}.items()
                    if c.uid and (c.ended is None or step - c.ended <= 12)}
        targets = {c.uid for c in contacts.values()}
        targets.update(uid for rows in (previous, current) for uid, r in rows.items()
                       if r.get('held_by') and not r.get('merged_into'))
        neighbors = []
        for uid, row in current.items():
            old = previous.get(uid, {})
            if not old or row.get('merged_into'):
                continue
            attachment = row.get('attachment', {})
            matches = [side for side, target in released.items() if uid == target and attachment.get('arm') in (None, side)]
            release_arm = matches[0] if len(matches) == 1 else None
            scoped = not released or (release_arm and not row.get('held_by'))
            start, end = _center(old), _center(row)
            prior_pose = start is not None and not old.get('merged_into') and observed(old, prior['sid'])
            measured = end is not None and observed(row, sid)
            predicted = end is not None and row.get('pose_source') == 'kinematic'
            evidence = None
            motion = {}
            if (not conflict(attachment) and row.get('held_by') and row['held_by'] != old.get('held_by')
                    and row.get('attachment', {}).get('confirmed_snapshot') == sid):
                evidence = 'hold_confirmed'
            elif (scoped and identity_visible(row, sid) and (uid, sid) not in self.observed_releases
                  and ((attachment.get('release_snapshot') == sid and attachment.get('confirmed_snapshot'))
                       or (release_arm and old.get('held_by') == release_arm))):
                evidence = 'released_object_observed'
                self.observed_releases.add((uid, sid))
            elif (scoped and attachment.get('release_snapshot')
                  and (uid, attachment['release_snapshot']) not in self.observed_releases
                  and attachment.get('reacquired_snapshot') == sid and identity_visible(row, sid)):
                evidence = 'released_identity_reacquired'
                self.observed_releases.add((uid, attachment['release_snapshot']))
            elif predicted and prior_pose and dist(end, start) >= .005:
                evidence = 'predicted_displacement'
                motion = dict(delta_xyz_m=tuple(round(x-y, 4) for x,y in zip(end,start)))
            elif measured and prior_pose:
                # Remove floating-point noise at the thresholds before display rounding.
                d = round(dist(end, start), 12)
                angle = _rotation_change(old, row)
                tilt = round(angle, 1) if angle is not None else None
                if d >= .005 or (angle or 0) >= 12:
                    evidence = 'object_moved' if d >= .005 else 'object_rotated'
                    motion = dict(delta_xyz_m=tuple(round(x - y, 4) for x, y in zip(end, start)),
                                  tilt_change_deg=tilt)
                if targets and uid not in targets and (d >= .015 or (angle or 0) >= 15):
                    neighbors.append(dict(uid=uid, label=row.get('label'), delta_m=round(d, 4), tilt_deg=tilt))
            if evidence:
                affected.add(uid)
                event = dict(kind=evidence, uid=uid, **motion)
                if measured or predicted:
                    event.update(xyz_m=end, pose_source='measured' if measured else 'kinematic_inferred')
                    ref_z, support = self._last_observed.get(uid, (None, None))
                    if prior_pose:
                        ref_z = start[2]
                    event.update(reference='prior_frame' if prior_pose else 'last_observed', reference_z_m=ref_z)
                    if ref_z is not None and (dz := round(end[2] - ref_z, 12)) >= .008:
                        event['z_delta_m'] = round(dz, 4)
                        if measured:
                            event['elevated_above_start_m'] = round(dz, 4)
                            for z in (row.get('support_z_m'), frame.get('table_support_z_m'), old.get('support_z_m') if prior_pose else support):
                                if isinstance(z, (float, int)) and isfinite(z):
                                    event['above_support_m'] = round(end[2] - z, 4)
                                    break
                if release_arm and evidence in ('released_object_observed', 'released_identity_reacquired'):
                    event['release_arm'] = release_arm
                if evidence == 'released_object_observed':
                    event['evidence'] = ('opening_transition_with_visible_identity' if attachment.get('release_snapshot') == sid
                                         else 'prior_hold_cleared_with_visible_identity')
                    if 'xyz_m' in event:
                        match = _inside_xy(uid, event['xyz_m'], current, sid)
                        if match is not None:
                            event.update(nearest_support_or_container_uid=match, inside_xy_of_uid=match)
                events.append(event)
                choices = [(side, c) for side, c in contacts.items() if c.uid == uid and not c.confirmed
                           and event.get('release_arm', side) == side]
                if len(choices) == 1 and evidence not in ('released_identity_reacquired', 'predicted_displacement'):
                    side, contact = choices[0]
                    contact.confirmed = True
                    self.confirmed[uid] += 1
                    events.append(dict(kind='contact_effect', uid=uid, arm=side,
                                       attempt_snapshot=contact.attempt_snapshot, effect=evidence))

        self._remember(frame, current)
        for event in events:
            event.update(snapshot_id=sid, native_step=step)
        holding = {}
        for side in arms:
            holding[side] = dict(state='unknown')
            bindings = [(uid,a) for uid,row in current.items() if not row.get('merged_into')
                        and (a := row.get('attachment', {})).get('arm') == side and a.get('state') == 'confirmed']
            if not bindings:
                for uid, old in previous.items():
                    prior_binding = current.get(uid, {}).get('attachment', {})
                    if old.get('held_by') == side and prior_binding.get('contact_conflict'):
                        holding[side]['contact_conflict'] = prior_binding['contact_conflict']
            if len(bindings) == 1:
                uid, a = bindings[0]
                if reason := conflict(a):
                    holding[side]['contact_conflict'] = reason
                elif a.get('contact_observed') and current[uid].get('held_by') == side:
                    holding[side] = dict(state='confirmed', uid=uid)
        record = dict(step=step, snapshot_id=sid, request_id=action['request_id'], events=events, holding=holding,
                      disturbed_neighbors=neighbors,
                      counts={uid: dict(attempted=self.attempted[uid],
                                        confirmed_effect=self.confirmed[uid]) for uid in affected})
        if single:
            record['release_arm'] = single
        self.frames.append(record)
        return record

    def receipt(self, before, after, before_step, after_step, uncertain=False):
        covered = [row for row in self.frames if before_step < row['step'] <= after_step]
        last = covered[-1] if covered else None
        complete = bool(last and last['snapshot_id'] == after and last['step'] == after_step and not uncertain)
        events = [e for row in covered for e in row['events']]
        neighbors = {}
        for row in covered:
            for n in row.get('disturbed_neighbors', ()):
                neighbors.pop(n['uid'], None)
                neighbors[n['uid']] = n
        counts = {uid: c for row in covered for uid, c in row['counts'].items()}
        status = 'observed' if any(e['kind'] not in ('contact_attempt','predicted_displacement') for e in events) else 'unknown'
        reason = ('execution_uncertain' if uncertain else 'no_acknowledged_motion' if before_step == after_step
                  else 'tracking_pending_or_missing' if not complete
                  else 'no_attributable_effect' if status == 'unknown' else 'current_rgb_or_attachment')
        # Keep recent evidence bounded in the operator receipt. The complete
        # step-level evidence is returned separately for telemetry.
        summary = dict(status=status, reason=reason, complete=complete, before_snapshot=before,
                       after_snapshot=after, covered_snapshot=last['snapshot_id'] if last else None,
                       last_request_id=last['request_id'] if last else None,
                       native_step_range=[before_step, after_step],
                       holding=last['holding'] if complete else dict(state='unknown'),
                       disturbed_neighbors=list(neighbors.values())[-8:],
                       neighbors_omitted=max(len(neighbors)-8, 0),
                       events=events[-8:], events_omitted=max(len(events)-8, 0),
                       contact_counts={uid: counts[uid] for uid in sorted(counts)[:8]},
                       counts_omitted=max(len(counts)-8, 0))
        if last and 'release_arm' in last:
            summary['release_arm'] = last['release_arm']
        return summary, events
