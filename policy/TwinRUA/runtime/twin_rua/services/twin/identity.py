"""Evidence-based association: a claimed UID never bypasses visual checks."""
import re

import numpy as np

from twin_rua.services.environment.contracts import RequestRejected
from .assets import QUALITY
from .fit import triangulate
from .validation import aperture_leak, appearance, independent, compatible, decode, half_extents, overlap, silhouette, object_kind

class ProposalRejected(RequestRejected):
    def __init__(self, message, *uids, reasons=None, details=None):
        super().__init__(message)
        self.conflicts, self.reasons, self.conflict_details = sorted(set(uids)), reasons or [message.partition(':')[0]], details

def separate_material(frame, views, row):
    """Simultaneous disjoint masks establish separate bodies, even if alike."""
    if (row.get('measurement_snapshot') != frame['sid'] or
            row.get('tracking') in ('lost', 'occluded')):
        return False
    common = set(views) & set(row.get('views', {}))
    if len(common) >= 2:
        return all(overlap(views[n], decode(row['views'][n])) < .05 for n in common)
    if common:
        name = next(iter(common))
        y, x = np.nonzero(views[name])
        if not len(x):
            return False
        box = row['views'][name].get('box')
        if not box or len(box) != 4:
            return overlap(views[name], decode(row['views'][name])) < .01
        left, top, right, bottom = box
        return bool(x.max() < left or x.min() > right or y.max() < top or y.min() > bottom)
    return False

def ray_match(cameras, masks, views):
    """Comparable apparent areas at a common depth contradict disjoint plane estimates."""
    for name, view in views.items():
        if not view.get('png') or name not in cameras:
            continue
        for other, mask in masks.items():
            if not independent(cameras, (name,other)):
                continue
            pair = {name: decode(view), other: mask}
            point = triangulate(cameras, {n: np.argwhere(m).mean(0)[::-1] for n,m in pair.items()})
            if point.get('status') != 'estimated' or max(point['per_view_error_px'].values()) > 3:
                continue
            widths = []
            for n,m in pair.items():
                t = np.asarray(cameras[n]['T_world_from_optical'])
                depth = (point['xyz'] - t[:3,3]) @ t[:3,2]
                widths.append(np.sqrt(m.sum())*depth/cameras[n]['intrinsic_K'][0][0])
            if min(widths) >= .7*max(widths):
                return True

def _has_current_pixels(frame, uid, row):
    return bool(frame.get('track_masks', {}).get(uid) or
                (row.get('measurement_snapshot') == frame['sid'] and row.get('views')))


def conflict_details(frame, masks, uids, known, *, match_basis=None):
    by_uid = known if isinstance(known, dict) else {r['uid']: r for r in known if isinstance(r, dict) and 'uid' in r}
    cameras = frame.get('public', {}).get('cameras', {}) if isinstance(frame, dict) else {}
    tr, out = frame.get('track_masks', {}), []
    for u in uids:
        if not (r := by_uid.get(u)): continue
        t, cur = tr.get(u, {}), r.get('measurement_snapshot') == frame['sid']
        if not masks:
            src = match_basis or 'unknown'
        elif any(n in t and overlap(m, t[n]) >= .2 for n, m in masks.items()):
            src = 'tracked_mask'
        elif cur and any((v := r.get('views', {}).get(n)) and v.get('png') and overlap(m, decode(v)) >= .2 for n, m in masks.items()):
            src = 'current_mask'
        elif 'size_m' in r and any(
            (cam := cameras.get(n)) and cam.get('intrinsic_K') is not None and cam.get('T_world_from_optical') is not None
            and overlap(m, silhouette(r, cam)) >= .15
            for n, m in masks.items()
        ):
            src = 'prior_projection'
        else:
            src = match_basis or 'appearance_or_proximity'
        out.append(dict(uid=u, label=r.get('label'), tracking=r.get('tracking'), pose_valid=r.get('pose_valid', True), last_seen_step=r.get('last_seen_step'), measurement_snapshot=r.get('measurement_snapshot'), has_current_pixels=_has_current_pixels(frame, u, r), score_source=src))
    return out

def match_masks(frame, masks, uid, row, prior=False, xyz=None, candidate=None):
    """Score measured material first. Missing views use the calibrated 3D envelope."""
    current, tracked = row.get('measurement_snapshot') == frame['sid'], frame.get('track_masks', {}).get(uid, {})
    stale = row.get('tracking') in ('lost', 'uncertain', 'occluded') or not row.get('pose_valid', True)
    sz, incompat = row.get('size_m'), candidate is not None and not compatible(row, candidate)
    flat = bool(row.get('verified_stationary') or (sz is not None and sz[2] <= max(.015, .25 * min(sz[:2])) and min(sz[:2]) >= .05))
    above = bool(flat and xyz is not None and candidate is not None and 'size_m' in candidate and xyz[2] + half_extents(candidate)[2] > row['xyz_m'][2] + half_extents(row)[2] + .004)
    covered, score, claimed = incompat and not current and (stale or above), 0., False
    for name, mask in masks.items():
        view = row.get('views', {}).get(name, {})
        measured = overlap(mask, decode(view)) if (current or (prior and not covered)) and view.get('png') else 0.
        if name in tracked: measured = max(measured, overlap(mask, tracked[name]))
        score, claimed = max(score, measured), claimed or measured >= (.5 if prior else .70)
        cam = frame.get('public', {}).get('cameras', {}).get(name, {})
        if (covered or not prior and (name in tracked or current and view or not (xyz is not None or row.get('views')))
                or cam.get('intrinsic_K') is None or cam.get('T_world_from_optical') is None or 'size_m' not in row):
            continue
        envelope = silhouette(row, cam)
        projected = overlap(mask, envelope)
        score = max(score, projected)
        # Contact with a larger surface does not confer ownership of distinct material.
        contained = prior and (mask & envelope).sum() >= .8*mask.sum() > 0
        if contained and projected < .25 and row.get('appearance') is not None:
            color = appearance(frame, {name: mask})
            contained = color is None or np.linalg.norm(np.subtract(color, row['appearance'])) <= .12
        if (prior or not view) and (projected >= .25 or contained):
            from .attachment import pose
            transform = pose(row)
            inside = xyz is not None and np.all(abs((xyz-transform[:3,3]) @ transform[:3,:3]) <= np.array(row['size_m'])/2)
            claimed |= bool(inside or projected >= .5)
    views = row.get('views', {})
    if (candidate and current and views and masks and not claimed and not views.keys() & masks.keys()
            and uid != candidate.get('uid') and 'size_m' in row and 'size_m' in candidate
            and np.linalg.norm(np.subtract(xyz, row['xyz_m'])) <= max(.12, np.linalg.norm(row['size_m'])) and compatible(row, candidate)):
        cameras = frame.get('public', {}).get('cameras', {})
        reverse = any(overlap(decode(v), silhouette(candidate, cameras[n])) >= .3 for n,v in views.items()
                      if v.get('png') and cameras.get(n, {}).get('intrinsic_K') is not None and cameras[n].get('T_world_from_optical') is not None)
        if reverse or score >= .3 or ray_match(cameras, masks, views):
            raise ProposalRejected('identity_ambiguous: corroborate disjoint camera masks before assigning ownership.', uid)
    return score, claimed

def owners(frame, masks, known, *, prior=False, xyz=None, candidate=None):
    return {uid for uid, row in known.items() if not row.get('merged_into')
            and match_masks(frame, masks, uid, row, prior, xyz, candidate)[1]}

def check_added(frame, masks, uid, row, rows):
    """Do not let agreement in one camera outweigh a rival in a new camera."""
    from .relocate import changed_destination
    previous = rows.get(uid)
    if not previous or previous.get('held_by'):
        return
    unresolved = previous.get('identity_state') == 'unresolved'
    for name in (masks if unresolved else masks.keys() - previous.get('views', {}).keys()):
        added = {name: masks[name]}
        score = match_masks(frame, added, uid, previous, xyz=row['xyz_m'])[0]
        uncertain = unresolved and score < .2 and not changed_destination(added, frame.get('changed', {}))
        for other, peer in rows.items():
            if other == uid or peer.get('merged_into') or not compatible(row, peer) or 'size_m' not in peer:
                continue
            if (row.get('identity_verified_snapshot') == frame['sid'] and not _has_current_pixels(frame, other, peer)
                    and (peer.get('tracking') in ('lost', 'uncertain', 'occluded') or not peer.get('pose_valid', True))):
                continue
            span = np.linalg.norm(peer['size_m'])
            if np.linalg.norm(np.subtract(row['xyz_m'], peer['xyz_m'])) > span:
                continue
            rival = match_masks(frame, added, other, peer, xyz=row['xyz_m'])[0]
            if rival >= max(.3, score-.15) or uncertain and .5*span <= np.linalg.norm(previous['size_m']) <= 2*span:
                raise ProposalRejected('identity_ambiguous: new camera cannot distinguish nearby material.', other)

def check_material(frame, masks, uid, rows):
    """No other camera can outvote a competing measured owner or fill an aperture."""
    for name, mask in masks.items():
        scores = {}
        for key, peer in rows.items():
            if peer.get('merged_into') or peer.get('tracking') in ('lost', 'occluded'):
                continue
            measured = frame.get('track_masks', {}).get(key, {}).get(name)
            view = peer.get('views', {}).get(name, {})
            if measured is None and peer.get('measurement_snapshot') == frame['sid'] and view.get('png'):
                measured = decode(view)
            if measured is None or measured.shape != mask.shape:
                continue
            if aperture_leak(mask, measured):
                raise ProposalRejected('ambiguous_material: select a visible material edge outside the opening.', key)
            scores[key] = overlap(mask, measured)
        for key, score in scores.items():
            if key != uid and score >= max(.35, scores.get(uid, 0.)-.15):
                raise ProposalRejected('identity_ambiguous: competing measured material in '+name, key)

def _covered(view, peer, tracked):
    if view.get('box') and peer.get('box') and tracked is None:
        a, b = np.asarray(view['box']), np.asarray(peer['box'])
        span = np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]) + 1
        if min(span) <= 0 or not (view.get('png') and peer.get('png')):
            return min(span) > 0 and span.prod() >= .5 * min((x[2:]-x[:2]+1).prod() for x in (a, b))
    if view.get('png') and (tracked is not None or peer.get('png')):
        a, b = decode(view), tracked if tracked is not None else decode(peer)
        return a.shape == b.shape and (a & b).sum() >= .5 * min(a.sum(), b.sum()) > 0
    return False

def stationary_occlusion(frame, old, row, rows):
    """Foreign material cannot re-identify an ungrasped support, even with identical appearance."""
    if not old or 'size_m' not in old or any(r.get('held_by') or (a := r.get('attachment', {})).get('state') in
            ('confirmed', 'released', 'reacquired') or a.get('state') == 'candidate' and a.get('contact_observed') for r in (old, row)):
        return False
    width, depth, h = old['size_m']
    flat_aspect = h <= max(.015, .25 * min(width, depth)) and min(width, depth) >= .05
    static_target = bool(old.get('verified_stationary') or (not old.get('thickness_uncertain') and flat_aspect))
    relabelled = bool(row.get('label') and old.get('label') and row['label'].casefold() != old['label'].casefold())
    if (static_target or flat_aspect) and not compatible(old, {'appearance': row.get('appearance')}):
        return True
    if static_target:
        if (abs(row['xyz_m'][2] - old['xyz_m'][2]) > max(.012, .35*h) or abs(row['size_m'][2] - h) > max(.005, .45*h)
                or not np.allclose(sorted(row['size_m'][:2]), sorted((width, depth)), rtol=.4)):
            return True
    def extent_of(r):
        return half_extents(r) if 'quaternion_wxyz' in r else np.asarray(r['size_m']) / 2
    held_arms = {p.get('held_by') for u, p in rows.items() if u != old['uid'] and p.get('held_by') and not p.get('merged_into')}
    for target in (old, row):
        center, extent = np.asarray(target['xyz_m']), extent_of(target)
        for aname, arm in frame.get('public', {}).get('arms', {}).items():
            tip = arm.get('control_pose', {}).get('position')
            if tip is not None and (aname in held_arms or (static_target and relabelled)) and np.all(abs(tip - center) <= extent + [0, 0, .06]):
                return True
        for uid, peer in rows.items():
            if (uid == old['uid'] or peer.get('merged_into') or 'size_m' not in peer
                    or (not peer.get('held_by') and (peer.get('tracking') in ('lost', 'occluded', 'uncertain')
                        or not peer.get('pose_valid', True)
                        or ('visible_cameras' in peer and not peer['visible_cameras'])))):
                continue
            other, delta = extent_of(peer), peer['xyz_m'] - center
            if peer['xyz_m'][2] + other[2] < row['xyz_m'][2] - .005:
                continue  # A bearer below the observation is not foreground material.
            if not peer.get('held_by') and peer['xyz_m'][2] + other[2] <= center[2] + extent[2] - .002 and delta[2] <= -.002:
                continue  # An underlying support below this object cannot occlude it from above.
            above = peer.get('held_by') or peer['xyz_m'][2] + other[2] > center[2] + extent[2] - .002 and delta[2] >= .002
            if (static_target or above) and delta[2] >= -.005 and np.all(abs(delta[:2]) <= np.maximum(extent, other)[:2]):
                return True
            tracked = frame.get('track_masks', {}).get(uid, {})
            if (static_target or above) and any(_covered(v, peer.get('views', {}).get(n, {}), tracked.get(n)) for n,v in target.get('views', {}).items()
                   if target is row or 'wrist' not in n or old.get('measurement_snapshot') == frame['sid']):
                return True
    return False

def protected(frame, row, rows, best=None):
    """Validate the proposal before asset creation, including historical branches."""
    uid = row.get('uid')
    masks = {n: decode(v) for n,v in row.get('views', {}).items() if v.get('png')}
    if rivals := owners(frame, masks, rows, xyz=row.get('xyz_m'), candidate=row) - {uid}:
        raise ProposalRejected('identity_conflict: measured mask already owned.', *rivals)
    check_material(frame, masks, uid, rows)
    previous = (best or {}).get((uid, frame['sid']), rows.get(uid))
    check_added(frame, masks, uid, row, rows)
    return previous if dominates(previous, row, frame['sid']) else None

def dominates(previous, row, sid):
    if not previous or previous.get('measurement_snapshot') != sid:
        return False
    old, new = previous.get('views', {}), row.get('views', {})
    if len(old) > len(new) or QUALITY.get(previous.get('quality'), -1) > QUALITY.get(row.get('quality'), -1):
        return True
    common = old.keys() & new.keys()
    if any(aperture_leak(decode(new[n]), decode(old[n])) for n in common if old[n].get('png') and new[n].get('png')):
        return True
    if len(common) < 2:
        return False
    scores = [overlap(decode(old[n]), decode(new[n])) for n in common if old[n].get('png') and new[n].get('png')]
    return min(scores, default=1) < .15 and max(scores) >= .85

def _primary_color_conflict(previous, candidate):
    """True when both candidate and previous declare explicit head-noun colors that are disjoint."""
    cand_label = (candidate.get('label') or '').strip()
    if not cand_label or cand_label == 'point-selected body':
        return False
    cc, _ = _merge_subject_info(cand_label)
    if not cc:
        return False
    prev_labels = [lbl for lbl in (previous.get('label'), *(previous.get('aliases') or ())) if isinstance(lbl, str) and lbl.strip()]
    prev_colors = [pc for pl in prev_labels if (pc := _merge_subject_info(pl)[0])]
    return bool(prev_colors) and all(not (cc & pc) for pc in prev_colors)


def _label_compatible_for_stale(previous, candidate):
    cand_label = (candidate.get('label') or '').strip()
    if not cand_label or cand_label == 'point-selected body':
        return True
    prev_labels = [lbl for lbl in (previous.get('label'), *(previous.get('aliases') or ())) if isinstance(lbl, str) and lbl.strip()]
    if not prev_labels:
        return True
    ck = object_kind(cand_label)
    cc, cn = _merge_subject_info(cand_label)
    for pl in prev_labels:
        pk = object_kind(pl)
        if ck and pk and ck != pk:
            continue
        pc, pn = _merge_subject_info(pl)
        if cc and pc and not (cc & pc):
            continue
        if not (ck and pk) and cn and pn and not (cn & pn):
            continue
        return True
    return False


def in_drop_column(prev, cand):
    """A downward release can travel much farther vertically than laterally."""
    if not (prev.get('unsupported_midair') or prev.get('released_unseen')
            or prev.get('pose_source') in ('release_prediction', 'slip_loss')
            or prev.get('attachment', {}).get('state') in ('released', 'slip_loss')):
        return False
    origin, xyz = prev['xyz_m'], cand['xyz_m']
    floor = prev.get('release_support_z_m')
    if floor is None:
        floor = prev.get('support_z_m')
    radius = max(.08, float(np.linalg.norm(prev['size_m'])))
    return bool((floor is None or xyz[2] >= floor) and xyz[2] <= origin[2] + .02
                and np.linalg.norm(np.subtract(xyz[:2], origin[:2])) <= radius)

def associate(frame, candidate, known, requested=None, *, anchors=None, guard=False, hint_uid=None, relocalize_stale=False):
    views = {n:decode(v) for n,v in candidate.get('views', {}).items()}
    if not views:
        if requested in known:
            raise ProposalRejected('identity_unverified: observe the requested object again.', requested)
        return None
    claimed = set()
    ranked, conflicts, unresolved, stale = [], [], [], set()
    unresolved_scores = {}
    for uid, previous in known.items():
        if previous.get('merged_into'):
            continue
        score, owned = match_masks(frame, views, uid, previous, xyz=candidate['xyz_m'], candidate=candidate)
        if owned:
            claimed.add(uid)
        drop = in_drop_column(previous, candidate)
        if guard and not drop and uid != requested and uid not in claimed and separate_material(frame, views, previous):
            continue
        same_subject = (object_kind(previous.get('label','')) is not None and
                        previous.get('label','').casefold()==candidate.get('label','').casefold())
        stale_pose = drop or previous.get('tracking') in ('lost','uncertain','occluded') or not previous.get('pose_valid',True)
        agrees = compatible(previous, candidate) and (uid == requested or not _primary_color_conflict(previous, candidate))
        distance = float(np.linalg.norm(np.subtract(previous['xyz_m'], candidate['xyz_m'])))
        radius = max(.04, float(np.linalg.norm(previous['size_m'])))
        sz = previous.get('size_m')
        flat = bool(previous.get('verified_stationary') or (sz is not None and sz[2] <= max(.015, .25 * min(sz[:2])) and min(sz[:2]) >= .05))
        prev_hz = half_extents(previous)[2] if 'quaternion_wxyz' in previous else (sz[2] / 2 if sz is not None else 0.)
        cand_hz = half_extents(candidate)[2] if ('quaternion_wxyz' in candidate and 'size_m' in candidate) else (candidate['size_m'][2] / 2 if 'size_m' in candidate else 0.)
        above_flat = bool(flat and 'size_m' in candidate and candidate['xyz_m'][2] + cand_hz > previous['xyz_m'][2] + prev_hz + .004)
        stale_eligible = uid == requested or (not above_flat and _label_compatible_for_stale(previous, candidate))
        if stale_pose and (agrees or same_subject) and stale_eligible:
            stale.add(uid)
            if drop or not guard or uid == requested or score >= .15 or distance <= min(.12, max(.05, .75 * radius)):
                unresolved.append(uid)
                unresolved_scores[uid] = score
        if uid not in claimed and (score < .2 or distance > radius):
            continue
        if not agrees:
            if score >= .35:
                conflicts.append(uid)
            continue
        if stale_pose and frame.get('rgb') and not independent(frame['public']['cameras'], views):
            from .relocate import long_jump_error, weak
            if (distance > .12 or weak(previous) and score < .5) and long_jump_error(frame, previous, views, frame.get('changed', {})):
                continue
        if anchors is not None:
            from .recovery import needs_recovery, verify_proposal
            if needs_recovery(previous) and not verify_proposal(frame, previous, dict(candidate), anchors):
                if uid not in unresolved:
                    unresolved.append(uid)
                    unresolved_scores[uid] = score
                continue
        ranked.append((score, uid))
    ranked.sort(reverse=True)
    if claimed and (not ranked or claimed != {ranked[0][1]}):
        raise ProposalRejected('identity_conflict: measured material already belongs to another UID.', *claimed, details=conflict_details(frame, views, claimed, known))
    unique_drop = (len(unresolved) == 1 and compatible(known[unresolved[0]], candidate)
                   and in_drop_column(known[unresolved[0]], candidate))
    if (relocalize_stale or unique_drop) and not ranked and not conflicts:
        unique = unresolved[0] if not requested and len(unresolved) == 1 else None
        uid = next((u for u in (requested, hint_uid, unique) if u in stale), None)
        implicit_unique = (requested is None and hint_uid is None and uid is not None and uid == unique)
        if uid:
            check_material(frame, views, uid, known)
            check_added(frame, views, uid, candidate, known)
            from .relocate import _still_there, long_jump_error, weak
            cameras = frame['public']['cameras']
            blocked = {n: views[n] if n in views else np.zeros(c['image_size'], bool) for n,c in cameras.items()}
            prior = known[uid]
            old = {n: silhouette(prior, c) for n,c in cameras.items()
                   if c.get('intrinsic_K') is not None and c.get('T_world_from_optical') is not None}
            stayed, seen = _still_there(frame, prior, blocked, anchors=anchors)
            rivals = owners(frame, old, known) - {uid}
            if rivals or stayed:
                if implicit_unique and stayed and not rivals:
                    # Prior asset is still visibly present at its old pose, so this observation is a separate instance.
                    unresolved = [u for u in unresolved if u != uid]
                    uid = None
                else:
                    raise ProposalRejected('identity_conflict: material remains visible at the previous pose.', *(rivals or {uid}),
                                           details=conflict_details(frame, views, rivals or {uid}, known, match_basis='prior_pose_material_remaining'))
        if uid:
            if rivals := owners(frame, views, known, prior=True, xyz=candidate['xyz_m'], candidate=candidate) - {uid}:
                raise ProposalRejected('identity_conflict: relocation mask already owned.', *rivals, details=conflict_details(frame, views, rivals, known))
            if not frame.get('rgb') and not candidate.get('measurement_snapshot'):
                return uid  # Geometry-only association cannot certify a new observation.
            jump_m = float(np.linalg.norm(np.subtract(candidate['xyz_m'], prior['xyz_m'])))
            if (not (unique_drop and uid == unresolved[0]) and not independent(cameras, views) and (weak(prior) or jump_m > .12) and
                    (not seen or long_jump_error(frame, prior, views, frame.get('changed', {})))):
                if implicit_unique:
                    candidate['identity_state'] = 'unresolved'
                    candidate['candidates'] = [uid]
                    check_material(frame, views, None, known)
                    return None
                jump_err = long_jump_error(frame, prior, views, frame.get('changed', {})) if seen else 'departure_unseen_at_prior_pose'
                exc = ProposalRejected('identity_unresolved: unverified relocation.', uid,
                                       details=conflict_details(frame, views, {uid}, known, match_basis='requested_or_unique_stale_match'))
                exc.relocation_diagnostics = dict(
                    matched_uid=uid,
                    association_basis='requested_or_unique_stale_match',
                    relocation_blocker=jump_err,
                    view_independence='single_calibrated_view' if len(views) < 2 else 'insufficient_inter_camera_angle',
                    prior_weak=bool(weak(prior)),
                    displacement_m=round(jump_m, 4),
                    prior_departure_seen=bool(seen),
                )
                raise exc
            candidate['identity_verified_snapshot'] = frame['sid']
            return uid
    if (not ranked and not conflicts and requested in unresolved and len(unresolved) > 1
            and compatible(known[requested], candidate)
            and all(not _has_current_pixels(frame, u, known[u]) for u in unresolved if u != requested)):
        # A stale duplicate with no pixels cannot compete with an explicit observation.
        candidate['identity_verified_snapshot'] = frame['sid']
        ranked.append((unresolved_scores[requested], requested))
    if requested and (not ranked or ranked[0][1] != requested):
        matched_or_req = {ranked[0][1] if ranked else requested}
        raise ProposalRejected('identity_conflict: requested UID does not match the observed material.',
                               *matched_or_req,
                               details=conflict_details(frame, views, matched_or_req, known, match_basis='requested_uid_mismatch'))
    if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < .15:
        raise ProposalRejected('identity_ambiguous: obtain another view before changing or creating a UID.',
                               ranked[0][1], ranked[1][1],
                               details=conflict_details(frame, views, {ranked[0][1], ranked[1][1]}, known, match_basis='ambiguous_mask_ranking'))
    if conflicts and (not ranked or ranked[0][0] < .65):
        raise ProposalRejected('identity_conflict: overlapping material has incompatible identity or appearance.', *conflicts, details=conflict_details(frame, views, conflicts, known))
    if not ranked and unresolved:
        if requested is None and all(unresolved_scores.get(u, 0.) < .15 for u in unresolved):
            candidate['identity_state'] = 'unresolved'
            candidate['candidates'] = list(unresolved)[:4]
            check_material(frame, views, None, known)
            return None
        raise ProposalRejected('identity_unresolved: potentially matching lost assets '+', '.join(unresolved)+
                              ' may have moved. Re-observe them in current views before creating another UID.',
                               *unresolved,
                               details=conflict_details(frame, views, unresolved, known, match_basis='stale_label_or_appearance_match'))
    uid = ranked[0][1] if ranked else None
    check_material(frame, views, uid, known)
    if not uid:
        return None
    check_added(frame, views, uid, candidate, known)
    if anchors is not None:
        from .recovery import needs_recovery
        if needs_recovery(known[uid]):
            candidate['identity_verified_snapshot'] = frame['sid']
    return uid

def _stale_for_merge(row, snapshot_id):
    return (not row.get('pose_valid', True)
            or row.get('tracking') in ('lost', 'uncertain', 'occluded')
            or (row.get('measurement_snapshot') != snapshot_id and not row.get('visible_cameras')))

def _size_compatible_for_merge(source, target):
    s1, s2 = np.asarray(source.get('size_m', ()), float), np.asarray(target.get('size_m', ()), float)
    if s1.shape != (3,) or s2.shape != (3,) or not (np.isfinite(s1).all() and np.isfinite(s2).all()):
        return False
    m1, m2 = float(np.max(s1)), float(np.max(s2))
    return min(m1, m2) > 0 and max(m1, m2) / min(m1, m2) <= 2.4

def _departed_in_frame(frame, stale_row, live_row, rows, *, anchors=None, head_refs=None):
    if not frame or not frame.get('rgb') or 'public' not in frame:
        return False
    cameras = frame['public'].get('cameras', {})
    if not cameras:
        return False
    from .relocate import _still_there
    sid = frame.get('sid')
    live_views = ({n: decode(v) for n, v in (live_row or {}).get('views', {}).items() if v.get('png')}
                  if live_row and live_row.get('measurement_snapshot') == sid else {})
    tracked = frame.get('track_masks', {})
    blocked = {}
    for name, cam in cameras.items():
        mask = np.zeros(cam['image_size'], bool)
        if name in live_views and live_views[name].shape == mask.shape:
            mask |= live_views[name]
        if live_row and live_row.get('uid') in tracked and name in tracked[live_row['uid']]:
            tm = np.asarray(tracked[live_row['uid']][name], bool)
            if tm.shape == mask.shape:
                mask |= tm
        for uid, peer in (rows or {}).items():
            if uid in {stale_row.get('uid'), (live_row or {}).get('uid')} or peer.get('merged_into'):
                continue
            if uid in tracked and name in tracked[uid]:
                pm = np.asarray(tracked[uid][name], bool)
                if pm.shape == mask.shape:
                    mask |= pm
            elif peer.get('measurement_snapshot') == sid and peer.get('views', {}).get(name, {}).get('png'):
                pm = decode(peer['views'][name])
                if pm.shape == mask.shape:
                    mask |= pm
        blocked[name] = mask
    stayed_cam, seen = _still_there(frame, stale_row, blocked, anchors=anchors, head_refs=head_refs)
    return bool(seen and stayed_cam is None)

_MERGE_COLORS = frozenset({
    'red', 'yellow', 'blue', 'green', 'orange', 'purple', 'pink',
    'white', 'black', 'brown', 'cyan', 'gold', 'golden', 'gray', 'grey',
})


def _merge_subject_info(label):
    head = re.split(
        r'\b(?:in|inside|into|from|on|at|near|under|above|below|behind|beside|between|with|covering|directly|held|grasped|gripped|carried|by)\b',
        (label or '').casefold(),
        maxsplit=1,
    )[0]
    words = re.findall(r'[a-z0-9]+', head)
    colors = {'gold' if w == 'golden' else ('gray' if w == 'grey' else w)
              for w in words if w in _MERGE_COLORS}
    stop = _MERGE_COLORS | {
        'a', 'an', 'the', 'of', 'dark', 'light', 'pale', 'bright', 'side', 'face',
        'top', 'bottom', 'edge', 'part', 'fragment', 'shaped', 'small', 'large',
        'table', 'tabletop', 'counter', 'object', 'item', 'piece', 'thing',
    }
    nouns = {w[:-1] if len(w) > 3 and w.endswith('s') and not w.endswith('ss') else w
             for w in words if w not in stop}
    return colors, nouns


def _merge_compatible(source, target, snapshot_id):
    if compatible(source, target):
        return True
    ak, bk = object_kind(source.get('label', '')), object_kind(target.get('label', ''))
    if ak and bk and ak != bk:
        return False
    if not (_stale_for_merge(source, snapshot_id) or _stale_for_merge(target, snapshot_id)):
        return False
    cs, ns = _merge_subject_info(source.get('label', ''))
    ct, nt = _merge_subject_info(target.get('label', ''))
    if not cs or not ct or cs != ct or not (ns & nt):
        return False
    x, y = source.get('appearance'), target.get('appearance')
    return x is not None and y is not None and float(np.linalg.norm(np.subtract(x, y))) <= .45


def verify_merge(source, target, snapshot_id, *, frame=None, rows=None, anchors=None, head_refs=None):
    if not _merge_compatible(source, target, snapshot_id):
        raise RequestRejected('Cannot merge conflicting identities or appearances.')
    if source.get('held_by') != target.get('held_by'):
        raise RequestRejected('Gripper bindings disagree; re-observe before merging.')
    if source.get('measurement_snapshot') == snapshot_id and target.get('measurement_snapshot') == snapshot_id:
        common = set(source.get('views', {})) & set(target.get('views', {}))
        if len(common) < 2 or any(overlap(decode(source['views'][n]), decode(target['views'][n])) < .75 for n in common):
            raise RequestRejected('Merge requires agreeing measured masks in at least two current views.')
        if np.linalg.norm(np.subtract(source['xyz_m'], target['xyz_m'])) > min(np.linalg.norm(source['size_m']), np.linalg.norm(target['size_m'])) * .25:
            raise RequestRejected('Object centers disagree; do not merge separate bodies.')
        return
    if not _size_compatible_for_merge(source, target):
        raise RequestRejected('Object sizes disagree; do not merge separate bodies.')
    src_stale = _stale_for_merge(source, snapshot_id)
    tgt_stale = _stale_for_merge(target, snapshot_id)
    if not src_stale and not tgt_stale:
        raise RequestRejected('Re-observe both UIDs in the current snapshot before merging.')
    max_diag = max(float(np.linalg.norm(source['size_m'])), float(np.linalg.norm(target['size_m'])))
    xy_dist = float(np.linalg.norm(np.subtract(source['xyz_m'][:2], target['xyz_m'][:2])))
    z_dist = abs(float(source['xyz_m'][2]) - float(target['xyz_m'][2]))
    colocated_prior = xy_dist <= max(.045, .65 * max_diag) and z_dist <= max(.035, .75 * max_diag)
    if src_stale and tgt_stale:
        if not colocated_prior:
            raise RequestRejected('Re-observe at least one UID in the current snapshot before merging distant lost tracks.')
        return
    stale_row, live_row = (source, target) if src_stale else (target, source)
    if xy_dist <= .35 * max_diag and z_dist <= .5 * max_diag:
        return
    if not _departed_in_frame(frame, stale_row, live_row, rows, anchors=anchors, head_refs=head_refs):
        raise RequestRejected('Material remains visible at the previous pose; do not merge separate bodies.')
