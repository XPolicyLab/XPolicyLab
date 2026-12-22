"""Bounded mask search and exclusive identity evidence for the current exposure."""
from __future__ import annotations

import numpy as np

from scipy.ndimage import label as _cc_label, shift as _shift_mask

from twin_rua.services.environment.contracts import RequestRejected
from .identity import check_added
from .attachment import half_height, reference, release_support
from .features import features
from .recovery import appearance_conflict, mask_reason, needs_recovery, pixels, signature
from .relocate import _centroid, ray_plane
from .validation import appearance, chroma, compatible, material_mask, overlap, silhouette


def _is_step_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _extrapolated_pose(host, frame, uid, row):
    """Return predicted planar xyz for an unheld object with active motion velocity, else None."""
    if not features(host).tracking_fix:
        return None
    tracks = getattr(host, 'motion_tracks', None)
    if not isinstance(tracks, dict):
        return None
    track = tracks.get(uid)
    if not isinstance(track, dict) or track.get('velocity_xy') is None:
        return None
    if (row.get('held_by') or row.get('unsupported_midair')
            or row.get('attachment', {}).get('state') in ('candidate', 'confirmed', 'suspect', 'released')
            or uid in getattr(host, 'contact_since_fit', ())
            or 'xyz_m' not in row or 'size_m' not in row):
        return None
    cur_step = frame.get('step')
    prev_step = track.get('step')
    if not _is_step_int(cur_step) or not _is_step_int(prev_step):
        return None
    dt = cur_step - prev_step
    if not (1 <= dt <= 45):
        return None
    vel = np.asarray(track['velocity_xy'], float)
    if vel.ndim != 1 or vel.size < 2 or not np.isfinite(vel[:2]).all():
        return None
    delta_xy = vel[:2] * dt
    dist = float(np.linalg.norm(delta_xy))
    if not (0.005 <= dist <= 0.30) or not np.isfinite(delta_xy).all():
        return None
    xyz = np.asarray(row['xyz_m'], float)
    return [float(xyz[0] + delta_xy[0]), float(xyz[1] + delta_xy[1]), float(xyz[2])]


def _changed_motion_prompts(frame, name, uid, row, pred, predicted, robot, changed):
    """When an unheld object's own prior pixels changed, sample up to 2 nearby changed blobs."""
    ch_map = changed.get(name)
    if ch_map is None or ch_map.shape != pred.shape or pred.sum() < 40:
        return []
    if (pred & ch_map).sum() < max(20, .25 * pred.sum()):
        return []
    camera = frame['public']['cameras'][name]
    if camera.get('intrinsic_K') is None or camera.get('T_world_from_optical') is None:
        return []
    other_mask = robot[name].copy()
    if other_mask.shape != ch_map.shape:
        return []
    for (ouid, oname), omask in predicted.items():
        if oname == name and ouid != uid and omask.shape == other_mask.shape:
            other_mask |= omask
    region_mask = ch_map & ~other_mask
    labels, count = _cc_label(region_mask)
    if count == 0:
        return []
    areas = np.bincount(labels.ravel())[1:]
    pred_area = float(pred.sum())
    rgb = pixels(frame, name)
    color = row.get('appearance')
    chromatic = (color is not None and len(color) == 3
                 and np.isfinite(color).all() and float(np.ptp(color)) >= 0.05)
    xyz = np.asarray(row['xyz_m'], float)
    cands = []
    for idx in np.argsort(-areas)[:10]:
        area = int(areas[idx])
        if area < 40:
            break
        if not (.25 * pred_area <= area <= 4.0 * pred_area):
            continue
        blob = labels == (idx + 1)
        pt = _centroid(blob)
        seed = ray_plane(camera, pt, float(xyz[2]))
        if seed is None:
            continue
        dist = float(np.linalg.norm(seed[:2] - xyz[:2]))
        if not (0.008 <= dist <= 0.12):
            continue
        if chromatic and rgb is not None and rgb.shape[:2] == blob.shape:
            med_c = np.median(chroma(rgb[blob]), axis=0)
            if float(np.linalg.norm(med_c - color)) > .15:
                continue
        cands.append((dist, [int(pt[0]), int(pt[1])]))
    cands.sort(key=lambda item: item[0])
    return [pt for _, pt in cands[:2]]


def _shifted_rigid_match(host, frame, uid, row, name, pred, mask, changed, extrap_info=None):
    """Strict 6-gate shifted-rigid verification for an unheld moving object."""
    if not features(host).tracking_fix:
        return None
    if (row.get('held_by') or row.get('unsupported_midair') or not row.get('pose_valid', True)
            or row.get('attachment', {}).get('state') in ('candidate', 'confirmed', 'suspect', 'released')
            or uid in getattr(host, 'contact_since_fit', ())
            or 'xyz_m' not in row or 'size_m' not in row):
        return None
    ref_mask = extrap_info[0] if extrap_info is not None else pred
    if ref_mask.shape != mask.shape or pred.shape != mask.shape:
        return None
    if ref_mask.sum() < 40 or not (.65 <= mask.sum() / ref_mask.sum() <= 1.50):
        return None
    anchors = getattr(host, 'appearance_references', None)
    anchor = anchors.get(uid, {}).get(name) if isinstance(anchors, dict) else None
    if anchor is None:
        return None
    sig = signature(pixels(frame, name), mask)
    if sig is None or appearance_conflict(anchor, sig):
        return None
    ch_map = changed.get(name)
    if ch_map is None or ch_map.shape != mask.shape:
        return None
    vacated = pred & ~mask
    arrived = mask & ~pred
    if vacated.sum() < 20 or (vacated & ch_map).sum() < max(15, .25 * vacated.sum()):
        return None
    if arrived.sum() < 20 or (arrived & ch_map).sum() < max(15, .35 * arrived.sum()):
        return None
    offset = np.argwhere(mask).mean(0) - np.argwhere(ref_mask).mean(0)
    if float(np.linalg.norm(offset)) < 3.0:
        return None
    shifted_iou = float(overlap(mask, _shift_mask(ref_mask, np.rint(offset), order=0)))
    if shifted_iou < .65:
        return None
    camera = frame['public']['cameras'][name]
    if camera.get('intrinsic_K') is None or camera.get('T_world_from_optical') is None:
        return None
    xyz = np.asarray(row['xyz_m'], float)
    seed_pt = ray_plane(camera, _centroid(mask), float(xyz[2]))
    if seed_pt is None:
        return None
    ref_xy = np.asarray(extrap_info[1], float) if extrap_info is not None else xyz[:2]
    max_dist = .08 if extrap_info is not None else .12
    dist = float(np.linalg.norm(seed_pt[:2] - ref_xy))
    if dist > max_dist or (extrap_info is None and dist < .008):
        return None
    track = (getattr(host, 'motion_tracks', None) or {}).get(uid)
    if isinstance(track, dict) and track.get('velocity_xy') is not None:
        v_xy = np.asarray(track['velocity_xy'], float)
        if v_xy.ndim != 1 or v_xy.size < 2 or not np.isfinite(v_xy[:2]).all():
            return None
        if float(np.dot(seed_pt[:2] - xyz[:2], v_xy[:2])) <= 0.0:
            return None
    return shifted_iou, [float(seed_pt[0]), float(seed_pt[1])], dist


def collect(host, frame, rows, predicted, robot, fractions, limits):
    prompts, ids, references, extrap_refs = {}, {}, {}, {}
    changed = frame.get('changed') or {}
    tracking_fix = features(host).tracking_fix
    for uid, row in rows.items():
        if uid in frame.get('_burst_candidates', {}) or row.get('pending_post_release_burst'):
            continue
        stationary = reference(row)
        extrap_xyz = _extrapolated_pose(host, frame, uid, row) if tracking_fix else None
        for name, camera in frame['public']['cameras'].items():
            pred = predicted[uid, name]
            refs = [pred]
            if stationary is not None:
                refs.append(silhouette(stationary, camera) & ~robot[name])
            falling = row.get('unsupported_midair') or row.get('attachment', {}).get('state') in ('released', 'suspect')
            if falling and (support := release_support(row, frame)) is not None:
                origin = row.get('release_xyz_m', row['xyz_m'])
                landed = dict(row, xyz_m=[*origin[:2], support + half_height(row)])
                refs.append(silhouette(landed, camera) & ~robot[name])
            if extrap_xyz is not None and not falling and name in changed and camera.get('intrinsic_K') is not None and camera.get('T_world_from_optical') is not None:
                extrap_mask = silhouette(dict(row, xyz_m=extrap_xyz), camera) & ~robot[name]
                if extrap_mask.sum() >= 25:
                    refs.append(extrap_mask)
                    extrap_refs[uid, name] = (extrap_mask, extrap_xyz[:2])
            references[uid, name] = refs
            points = []
            for index, mask in enumerate(refs):
                if not mask.any():
                    continue
                if index == 0 and fractions[uid, name] < limits.get('min_visible', .3):
                    continue
                y, x = np.nonzero(mask)
                i = np.argmin((y-y.mean())**2 + (x-x.mean())**2)
                points.append([int(y[i]), int(x[i])])
                if falling:
                    dy, dx = max(2, int(np.ptp(y)/2)), max(2, int(np.ptp(x)/2))
                    for oy, ox in ((dy, 0), (-dy, 0), (0, dx), (0, -dx)):
                        py, px = int(y[i])+oy, int(x[i])+ox
                        if 0 <= py < mask.shape[0] and 0 <= px < mask.shape[1] and not robot[name][py, px]:
                            points.append([py, px])
            if (tracking_fix and (uid, name) not in extrap_refs and not falling and not row.get('held_by')
                    and row.get('pose_valid', True) and uid not in getattr(host, 'contact_since_fit', ())
                    and row.get('attachment', {}).get('state') not in ('candidate', 'confirmed', 'suspect', 'released')):
                points.extend(_changed_motion_prompts(frame, name, uid, row, pred, predicted, robot, changed))
            for point in sorted(set(map(tuple, points))):
                prompts.setdefault(name, []).append(list(point))
                ids.setdefault(name, []).append(uid)
    result = host.sam.frame_points(frame['rgb'], prompts) if prompts else {}
    masks = {uid: {} for uid in rows}
    scores = {uid: {} for uid in rows}
    confidence = {uid: {} for uid in rows}
    motion_seeds = {}
    motion_shifted_uids = set()
    normal_head_uids = set()
    recovery = features(host).recovery
    anchors_map = getattr(host, 'appearance_references', None) or {}
    for name in sorted(result, key=lambda n: n != 'head'):
        items = result[name]
        options = {}
        for uid, item in zip(ids[name], items, strict=True):
            if item.status != 'matched':
                continue
            mask = material_mask(item.mask, robot[name])
            if mask is None:
                continue
            refs = references[uid, name]
            pred = predicted[uid, name]
            match = max((overlap(mask, ref) for ref in refs), default=0.)
            area = max((ref.sum() for ref in refs), default=0)
            extrap_info = extrap_refs.get((uid, name))
            is_normal = True
            seed_xy = None
            from_shifted = False
            shift_dist = 0.0
            pred_match = overlap(mask, pred) if pred.shape == mask.shape else 0.0
            if extrap_info is not None:
                extrap_mask, extrap_xy = extrap_info
                extrap_match = overlap(mask, extrap_mask) if extrap_mask.shape == mask.shape else 0.0
                if extrap_match > pred_match and pred_match < .7:
                    anchor = anchors_map.get(uid, {}).get(name) if isinstance(anchors_map, dict) else None
                    sig = signature(pixels(frame, name), mask)
                    if anchor is None or sig is None or appearance_conflict(anchor, sig):
                        if anchor is not None and appearance_conflict(anchor, sig):
                            frame.setdefault('identity_rejections', {}).setdefault(uid, set()).add('appearance_conflict')
                        continue
                    ch_map = changed.get(name)
                    if ch_map is None or ch_map.shape != mask.shape or (mask & ch_map).sum() < max(15, .15 * mask.sum()):
                        continue
                    cam = frame['public']['cameras'][name]
                    pt = (ray_plane(cam, _centroid(mask), float(rows[uid]['xyz_m'][2]))
                          if cam.get('intrinsic_K') is not None and cam.get('T_world_from_optical') is not None else None)
                    if pt is None or float(np.linalg.norm(pt[:2] - extrap_xy)) > .08:
                        continue
                    seed_xy = [float(pt[0]), float(pt[1])]
            if match < .15 or not .25 <= mask.sum()/max(area, 1) <= 4:
                shifted = _shifted_rigid_match(host, frame, uid, rows[uid], name, pred, mask, changed, extrap_info)
                if shifted is None:
                    continue
                match, seed_xy, shift_dist = shifted
                is_normal = False
                from_shifted = True
            elif not compatible(rows[uid], dict(appearance=appearance(frame, {name:mask}))):
                continue
            elif recovery and (match < .5 or needs_recovery(rows[uid])):
                reason = mask_reason(mask, refs, signature(pixels(frame, name), mask),
                                     anchors_map.get(uid, {}).get(name) if isinstance(anchors_map, dict) else None)
                if reason:
                    shifted = (_shifted_rigid_match(host, frame, uid, rows[uid], name, pred, mask, changed, extrap_info)
                               if reason == 'insufficient_silhouette_coverage' else None)
                    if shifted is not None:
                        match, seed_xy, shift_dist = shifted
                        is_normal = False
                        from_shifted = True
                    else:
                        frame.setdefault('identity_rejections', {}).setdefault(uid, set()).add(reason)
                        continue
            options.setdefault(uid, []).append((is_normal, match, mask, float(getattr(item, 'score', 0) or 0), seed_xy, from_shifted, shift_dist, pred_match))
        selected = {}
        for uid, values in options.items():
            normals = [v for v in values if v[0]]
            if normals:
                selected[uid] = max(normals, key=lambda v: v[1])
                continue
            # Shifted-rigid fallback: deduplicate same-object masks and reject ambiguous identical twins.
            distinct = []
            for v in sorted(values, key=lambda item: (item[6], -item[1])):
                if not any(overlap(v[2], d[2]) >= .3 for d in distinct):
                    distinct.append(v)
            if len(distinct) == 1 or (len(distinct) >= 2 and distinct[0][6] < .6 * distinct[1][6]):
                selected[uid] = distinct[0]
        rejected = set()
        keys = list(selected)
        for i, uid in enumerate(keys):
            for other in keys[i+1:]:
                a, b = selected[uid], selected[other]
                if overlap(a[2], b[2]) < .6:
                    continue
                if abs(a[1]-b[1]) < .15:
                    rejected.update((uid, other))
                else:
                    rejected.add(uid if a[1] < b[1] else other)
        for uid, (_, score, mask, certainty, seed_xy, from_shifted, _, pred_match) in selected.items():
            if uid in rejected:
                continue
            try:
                check_added(frame, {name:mask}, uid, rows[uid], rows)
            except RequestRejected:
                continue
            masks[uid][name] = mask
            scores[uid][name] = score
            confidence[uid][name] = certainty
            if name == 'head' and seed_xy is None and pred_match >= .7:
                normal_head_uids.add(uid)
                motion_seeds.pop(uid, None)
                motion_shifted_uids.discard(uid)
            elif seed_xy is not None and uid not in normal_head_uids and (uid not in motion_seeds or name == 'head'):
                motion_seeds[uid] = seed_xy
                if from_shifted:
                    motion_shifted_uids.add(uid)
    if motion_seeds:
        frame['_motion_seeds'] = motion_seeds
    if motion_shifted_uids:
        frame['_motion_shifted_uids'] = motion_shifted_uids
    # Count cameras, not search points, when deciding tracking quality.
    ious = {uid: [scores[uid].get(n, 0.) for n in ids if uid in ids[n]] for uid in rows}
    return masks, scores, confidence, ious, sum(map(len, ids.values()))
