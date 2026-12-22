"""Advisory registration, visibility and visual similarity history (RD_TWIN_HISTORY)."""
from __future__ import annotations

import json

import numpy as np
from scipy import ndimage

SIMILAR_COLOR = .05   # chromaticity distance between row appearances
SIMILAR_SIZE = 1.5    # largest ratio between sorted row extents
KEEP_FRAMES = 32      # thinned earlier scene frames kept for the look-back
SCALE = 4             # downsampling of kept frames
REGISTERED_BY = {'reconstruction': 'robot_model_locate', 'identity': 'twin_maintainer',
                 'host': 'twin_tracking', 'identity_resolution': 'robot_model_identity',
                 'asset_restore': 'robot_model_asset_restore'}
# What identity_state values actually checked, so no bare "verified" is implied.
IDENTITY_MEANING = {'observed': 'matched_its_own_track_when_last_updated',
                    'retained': 'carried_from_its_own_earlier_track_without_new_match',
                    'unresolved': 'not_matched_to_its_own_track'}

def scene_camera(frame):
    names = list((frame or {}).get('public', {}).get('cameras', {}))
    return next((n for n in names if 'head' in n), names[0] if names else None)

def remember_frame(host, frame):
    """Keep a thinned, downsampled copy of the scene camera for later look-backs."""
    from .recovery import pixels
    name = scene_camera(frame)
    rgb = pixels(frame, name) if name else None
    if rgb is None or frame.get('step') is None:
        return
    kept = host.history_frames
    if kept and kept[-1][0] == frame['step']:
        return
    kept.append((frame['step'], name, rgb[::SCALE, ::SCALE].copy()))
    if len(kept) > KEEP_FRAMES:
        # Halve the older history; the first frame of the episode is always kept.
        host.history_frames = kept[:1] + kept[1:-KEEP_FRAMES // 2:2] + kept[-KEEP_FRAMES // 2:]

def similar(a, b):
    from .validation import object_kind
    x, y = a.get('appearance'), b.get('appearance')
    if x is None or y is None or 'size_m' not in a or 'size_m' not in b:
        return False
    ak, bk = object_kind(a.get('label', '')), object_kind(b.get('label', ''))
    if ak and bk and ak != bk:
        return False
    sa, sb = np.sort(a['size_m']), np.sort(b['size_m'])
    ratio = np.maximum(sa, sb) / np.maximum(np.minimum(sa, sb), 1e-3)
    return float(np.linalg.norm(np.subtract(x, y))) <= SIMILAR_COLOR and float(ratio.max()) <= SIMILAR_SIZE

def look_back(host, frame, row):
    """Earliest kept earlier frame with a region of this row's colour and about its size."""
    from .validation import silhouette
    color = row.get('appearance')
    name = scene_camera(frame)
    if color is None or name is None or 'xyz_m' not in row:
        return None
    camera = frame['public']['cameras'][name]
    if camera.get('intrinsic_K') is None or camera.get('T_world_from_optical') is None:
        return None
    expected = silhouette(row, camera).sum() / SCALE**2
    if expected < 2:
        return None
    for step, kept_name, rgb in host.history_frames:
        if step >= frame.get('step', 0) or kept_name != name:
            continue
        chroma = rgb.astype(float) / np.maximum(rgb.sum(axis=2, keepdims=True), 30)
        near = np.linalg.norm(chroma - np.asarray(color), axis=2) <= SIMILAR_COLOR
        labels, count = ndimage.label(near)
        if count and np.any((lambda a: (a >= .3 * expected) & (a <= 3 * expected))(
                ndimage.sum_labels(near, labels, np.arange(1, count + 1)))):
            return step
    return None

def observe(host, frame, rows, changes, event, tracking_frame):
    """Update histories after a publish; called with the host condition held."""
    history = host.object_history
    frame = frame or {}
    step = frame.get('step', getattr(host, 'native_step', None))
    if host.history_start is None:
        host.history_start = step
    for uid, kind in changes:
        if kind == 'new' and uid not in history and uid in rows:
            history[uid] = dict(first_registered_step=step, registered_by=REGISTERED_BY.get(event, event),
                                visible=True, last_seen_step=step, left_view_steps=[],
                                similar_material_seen_from_step=look_back(host, frame, rows[uid]),
                                label=rows[uid].get('label'))
            history[uid]['label_by'] = history[uid]['registered_by']
        elif uid in history and uid in rows and rows[uid].get('label') != history[uid]['label']:
            # Labels are text from whoever registered or revised the row, never a Twin judgement.
            history[uid].update(label=rows[uid].get('label'), label_by=REGISTERED_BY.get(event, event))
    if not tracking_frame:
        return
    for uid, item in history.items():
        row = rows.get(uid)
        if row is None or row.get('merged_into'):
            continue
        visible = bool(row.get('visible_cameras')) or bool(row.get('held_by'))
        if item['visible'] and not visible:
            item['left_view_steps'] = (item['left_view_steps'] + [step])[-4:]
            item['left_view_count'] = item.get('left_view_count', 0) + 1
        item['visible'] = visible
        if visible:
            item['last_seen_step'] = step

def _state(row, item):
    return 'held' if row.get('held_by') else 'in_view' if item['visible'] else 'out_of_view'

def summary(host, uid, full=True):
    """History fields for one row; the short form keeps only the registration step."""
    item, row = host.object_history.get(uid), host.rows.get(uid)
    if item is None or row is None:
        return None
    if not full:
        return dict(first_registered_step=item['first_registered_step'])
    out = dict(first_registered_step=item['first_registered_step'], registered_by=item['registered_by'],
               label_by=item['label_by'],
               registered_after_episode_start=item['first_registered_step'] != host.history_start,
               in_view_since_registration=not item.get('left_view_count'), now=_state(row, item),
               last_seen_step=item['last_seen_step'])
    if item.get('left_view_count'):
        out['left_view_count'] = item['left_view_count']
    if item['similar_material_seen_from_step'] is not None:
        out['similar_material_seen_from_step'] = item['similar_material_seen_from_step']
    if row.get('identity_state') in IDENTITY_MEANING:
        out['identity_state_means'] = IDENTITY_MEANING[row['identity_state']]
    alike = [[u, other['first_registered_step'], _state(host.rows[u], other)]
             for u, other in sorted(host.object_history.items(), key=lambda kv: kv[1]['first_registered_step'])
             if u != uid and u in host.rows and not host.rows[u].get('merged_into') and similar(row, host.rows[u])]
    out['similar_objects_registered'] = len(alike)
    if alike:
        out['similar_objects'] = alike[:4]  # [uid, first_registered_step, now]
    return out

def annotate(host, block, preferred, queried, limit):
    """Fit history after the object rows, prioritizing queried, acted-on and held UIDs."""
    rows = [r for r in block.get('objects', []) if r.get('uid') in host.rows]
    def first(r):
        return r['uid'] == preferred or queried or bool(host.rows[r['uid']].get('held_by'))
    size = len(json.dumps(block).encode())
    from .features import features
    compact_others = features(host).compact_budget and len(rows) >= 6
    passes = ((True, True), (False, None)) if compact_others else ((True, True), (True, False), (False, None))
    for want_full, want_first in passes:
        for r in rows:
            if 'history' in r or (want_first is not None and first(r) != want_first):
                continue
            h = summary(host, r['uid'], full=want_full)
            if h and size + (cost := len(json.dumps(h).encode()) + len(', "history": ')) <= limit:
                r['history'] = h
                size += cost

def recap(host, uid):
    """One neutral line for the first receipt in which a row is held."""
    item = summary(host, uid)
    if item is None:
        return None
    others = ', '.join(f'{u} (registered step {s}, {now})' for u, s, now in item.get('similar_objects', []))
    seen = item.get('similar_material_seen_from_step')
    return (f'Twin history for held {uid}: registered at step {item["first_registered_step"]} by '
            f'{item["registered_by"]}; ' + ('in view since then' if item['in_view_since_registration']
                                            else f'left view {item.get("left_view_count", 0)} time(s)')
            + (f'; similar colour and size seen from step {seen}' if seen is not None else '')
            + (f'; similar registered objects: {others}' if others else '; no similar registered objects')
            + '. Observation only.')
