"""Episode-local appearance evidence for identity through contact and occlusion."""
from io import BytesIO

import numpy as np
from PIL import Image

from .validation import decode, overlap, silhouette

def pixels(frame, camera):
    cache = frame.setdefault('_recovery_rgb', {})
    if camera not in cache:
        data = frame.get('rgb', {}).get(camera)
        cache[camera] = np.asarray(Image.open(BytesIO(data)).convert('RGB')) if isinstance(data, bytes) and data else None
    return cache[camera]

def signature(rgb, mask):
    if rgb is None or mask.sum() < 24:
        return None
    sample = rgb[mask]
    return np.stack([np.bincount(sample[:, c] // 32, minlength=8)
                     for c in range(3)]) / len(sample)

def appearance_conflict(anchor, current):
    return current is None or np.abs(np.cumsum(anchor-current, axis=1)).sum(axis=1).mean() / 7 > .24

def mask_reason(mask, references, current, anchor):
    """Require appreciable silhouette coverage and reject strong appearance conflicts."""
    fits = any(ref.any() and overlap(mask, ref) >= .35
               and (mask & ref).sum() >= .55 * ref.sum() for ref in references)
    if not fits:
        return 'insufficient_silhouette_coverage'
    if current is None:
        return 'insufficient_rgb'
    if anchor is not None:
        if appearance_conflict(anchor, current):
            return 'appearance_conflict'
    elif not any(overlap(mask, ref) >= .55 for ref in references):
        return 'no_appearance_reference'
    return None

def needs_recovery(row):
    return (row.get('attachment', {}).get('state') in
            ('candidate', 'confirmed', 'suspect', 'released', 'unresolved')
            or row.get('tracking') in ('lost', 'occluded', 'uncertain')
            or row.get('identity_state') == 'unresolved')

def remember(references, frame, row):
    """Preserve the first compatible reference for each UID and camera."""
    if row.get('measurement_snapshot') != frame['sid'] or not row.get('pose_valid', True):
        return
    uid = row.get('uid')
    if not uid:
        return
    anchors = references[uid] = references.get(uid, {}).copy()
    # Only verified recoveries may add a viewpoint.
    if needs_recovery(row) and row.get('identity_verified_snapshot') != frame['sid']:
        return
    for name, view in row.get('views', {}).items():
        if name not in anchors:
            profile = signature(pixels(frame, name), decode(view))
            if profile is not None:
                anchors[name] = profile

def verify_proposal(frame, previous, candidate, anchors):
    """Check a reconstructed candidate in its own measured views before reuse."""
    checked = []
    for name, view in candidate.get('views', {}).items():
        camera = frame.get('public', {}).get('cameras', {}).get(name)
        if not camera or camera.get('intrinsic_K') is None:
            continue
        mask = decode(view)
        prev_uid = previous.get('uid') if isinstance(previous, dict) else None
        ref_anchor = anchors.get(prev_uid, {}).get(name) if (anchors and prev_uid) else None
        checked.append(mask_reason(mask, [silhouette(candidate, camera)],
                                   signature(pixels(frame, name), mask),
                                   ref_anchor))
    if checked and all(reason is None for reason in checked):
        candidate['identity_verified_snapshot'] = frame['sid']
        return True
    return False
