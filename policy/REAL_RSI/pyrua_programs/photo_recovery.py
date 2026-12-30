"""Verify public, recorded head RGB after the picking arm has cleared the basket."""
import re
import json

import cv2
import numpy as np


def contained_target(rgb, reference, segmenter):
    box = reference.get('box')
    phrases = reference.get('phrases', ())
    if not box or not phrases:
        return False, []
    x, y, right, bottom = map(int, box)
    h, w = rgb.shape[:2]
    if not (0 <= x < right <= w and 0 <= y < bottom <= h):
        return False, []
    board = np.s_[max(0, y-3):min(h, bottom+3), max(0, x-3):min(w, right+3)]
    masked = rgb.copy()
    masked[board] = 0
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    blue = cv2.inRange(hsv, (88, 12, 100), (112, 110, 255))
    blue[rgb[:, :, 2].astype(np.int16) - rgb[:, :, 0] < 8] = 0
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    blue[board] = 0
    votes = []
    for phrase in dict.fromkeys(phrases):
        result = segmenter.segment(masked, text_prompt=phrase, min_score=0.35)
        if not result.found:
            votes.append(None)
            continue
        mask = np.asarray(result.mask, dtype=bool)
        if mask.shape != blue.shape or not mask.any() or mask[board].any():
            return False, votes
        other = blue.copy()
        other[mask] = 0
        contours, _ = cv2.findContours(other, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return False, votes
        hull = cv2.convexHull(max(contours, key=cv2.contourArea))
        if cv2.contourArea(hull) < 3000:
            return False, votes
        interior = np.zeros_like(other)
        cv2.fillConvexPoly(interior, hull, 1)
        votes.append(float(interior[mask].mean()))
    found = [v for v in votes if v is not None]
    return bool(found) and all(v == 1.0 for v in found), votes


def review_release_views(workspace, steps, heads):
    from PIL import Image
    import io
    import hashlib
    from ..astra_api import landmarks

    with np.load(workspace / f'release_views_{steps[-1]}.npz', allow_pickle=False) as views:
        if tuple(views['steps']) != steps or not 1 <= int(views['before_open']) < steps[0]:
            return None
        sample, history, wrists = views['sample'], views['history'], views['wrists']
    if (sample.dtype != np.uint8 or sample.ndim != 3 or sample.shape[2] != 3 or not sample.size
            or history.dtype != np.uint8 or history.shape != (2, 480, 640, 3)
            or wrists.dtype != np.uint8 or wrists.shape != (2, 2, 480, 640, 3)
            or any(im.shape != (480, 640, 3) for im in heads)):
        return None
    canvas = Image.new('RGB', (1440, 856), 'black')
    resample = Image.Resampling.LANCZOS
    ref = Image.fromarray(sample)
    if ref.height > 118:
        ref.thumbnail((170, 118))
    canvas.paste(ref.resize((round(ref.width * 118 / ref.height), 118)), (5, 0))
    for i, im in enumerate(history):
        preview = Image.fromarray(im).resize((296, 222), resample).resize((160, 120), resample)
        canvas.paste(preview, (300 + i * 180, 2))
    for row, head in enumerate(heads):
        for col, im in enumerate((head, *wrists[row])):
            canvas.paste(Image.fromarray(im).resize((480, 360), resample), (480 * col, 128 + 364 * row))
    stream = io.BytesIO()
    canvas.save(stream, format='PNG')
    png = stream.getvalue()
    reply = landmarks(np.frombuffer(png, dtype=np.uint8), 'Top left is the printed target reference. Next to the print are up to two older left wrist views leading to the most recent opening command after a confirmed grasp, if available; those views can help identify the item across a turnover. Below, each row is one observation in time order, with head, left wrist and right wrist views left to right. Decide whether the depicted physical target is visibly resting inside the blue basket in BOTH observations, with the picking hand clear. Match the actual item including distinguishing appearance. The printed target, a similar object outside, a target still gripped, a target behind a wall, or one hanging over the mouth do not qualify. If occlusion or viewpoint prevents deciding, abstain. Return only JSON {"decision":"inside" or "outside" or "uncertain","evidence":"brief visible details"}; use no tools.')
    if not isinstance(reply, dict) or reply.get('decision') not in ('inside', 'outside', 'uncertain') or not isinstance(reply.get('evidence'), str) or not reply['evidence'].strip():
        return None
    return {'rgb_sha256': hashlib.sha256(png).hexdigest(), 'decision': reply['decision'], 'evidence': reply['evidence']}


def recovery_step(messages, episode):
    out, reference, gpu = episode
    content = next((m.get('content') for m in reversed(messages) if m.get('role') == 'tool'), None)
    if not isinstance(content, str):
        return None
    try:
        stdout = json.loads(content).get('stdout', '')
        match = re.search(r'^PHOTO_RECOVERY (\d+) (\d+)$', stdout, re.M)
        if match is None:
            return None
        steps = tuple(map(int, match.groups()))
        if steps[1] != steps[0] + 1:
            return None
        from pyrualean.hosts.sam3_local import shared
        model = shared(cuda_device=gpu)
        results = []
        heads = []
        for step in steps:
            rgb = np.load(out / 'workspace' / f'photo_rgb_{step}.npy', allow_pickle=False)
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
                return None
            heads.append(rgb)
            results.append(contained_target(rgb, reference, model))
        confirmed = all(ok for ok, _ in results)
        record = dict(steps=steps, results=results)
        if not confirmed:
            try:
                review = review_release_views(out / 'workspace', steps, heads)
                record['visual_review'] = review
                confirmed = review is not None and review['decision'] == 'inside'
            except Exception as exc:
                record['visual_review_error'] = type(exc).__name__
        (out / 'photo_recovery.json').write_text(json.dumps(record))
        return steps[1] if confirmed else None
    except Exception as exc:
        print('Photo recovery unavailable', type(exc).__name__, flush=True)
        return None
