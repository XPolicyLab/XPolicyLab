"""Read the live reference print with the authenticated Astra CLI."""
import hashlib
import io
import json

import cv2
import numpy as np
from PIL import Image

from ..astra_api import landmarks, model_name


# Median of the five RGB stereo groove measurements in pick_from_conveyor_rgb_fit.json.
BELT_SURFACE_M = 0.762


def paper_box(rgb):
    # White paper has a contiguous light border inside a brown wooden frame.
    im = np.asarray(rgb, dtype=np.int16)
    paper = ((im.min(2) >= 220) & (np.ptp(im, axis=2) <= 25)).astype('uint8')
    _, _, boxes, _ = cv2.connectedComponentsWithStats(paper)
    best = None
    for x, y, w, h, area in boxes[1:]:
        if min(w, h) < 10 or area < 0.35*w*h:
            continue
        margin = max(2, min(w, h)//12)
        if x < margin or y < margin or x+w+margin > im.shape[1] or y+h+margin > im.shape[0]:
            continue
        border = np.concatenate([im[y-margin:y, x:x+w].reshape(-1, 3),
                                 im[y+h:y+h+margin, x:x+w].reshape(-1, 3),
                                 im[y:y+h, x-margin:x].reshape(-1, 3),
                                 im[y:y+h, x+w:x+w+margin].reshape(-1, 3)])
        r, g, b = border.T
        wood = ((r-g > 12) & (g-b > 12) & (r > 100)).mean()
        if wood >= 0.6 and (best is None or wood*area > best[0]):
            best = (wood*area, [int(x), int(y), int(x+w), int(y+h)])
    return best[1] if best else None


def read_photo(rgb, out):
    frame = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    stream = io.BytesIO()
    frame.save(stream, format='PNG')
    record = {'model': model_name(), 'rgb_sha256': hashlib.sha256(stream.getvalue()).hexdigest()}
    box = paper_box(rgb)
    decision = {'box': box, 'phrases': []}
    record['status'] = 'paper_not_found'
    if box:
        crop = frame.crop(box)
        # White-on-white objects lose their outline in a small print. Stretch
        # local luminance, retaining the original below it for colour cues.
        pixels = np.asarray(crop)
        interior = pixels[2:-2, 2:-2]
        if np.mean(interior.min(2) < 155) < 0.015:
            lab = cv2.cvtColor(pixels, cv2.COLOR_RGB2LAB)
            luminance = lab[:, :, 0].astype(float)
            lo, hi = np.percentile(luminance[2:-2, 2:-2], [2, 85])
            if hi > lo:
                lab[:, :, 0] = np.clip((luminance-lo)*255/(hi-lo), 0, 255).astype('uint8')
                enhanced = Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))
                pair = Image.new('RGB', (2*crop.width, crop.height))
                pair.paste(crop, (0, 0))
                pair.paste(enhanced, (crop.width, 0))
                crop = pair
                record['contrast_view'] = True
        crop = crop.resize((4*crop.width, 4*crop.height), Image.Resampling.BICUBIC)
        stream = io.BytesIO()
        crop.save(stream, format='PNG')
        png = stream.getvalue()
        record['crop_sha256'] = hashlib.sha256(png).hexdigest()
        prompt = ('Name the object depicted on this reference print. Give a short, visually '
                  'distinctive English segmentation phrase and a simpler synonym for the same '
                  'object. Two panels, if present, show the same print at different contrast. '
                  'If the exact name is uncertain, use visible shape, colour and markings. Return JSON {"phrase":"...", "alias":"..."} or null only if no object is visible. Use no tools.')
        try:
            raw = landmarks(np.frombuffer(png, dtype=np.uint8), prompt)
            if raw is not None:
                phrases = list(dict.fromkeys(p.strip() for p in (raw['phrase'], raw['alias']) if p.strip()))
                if not phrases or any(len(p) > 100 for p in phrases):
                    raise ValueError('invalid segmentation phrase')
                decision['phrases'] = phrases
            record['status'] = 'returned' if decision['phrases'] else 'abstained'
        except Exception as exc:
            record['status'] = type(exc).__name__
    out.mkdir(parents=True, exist_ok=True)
    (out / 'astra_photo.json').write_text(json.dumps({**record, 'decision': decision}, indent=2))
    return decision
