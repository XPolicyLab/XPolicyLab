"""One current-frame Astra decision at the beginning of a sweep."""
import hashlib
import json
from urllib.error import HTTPError
from ..astra_api import api_key, landmarks, model_name

import cv2
import numpy as np


def pan_landmarks(frame, out):
    from XPolicyLab.utils.process_data import decode_image_bit

    rgb = np.asarray(decode_image_bit(frame))
    h, w = rgb.shape[:2]
    ok, png = cv2.imencode('.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError('could not encode head RGB')
    record = {'model': model_name(), 'rgb_png_sha256': hashlib.sha256(png).hexdigest()}
    points = None
    if api_key():
        try:
            prompt = (f'In this {w}x{h} RGB view locate the dustpan. Return JSON [[u,v],[u,v]] '
                      'in original pixels, first the middle of the broad open lip, second the '
                      'tip of its narrow handle. Return null if either is hidden. Ignore the broom.')
            raw = landmarks(png, prompt)
            record['status'] = 'abstained'
            if raw is not None:
                xy = np.asarray(raw, float)
                if xy.shape != (2, 2) or not ((xy >= 0) & (xy < [w, h])).all():
                    raise ValueError('invalid image coordinates')
                points = xy.tolist()
                record['status'] = 'returned'
        except HTTPError as exc:
            record['status'] = f'http_error:{exc.code}'
        except Exception as exc:
            record['status'] = 'error:' + type(exc).__name__
    else:
        record['status'] = 'missing_credentials'
    record['pixels'] = points
    out.mkdir(parents=True, exist_ok=True)
    (out / 'astra_pan.json').write_text(json.dumps(record, indent=2))
    print('[sweep_blocks] Astra:', record['status'], flush=True)
    return points
