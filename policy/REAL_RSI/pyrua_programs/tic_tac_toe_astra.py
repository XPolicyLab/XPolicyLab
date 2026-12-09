"""Request one ring centre from public head RGB when the opponent has not moved."""
import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np

from ..astra_api import landmarks, model_name

PROMPT = (
    'Two identically cropped RGB views of a physical tic-tac-toe board are stacked vertically. '
    'Top is BEFORE placing a gold ring, bottom is AFTER. Locate the centre of the NEW O-shaped '
    'ring in the bottom panel, even if it overlaps a yellow line or another ring. Ignore X pieces. '
    'Return only JSON {"xy":[x,y]} with coordinates from 0 to 1000 relative to the BOTTOM PANEL '
    'alone (left to right, top to bottom), or {"xy":null} if indeterminate.'
)


def repair_request(messages):
    if not messages or messages[-1].get('role') != 'tool':
        return None
    stdout = json.loads(messages[-1]['content']).get('stdout', '').rstrip()
    match = re.search(r'^TTT_RING_REPAIR (\d{1,4}) (\d{1,4}) (\d{1,3}) (\d{1,3})$', stdout.split('\n')[-1])
    return tuple(map(int, match.groups())) if match else None


def locate_ring(out, request):
    before, after, x, y = request
    out = Path(out)
    record = {'snapshots': [before, after], 'target_pixel': [x, y], 'prompt': PROMPT, 'model': model_name()}
    point = None
    try:
        if not 0 <= before < after:
            raise ValueError('invalid snapshot order')
        crops = []
        for step in (before, after):
            frame = cv2.imread(str(out / 'steps' / f'{step:04d}' / 'cam_head.png'))
            if frame is None:
                raise ValueError('public RGB snapshot missing')
            h, w = frame.shape[:2]
            if not (0 <= x < w and 0 <= y < h):
                raise ValueError('target outside image')
            x0, y0 = max(0, x-65), max(0, y-55)
            crop = frame[y0:min(y+56,h), x0:min(x+66,w)]
            ch, cw = crop.shape[:2]
            crops.append(cv2.resize(crop, (cw*4,ch*4), interpolation=cv2.INTER_NEAREST))
        ok, png = cv2.imencode('.png', np.vstack(crops))
        if not ok:
            raise ValueError('could not encode RGB crops')
        stem = f'astra_ring_{after:04d}'
        (out / (stem+'.png')).write_bytes(png.tobytes())
        record['rgb_sha256'] = hashlib.sha256(png).hexdigest()
        answer = landmarks(png, PROMPT)
        record['answer'] = answer
        xy = answer['xy']
        if isinstance(xy, list) and len(xy) == 2 and all(type(v) in (float,int) and 0 <= v <= 1000 for v in xy):
            point = [x0+xy[0]*(cw-1)/1000, y0+xy[1]*(ch-1)/1000]
    except Exception as exc:
        record['error'] = f'{type(exc).__name__}: {exc}'[:500]
    record['point'] = point
    (out / f'astra_ring_{after:04d}.json').write_text(json.dumps(record, indent=2))
    return point
