"""Select the figurine display pad from a single head-camera image."""
import hashlib
import io
import json

import numpy as np
from PIL import Image

from XPolicyLab.utils.process_data import decode_image_bit
from .. import astra_api


def choose_pixel(frame, out):
    image = Image.fromarray(decode_image_bit(frame))
    stream = io.BytesIO()
    image.save(stream, format='PNG')
    png = stream.getvalue()
    prompt = (f'In this {image.width} by {image.height} tabletop RGB, select the centre of the '
              'small grey square display pad for the figurine. Ignore the mouse mat, monitor '
              'base and drawer. Return [[column,row]] in original pixels or null if the pad '
              'cannot be located. JSON only. Use no tools.')
    model = astra_api.model_name()
    selected = None
    try:
        raw = astra_api.landmarks(png, prompt)
        if raw is not None:
            points = np.asarray(raw, dtype=float)
            if points.shape != (1, 2) or not ((points >= 0) & (points < image.size)).all():
                raise ValueError('invalid display pad coordinates')
            selected = points[0].tolist()
        status = 'returned' if selected else 'abstained'
    except Exception as exc:
        status = type(exc).__name__
    out.mkdir(parents=True, exist_ok=True)
    record = dict(model=model, rgb_sha256=hashlib.sha256(png).hexdigest(), status=status,
                  pixels=[selected] if selected else None)
    (out / 'organize_stand_online.json').write_text(json.dumps(record, indent=2))
    return selected
