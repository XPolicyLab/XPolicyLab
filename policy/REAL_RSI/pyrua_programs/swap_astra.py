"""Locate the two visible T blocks in this episode's first head RGB."""
import hashlib
import io
import json

import numpy as np
from PIL import Image

from ..astra_api import landmarks, model_name


def block_centres(frame, out):
    prompt = ("In this {width} by {height} RGB image, point inside the red T block "
              "and inside the blue T block, near the junction of each T. Return JSON "
              "[[red_column,red_row],[blue_column,blue_row]] using original pixels, or null "
              "if unsure. Use no tools.")
    return image_points(frame, out, prompt, 'astra_swap.json')


def toast_centres(frame, out):
    prompt = ('In this {width} by {height} RGB view, mark the middle of the cluster of upright '
              'bread slices on their top edges, then the centre of the toaster top between its slots. '
              'If the push-down lever is visible, also mark the midpoint of the TOP RIM end '
              'above that lever, followed by the center of the exposed push tab itself if visible. '
              'Return two, three or four [column,row] pairs in that order using '
              'original pixels, or null if unsure about the first two. Use no tools.')
    return image_points(frame, out, prompt, 'astra_toast.json', counts=(2, 3, 4))


def image_points(frame, out, prompt, record, counts=(2,)):
    from XPolicyLab.utils.process_data import decode_image_bit

    image = Image.fromarray(decode_image_bit(frame))
    stream = io.BytesIO()
    image.save(stream, format='PNG')
    png = stream.getvalue()
    points = None
    try:
        xy = np.asarray(landmarks(np.frombuffer(png, np.uint8), prompt.format(width=image.width, height=image.height)), dtype=float)
        if xy.ndim == 2 and xy.shape[0] in counts and xy.shape[1] == 2 and ((xy >= 0) & (xy < image.size)).all():
            points = xy.tolist()
        status = 'returned' if points else 'abstained'
    except Exception as exc:
        status = type(exc).__name__
    out.mkdir(parents=True, exist_ok=True)
    (out / record).write_text(json.dumps(dict(model=model_name(), status=status,
        rgb_sha256=hashlib.sha256(png).hexdigest(), pixels=points), indent=2))
    return points
