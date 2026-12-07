"""Identify the two cap pieces in the first head RGB."""
import hashlib
import io
import json

import numpy as np
from PIL import Image

from ..astra_api import landmarks, model_name


def cap_centres(frame, out):
    from XPolicyLab.utils.process_data import decode_image_bit

    rgb = Image.fromarray(decode_image_bit(frame))
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    png = buf.getvalue()
    prompt = (f"In this {rgb.width} by {rgb.height} robot camera RGB, point to the middle "
              "of the small tan rectangular block (exclude both long pale boards) and the green triangular roof block. "
              "Return [[u,v],[u,v]] in that order, original image pixels, u right and v down. "
              "Return null if either object is hidden. JSON only. Use no tools.")
    points = None
    record = {"model": model_name(), "rgb_sha256": hashlib.sha256(png).hexdigest()}
    try:
        raw = landmarks(np.frombuffer(png, np.uint8), prompt)
        if raw is not None:
            xy = np.asarray(raw, dtype=float)
            if xy.shape != (2, 2) or not ((xy >= 0) & (xy < rgb.size)).all():
                raise ValueError("invalid cap coordinates")
            if np.linalg.norm(xy[0]-xy[1]) < 5:
                raise ValueError("endpoints coincide")
            points = xy.tolist()
        record["status"] = "returned" if points else "abstained"
    except Exception as exc:
        record["status"] = type(exc).__name__
    out.mkdir(parents=True, exist_ok=True)
    (out / "astra_cap_centres.json").write_text(json.dumps({**record, "pixels": points}, indent=2))
    return points
