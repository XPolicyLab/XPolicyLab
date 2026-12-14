"""Identify the body and plug ends in the current head RGB."""
import hashlib
import io
import json

import numpy as np
from PIL import Image

from ..astra_api import landmarks, model_name


def charger_axis(frame, out):
    from XPolicyLab.utils.process_data import decode_image_bit

    rgb = Image.fromarray(decode_image_bit(frame))
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    png = buf.getvalue()
    prompt = (f"Use only this {rgb.width} by {rgb.height} RGB image. Locate the compact mains charger lying on the table. "
              "Return [[u,v],[u,v]] in original image pixels: first the middle of the rear "
              "edge of the charger body opposite the prongs, then the midpoint between its "
              "metal prong tips. u increases rightwards and v downwards. Return null if "
              "you cannot distinguish the prong end. "
              "JSON only. Use no tools.")
    points = None
    record = {"model": model_name(), "rgb_sha256": hashlib.sha256(png).hexdigest()}
    try:
        raw = landmarks(np.frombuffer(png, np.uint8), prompt)
        if raw is not None:
            xy = np.asarray(raw, dtype=float)
            if xy.shape != (2, 2) or not ((xy >= 0) & (xy < rgb.size)).all():
                raise ValueError("invalid charger coordinates")
            if np.linalg.norm(xy[0]-xy[1]) < 5:
                raise ValueError("endpoints coincide")
            points = xy.tolist()
        record["status"] = "returned" if points else "abstained"
    except Exception as exc:
        record["status"] = type(exc).__name__
    out.mkdir(parents=True, exist_ok=True)
    (out / "astra_charger.json").write_text(json.dumps({**record, "pixels": points}, indent=2))
    return points
