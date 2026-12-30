from contextlib import contextmanager
import hashlib
import io
import json

import numpy as np
from PIL import Image

from ..astra_api import landmarks, model_name


@contextmanager
def fitted_table_surface(height, out):
    from pyrualean.hosts import robodojo_kinematics as kin

    previous = kin.TABLE_Z, kin.TABLE_X, kin.TABLE_Y
    kin.TABLE_Z = float(height)
    kin.TABLE_X = kin.TABLE_Y = (-float("inf"), float("inf"))
    try:
        out.mkdir(parents=True, exist_ok=True)
        (out / "collision_surface.json").write_text(json.dumps({
            "table_z_m": kin.TABLE_Z,
            "unbounded_xy": all(bounds == (-float("inf"), float("inf")) for bounds in (kin.TABLE_X, kin.TABLE_Y)),
        }))
        yield
    finally:
        kin.TABLE_Z, kin.TABLE_X, kin.TABLE_Y = previous


def peg_axis(frame, out):
    from XPolicyLab.utils.process_data import decode_image_bit

    rgb = Image.fromarray(decode_image_bit(frame))
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    png = buf.getvalue()
    prompt = (f"Use only this {rgb.width} by {rgb.height} RGB image. Find the white board with "
              "the row of upright posts. In original image pixels (u right, v down), return "
              "[[u,v],[u,v]] for where the tallest post and shortest post respectively meet "
              "the board. Check their apparent lengths. Return null if you cannot see both ends. "
              "JSON only. Use no tools.")
    points = None
    record = {"model": model_name(), "rgb_sha256": hashlib.sha256(png).hexdigest()}
    try:
        raw = landmarks(np.frombuffer(png, np.uint8), prompt)
        if raw is not None:
            xy = np.asarray(raw, dtype=float)
            if xy.shape != (2, 2) or not ((xy >= 0) & (xy < rgb.size)).all():
                raise ValueError("invalid peg coordinates")
            if np.linalg.norm(xy[0]-xy[1]) < 5:
                raise ValueError("endpoints coincide")
            points = xy.tolist()
        record["status"] = "returned" if points else "abstained"
    except Exception as exc:
        record["status"] = type(exc).__name__
    out.mkdir(parents=True, exist_ok=True)
    (out / "astra_pegs.json").write_text(json.dumps({**record, "pixels": points}, indent=2))
    return points
