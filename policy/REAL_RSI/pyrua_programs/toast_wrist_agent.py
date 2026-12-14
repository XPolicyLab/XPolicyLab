"""Episode-local Astra review of an RGB-only wrist image pair."""
from unittest.mock import patch
import hashlib
import io
import json

import numpy as np
from PIL import Image
from pyrualean.robodojo_xpl_rgb import RobodojoOfficialColourRobot
from ..astra_api import landmarks, model_name

PROMPT = 'These two adjacent 240x240 robot wrist views are rectified to the same observed rack region. In both panels identify the same upright bread top crust nearest panel centre, if visible; distinguish rack rails, fingers, table. Its crosswise column should agree between panels; look at texture and nearby slices too. Use within-panel coordinates. Reply only JSON [[first_x,first_y],[second_x,second_y]] at its visible centerline nearest the middle row, or null if absent or ambiguous. No tools.'

def enable_wrist_review(stack, out):
    used = False

    def review(robot, panels):
        nonlocal used
        if used or len(panels) != 2:
            return None
        used = True
        if any(not isinstance(p, np.ndarray) or p.dtype != np.uint8 or p.shape != (240, 240, 3) for p in panels):
            return None
        buf = io.BytesIO()
        Image.fromarray(np.hstack(panels)).save(buf, format="PNG")
        png = buf.getvalue()
        (out / "astra_wrist_pair.png").write_bytes(png)
        points = None
        try:
            raw = landmarks(np.frombuffer(png, np.uint8), PROMPT)
            if raw is not None:
                arr = np.asarray(raw, float)
                if arr.shape == (2, 2) and ((arr >= 0) & (arr < 240)).all():
                    points = arr.tolist()
            status = "returned" if points else "abstained"
        except Exception as exc:
            status = type(exc).__name__
        (out / "astra_wrist.json").write_text(json.dumps(dict(status=status, points=points,
            rgb_sha256=hashlib.sha256(png).hexdigest(), model=model_name()), indent=2))
        return points

    stack.enter_context(patch.object(RobodojoOfficialColourRobot, "review_toast_crust", review, create=True))
