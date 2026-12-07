"""Locate the movable block and target pad in the first head RGB."""
import hashlib
import io
import json

import numpy as np
from PIL import Image

from ..astra_api import landmarks, model_name


def push_centres(frame, out):
    from XPolicyLab.utils.process_data import decode_image_bit

    rgb = Image.fromarray(decode_image_bit(frame))
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    png = buf.getvalue()
    prompt = (f"In this {rgb.width} by {rgb.height} robot camera RGB, point to the middle "
              "of the colored T-shaped block and the middle of the flat T-shaped target pad. "
              "Return [[u,v],[u,v]] in that order, original image pixels, u right and v down. "
              "Return null if either object is hidden. JSON only. Use no tools.")
    points = None
    record = {"model": model_name(), "rgb_sha256": hashlib.sha256(png).hexdigest()}
    try:
        raw = landmarks(np.frombuffer(png, np.uint8), prompt)
        if raw is not None:
            xy = np.asarray(raw, dtype=float)
            if xy.shape != (2, 2) or not ((xy >= 0) & (xy < rgb.size)).all():
                raise ValueError("invalid T coordinates")
            if np.linalg.norm(xy[0]-xy[1]) < 5:
                raise ValueError("endpoints coincide")
            points = xy.tolist()
        record["status"] = "returned" if points else "abstained"
    except Exception as exc:
        record["status"] = type(exc).__name__
    out.mkdir(parents=True, exist_ok=True)
    (out / "astra_push_centres.json").write_text(json.dumps({**record, "pixels": points}, indent=2))
    return points


def push_workspace(state, bases, plane_z, top_z):
    """Radial reach of a top-down grasp and approach, using the calibrated arm."""
    import math
    from pyrualean.hosts import robodojo_kinematics as kin

    grip = max(top_z + 0.002, plane_z + kin.TIP_OFFSET - kin.TCP_OFFSET + 0.003)
    hover = top_z + 0.08
    limits = {}
    for arm in kin.ARMS:
        base = np.asarray(bases[arm])
        forward = base[:2, 0]
        yaw = math.degrees(math.atan2(forward[1], forward[0])) - 90
        target = np.eye(4)
        target[:3, :3] = kin.orientation(90, yaw, 0)
        max_length = sum(np.linalg.norm(origin[:3, 3]) for origin in kin._ORIGINS) + kin.TCP_OFFSET
        radii = np.arange(0.04, max_length, 0.01)
        usable = np.ones(len(radii), bool)
        for z in (hover, grip):
            seed = np.ravel(state[arm + '_arm_joint_state'])
            for i, radius in enumerate(radii):
                target[:3, 3] = [*(base[:2, 3] + forward * radius), z]
                ik = kin.solve(arm, target, seed, iterations=45)
                usable[i] &= ik.ok and not ik.collides
                if ik.ok:
                    seed = ik.q
        indices = np.flatnonzero(usable)
        if not len(indices):
            raise ValueError(f'No top-down reach for {arm}')
        runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
        longest = max(runs, key=len)
        limits[arm] = [float(radii[longest[0]]), float(radii[longest[-1]])]
    return dict(bases=bases, radius=limits, grip=grip, hover=hover, table=plane_z)
