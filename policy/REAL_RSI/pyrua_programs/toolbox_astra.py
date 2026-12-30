"""Identify matching empty recesses in this episode's first head RGB."""
import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..astra_api import landmarks, model_name

# fit_toolbox_rgb.py: median triangulated wood height rounded to 5 mm.
RGB_TABLE_Z = 0.765


def visible_tray(rgb):
    hsv = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (76, 35, 25), (108, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
        if w > rgb.width / 12 and h > rgb.height / 12:
            return x, y, w, h
    return None


def match_beds(frame, out):
    from XPolicyLab.utils.process_data import decode_image_bit

    rgb = Image.fromarray(decode_image_bit(frame))
    box = visible_tray(rgb)
    points, evidence = {}, {}
    if box:
        x, y, w, h = box
        gray = np.asarray(rgb.crop((x, y, x+w, y+h)).convert("L"))
        for name in ("hammer", "wrench"):
            path = Path(__file__).with_name("toolbox_appearance") / f"{name}.png"
            with Image.open(path) as img:
                template = np.asarray(img.convert("L"))
            scores = np.full(gray.shape, -1, np.float32)
            for factor in (0.85, 0.92, 1.0, 1.08, 1.16):
                patch = cv2.resize(template, None, fx=factor, fy=factor)
                ph, pw = patch.shape
                if ph > h or pw > w:
                    continue
                response = cv2.matchTemplate(gray, patch, cv2.TM_CCOEFF_NORMED)
                dest = scores[ph//2:ph//2+response.shape[0], pw//2:pw//2+response.shape[1]]
                np.maximum(dest, response, out=dest)
            _, score, _, peak = cv2.minMaxLoc(scores)
            cv2.circle(scores, peak, template.shape[1] // 2 + 2, -1, -1)
            gap = score - float(scores.max())
            evidence[name] = dict(score=score, gap=gap)
            if score >= 0.55 and gap >= 0.12:
                points[name] = [x+peak[0], y+peak[1]]
    out.mkdir(parents=True, exist_ok=True)
    (out / "visible_beds.json").write_text(json.dumps(dict(points=points, matches=evidence), indent=2))
    return points


def recess_centres(frame, out):
    from XPolicyLab.utils.process_data import decode_image_bit

    rgb = Image.fromarray(decode_image_bit(frame))
    # The molded recesses occupy only a small part of the head frame. Show the
    # agent both the loose tools and a magnified crop of the visible teal tray.
    box = visible_tray(rgb)
    crop = (0, 0, *rgb.size)
    if box:
        x, y, w, h = box
        crop = (max(0, x-4), max(0, y-4), min(rgb.width, x+w+4), min(rgb.height, y+h+4))
    detail = rgb.crop(crop)
    zoom = detail.resize((rgb.width, round(detail.height * rgb.width / detail.width)))
    sheet = Image.new("RGB", (rgb.width, rgb.height + zoom.height))
    sheet.paste(rgb)
    sheet.paste(zoom, (0, rgb.height))
    stream = io.BytesIO()
    sheet.save(stream, format="PNG")
    png = stream.getvalue()
    prompt = ("Upper panel: current camera view of loose tools and molded toolbox. "
              "Lower panel: enlarged tray. Identify the empty molded bed that each loose tool "
              "would fit. Inspect the contours and compare each tool's head, handle and length. "
              "Return the midpoint along each bed's full length, not its distinctive end. "
              "For each point use normalized coordinates [x,y] in the LOWER panel ONLY "
              "(0..1 left to right and top to bottom). Return an object with keys hammer, "
              "wrench, pliers, tape (tape measure). Use null for individual ambiguous matches. "
              "JSON only, no tools.")
    points = {}
    try:
        raw = landmarks(np.frombuffer(png, dtype=np.uint8), prompt)
        for name in ("hammer", "wrench", "pliers", "tape"):
            xy = np.asarray((raw or {}).get(name), dtype=float)
            if xy.shape == (2,) and ((0 <= xy) & (xy < 1)).all():
                points[name] = (xy * detail.size + crop[:2]).tolist()
        status = "returned" if points else "abstained"
    except Exception as exc:
        status = type(exc).__name__
    out.mkdir(exist_ok=True, parents=True)
    record = dict(model=model_name(), head_rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                  input_png_sha256=hashlib.sha256(png).hexdigest(), crop=crop,
                  status=status, pixels=points)
    (out / "astra_toolbox.json").write_text(json.dumps(record, indent=2))
    return points
