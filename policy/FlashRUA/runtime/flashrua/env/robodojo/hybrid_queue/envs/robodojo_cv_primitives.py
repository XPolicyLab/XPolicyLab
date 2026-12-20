"""Reusable Zero-Oracle Python CV & Visual-Inspection Primitives for RoboDojo.

Pure OpenCV / NumPy / PIL helpers that eliminate repetitive 40-line boilerplate inside
the episode coding sandbox (faster turns, fewer shape/channel crashes, higher accuracy).
Strictly zero-privileged-state: operates only on RGB frames and calibrated camera models.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None


# Broad, illumination-tolerant HSV ranges (OpenCV H in [0,179], S,V in [0,255])
_HSV_COLORS: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "red": [((0, 75, 50), (10, 255, 255)), ((168, 75, 50), (179, 255, 255))],
    "orange": [((10, 85, 60), (24, 255, 255))],
    "yellow": [((22, 80, 70), (36, 255, 255))],
    "green": [((36, 55, 45), (85, 255, 255))],
    "cyan": [((82, 60, 55), (105, 255, 255))],
    "blue": [((100, 65, 45), (132, 255, 255))],
    "purple": [((128, 45, 45), (168, 255, 255))],
    "pink": [((145, 35, 110), (175, 190, 255))],
    "white": [((0, 0, 185), (179, 48, 255))],
    "gray": [((0, 0, 58), (179, 55, 195))],
    "grey": [((0, 0, 58), (179, 55, 195))],
    "silver": [((0, 0, 110), (179, 45, 225))],
    "black": [((0, 0, 0), (179, 255, 58))],
    "brown": [((5, 50, 35), (25, 200, 145))],
    "tan": [((8, 30, 100), (28, 140, 225))],
    "beige": [((8, 20, 120), (30, 115, 240))],
}


def _to_rgb_uint8(img: Any) -> np.ndarray:
    if isinstance(img, Image.Image):
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    else:
        arr = np.asarray(img)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            if float(np.nanmax(arr)) <= 1.05 and float(np.nanmin(arr)) >= 0.0:
                arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def crop_zoom(
    img: Any,
    center_uv: Sequence[float],
    box_px: int = 160,
    out_size: int = 320,
    draw_crosshair: bool = True,
) -> np.ndarray:
    """Safely crop a square ROI around (u, v) and resize to (out_size, out_size) RGB."""
    rgb = _to_rgb_uint8(img)
    h, w = rgb.shape[:2]
    cu, cv = float(center_uv[0]), float(center_uv[1])
    half = max(12, int(box_px) // 2)
    x0 = max(0, int(round(cu)) - half)
    y0 = max(0, int(round(cv)) - half)
    x1 = min(w, x0 + 2 * half)
    y1 = min(h, y0 + 2 * half)
    x0 = max(0, x1 - 2 * half)
    y0 = max(0, y1 - 2 * half)
    crop = rgb[y0:y1, x0:x1]
    if crop.size == 0:
        crop = rgb
    im = Image.fromarray(crop).resize((int(out_size), int(out_size)), Image.Resampling.BILINEAR)
    if draw_crosshair and (x1 > x0) and (y1 > y0):
        du = (cu - x0) * (float(out_size) / float(x1 - x0))
        dv = (cv - y0) * (float(out_size) / float(y1 - y0))
        dr = ImageDraw.Draw(im)
        r = 12
        dr.line([(du - r, dv), (du + r, dv)], fill=(0, 255, 0), width=2)
        dr.line([(du, dv - r), (du, dv + r)], fill=(0, 255, 0), width=2)
        dr.ellipse([(du - 5, dv - 5), (du + 5, dv + 5)], outline=(255, 255, 0), width=2)
    return np.asarray(im, dtype=np.uint8)


def stack_grid(
    images: Sequence[Any],
    labels: Optional[Sequence[str]] = None,
    cols: int = 2,
    cell_w: int = 360,
) -> np.ndarray:
    """Safely resize & tile any mix of images (even different shapes/channels) into a labeled RGB grid."""
    if not images:
        return np.zeros((240, 320, 3), dtype=np.uint8)
    cols_i = max(1, min(int(cols), len(images)))
    tiles: list[Image.Image] = []
    max_h = 1
    for i, raw in enumerate(images):
        arr = _to_rgb_uint8(raw)
        h, w = arr.shape[:2]
        nh = max(24, int(round(h * (float(cell_w) / max(1.0, float(w))))))
        im = Image.fromarray(arr).resize((int(cell_w), nh), Image.Resampling.BILINEAR)
        if labels is not None and i < len(labels) and labels[i]:
            dr = ImageDraw.Draw(im)
            dr.rectangle([(0, 0), (int(cell_w), 20)], fill=(0, 0, 0))
            dr.text((6, 3), str(labels[i])[:56], fill=(255, 255, 0))
        tiles.append(im)
        max_h = max(max_h, im.height)
    rows_i = int(math.ceil(len(tiles) / float(cols_i)))
    canvas = Image.new("RGB", (cols_i * int(cell_w), rows_i * max_h), (24, 24, 24))
    for i, im in enumerate(tiles):
        r, c = divmod(i, cols_i)
        canvas.paste(im, (c * int(cell_w), r * max_h))
    return np.asarray(canvas, dtype=np.uint8)


def find_color_blobs(
    img: Any,
    color: str,
    min_area: int = 40,
    roi: Optional[Sequence[int]] = None,
) -> list[dict[str, Any]]:
    """Find color blobs in an RGB image; returns sorted list of {cx, cy, area, bbox, angle_deg, major_px, minor_px}."""
    rgb = _to_rgb_uint8(img)
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = 0, 0, w, h
    if roi is not None and len(roi) == 4:
        x0 = max(0, min(w - 1, int(roi[0])))
        y0 = max(0, min(h - 1, int(roi[1])))
        x1 = max(x0 + 1, min(w, int(roi[2])))
        y1 = max(y0 + 1, min(h, int(roi[3])))
    sub = rgb[y0:y1, x0:x1]
    key = str(color).strip().lower()
    ranges = _HSV_COLORS.get(key)
    if ranges is None:
        raise ValueError(f"Unsupported color {color!r}; supported: {sorted(_HSV_COLORS)}")
    if cv2 is not None:
        hsv = cv2.cvtColor(sub, cv2.COLOR_RGB2HSV)
        mask = np.zeros(sub.shape[:2], dtype=np.uint8)
        for lo, hi in ranges:
            mask |= cv2.inRange(hsv, np.asarray(lo, dtype=np.uint8), np.asarray(hi, dtype=np.uint8))
        k3 = np.ones((3, 3), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k3)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out: list[dict[str, Any]] = []
        for c in cnts:
            area = float(cv2.contourArea(c))
            if area < float(min_area):
                continue
            bx, by, bw, bh = cv2.boundingRect(c)
            m = cv2.moments(c)
            cx = (m["m10"] / m["m00"]) if m["m00"] > 1e-6 else (bx + 0.5 * bw)
            cy = (m["m01"] / m["m00"]) if m["m00"] > 1e-6 else (by + 0.5 * bh)
            (_, _), (rw, rh), ang = cv2.minAreaRect(c)
            major, minor = (rw, rh) if rw >= rh else (rh, rw)
            angle_deg = float(ang if rw >= rh else (ang + 90.0))
            out.append(
                {
                    "cx": round(float(cx + x0), 1),
                    "cy": round(float(cy + y0), 1),
                    "area": round(area, 1),
                    "bbox": [int(bx + x0), int(by + y0), int(bx + bw + x0), int(by + bh + y0)],
                    "angle_deg": round(angle_deg, 1),
                    "major_px": round(float(major), 1),
                    "minor_px": round(float(minor), 1),
                }
            )
        out.sort(key=lambda d: -d["area"])
        return out
    # Fallback without cv2: simple PIL HSV conversion
    hsv_arr = np.asarray(Image.fromarray(sub).convert("HSV"), dtype=np.uint8)
    mask = np.zeros(sub.shape[:2], dtype=bool)
    for lo, hi in ranges:
        # PIL H is [0,255], OpenCV H is [0,179]
        lo_h = int(round(lo[0] * 255.0 / 180.0))
        hi_h = int(round(hi[0] * 255.0 / 180.0))
        m = (
            (hsv_arr[:, :, 0] >= lo_h)
            & (hsv_arr[:, :, 0] <= hi_h)
            & (hsv_arr[:, :, 1] >= lo[1])
            & (hsv_arr[:, :, 1] <= hi[1])
            & (hsv_arr[:, :, 2] >= lo[2])
            & (hsv_arr[:, :, 2] <= hi[2])
        )
        mask |= m
    ys, xs = np.nonzero(mask)
    if xs.size < int(min_area):
        return []
    return [
        {
            "cx": round(float(np.mean(xs) + x0), 1),
            "cy": round(float(np.mean(ys) + y0), 1),
            "area": float(xs.size),
            "bbox": [int(xs.min() + x0), int(ys.min() + y0), int(xs.max() + x0), int(ys.max() + y0)],
            "angle_deg": 0.0,
            "major_px": float(xs.max() - xs.min() + 1),
            "minor_px": float(ys.max() - ys.min() + 1),
        }
    ]


def find_circles(
    img: Any,
    min_r: int = 8,
    max_r: int = 90,
    roi: Optional[Sequence[int]] = None,
) -> list[dict[str, Any]]:
    """Detect circular rims/openings/cavities in an RGB image (returns sorted [{cx, cy, r}])."""
    rgb = _to_rgb_uint8(img)
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = 0, 0, w, h
    if roi is not None and len(roi) == 4:
        x0 = max(0, min(w - 1, int(roi[0])))
        y0 = max(0, min(h - 1, int(roi[1])))
        x1 = max(x0 + 1, min(w, int(roi[2])))
        y1 = max(y0 + 1, min(h, int(roi[3])))
    sub = rgb[y0:y1, x0:x1]
    if cv2 is None:
        return []
    gray = cv2.cvtColor(sub, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.2)
    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(10, int(min_r) * 2),
        param1=90,
        param2=28,
        minRadius=max(4, int(min_r)),
        maxRadius=max(int(min_r) + 2, int(max_r)),
    )
    if circles is None:
        return []
    out = [
        {"cx": round(float(c[0] + x0), 1), "cy": round(float(c[1] + y0), 1), "r": round(float(c[2]), 1)}
        for c in circles[0]
    ]
    return out[:12]


def diff_frames(img_a: Any, img_b: Any, thresh: int = 22, min_area: int = 25) -> dict[str, Any]:
    """Compute pixel-wise absolute diff between two RGB frames; returns changed ratio, centroid, bbox, and blobs."""
    a = _to_rgb_uint8(img_a).astype(np.int16)
    b = _to_rgb_uint8(img_b).astype(np.int16)
    if a.shape != b.shape:
        b = np.asarray(Image.fromarray(_to_rgb_uint8(img_b)).resize((a.shape[1], a.shape[0])), dtype=np.int16)
    mag = np.max(np.abs(a - b), axis=-1)
    mask = (mag >= int(thresh)).astype(np.uint8) * 255
    ys, xs = np.nonzero(mask)
    ratio = float(xs.size) / max(1.0, float(mask.size))
    if xs.size == 0:
        return {"changed_ratio": 0.0, "centroid": None, "bbox": None, "blobs": []}
    centroid = [round(float(np.mean(xs)), 1), round(float(np.mean(ys)), 1)]
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    blobs: list[dict[str, Any]] = []
    if cv2 is not None:
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            area = float(cv2.contourArea(c))
            if area < float(min_area):
                continue
            bx, by, bw, bh = cv2.boundingRect(c)
            blobs.append({"cx": round(bx + 0.5 * bw, 1), "cy": round(by + 0.5 * bh, 1), "area": round(area, 1), "bbox": [bx, by, bx + bw, by + bh]})
        blobs.sort(key=lambda d: -d["area"])
    return {"changed_ratio": round(ratio, 4), "centroid": centroid, "bbox": bbox, "blobs": blobs[:8]}


def overlay_points_on_image(
    img: Any,
    points_uv: dict[str, Sequence[float]],
) -> np.ndarray:
    """Draw labeled crosshairs at pixel coordinates {label: [u, v]} on an RGB image."""
    rgb = _to_rgb_uint8(img)
    im = Image.fromarray(rgb)
    dr = ImageDraw.Draw(im)
    palette = [(0, 255, 0), (255, 255, 0), (0, 220, 255), (255, 120, 40), (255, 80, 220)]
    for idx, (name, uv) in enumerate(points_uv.items()):
        if uv is None or len(uv) < 2:
            continue
        u, v = float(uv[0]), float(uv[1])
        col = palette[idx % len(palette)]
        dr.line([(u - 10, v), (u + 10, v)], fill=col, width=2)
        dr.line([(u, v - 10), (u, v + 10)], fill=col, width=2)
        dr.ellipse([(u - 4, v - 4), (u + 4, v + 4)], outline=col, width=2)
        dr.text((u + 7, v - 12), str(name)[:24], fill=col)
    return np.asarray(im, dtype=np.uint8)
