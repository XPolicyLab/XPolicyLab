import math

import numpy as np
from PIL import Image

from robo import calib

RING = (0.14, 0.25)
SEARCH = 0.9
HOLE_D = (0.12, 0.45)
OFF_MAX = 0.40
HUE_GAP = 25.0
SAT_SHARE, VAL_SHARE = 0.4, 0.7


def _hsv(img):
    x = img / 255.0
    mx, mn = x.max(2), x.min(2)
    d = np.where(mx - mn > 1e-6, mx - mn, 1e-6)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    h = np.where(mx == r, ((g - b) / d) % 6.0, np.where(mx == g, (b - r) / d + 2.0, (r - g) / d + 4.0)) * 60.0
    return h, np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0), mx


def _image(path):
    return np.asarray(Image.open(path).convert("RGB"), float)


def _obs(robo):
    r = robo.obs()
    res = r.get("result") or {}
    return res.get("images") or {}, res.get("arms") or {}


def _camera(arm, arms):
    return calib.wrist_camera(arm, arms[arm]["ee_pose"])


def _pixel(cam, xyz):
    uv, depth = cam.project([list(xyz)])
    return float(uv[0][0]), float(uv[0][1]), float(depth[0])


def _on_plane(cam, uv, z):
    o, d = cam.rays(np.atleast_2d(uv))
    t = (z - o[:, 2]) / d[:, 2]
    return o + d * t[:, None]


def _px_per_m(cam, xyz):
    u, v, depth = _pixel(cam, xyz)
    return cam.K[0, 0] / max(depth, 1e-3)


def _head_pixel(x, y, z):
    u, v, depth = _pixel(calib.head_camera(), [x, y, z])
    if depth <= 0 or not (0 <= u < calib.WIDTH and 0 <= v < calib.HEIGHT):
        return None
    return [int(round(u)), int(round(v))]


def _piece_colour(robo, arm, x, y, z_top, length):
    images, arms = _obs(robo)
    if arm not in images or arm not in arms:
        return None
    cam = _camera(arm, arms)
    img = _image(images[arm])
    pts = []
    for r in np.linspace(RING[0], RING[1], 4) * length:
        for a in np.linspace(0.0, 2 * math.pi, 24, endpoint=False):
            pts.append([x + r * math.cos(a), y + r * math.sin(a), z_top])
    uv, depth = cam.project(pts)
    keep = (depth > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < img.shape[1] - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < img.shape[0] - 1)
    if keep.sum() < 20:
        return None
    px = img[np.round(uv[keep, 1]).astype(int), np.round(uv[keep, 0]).astype(int)]
    colour = np.median(px, axis=0)
    spread = float(np.median(np.linalg.norm(px - colour, axis=1)))
    return {"rgb": colour.tolist(), "spread": spread}


def _components(mask):
    h, w = mask.shape
    seen = np.zeros((h, w), bool)
    out = []
    for v0, u0 in zip(*np.nonzero(mask)):
        if seen[v0, u0]:
            continue
        seen[v0, u0] = True
        stack, comp = [(v0, u0)], []
        while stack:
            v, u = stack.pop()
            comp.append((v, u))
            for dv, du in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = v + dv, u + du
                if 0 <= a < h and 0 <= b < w and mask[a, b] and not seen[a, b]:
                    seen[a, b] = True
                    stack.append((a, b))
        out.append(np.array(comp))
    return out


def _held_offset(robo, arm, colour, top_drop, length):
    if not colour or not length:
        return None
    images, arms = _obs(robo)
    if arm not in images or arm not in arms:
        return None
    cam = _camera(arm, arms)
    img = _image(images[arm])
    tcp = np.asarray(arms[arm]["tcp"]["xyz"], float)
    z_top = tcp[2] + top_drop
    u0, v0, depth = _pixel(cam, [tcp[0], tcp[1], z_top])
    if depth <= 0:
        return None
    scale = _px_per_m(cam, [tcp[0], tcp[1], z_top])
    r = int(SEARCH * length * scale) + 2
    h, w = img.shape[:2]
    a0, a1 = max(0, int(v0) - r), min(h, int(v0) + r + 1)
    b0, b1 = max(0, int(u0) - r), min(w, int(u0) + r + 1)
    if a1 - a0 < 8 or b1 - b0 < 8:
        return None
    roi = img[a0:a1, b0:b1]
    h0, s0, v0c = _hsv(np.asarray(colour["rgb"], float).reshape(1, 1, 3))
    h0, s0, v0c = float(h0[0, 0]), float(s0[0, 0]), float(v0c[0, 0])
    hue, sat, val = _hsv(roi)
    piece = (np.abs((hue - h0 + 180.0) % 360.0 - 180.0) < HUE_GAP) & (sat > SAT_SHARE * s0) & (val > VAL_SHARE * v0c)
    comps = [c for c in _components(piece) if len(c) > 30]
    if not comps:
        return None
    near = max(comps, key=len)
    body = np.zeros_like(piece)
    body[near[:, 0], near[:, 1]] = True
    r0, r1, c0, c1 = near[:, 0].min(), near[:, 0].max() + 1, near[:, 1].min(), near[:, 1].max() + 1
    inside = ~body[r0:r1, c0:c1]
    holes = []
    for c in _components(inside):
        rows, cols = c[:, 0], c[:, 1]
        if rows.min() == 0 or cols.min() == 0 or rows.max() == r1 - r0 - 1 or cols.max() == c1 - c0 - 1:
            continue
        d_eq = 2.0 * math.sqrt(len(c) / math.pi) / scale
        if HOLE_D[0] * length <= d_eq <= HOLE_D[1] * length:
            holes.append((c + [r0, c0], d_eq))
    if not holes:
        return None
    hole, d_eq = min(holes, key=lambda t: math.hypot(t[0][:, 0].mean() + a0 - v0, t[0][:, 1].mean() + b0 - u0))
    centre = _on_plane(cam, [[hole[:, 1].mean() + b0, hole[:, 0].mean() + a0]], z_top)[0]
    off = (float(centre[0] - tcp[0]), float(centre[1] - tcp[1]))
    if math.hypot(*off) > OFF_MAX * length:
        return None
    return {"offset": off, "hole_d": round(d_eq, 4), "hole_px": int(len(hole))}
