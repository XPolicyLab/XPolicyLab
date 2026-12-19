from collections import deque

import numpy as np
from PIL import Image

from robo import calib


def _img(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=float)


def _wrist(arm, arms):
    return calib.wrist_camera(arm, arms[arm]["ee_pose"])


def _on_plane(cam, uv, z):
    o, d = cam.rays(np.asarray(uv, float))
    t = (float(z) - o[:, 2]) / np.where(np.abs(d[:, 2]) > 1e-9, d[:, 2], -1e-9)
    return o + d * t[:, None]


def _window(cam, centre, reach, z):
    c = np.asarray(centre, float)[:2]
    pts = [[c[0] + dx, c[1] + dy, z] for dx in (-reach, reach) for dy in (-reach, reach)]
    uv, depth = cam.project(pts)
    if np.any(depth <= 0):
        return None
    u0, v0 = np.floor(uv.min(0)).astype(int)
    u1, v1 = np.ceil(uv.max(0)).astype(int) + 1
    u0, v0, u1, v1 = max(u0, 0), max(v0, 0), min(u1, cam.width), min(v1, cam.height)
    if u1 - u0 < 4 or v1 - v0 < 4:
        return None
    return u0, v0, u1, v1


def _component(mask, near, step=1):
    vs, us = np.nonzero(mask)
    if len(us) == 0:
        return np.zeros((0, 2))
    i = int(np.argmin((us - near[0]) ** 2 + (vs - near[1]) ** 2))
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    todo = deque([(int(vs[i]), int(us[i]))])
    seen[vs[i], us[i]] = True
    out = []
    near_ = range(-step, step + 1)
    while todo:
        v, u = todo.popleft()
        out.append((u, v))
        for dv in near_:
            for du in near_:
                a, b = v + dv, u + du
                if 0 <= a < h and 0 <= b < w and mask[a, b] and not seen[a, b]:
                    seen[a, b] = True
                    todo.append((a, b))
    return np.asarray(out, float)


def _axes(P):
    m = P.mean(0)
    w, V = np.linalg.eigh(np.cov((P - m).T))
    e1 = V[:, int(np.argmax(w))]
    return m, e1, np.array([-e1[1], e1[0]])


def _spread(w):
    return float(w.max() - w.min()) if len(w) else 0.0


def _key_shape(img, cam, z, guess, reach):
    box = _window(cam, guess, reach, z)
    if box is None:
        return None
    u0, v0, u1, v1 = box
    sub = img[v0:v1, u0:u1]
    hi, lo = sub.max(2), sub.min(2)
    white = (lo > 0.72 * 255) & (hi - lo < 0.14 * 255)
    guess_uv, _ = cam.project([[guess[0], guess[1], z]])
    pix = _component(white, (guess_uv[0][0] - u0, guess_uv[0][1] - v0), step=2)
    if len(pix) < 60:
        return None
    P = _on_plane(cam, pix + [u0, v0], z)[:, :2]
    m, e1, e2 = _axes(P)
    s, w = (P - m) @ e1, (P - m) @ e2
    span = s.max() - s.min()
    if span <= 0:
        return None
    ends = [(s < s.min() + 0.25 * span), (s > s.max() - 0.25 * span)]
    if _spread(w[ends[1]]) > _spread(w[ends[0]]):
        e1, e2, s, w = -e1, -e2, -s, -w
    s0 = s.min()
    bow = s < s0 + 0.3 * span
    r = 0.5 * _spread(w[bow])
    bc = np.array([s0 + r, 0.5 * (w[bow].max() + w[bow].min())])
    length = s.max() - bc[0]
    if r <= 0 or length <= 2 * r:
        return None
    shaft = (s > bc[0] + 0.3 * length) & (s < bc[0] + 0.55 * length)
    if shaft.sum() < 5:
        return None
    mid = np.array([np.median(s[shaft]), np.median(w[shaft])])
    d = (mid - bc) / np.linalg.norm(mid - bc)
    u = d[0] * e1 + d[1] * e2
    n = np.array([-u[1], u[0]])
    bow_xy = m + bc[0] * e1 + bc[1] * e2
    a, c = (P - bow_xy) @ u, (P - bow_xy) @ n
    length = float(a.max())
    tip = a > 0.6 * length
    if tip.sum() < 5:
        return None
    lo_c, hi_c = float(c[tip].min()), float(c[tip].max())
    side = 1.0 if hi_c > -lo_c else -1.0
    return {"bow": bow_xy.tolist(), "u": u.tolist(), "length": length, "bow_r": float(r),
            "teeth": (side * n).tolist(), "foot": side * 0.5 * (hi_c + lo_c), "px": int(len(pix))}


def _keyhole(img, cam, z, guess, reach):
    box = _window(cam, guess, reach, z)
    if box is None:
        return None
    u0, v0, u1, v1 = box
    sub = img[v0:v1, u0:u1]
    bright = sub.mean(2)
    top = np.percentile(bright, 80)
    dark = bright < 0.4 * top
    guess_uv, _ = cam.project([[guess[0], guess[1], z]])
    pix = _component(dark, (guess_uv[0][0] - u0, guess_uv[0][1] - v0))
    if len(pix) < 8 or len(pix) > 0.25 * dark.size:
        return None
    if pix[:, 0].min() == 0 or pix[:, 1].min() == 0 or pix[:, 0].max() == sub.shape[1] - 1 \
            or pix[:, 1].max() == sub.shape[0] - 1:
        return None
    P = _on_plane(cam, pix + [u0, v0], z)[:, :2]
    m, e1, e2 = _axes(P)
    s, w = (P - m) @ e1, (P - m) @ e2
    span = s.max() - s.min()
    ends = [(s < s.min() + 0.3 * span), (s > s.max() - 0.3 * span)]
    if _spread(w[ends[0]]) < _spread(w[ends[1]]):
        e1, e2, s, w = -e1, -e2, -s, -w
    centre = m + 0.5 * (s.max() + s.min()) * e1 + 0.5 * (w.max() + w.min()) * e2
    return {"centre": centre.tolist(), "e": e1.tolist(), "length": float(span), "width": _spread(w),
            "px": int(len(pix))}


def _hole_pixels(img, at, half):
    u0, v0 = max(int(at[0] - half), 0), max(int(at[1] - half), 0)
    u1, v1 = min(int(at[0] + half), img.shape[1]), min(int(at[1] + half), img.shape[0])
    if u1 - u0 < 20 or v1 - v0 < 20:
        return None
    b = img[v0:v1, u0:u1].mean(2)
    ref = np.percentile(b, 75)
    dark = b < 0.35 * ref
    near = (at[0] - u0, at[1] - v0)
    for _ in range(12):
        pix = _component(dark, near)
        if len(pix) == 0:
            return None
        dark[pix[:, 1].astype(int), pix[:, 0].astype(int)] = False
        lo_u, lo_v = pix.min(0).astype(int)
        hi_u, hi_v = pix.max(0).astype(int)
        if len(pix) < 20 or lo_u < 3 or lo_v < 3 or hi_u > b.shape[1] - 4 or hi_v > b.shape[0] - 4:
            continue
        box = b[lo_v - 3:hi_v + 4, lo_u - 3:hi_u + 4]
        own = np.zeros(box.shape, bool)
        own[pix[:, 1].astype(int) - lo_v + 3, pix[:, 0].astype(int) - lo_u + 3] = True
        ring = box[~own]
        if (ring > 0.6 * ref).mean() < 0.6 or (ring < 0.35 * ref).mean() > 0.1:
            continue
        m, e1, e2 = _axes(pix)
        s, w = (pix - m) @ e1, (pix - m) @ e2
        span = s.max() - s.min()
        if span < 4:
            continue
        ends = [(s < s.min() + 0.3 * span), (s > s.max() - 0.3 * span)]
        if _spread(w[ends[0]]) < _spread(w[ends[1]]):
            e1, s, w = -e1, -s, -w
        r = 0.5 * _spread(w[s < s.min() + 0.3 * span])
        rnd = m + (s.min() + r) * e1 + np.median(w[s < s.min() + 2 * r]) * e2
        slit = m + (s.max() - 0.5 * r) * e1 + np.median(w[s > s.max() - r]) * e2
        off = np.array([u0, v0], float)
        return {"round": (rnd + off).tolist(), "mid": (m + off).tolist(), "slit": (slit + off).tolist(),
                "px": int(len(pix))}
    return None


def _bow_edge(img, cam, tcp, a, h_lo, h_hi, half):
    hs = np.linspace(h_lo, h_hi, 81)
    uv, depth = cam.project(np.asarray(tcp, float)[None] + hs[:, None] * np.asarray(a, float)[None])
    if np.any(depth <= 0):
        return None
    uc = float(np.median(uv[:, 0]))
    band = max(2, int(half * cam.K[0, 0] / float(np.mean(depth))))
    v0, v1 = int(max(np.floor(uv[:, 1].min()), 0)), int(min(np.ceil(uv[:, 1].max()) + 1, cam.height))
    c0, c1 = int(max(uc - band, 0)), int(min(uc + band + 1, cam.width))
    if v1 - v0 < 6 or c1 - c0 < 3:
        return None
    sub = img[v0:v1, c0:c1]
    hi, lo = sub.max(2), sub.min(2)
    frac = ((lo > 0.4 * 255) & (hi - lo < 0.05 * 255)).mean(1)
    tip_first = uv[-1, 1] < uv[0, 1]
    order = range(len(frac)) if tip_first else range(len(frac) - 1, -1, -1)
    rows = list(order)
    for k in range(len(rows) - 3):
        if all(frac[rows[k + j]] > 0.5 for j in range(4)):
            i = rows[k]
            prev = rows[k - 1] if k > 0 else i
            f0, f1 = frac[prev], frac[i]
            t = 0.0 if f1 == f0 else float(np.clip((0.5 - f0) / (f1 - f0), 0.0, 1.0))
            v = v0 + prev + (i - prev) * t
            vs, hh = uv[:, 1], hs
            if vs[0] > vs[-1]:
                vs, hh = vs[::-1], hh[::-1]
            if not vs[0] <= v <= vs[-1]:
                return None
            return float(np.interp(v, vs, hh))
    return None


def _head_key(img, cam, box, z):
    u0, v0, u1, v1 = [int(round(t)) for t in box]
    u0, v0 = max(u0 - 3, 0), max(v0 - 3, 0)
    sub = img[v0:v1 + 4, u0:u1 + 4]
    hi, lo = sub.max(2), sub.min(2)
    vs, us = np.nonzero((lo > 0.6 * 255) & (hi - lo < 0.15 * 255))
    if len(us) < 6:
        vs, us = np.nonzero((lo > 0.5 * 255) & (hi - lo < 0.15 * 255))
    if len(us) < 6:
        return None
    P = _on_plane(cam, np.c_[us + u0, vs + v0], z)[:, :2]
    m, e1, e2 = _axes(P)
    s, w = (P - m) @ e1, (P - m) @ e2
    span = s.max() - s.min()
    if span <= 0:
        return None
    a, b = s < s.min() + 0.3 * span, s > s.max() - 0.3 * span
    if _spread(w[b]) > _spread(w[a]):
        e1, s, w, a = -e1, -s, -w, b
    r = 0.5 * _spread(w[a])
    bow = m + (s.min() + r) * e1
    return {"u": e1.tolist(), "bow": bow.tolist(), "length": float(s.max() - s.min() - r)}
