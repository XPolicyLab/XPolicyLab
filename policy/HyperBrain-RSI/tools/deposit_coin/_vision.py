import math

import numpy as np
from PIL import Image

from robo import calib

TABLE_Z = 0.765


def _rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB")).astype(np.int16)


def _masks(a):
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    pink = (r > 185) & (g > 90) & (b > 80) & (r - b > 25) & (g - b < 70)
    dark = (r < 110) & (g < 45) & (b < 45) & (r + g + b < 160)
    gold = (r > 140) & (g > 80) & (r - b > 100) & (g - b > 55)
    return pink, dark, gold


def _components(m):
    h, w = m.shape
    lab = np.zeros((h, w), np.int32)
    out = []
    vs, us = np.nonzero(m)
    for v0, u0 in zip(vs.tolist(), us.tolist()):
        if lab[v0, u0]:
            continue
        k = len(out) + 1
        lab[v0, u0] = k
        stack, pv, pu = [(v0, u0)], [], []
        while stack:
            v, u = stack.pop()
            pv.append(v)
            pu.append(u)
            for dv, du in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                y, x = v + dv, u + du
                if 0 <= y < h and 0 <= x < w and m[y, x] and not lab[y, x]:
                    lab[y, x] = k
                    stack.append((y, x))
        out.append((np.array(pv), np.array(pu)))
    return out, lab


def _ring(lab, k, v, u, r=3):
    h, w = lab.shape
    v0, v1, u0, u1 = max(v.min() - r, 0), min(v.max() + r + 1, h), max(u.min() - r, 0), min(u.max() + r + 1, w)
    sub = lab[v0:v1, u0:u1] == k
    d = sub.copy()
    for _ in range(r):
        e = d.copy()
        e[1:] |= d[:-1]
        e[:-1] |= d[1:]
        e[:, 1:] |= d[:, :-1]
        e[:, :-1] |= d[:, 1:]
        d = e
    rv, ru = np.nonzero(d & ~sub)
    return rv + v0, ru + u0


def _elongation(uv):
    x = uv - uv.mean(0)
    ev = np.linalg.eigvalsh(x.T @ x / max(len(x), 1))
    return math.sqrt(ev[1] / max(ev[0], 1e-6))


def _gold_blob(a, near_uv=None, min_px=40, merge=40.0):
    _, _, gold = _masks(a)
    comps, _ = _components(gold)
    comps = [c for c in comps if len(c[0]) >= 8]
    if not comps:
        return None
    if near_uv is not None:
        comps.sort(key=lambda c: math.hypot(c[1].mean() - near_uv[0], c[0].mean() - near_uv[1]) - 0.05 * len(c[0]))
    v, u = comps[0]
    cu, cv = u.mean(), v.mean()
    vs, us = [v], [u]
    for vv, uu in comps[1:]:
        if math.hypot(uu.mean() - cu, vv.mean() - cv) < merge:
            vs.append(vv)
            us.append(uu)
    uv = np.c_[np.concatenate(us), np.concatenate(vs)].astype(float)
    return uv if len(uv) >= min_px else None


def _strip_end(a, u_mid, half=7):
    _, _, gold = _masks(a)
    u0 = max(int(u_mid) - 30, 0)
    comps, _ = _components(gold[:, u0:int(u_mid) + 31])
    rows = [int(v[np.abs(u + u0 - u_mid) <= half].max()) for v, u in comps if (np.abs(u + u0 - u_mid) <= half).sum() >= 5]
    return max(rows) if rows else None


def _disc_depth(cam, xyz, rot, row, radius):
    t = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False)
    ring = np.asarray(xyz, float) + np.outer(radius * np.cos(t), rot[:, 0]) + np.outer(radius * np.sin(t), rot[:, 2])

    def lowest(h):
        return float(cam.project(ring + rot[:, 0] * h)[0][:, 1].max())

    lo, hi = -0.03, 0.08
    if not lowest(hi) <= row <= lowest(lo):
        return None
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if lowest(mid) > row else (lo, mid)
    return 0.5 * (lo + hi)


def _slot_blob(a, near_uv=None):
    pink, dark, _ = _masks(a)
    h, w = dark.shape
    comps, lab = _components(dark)
    best, info = None, []
    for i, (v, u) in enumerate(comps):
        if len(v) < 60 or len(v) > 40000:
            continue
        if v.min() == 0 or u.min() == 0 or v.max() == h - 1 or u.max() == w - 1:
            continue
        rv, ru = _ring(lab, i + 1, v, u)
        frac = float(pink[rv, ru].mean()) if len(rv) else 0.0
        uv = np.c_[u, v].astype(float)
        el = _elongation(uv)
        info.append({"px": len(v), "pink": round(frac, 2), "elong": round(el, 1),
                     "uv": [round(float(u.mean())), round(float(v.mean()))]})
        if frac < 0.45 or el < 3.0:
            continue
        d = 0.0 if near_uv is None else math.hypot(u.mean() - near_uv[0], v.mean() - near_uv[1])
        score = len(v) * frac / (1.0 + d / 100.0)
        if best is None or score > best[0]:
            best = (score, uv)
    return (None if best is None else best[1]), info


def _cam(arm, ee_pose):
    return calib.wrist_camera(arm, ee_pose)


def _head():
    return calib.head_camera()


def _on_plane(cam, uv, z):
    o, d = cam.rays(np.atleast_2d(np.asarray(uv, float)))
    t = (float(z) - o[:, 2]) / d[:, 2]
    return o + d * t[:, None]


def _triangulate(cams, uvs):
    a, b, rays = np.zeros((3, 3)), np.zeros(3), []
    for cam, uv in zip(cams, uvs):
        o, d = cam.rays([uv])
        o, d = o[0], d[0]
        m = np.eye(3) - np.outer(d, d)
        a += m
        b += m @ o
        rays.append((o, d))
    p = np.linalg.solve(a, b)
    gap = max(float(np.linalg.norm((p - o) - d * ((p - o) @ d))) for o, d in rays)
    return p, gap


def _line(points):
    p = np.asarray(points, float)[:, :2]
    c = p.mean(0)
    x = p - c
    _, vecs = np.linalg.eigh(x.T @ x)
    d = vecs[:, 1]
    s = x @ d
    mid = c + d * (s.min() + s.max()) / 2
    return mid, d, float(s.max() - s.min())


def _pixel(cam, xyz):
    uv, depth = cam.project([xyz])
    return [float(uv[0][0]), float(uv[0][1])], float(depth[0])


def _images(reply):
    r = reply.get("result") if isinstance(reply, dict) else None
    if not isinstance(r, dict) or not isinstance(r.get("images"), dict):
        return None, None
    return r["images"], r.get("arms") or {}


def _head_coin(path):
    try:
        a = _rgb(path)
    except Exception:
        return None
    _, _, gold = _masks(a)
    cam = _head()
    vs, us = np.nonzero(gold)
    if len(vs) == 0:
        return None
    p = _on_plane(cam, np.c_[us, vs].astype(float), TABLE_Z)
    keep = (np.abs(p[:, 0]) < 0.55) & (p[:, 1] > -0.32) & (p[:, 1] < 0.08)
    m = np.zeros_like(gold)
    m[vs[keep], us[keep]] = True
    comps, _ = _components(m)
    comps = [c for c in comps if len(c[0]) >= 3]
    if not comps:
        return None
    v, u = comps[0]
    uv = [float(u.mean()), float(v.mean())]
    near = (np.abs(us - uv[0]) < 12) & (np.abs(vs - uv[1]) < 10)
    yaw = None
    if near.sum() >= 6:
        _, d, _ = _line(_on_plane(cam, np.c_[us[near], vs[near]].astype(float), TABLE_Z))
        yaw = math.degrees(math.atan2(d[1], d[0])) + 90.0
    return {"xy": [float(t) for t in _on_plane(cam, [uv], TABLE_Z)[0][:2]], "uv": uv, "finger_yaw": yaw}
