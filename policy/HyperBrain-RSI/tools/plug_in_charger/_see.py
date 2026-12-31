import math

import numpy as np
from PIL import Image

from robo import calib, kinematics as kin, motion

TABLE_Z = 0.765
RES = 0.00025


def _gray(path):
    return np.asarray(Image.open(path).convert("L"), float)


def _tcp_matrix(rpy):
    return motion.rpy_matrix(rpy) @ motion.R_NEUTRAL


def _cam_at(arm, xyz, rpy):
    T6 = kin.link6_from_tcp(kin.transform(np.asarray(xyz, float), _tcp_matrix(rpy)))
    return calib.wrist_camera(arm, np.r_[T6[:3, 3], kin.mat_to_quat(T6[:3, :3])])


def _cam_offset(rpy):
    return _cam_at("left", [0.0, 0.0, 0.0], rpy).center


def _view(robo, arm):
    r = robo.obs()
    res = r.get("result") if isinstance(r, dict) else None
    if not r.get("ok") or not isinstance(res, dict):
        return None, None, r
    try:
        img = _gray(res["images"][arm])
        cam = calib.wrist_camera(arm, res["arms"][arm]["ee_pose"])
    except (KeyError, OSError, ValueError, TypeError):
        return None, None, r
    return img, cam, r


def _frame(center, yaw_deg):
    a = math.radians(yaw_deg)
    return np.asarray(center, float)[:2], np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])


def _plane_points(frame, xs, ys, z):
    o, ux, uy = frame
    X, Y = np.meshgrid(xs, ys)
    P = o[None, None] + X[..., None] * ux[None, None] + Y[..., None] * uy[None, None]
    return np.concatenate([P, np.full(X.shape + (1,), float(z))], axis=2)


def _sample(img, uv):
    H, W = img.shape
    u, v = uv[..., 0], uv[..., 1]
    ok = (u >= 0) & (u <= W - 1.001) & (v >= 0) & (v <= H - 1.001)
    u, v = np.clip(u, 0, W - 1.001), np.clip(v, 0, H - 1.001)
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    fu, fv = u - u0, v - v0
    s = (img[v0, u0] * (1 - fu) * (1 - fv) + img[v0, u0 + 1] * fu * (1 - fv)
         + img[v0 + 1, u0] * (1 - fu) * fv + img[v0 + 1, u0 + 1] * fu * fv)
    return np.where(ok, s, np.nan)


def _rectify(img, cam, frame, xs, ys, z):
    P = _plane_points(frame, xs, ys, z)
    uv, depth = cam.project(P.reshape(-1, 3))
    uv = np.where((depth > 0)[:, None], uv, -1.0)
    return _sample(img, uv.reshape(P.shape[:2] + (2,)))


def _to_world(frame, x, y, z):
    o, ux, uy = frame
    p = o + x * ux + y * uy
    return np.array([p[0], p[1], z])


def _highpass(a):
    b = np.nan_to_num(a, nan=float(np.nanmean(a)) if np.isfinite(a).any() else 0.0)
    k = np.zeros_like(b)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            k += np.roll(np.roll(b, dy, 0), dx, 1)
    return b - k / 25.0


def _ncc(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 500:
        return -1.0
    a, b = _highpass(a)[m], _highpass(b)[m]
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / math.sqrt(float((a * a).sum() * (b * b).sum()) + 1e-9))


def _sweep(views, frame, xs, ys, z0, span, step=0.0005):
    zs = np.arange(z0 - span, z0 + span + 1e-9, step)
    scores = []
    for z in zs:
        rect = [_rectify(img, cam, frame, xs, ys, z) for img, cam in views]
        scores.append(np.mean([_ncc(rect[i], rect[j]) for i in range(len(rect)) for j in range(i + 1, len(rect))]))
    scores = np.array(scores)
    k = int(np.argmax(scores))
    z = float(zs[k])
    if 0 < k < len(zs) - 1:
        a, b, c = scores[k - 1], scores[k], scores[k + 1]
        d = a - 2 * b + c
        if d < 0:
            z += float(np.clip(0.5 * (a - c) / d, -0.5, 0.5)) * step
    return z, float(scores[k])


def _otsu(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 128.0
    hist, edges = np.histogram(v, bins=64, range=(0, 256))
    w = np.cumsum(hist)
    m = np.cumsum(hist * (edges[:-1] + edges[1:]) / 2)
    total, mean = w[-1], m[-1]
    w1 = total - w
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mean * w - m * total) ** 2 / (w * w1)
    between = np.nan_to_num(between)
    return float(edges[int(np.argmax(between)) + 1])


def _components(mask):
    H, W = mask.shape
    seen = np.zeros_like(mask, bool)
    out = []
    for start in zip(*np.nonzero(mask)):
        if seen[start]:
            continue
        seen[start] = True
        stack, rows, cols = [start], [], []
        while stack:
            r, c = stack.pop()
            rows.append(r)
            cols.append(c)
            for rr, cc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if 0 <= rr < H and 0 <= cc < W and mask[rr, cc] and not seen[rr, cc]:
                    seen[rr, cc] = True
                    stack.append((rr, cc))
        out.append((np.array(rows), np.array(cols)))
    return out


def _erode(mask, k):
    out = mask.copy()
    for _ in range(k):
        out = out & np.roll(out, 1, 0) & np.roll(out, -1, 0) & np.roll(out, 1, 1) & np.roll(out, -1, 1)
    return out


def _dilate(mask, k):
    out = mask.copy()
    for _ in range(k):
        out = out | np.roll(out, 1, 0) | np.roll(out, -1, 0) | np.roll(out, 1, 1) | np.roll(out, -1, 1)
    return out


def _blob(rows, cols, xs, ys):
    x, y = xs[cols], ys[rows]
    cx, cy = float(x.mean()), float(y.mean())
    if len(x) < 3:
        return cx, cy, 0.0, 0.0, 0.0
    C = np.cov(np.vstack([x - cx, y - cy]))
    w, V = np.linalg.eigh(C)
    d = V[:, 1]
    ang = math.degrees(math.atan2(d[0], d[1]))
    ang = (ang + 90) % 180 - 90
    return cx, cy, ang, 4 * math.sqrt(max(w[1], 0)), 4 * math.sqrt(max(w[0], 0))


def _strip_slots(rect, xs, ys):
    valid = np.isfinite(rect)
    thr = _otsu(rect[valid])
    bright = valid & (rect > thr)
    comps = _components(~bright & valid)
    H, W = rect.shape
    out = []
    for rows, cols in comps:
        if len(rows) < 6:
            continue
        if rows.min() == 0 or cols.min() == 0 or rows.max() == H - 1 or cols.max() == W - 1:
            continue
        cx, cy, ang, length, width = _blob(rows, cols, xs, ys)
        out.append({"x": cx, "y": cy, "angle": ang, "length": length, "width": width, "n": len(rows)})
    return out


def _outlets(slots):
    par = [s for s in slots if s["length"] > 2.2 * max(s["width"], RES) and abs(s["angle"]) < 20]
    if len(par) < 2:
        return []
    med = float(np.median([s["length"] for s in par]))
    par = [s for s in par if 0.5 * med < s["length"] < 2.0 * med]
    par.sort(key=lambda s: s["x"])
    if len(par) < 2:
        return []
    gaps = np.diff([s["x"] for s in par])
    small = float(np.min(gaps))
    groups, cur = [], [par[0]]
    for s, g in zip(par[1:], gaps):
        if g > 2.5 * small:
            groups.append(cur)
            cur = []
        cur.append(s)
    groups.append(cur)
    groups = [g for g in groups if len(g) >= 2]
    groups.sort(key=lambda g: abs(np.mean([s["x"] for s in g])))
    return groups


def _pair(group, spacing=None):
    pairs = [(a, b) for i, a in enumerate(group) for b in group[i + 1:]]
    if spacing:
        return min(pairs, key=lambda p: abs(abs(p[1]["x"] - p[0]["x"]) - spacing))
    return group[0], group[-1]


def _axis_fit(slots):
    if len(slots) < 2:
        return 1.0, 0.0
    x = np.array([s["x"] for s in slots])
    y = np.array([s["y"] for s in slots])
    A = np.vstack([x - x.mean(), np.ones_like(x)]).T
    k = float(np.linalg.lstsq(A, y - y.mean(), rcond=None)[0][0])
    n = math.hypot(1.0, k)
    return 1.0 / n, k / n


def _body(rect, xs, ys):
    valid = np.isfinite(rect)
    if valid.mean() < 0.5:
        return None
    bright = valid & (rect > _otsu(rect[valid]))
    comps = sorted(_components(bright), key=lambda c: -len(c[0]))
    if not comps:
        return None
    whole = np.zeros_like(bright)
    whole[comps[0]] = True
    body = _erode(whole, 6)
    bc = sorted(_components(body), key=lambda c: -len(c[0]))
    if not bc:
        return None
    body = np.zeros_like(bright)
    body[bc[0]] = True
    body = _dilate(body, 6) & whole
    rows, cols = np.nonzero(body)
    if rows.min() == 0 or cols.min() == 0 or rows.max() == len(ys) - 1 or cols.max() == len(xs) - 1:
        return None
    cx, cy, ang, _, _ = _blob(rows, cols, xs, ys)
    return valid, body, cx, cy, ang


def _charger_top(img, cam, frame, z_top, z_mid, half=0.05):
    xs = np.arange(-half, half, RES)
    ys = np.arange(-half, half, RES)
    found = _body(_rectify(img, cam, frame, xs, ys, z_top), xs, ys)
    if found is None:
        return None
    _, _, cx, cy, ang = found
    yaw = math.degrees(math.atan2(frame[1][1], frame[1][0])) - ang
    frame = _frame(_to_world(frame, cx, cy, z_top), yaw)
    rect = _rectify(img, cam, frame, xs, ys, z_top)
    found = _body(rect, xs, ys)
    if found is None:
        return None
    valid, body, cx, cy, ang = found
    a = np.array([math.sin(math.radians(ang)), math.cos(math.radians(ang))])
    b = np.array([-a[1], a[0]])
    X, Y = np.meshgrid(xs - cx, ys - cy)
    S, T = X * a[0] + Y * a[1], X * b[0] + Y * b[1]
    s, t = S[body], T[body]
    s_lo, s_hi = np.percentile(s, [0.5, 99.5])
    t_lo, t_hi = np.percentile(t, [0.5, 99.5])
    length = float(s_hi - s_lo)
    body_level = float(np.median(rect[body]))
    filled = np.nan_to_num(rect, nan=0.0)
    ridge = filled - np.maximum(np.roll(filled, 6, 1), np.roll(filled, -6, 1))
    best = None
    for side, end in ((1.0, s_hi), (-1.0, s_lo)):
        region = valid & ~_dilate(body, 2) & (side * (S - end) > -RES) & (side * (S - end) < 0.5 * length) \
            & (T > t_lo) & (T < t_hi)
        if region.sum() < 50:
            continue
        floor = float(np.median(rect[region]))
        lines = region & (ridge > 0.2 * (body_level - floor))
        found = []
        for rows_p, cols_p in _components(lines):
            if len(rows_p) < 6:
                continue
            sp, tp = S[rows_p, cols_p], T[rows_p, cols_p]
            run = float(sp.max() - sp.min())
            if run < 3 * max(float(tp.max() - tp.min()), 2 * RES):
                continue
            found.append((run, rows_p, cols_p))
        if len(found) >= 2:
            found.sort(key=lambda f: -f[0])
            score = found[0][0] + found[1][0]
            if best is None or score > best[0]:
                best = (score, side, found[:2])
    if best is None:
        return None
    _, sign, prongs = best

    def lowered(i, j):
        uv, _ = cam.project([_to_world(frame, xs[j], ys[i], z_top)])
        org, d = cam.rays(uv)
        return (org[0] + d[0] * ((z_mid - org[0][2]) / d[0][2]))[:2]

    tips, mids = [], []
    for _, rows_p, cols_p in prongs:
        k = int(np.argmax(sign * S[rows_p, cols_p]))
        tips.append(lowered(rows_p[k], cols_p[k]))
        m = int(np.argsort(S[rows_p, cols_p])[len(rows_p) // 2])
        mids.append(lowered(rows_p[m], cols_p[m]))
    o, ux, uy = frame
    axis_f = -sign * a
    axis = axis_f[0] * ux + axis_f[1] * uy
    axis = axis / np.linalg.norm(axis)
    side_w = np.array([-axis[1], axis[0]])
    center = _to_world(frame, cx, cy, z_top)[:2]
    port = center + axis * (s_hi if sign < 0 else -s_lo)
    base = center - axis * (-s_lo if sign < 0 else s_hi)
    return {"axis": axis, "center": center, "port": port, "base": base, "length": length,
            "width": float(t_hi - t_lo), "tips": tips,
            "spacing": abs(float(np.dot(mids[0] - mids[1], side_w)))}


def _shift(ref, cur, uv, half_u, half_v, reach=18):
    H, W = ref.shape
    u0, v0 = int(round(uv[0])), int(round(uv[1]))
    hu, hv = int(half_u), int(half_v)
    r0, r1 = max(v0 - hv, reach), min(v0 + hv, H - reach - 1)
    c0, c1 = max(u0 - hu, reach), min(u0 + hu, W - reach - 1)
    if r1 - r0 < 8 or c1 - c0 < 8:
        return None
    a = ref[r0:r1, c0:c1]
    a = a - a.mean()
    best = None
    for dv in range(-reach, reach + 1):
        for du in range(-reach, reach + 1):
            b = cur[r0 + dv:r1 + dv, c0 + du:c1 + du]
            e = float(np.mean(np.abs(a - (b - b.mean()))))
            if best is None or e < best[2]:
                best = (du, dv, e)
    return best


def _port(img, cam, centre, z_face, half=0.012):
    xs = np.arange(-half, half, 0.0002)
    frame = _frame(centre, 0.0)
    rect = _rectify(img, cam, frame, xs, xs, z_face)
    valid = np.isfinite(rect)
    if valid.mean() < 0.8:
        return None
    face = float(np.percentile(rect[valid], 75))
    dark = valid & (rect < 0.55 * face)
    best = None
    for rows, cols in _components(dark):
        if len(rows) < 20:
            continue
        cx, cy = float(xs[cols].mean()), float(xs[rows].mean())
        span = max(float(xs[cols].max() - xs[cols].min()), float(xs[rows].max() - xs[rows].min()))
        if span > 1.2 * half:
            continue
        d = math.hypot(cx, cy)
        if best is None or d < best[0]:
            best = (d, cx, cy, len(rows))
    if best is None:
        return None
    return _to_world(frame, best[1], best[2], z_face)[:2]
