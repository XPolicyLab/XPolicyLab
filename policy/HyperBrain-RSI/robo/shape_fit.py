import time

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

Z_TABLE = 0.765
KINDS = ("cylinder", "bowl", "box", "hull")
N_OUT = 80
RING = 36
BOWL_RINGS = 6
BORDER = 3
LOSS_SCALE = 2.0
SIMPLER = 1.05
SIMPLER_PX = 0.05
WEAK_PX = 3.0
MIN_IOU = 0.5
AGREE_IOU = 0.75
LIFT = 0.01
LIFT_GAIN = 0.6
GRID = 0.002
MAX_H = 0.4
ROUND_PX = 1.0


class View:

    def __init__(self, cam, mask, occluder=None):
        m = np.asarray(mask, bool)
        self.cam, self.mask, self.h, self.w = cam, m, m.shape[0], m.shape[1]
        self.T = np.linalg.inv(cam.T_world_cam)
        self._R, self._t, self._K = self.T[:3, :3].T.copy(), self.T[:3, 3].copy(), cam.K.T.copy()
        self.occ = np.zeros_like(m) if occluder is None else np.asarray(occluder, bool) & ~m
        grow = np.ones((2 * BORDER + 1, 2 * BORDER + 1), np.uint8)
        self.hidden = cv2.dilate(self.occ.astype(np.uint8), grow).astype(bool)
        u8 = m.astype(np.uint8)
        self.sdt = (cv2.distanceTransform(1 - u8, cv2.DIST_L2, 5)
                    - cv2.distanceTransform(u8, cv2.DIST_L2, 5)).astype(np.float32)
        contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        pts = np.concatenate([c[:, 0] for c in contours]).astype(float) if contours else np.zeros((0, 2))
        gv, gu = np.gradient(self.sdt)
        iu, iv = pts[:, 0].astype(int), pts[:, 1].astype(int)
        n = np.c_[gu[iv, iu], gv[iv, iu]]
        pts += 0.5 * n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        border, hidden = ~self.in_image(pts, BORDER), self.hidden[iv, iu]
        self.truncated, self.occluded = bool(border.any()), bool(hidden.any())
        pts = pts[~border & ~hidden]
        self.contour = pts[np.linspace(0, len(pts) - 1, N_OUT).astype(int)] if len(pts) else np.zeros((0, 2))

    def in_image(self, uv, margin=0.0):
        return ((uv[:, 0] >= margin) & (uv[:, 0] <= self.w - 1 - margin)
                & (uv[:, 1] >= margin) & (uv[:, 1] <= self.h - 1 - margin))

    def project(self, p):
        pc = p @ self.T[:3, :3].T + self.T[:3, 3]
        uv = pc @ self.cam.K.T
        return uv[:, :2] / uv[:, 2:3], pc[:, 2]

    def inside(self, p):
        uv, depth = self.project(p)
        vis = self.in_image(uv) & (depth > 0)
        iu, iv = np.round(uv[vis]).astype(int).T
        iu, iv = np.clip(iu, 0, self.w - 1), np.clip(iv, 0, self.h - 1)
        inm = np.zeros(len(p), bool)
        inm[vis] = self.mask[iv, iu]
        vis[vis] = ~self.occ[iv, iu]
        return inm, vis

    def residuals(self, pts):
        pc = pts @ self._R + self._t
        np.maximum(pc[:, 2], 0.02, out=pc[:, 2])
        uv = pc @ self._K
        uv = uv[:, :2] / uv[:, 2:3]
        poly = cv2.convexHull(uv.astype(np.float32))[:, 0].astype(float)
        outline = _resample(poly, N_OUT)
        on = self.in_image(outline)
        on[on] = ~self.hidden[np.round(outline[on, 1]).astype(int), np.round(outline[on, 0]).astype(int)]
        r = np.zeros(2 * N_OUT)
        r[:N_OUT][on] = map_coordinates(self.sdt, [outline[on, 1], outline[on, 0]], order=1, mode="nearest")
        r[N_OUT:N_OUT + len(self.contour)] = _poly_sdist(poly, self.contour)
        return r

    def silhouette(self, pts):
        uv, _ = self.project(pts)
        img = np.zeros((self.h, self.w), np.uint8)
        poly = cv2.convexHull(uv.astype(np.float32))[:, 0]
        cv2.fillPoly(img, [np.round(np.clip(poly, -1e4, 1e4) * 16).astype(np.int32)], 1, cv2.LINE_8, shift=4)
        return img.astype(bool)

    def iou(self, sil):
        return _iou(sil & ~self.occ, self.mask)


def _resample(poly, n):
    closed = np.concatenate([poly, poly[:1]])
    step = np.diff(closed, axis=0)
    s = np.zeros(len(closed))
    np.cumsum(np.sqrt((step * step).sum(1)), out=s[1:])
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])], 1)


def _poly_sdist(poly, pts):
    px, py = poly[:, 0], poly[:, 1]
    nx, ny = np.roll(px, -1), np.roll(py, -1)
    ex, ey = nx - px, ny - py
    dx, dy = pts[:, :1] - px, pts[:, 1:2] - py
    t = (dx * ex + dy * ey) / np.maximum(ex * ex + ey * ey, 1e-12)
    np.clip(t, 0, 1, out=t)
    qx, qy = dx - t * ex, dy - t * ey
    dist = np.sqrt((qx * qx + qy * qy).min(1))
    area = np.sum(px * ny - nx * py)
    inside = ((ex * dy - ey * dx) * np.sign(area) >= 0).all(1)
    return np.where(inside, -dist, dist)


_CIRCLE = np.c_[np.cos(np.linspace(0, 2 * np.pi, RING, endpoint=False)),
                np.sin(np.linspace(0, 2 * np.pi, RING, endpoint=False))]
_BOWL_T = np.linspace(0, 1, BOWL_RINGS)
_BOX_CORNERS = np.array([[sx, sy] for sx in (-1, 1) for sy in (-1, 1)], float)
NAMES = {"cylinder": ("x", "y", "radius", "height"),
         "bowl": ("x", "y", "top_radius", "bottom_ratio", "height", "profile"),
         "box": ("x", "y", "length", "width", "height", "yaw")}
LOWER = {"cylinder": (-np.inf, -np.inf, 0.003, 0.003),
         "bowl": (-np.inf, -np.inf, 0.003, 0.05, 0.003, 0.3),
         "box": (-np.inf, -np.inf, 0.003, 0.003, 0.003, -np.inf)}
UPPER = {"cylinder": (np.inf, np.inf, 0.3, MAX_H),
         "bowl": (np.inf, np.inf, 0.3, 1.0, MAX_H, 1.0),
         "box": (np.inf, np.inf, 0.6, 0.6, MAX_H, np.inf)}


def model_points(kind, p, z0):
    if kind == "cylinder":
        x, y, r, h = p
        out = np.empty((2, RING, 3))
        out[:, :, 0] = x + r * _CIRCLE[:, 0]
        out[:, :, 1] = y + r * _CIRCLE[:, 1]
        out[0, :, 2], out[1, :, 2] = z0, z0 + h
        return out.reshape(-1, 3)
    if kind == "bowl":
        x, y, rt, ratio, h, e = p
        rb = ratio * rt
        r = rb + (rt - rb) * _BOWL_T ** e
        out = np.empty((BOWL_RINGS, RING, 3))
        out[..., 0] = x + r[:, None] * _CIRCLE[:, 0]
        out[..., 1] = y + r[:, None] * _CIRCLE[:, 1]
        out[..., 2] = (z0 + _BOWL_T * h)[:, None]
        return out.reshape(-1, 3)
    if kind == "box":
        x, y, length, width, h, yaw = p
        c, s = np.cos(yaw), np.sin(yaw)
        corners = _BOX_CORNERS * [length / 2, width / 2]
        out = np.empty((2, 4, 3))
        out[:, :, :2] = corners @ np.array([[c, s], [-s, c]]) + [x, y]
        out[0, :, 2], out[1, :, 2] = z0, z0 + h
        return out.reshape(-1, 3)
    raise ValueError(kind)


def _table_slice(views, z):
    boxes = []
    for v in views:
        ys, xs = np.nonzero(v.mask)
        idx = np.linspace(0, len(xs) - 1, min(len(xs), 4000)).astype(int)
        o, d = v.cam.rays(np.c_[xs[idx], ys[idx]])
        down = d[:, 2] < -1e-6
        if down.any():
            hit = o[down] + d[down] * ((z - o[down, 2]) / d[down, 2])[:, None]
            boxes.append((v.truncated or v.occluded, hit[:, :2].min(0), hit[:, :2].max(0)))
    whole = [b for b in boxes if not b[0]]
    if whole:
        lo, hi = np.max([b[1] for b in whole], 0), np.min([b[2] for b in whole], 0)
    elif boxes:
        lo, hi = np.min([b[1] for b in boxes], 0), np.max([b[2] for b in boxes], 0)
    else:
        return np.zeros((0, 2))
    if (hi <= lo).any():
        return np.zeros((0, 2))
    hi = np.minimum(hi, lo + 1.0)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + GRID, GRID), np.arange(lo[1], hi[1] + GRID, GRID))
    pts = np.c_[gx.ravel(), gy.ravel(), np.full(gx.size, z)]
    return pts[_carve(views, pts), :2]


def _initial(views, z0):
    s = _table_slice(views, z0)
    if len(s) < 3:
        return []
    if len(views) == 1:
        cam = views[0].cam.center
        hc = cam[2] - z0
        d = s.mean(0) - cam[:2]
        d /= np.linalg.norm(d)
        n = np.array([-d[1], d[0]])
        along, across = (s - cam[:2]) @ d, (s - cam[:2]) @ n
        w, far = np.ptp(across), along.max()
        out = []
        for f in (0.0, 0.5, 1.0):
            near = along.min()
            for _ in range(2):
                h = np.clip(hc * (1 - (near + w) / far), 0.01, MAX_H)
                near = along.min() - f * h * along.min() / hc
            xy = cam[:2] + d * (near + w / 2) + n * (across.max() + across.min()) / 2
            for hh in {h, max(h, w / 2)}:
                out.append((xy, w, w, np.arctan2(d[1], d[0]), hh))
        return out
    (cx, cy), (a, b), ang = cv2.minAreaRect(s.astype(np.float32))
    h = GRID
    for z in np.arange(z0 + GRID, z0 + MAX_H, GRID):
        if _carve(views, np.array([[cx, cy, z]]), 2)[0]:
            h = z - z0
    return [(np.array([cx, cy]), max(a, b), min(a, b), np.radians(ang) + (0 if a >= b else np.pi / 2), max(h, 0.01))]


def _starts(kind, init, many=True):
    xy, length, width, yaw, h = init
    if kind == "cylinder":
        return [[*xy, width / 2, h]]
    if kind == "bowl":
        shapes = ((0.6, 0.6), (0.35, 0.4), (0.8, 0.9)) if many else ((0.6, 0.6),)
        return [[*xy, width / 2, ratio, h, e] for ratio, e in shapes]
    return [[*xy, length, width, h, yaw], [*xy, length, width, h, yaw + np.pi / 4]]


def _reseed(kind, src, p):
    x, y = p[:2]
    h = p[NAMES[src].index("height")]
    if src == "box":
        r, yaw = min(p[2], p[3]) / 2, p[5]
    else:
        r, yaw = (p[2] * (1 + p[3]) / 2 if src == "bowl" else p[2]), 0.0
    if kind == "cylinder":
        return [x, y, r, h]
    if kind == "bowl":
        return [x, y, r, 0.9, h, 0.7] if src == "cylinder" else [x, y, r, 0.6, h, 0.6]
    return [x, y, 2 * r, 2 * r, h, yaw]


def _solve(views, kind, x0, z0, free_bottom, height=None):
    x0 = np.r_[x0, z0] if free_bottom else np.array(x0, float)
    lo = np.r_[LOWER[kind], z0 - 0.3] if free_bottom else np.array(LOWER[kind])
    hi = np.r_[UPPER[kind], z0 + 0.5] if free_bottom else np.array(UPPER[kind])
    if height:
        i = NAMES[kind].index("height")
        x0[i], lo[i], hi[i] = height, height - 1e-5, height + 1e-5
    x0 = np.clip(x0, lo + 1e-6, hi - 1e-6)

    def fun(x):
        pts = model_points(kind, x[:len(LOWER[kind])], x[-1] if free_bottom else z0)
        return np.concatenate([v.residuals(pts) for v in views])

    r = least_squares(fun, x0, bounds=(lo, hi), loss="soft_l1", f_scale=LOSS_SCALE, x_scale="jac",
                      diff_step=1e-3, max_nfev=300)
    res = np.abs(fun(r.x))
    return r.x[:len(LOWER[kind])], (r.x[-1] if free_bottom else z0), float(res.mean())


def _fit_kind(views, kind, inits, z0, free_bottom=False, height=None):
    best, done = None, []
    for x0 in (x for init in inits for x in _starts(kind, init, len(inits) == 1)):
        if height:
            x0 = list(x0)
            x0[NAMES[kind].index("height")] = height
            if any(np.allclose(x0, d) for d in done):
                continue
            done.append(x0)
        p, zb, res = _solve(views, kind, x0, z0, free_bottom, height)
        if best is None or res < best[2]:
            best = (p, zb, res)
    return best


def _carve(views, pts, min_seen=1):
    keep, seen = np.ones(len(pts), bool), np.zeros(len(pts), int)
    for v in views:
        inm, vis = v.inside(pts)
        keep &= inm | ~vis
        seen += vis
    return keep & (seen >= min(min_seen, len(views)))


def _prism(views, z0, height=None):
    s = _table_slice(views, z0)
    if len(s) < 3:
        return None
    origin = s.min(0) - GRID

    def polygons(h):
        keep = np.ones(len(s), bool)
        for f in (0.25, 0.5, 0.75, 1.0):
            keep[keep] = _carve(views, np.c_[s[keep], np.full(keep.sum(), z0 + f * h)])
        if keep.sum() < 3:
            return []
        ij = np.round((s[keep] - origin) / GRID).astype(int)
        img = np.zeros((ij[:, 1].max() + 2, ij[:, 0].max() + 2), np.uint8)
        img[ij[:, 1], ij[:, 0]] = 1
        cs, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cs = [cv2.approxPolyDP(c, 1.0, True) for c in cs]
        return [c[:, 0] * GRID + origin for c in cs if len(c) >= 3]

    def score(h):
        ps = polygons(h)
        return (np.mean([v.iou(_prism_silhouette(v, ps, z0, h)) for v in views]) if ps else 0.0), ps

    if height:
        h = height
    else:
        hs = np.arange(0.004, MAX_H, 0.004)
        h = hs[int(np.argmax([score(h)[0] for h in hs]))]
        fine = np.arange(max(h - 0.004, 0.002), h + 0.0045, 0.001)
        h = fine[int(np.argmax([score(h)[0] for h in fine]))]
    iou, ps = score(h)
    return (ps, h, iou) if ps else None


def _prism_silhouette(view, polys, z0, h):
    img = np.zeros((view.h, view.w), np.uint8)
    for poly in polys:
        b, _ = view.project(np.c_[poly, np.full(len(poly), z0)])
        t, _ = view.project(np.c_[poly, np.full(len(poly), z0 + h)])
        quads = np.stack([b, np.roll(b, -1, 0), np.roll(t, -1, 0), t], 1)
        for f in [b, t] + list(quads):
            cv2.fillPoly(img, [np.round(np.clip(f, -1e4, 1e4) * 16).astype(np.int32)], 1, cv2.LINE_8, shift=4)
    return img.astype(bool)


def _iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def _box_summary(xy, length, width, yaw):
    if width > length:
        length, width, yaw = width, length, yaw + np.pi / 2
    yaw = (np.degrees(yaw) + 90) % 180 - 90
    return xy, length, width, yaw


def _norm_deg(a):
    a = (a + 90) % 180 - 90
    return 90.0 if a == -90 else a


def fit(cameras, masks, z_table=Z_TABLE, kinds=KINDS, on_table=True, occluders=None, height=None):
    t0 = time.time()
    if isinstance(cameras, dict):
        names = [k for k in cameras if masks.get(k) is not None]
        occluders = [(occluders or {}).get(k) for k in names]
        cameras, masks = [cameras[k] for k in names], [masks[k] for k in names]
    occluders = occluders or [None] * len(cameras)
    pairs = [(i, View(c, m, o)) for i, (c, m, o) in enumerate(zip(cameras, masks, occluders))
             if m is not None and np.asarray(m).any()]
    if not pairs:
        raise ValueError("no non-empty mask")
    models = [k for k in ("cylinder", "bowl", "box") if k in kinds]
    notes = []

    def run(pairs, free_bottom):
        views = [v for _, v in pairs]
        z0, init = z_table, _initial(views, z_table)
        if not init and len(views) > 1:
            for z0 in np.arange(z_table + 0.01, z_table + MAX_H, 0.01):
                init = _initial(views, z0)
                if init:
                    free_bottom = True
                    break
        if not init:
            raise ValueError("masks do not meet over the table")
        fits = {}
        for k in models:
            if k == "box" and fits and min(f[2] for f in fits.values()) < ROUND_PX:
                continue
            fits[k] = _fit_kind(views, k, init, z0, free_bottom, height)
        best = min(fits, key=lambda k: fits[k][2])
        for k in fits:
            if k != best:
                f = _solve(views, k, _reseed(k, best, fits[best][0]), z0, free_bottom, height)
                fits[k] = min(fits[k], f, key=lambda f: f[2])
        return fits

    def choose(fits):
        if not fits:
            return None
        best = min(fits, key=lambda k: fits[k][2])
        return next(k for k in fits if fits[k][2] <= fits[best][2] * SIMPLER + SIMPLER_PX)

    fits = run(pairs, not on_table)
    kind = choose(fits)
    if kind and len(pairs) > 1:
        ious = [v.iou(v.silhouette(model_points(kind, *fits[kind][:2]))) for _, v in pairs]
        if min(ious) < MIN_IOU:
            if len(pairs) == 2:
                cut = [v.truncated or v.occluded for _, v in pairs]
                order = [min(range(2), key=lambda i: (not cut[i], ious[i]))]
            else:
                order = range(len(pairs))
            best = None
            for bad in order:
                rest = pairs[:bad] + pairs[bad + 1:]
                fits2 = run(rest, not on_table)
                k2 = choose(fits2)
                agree = min(v.iou(v.silhouette(model_points(k2, *fits2[k2][:2]))) for _, v in rest)
                if agree > AGREE_IOU and (best is None or fits2[k2][2] < best[2][best[3]][2]):
                    best = (bad, rest, fits2, k2)
            if best:
                bad, pairs, fits, kind = best
                notes.append(f"view {bad} disagrees (IoU {ious[bad]:.2f}), dropped")
    views = [v for _, v in pairs]
    if kind and on_table and len(views) > 1 and fits[kind][1] == z_table:
        free = {k: _solve(views, k, f[0], z_table, True, height) for k, f in fits.items()}
        k2 = choose(free)
        if free[k2][2] < LIFT_GAIN * fits[kind][2] and free[k2][1] - z_table > LIFT:
            fits, kind = free, k2

    res = fits[kind][2] if kind else np.inf
    zb = fits[kind][1] if kind else z_table
    lifted = abs(zb - z_table) > LIFT
    if lifted:
        notes.append(f"bottom {zb - z_table:+.3f} m from the table")
    if kind:
        p = fits[kind][0]
        pts = model_points(kind, p, zb)
        ious = [v.iou(v.silhouette(pts)) for v in views]
    if "hull" in kinds and res > WEAK_PX:
        hull = _prism(views, zb, height)
        if hull and (not kind or hull[2] > np.mean(ious) + 0.02):
            polys, h, _ = hull
            sils = [_prism_silhouette(v, polys, zb, h) for v in views]
            ious = [v.iou(sil) for sil, v in zip(sils, views)]
            if kind:
                notes.append(f"irregular: best model ({kind}) off by {res:.1f} px, used the extruded visual hull")
            allp = np.concatenate(polys).astype(np.float32)
            (cx, cy), (a, b), ang = cv2.minAreaRect(allp)
            xy, length, width, yaw = _box_summary(np.array([cx, cy]), a + GRID, b + GRID, np.radians(ang))
            top = zb + h
            res = float(np.mean([_outline_gap(sil, v) for sil, v in zip(sils, views)]))
            kind, params = "hull", {"footprint": [np.round(q, 4).tolist() for q in polys]}
    if kind is None:
        raise ValueError("nothing fits")
    if kind != "hull":
        params = dict(zip(NAMES[kind][2:], (round(float(q), 4) for q in p[2:])))
        if kind == "box":
            xy, length, width, yaw = _box_summary(p[:2], p[2], p[3], p[5])
            params.update(length=round(float(length), 4), width=round(float(width), 4))
            params.pop("yaw")
        else:
            if kind == "bowl":
                params = {"top_radius": round(float(p[2]), 4), "bottom_radius": round(float(p[2] * p[3]), 4),
                          "height": round(float(p[4]), 4), "profile": round(float(p[5]), 2)}
            xy, length, width, yaw = p[:2], 2 * p[2], 2 * p[2], 0.0
        top = zb + p[NAMES[kind].index("height")]
    if res > WEAK_PX:
        notes.append(f"weak fit: outline off by {res:.1f} px")
    iou = [None] * len(cameras)
    for (i, _), q in zip(pairs, ious):
        iou[i] = round(q, 3)
    if len(views) == 1 and not height:
        notes.append("single view: height and depth inferred from one outline, uncertain")
    trunc = [i for i, v in pairs if v.truncated]
    if trunc:
        notes.append(f"mask cut by the image border in view(s) {trunc}")
    occl = [i for i, v in pairs if v.occluded]
    if occl:
        notes.append(f"mask cut by an occluder in view(s) {occl}")
    return dict(
        shape=kind, params=params,
        center_xyz=[round(float(xy[0]), 4), round(float(xy[1]), 4), round(float((zb + top) / 2), 4)],
        bottom_z=round(float(zb), 4), top_z=round(float(top), 4), height_m=round(float(top - zb), 4),
        length_m=round(float(length), 4), width_m=round(float(width), 4),
        yaw_deg=round(float(_norm_deg(yaw)), 1), grasp_yaw=round(float(_norm_deg(yaw + 90)), 1),
        residual_px=round(float(res), 2), iou=iou, views=len(views),
        height_uncertain=len(views) == 1 and not height,
        on_table=not lifted, fits={k: round(f[2], 2) for k, f in fits.items()},
        note="; ".join(notes), time_s=round(time.time() - t0, 2))


def silhouette(result, camera, height=480, width=640):
    v = View(camera, np.zeros((height, width), bool))
    zb, h, p = result["bottom_z"], result["height_m"], result["params"]
    x, y = result["center_xyz"][:2]
    if result["shape"] == "hull":
        return _prism_silhouette(v, [np.array(q) for q in p["footprint"]], zb, h)
    if result["shape"] == "cylinder":
        q = [x, y, p["radius"], h]
    elif result["shape"] == "bowl":
        q = [x, y, p["top_radius"], p["bottom_radius"] / p["top_radius"], h, p["profile"]]
    else:
        q = [x, y, result["length_m"], result["width_m"], h, np.radians(result["yaw_deg"])]
    return v.silhouette(model_points(result["shape"], q, zb))


def _outline_gap(sil, view):
    u8 = sil.astype(np.uint8)
    cs, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return 99.0
    pts = np.concatenate([c[:, 0] for c in cs]).astype(float)
    pts = pts[view.in_image(pts, BORDER)]
    a = np.abs(view.sdt[pts[:, 1].astype(int), pts[:, 0].astype(int)]).mean() if len(pts) else 0.0
    sdt = cv2.distanceTransform(1 - u8, cv2.DIST_L2, 5) - cv2.distanceTransform(u8, cv2.DIST_L2, 5)
    c = np.round(view.contour).astype(int).clip(0, [view.w - 1, view.h - 1])
    b = np.abs(sdt[c[:, 1], c[:, 0]]).mean() if len(c) else 0.0
    return (a + b) / 2
