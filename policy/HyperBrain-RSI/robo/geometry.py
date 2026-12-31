import numpy as np

TABLE_Z = 0.765
MAX_GAP_MM = 3.0
MIN_ANGLE_DEG = 10.0
MIN_SCORE = 0.8
MIN_MARGIN = 0.05
PATCH = 15
SMALL_PATCH = 9
BAND = 2
NEAR = 0.03
FAR = 2.5
BLUR_SIGMAS = (0.0, 0.7, 1.4, 2.8)


def ray_plane(origins, dirs, z=TABLE_Z):
    o, d = np.atleast_2d(np.asarray(origins, float)), np.atleast_2d(np.asarray(dirs, float))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (z - o[:, 2]) / d[:, 2]
    valid = np.isfinite(t) & (t > 0)
    points = o + np.where(valid, t, np.nan)[:, None] * d
    return points, valid


def _world_to_cam(cam):
    T = np.linalg.inv(cam.T_world_cam)
    return T[:3, :3], T[:3, 3]


def triangulate(cameras, pixels, max_gap_mm=MAX_GAP_MM, min_angle_deg=MIN_ANGLE_DEG, iters=10):
    cams = list(cameras)
    px = np.asarray(pixels, float).reshape(-1, 2)
    n = len(cams)
    O = np.array([c.center for c in cams], float)
    D = np.concatenate([c.rays(p[None])[1] for c, p in zip(cams, px)])
    M = np.eye(3)[None] - D[:, :, None] * D[:, None, :]
    sin = np.array([[np.linalg.norm(np.cross(a, b)) for b in D] for a in D])
    angle = float(np.degrees(np.arcsin(np.clip(sin.max(), 0, 1)))) if n > 1 else 0.0
    out = dict(xyz=np.full(3, np.nan), gap_mm=np.inf, max_angle_deg=angle, reproj_px=np.full(n, np.inf),
               sigma_mm=np.inf, ok=False, reason="")
    A = M.sum(0)
    if n < 2 or not np.isfinite(A).all() or np.linalg.cond(A) > 1e10:
        out["reason"] = "fewer than 2 views" if n < 2 else "no pixel" if not np.isfinite(A).all() else "parallel rays"
        return out
    x = np.linalg.solve(A, (M @ O[..., None]).sum(0)[:, 0])
    Rt = [_world_to_cam(c) for c in cams]

    def residual(x):
        r, J = [], []
        for c, (R, t), p in zip(cams, Rt, px):
            q = c.K @ (R @ x + t)
            r.append(q[:2] / q[2] - p)
            J.append(np.array([[1 / q[2], 0, -q[0] / q[2] ** 2], [0, 1 / q[2], -q[1] / q[2] ** 2]]) @ c.K @ R)
        return np.concatenate(r), np.vstack(J)

    depths = np.array([(R @ x + t)[2] for R, t in Rt])
    if (depths > 0).all():
        for _ in range(iters):
            r, J = residual(x)
            dx = np.linalg.lstsq(J, -r, rcond=None)[0]
            x = x + dx
            if np.linalg.norm(dx) < 1e-8:
                break
        depths = np.array([(R @ x + t)[2] for R, t in Rt])
    r, J = residual(x)
    gap = float(np.max(np.linalg.norm(M @ (x - O)[..., None], axis=1))) * 1000
    try:
        sigma = float(np.sqrt(np.trace(np.linalg.inv(J.T @ J)))) * 1000
    except np.linalg.LinAlgError:
        sigma = np.inf
    reasons = []
    if not (depths > 0).all():
        reasons.append("behind a camera")
    if not gap <= max_gap_mm:
        reasons.append(f"gap {gap:.1f} mm > {max_gap_mm:g}")
    if not angle >= min_angle_deg:
        reasons.append(f"angle {angle:.1f} deg < {min_angle_deg:g}")
    out.update(xyz=x, gap_mm=gap, reproj_px=np.linalg.norm(r.reshape(-1, 2), axis=1), sigma_mm=sigma,
               ok=not reasons, reason="; ".join(reasons))
    return out


def _ray_depth_range(cam_a, uv, z_min=None, z_max=None, near=NEAR, far=FAR):
    o, d = cam_a.rays([uv])
    o, d = o[0], d[0]
    lo, hi = near, far
    for z, below in ((z_min, True), (z_max, False)):
        if z is None:
            continue
        if abs(d[2]) < 1e-9:
            if (o[2] < z) == below:
                return o, d, 1.0, 0.0
            continue
        t = (z - o[2]) / d[2]
        if (d[2] < 0) == below:
            hi = min(hi, t)
        else:
            lo = max(lo, t)
    return o, d, lo, hi


def epipolar_line(cam_a, uv, cam_b, z_min=None, z_max=None, near=NEAR, far=FAR):
    o, d, lo, hi = _ray_depth_range(cam_a, uv, z_min, z_max, near, far)
    out = dict(line=np.full(3, np.nan), p0=np.full(2, np.nan), p1=np.full(2, np.nan), ok=False)
    if hi <= lo:
        return out
    t = np.geomspace(lo, hi, 4000)
    uvb, zb = cam_b.project(o + t[:, None] * d)
    inside = (zb > 1e-3) & (uvb[:, 0] >= 0) & (uvb[:, 1] >= 0) & (uvb[:, 0] <= cam_b.width - 1) \
        & (uvb[:, 1] <= cam_b.height - 1)
    if inside.sum() < 2:
        return out
    p0, p1 = uvb[inside][0], uvb[inside][-1]
    if np.linalg.norm(p1 - p0) < 1:
        return out
    line = np.cross(np.r_[p0, 1], np.r_[p1, 1])
    out.update(line=line / np.linalg.norm(line[:2]), p0=p0, p1=p1, ok=True)
    return out


def _as_float(img):
    img = np.asarray(img, float)
    return img[..., None] if img.ndim == 2 else img[..., :3]


def _sample(img, uv):
    h, w = img.shape[:2]
    u, v = uv[..., 0], uv[..., 1]
    inside = (u >= 0) & (v >= 0) & (u <= w - 1) & (v <= h - 1)
    u, v = np.clip(np.nan_to_num(u), 0, w - 1.001), np.clip(np.nan_to_num(v), 0, h - 1.001)
    u0, v0 = u.astype(int), v.astype(int)
    fu, fv = (u - u0)[..., None], (v - v0)[..., None]
    out = (img[v0, u0] * (1 - fu) * (1 - fv) + img[v0, u0 + 1] * fu * (1 - fv)
           + img[v0 + 1, u0] * (1 - fu) * fv + img[v0 + 1, u0 + 1] * fu * fv)
    out[~inside] = np.nan
    return out


def _normalize(p):
    p = p - p.mean(axis=-2, keepdims=True)
    return p / np.maximum(np.sqrt((p ** 2).sum(axis=(-2, -1), keepdims=True)), 1e-9)


def _gauss(img, sigma):
    if sigma <= 0:
        return img
    r = int(3 * sigma + 0.5)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    h, w = img.shape[:2]
    pad = np.pad(img, [(r, r), (r, r)] + [(0, 0)] * (img.ndim - 2), mode="edge")
    out = sum(c * pad[i:i + h] for i, c in enumerate(k))
    return sum(c * out[:, i:i + w] for i, c in enumerate(k))


def _max_filter(img, size):
    r = size // 2
    h, w = img.shape
    pad = np.pad(img, r, mode="edge")
    out = np.max([pad[i:i + h] for i in range(size)], axis=0)
    return np.max([out[:, i:i + w] for i in range(size)], axis=0)


def _blurred(img, sigma, cache):
    if sigma not in cache:
        cache[sigma] = _gauss(img, sigma)
    return cache[sigma]


def _parabola(sm, s0, sp):
    den = sm - 2 * s0 + sp
    return float(np.clip(0.5 * (sm - sp) / den, -0.5, 0.5)) if den < 0 else 0.0


def match_along_epipolar(img_a, uv, img_b, cam_a, cam_b, patch=PATCH, band=BAND, z_min=None, z_max=None,
                         normals=("view", "up"), mask_a=None, min_score=MIN_SCORE, min_margin=MIN_MARGIN):
    out = dict(uv=np.full(2, np.nan), score=-1.0, margin=0.0, offset_px=np.nan, normal=None, ok=False, reason="")
    uv = np.asarray(uv, float)
    ep = epipolar_line(cam_a, uv, cam_b, z_min, z_max)
    if not ep["ok"]:
        out["reason"] = "ray not visible in the second view"
        return out
    A, B = _as_float(img_a), _as_float(img_b)
    o, d = cam_a.rays([uv])
    o, d = o[0], d[0]
    n_c = int(np.ceil(np.linalg.norm(ep["p1"] - ep["p0"]))) + 1
    q = ep["p0"] + np.linspace(0, 1, n_c)[:, None] * (ep["p1"] - ep["p0"])
    ob, db = cam_b.rays(q)
    b_ = db @ d
    s = ((ob - o) @ d - b_ * np.einsum("ij,ij->i", db, ob - o)) / np.maximum(1 - b_ ** 2, 1e-12)
    X = o + s[:, None] * d
    along = (ep["p1"] - ep["p0"]) / np.linalg.norm(ep["p1"] - ep["p0"])
    perp = np.array([-along[1], along[0]])
    depth_a = (X - cam_a.center) @ cam_a.T_world_cam[:3, 2]
    depth_b = cam_b.project(X)[1]
    scale = (cam_b.K[0, 0] / np.maximum(depth_b, 1e-6)) / (cam_a.K[0, 0] / depth_a)
    s_med = float(np.median(scale))
    step_a = max(1.0, 1.0 / s_med)
    A_t = _gauss(A, 0.5 * np.sqrt(step_a ** 2 - 1))
    k = np.arange(patch) - (patch - 1) / 2
    grid = uv + step_a * np.stack(np.meshgrid(k, k), -1).reshape(-1, 2)
    if mask_a is not None:
        r = np.clip(np.rint(grid), 0, [mask_a.shape[1] - 1, mask_a.shape[0] - 1]).astype(int)
        keep = np.asarray(mask_a, bool)[r[:, 1], r[:, 0]]
        if keep.sum() < 0.3 * len(grid):
            out["reason"] = "mask covers too little of the patch"
            return out
        grid = grid[keep]
    tmpl = _sample(A_t, grid)
    if np.isnan(tmpl).any():
        out["reason"] = "patch leaves the first image"
        return out
    if tmpl.mean(axis=1).std() < 2.0:
        out["reason"] = "no texture under the patch"
        return out
    tmpl = _normalize(tmpl)
    _, dirs = cam_a.rays(grid)
    plane_normals = {"view": cam_a.T_world_cam[:3, 2], "up": np.array([0.0, 0.0, 1.0])}
    shifts = np.arange(-band, band + 1, dtype=float)
    eff = scale * step_a
    sig = 0.5 * np.sqrt(np.maximum(eff ** 2 - 1, 0))
    level = np.abs(sig[:, None] - np.array(BLUR_SIGMAS)[None]).argmin(1)
    cache_b = {}
    scores = np.full((len(normals), n_c, len(shifts)), -1.0)
    for i, name in enumerate(normals):
        nrm = plane_normals[name]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((X - o) @ nrm)[:, None] / (dirs @ nrm)[None]
        P = o + t[..., None] * dirs[None]
        uvb = cam_b.project(P.reshape(-1, 3))[0].reshape(n_c, -1, 2)
        uvb[~(t > 0)] = np.nan
        for lv in np.unique(level):
            sel = np.nonzero(level == lv)[0]
            Bl = _blurred(B, BLUR_SIGMAS[lv], cache_b)
            pts = uvb[sel][:, None] + shifts[None, :, None, None] * perp
            smp = _sample(Bl, pts)
            sc = (_normalize(smp) * tmpl).sum((-2, -1))
            scores[i, sel] = np.where(np.isnan(sc), -1.0, sc)
    i, c, j = np.unravel_index(np.argmax(scores), scores.shape)
    best = float(scores[i, c, j])
    far_mask = np.abs(np.arange(n_c) - c) > patch / 2 * max(1.0, eff[c] / step_a)
    second = float(scores[:, far_mask].max()) if far_mask.any() else -1.0
    dc = _parabola(*scores[i, c - 1:c + 2, j]) if 0 < c < n_c - 1 else 0.0
    dj = _parabola(*scores[i, c, j - 1:j + 2]) if 0 < j < len(shifts) - 1 else 0.0
    spacing = np.linalg.norm(ep["p1"] - ep["p0"]) / (n_c - 1)
    off = shifts[j] + dj
    reasons = []
    if best < min_score:
        reasons.append(f"score {best:.2f} < {min_score:g}")
    if best - second < min_margin:
        reasons.append(f"ambiguous (margin {best - second:.2f})")
    out.update(uv=q[c] + dc * spacing * along + off * perp, score=best, margin=best - second, offset_px=abs(off),
               normal=normals[i], ok=not reasons, reason="; ".join(reasons))
    return out


def point_at(cameras, images, camera_name, uv, z_table=TABLE_Z, others=None, mask=None, max_gap_mm=MAX_GAP_MM,
             min_angle_deg=MIN_ANGLE_DEG, min_score=MIN_SCORE, z=None):
    cam = cameras[camera_name]
    o, d = cam.rays([uv])
    table_xyz = ray_plane(o, d, z_table)[0][0]
    out = dict(xyz=table_xyz, method="table", table_xyz=table_xyz, views=[camera_name], score=np.nan,
               gap_mm=np.nan, max_angle_deg=np.nan, reproj_px=np.full(1, np.nan), sigma_mm=np.nan, tried={})
    if z is not None:
        p, hit = ray_plane(o, d, z)
        out.update(xyz=p[0] if hit[0] else None, method="plane")
        return out
    names = others if others is not None else [n for n in cameras if n != camera_name and n in images]
    matches = {}
    for name in names:
        for patch in (PATCH, SMALL_PATCH):
            m = match_along_epipolar(images[camera_name], uv, images[name], cam, cameras[name], patch=patch,
                                     z_min=z_table - 0.02, mask_a=mask, min_score=min_score)
            if m["ok"]:
                matches[name] = m
                break
        else:
            out["tried"][name] = m["reason"]
    trials = [list(matches)] if len(matches) > 1 else []
    trials += [[n] for n in sorted(matches, key=lambda n: -matches[n]["score"])]
    for group in trials:
        tri = triangulate([cam] + [cameras[n] for n in group], [uv] + [matches[n]["uv"] for n in group],
                          max_gap_mm, min_angle_deg)
        if tri["ok"]:
            out.update(xyz=tri["xyz"], method="triangulated", views=[camera_name, *group],
                       score=min(matches[n]["score"] for n in group),
                       **{k: tri[k] for k in ("gap_mm", "max_angle_deg", "reproj_px", "sigma_mm")})
            return out
        out["tried"]["+".join(group)] = tri["reason"]
    return out


def corners(img, n=200, mask=None, border=20, min_dist=8):
    g = _as_float(img).mean(-1)
    gy, gx = np.gradient(_gauss(g, 1.0))
    sxx, syy, sxy = (_gauss(a, 2.0) for a in (gx * gx, gy * gy, gx * gy))
    lam = 0.5 * (sxx + syy - np.sqrt((sxx - syy) ** 2 + 4 * sxy ** 2))
    lam[:border], lam[-border:], lam[:, :border], lam[:, -border:] = 0, 0, 0, 0
    if mask is not None:
        lam[~mask] = 0
    peak = (lam == _max_filter(lam, 2 * min_dist + 1)) & (lam > 0.1)
    v, u = np.nonzero(peak)
    order = np.argsort(-lam[v, u])[:n]
    return np.c_[u[order], v[order]].astype(float)


def table_height(cameras, images, pairs=None, z_guess=TABLE_Z, window=0.04, n=80):
    names = [n_ for n_ in cameras if n_ in images]
    pairs = pairs or [(names[0], b) for b in names[1:]]
    pts = []
    for a, b in pairs:
        ca, cb = cameras[a], cameras[b]
        h, w = images[a].shape[:2]
        grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1).reshape(-1, 2).astype(float)
        P, hit = ray_plane(*ca.rays(grid), z_guess)
        uvb, zb = cb.project(np.nan_to_num(P))
        vis = hit & (zb > 0) & (uvb[:, 0] > 20) & (uvb[:, 1] > 20) & (uvb[:, 0] < cb.width - 20) \
            & (uvb[:, 1] < cb.height - 20)
        for p in corners(images[a], n=n, mask=vis.reshape(h, w)):
            m = match_along_epipolar(images[a], p, images[b], ca, cb, z_min=z_guess - window,
                                     z_max=z_guess + window, normals=("up",))
            if not m["ok"]:
                continue
            tri = triangulate([ca, cb], [p, m["uv"]])
            if tri["ok"] and abs(tri["xyz"][2] - z_guess) <= window:
                pts.append(tri["xyz"])
    out = dict(z=np.nan, spread_mm=np.inf, n=0, tilt_deg=np.nan, points=np.zeros((0, 3)), ok=False)
    if len(pts) < 3:
        return out
    pts = np.array(pts)
    zs = np.sort(pts[:, 2])
    count = np.searchsorted(zs, zs + 0.01, side="right") - np.arange(len(zs))
    i = int(np.argmax(count))
    z = np.median(zs[i:i + count[i]])
    mad = 1.4826 * np.median(np.abs(zs[i:i + count[i]] - z))
    pts = pts[np.abs(pts[:, 2] - z) <= max(3 * mad, 0.002)]
    z = float(np.median(pts[:, 2]))
    spread = float(1.4826 * np.median(np.abs(pts[:, 2] - z))) * 1000
    tilt = np.nan
    if len(pts) >= 3:
        coef = np.linalg.lstsq(np.c_[pts[:, :2], np.ones(len(pts))], pts[:, 2], rcond=None)[0]
        tilt = float(np.degrees(np.arctan(np.linalg.norm(coef[:2]))))
    out.update(z=z, spread_mm=spread, n=len(pts), tilt_deg=tilt, points=pts, ok=len(pts) >= 8 and spread <= 3.0)
    return out
