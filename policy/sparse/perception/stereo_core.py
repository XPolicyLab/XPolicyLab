"""Depth for one wrist-camera image from earlier images of the SAME camera (RGB + calibration only).

Each earlier frame forms a two-view stereo pair with the reference: both are rotated (pure homographies) onto a common
rectified plane, a stereo network gives the disparity, and the disparity is converted to range along each original
reference pixel ray. Several pairs with different baseline directions/lengths are fused; a pixel gets a value only
where at least two pairs agree. No simulator depth is used anywhere."""
import cv2
import numpy as np

GL2CV = np.diag([1.0, -1.0, -1.0])
SH = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1.0]])   # pixel index <-> pixel-centre coordinates


def make_view(rgb, K, c2w):
    c2w = np.asarray(c2w, float)
    return {'rgb': np.ascontiguousarray(rgb), 'K': np.asarray(K, float), 'R': GL2CV @ np.linalg.inv(c2w)[:3, :3],
            'C': c2w[:3, 3].copy()}


class Pair:
    """Rectified pair with the reference as the LEFT image (both mirrored when it is physically the right one).

    The rectified canvas is sized and shifted so that the whole reference image stays inside it: when the camera
    moved partly along its viewing direction the rectifying rotation is large and a canvas of the original size would
    cut away a big part of the image."""
    MAX_GROW = 1.75

    def __init__(self, ref, src):
        H, W = ref['rgb'].shape[:2]
        self.H, self.W = H, W
        x = src['C'] - ref['C']
        self.B = float(np.linalg.norm(x))
        x = x / self.B
        self.flip = not bool(x @ ref['R'][0] > 0)
        if self.flip:
            x = -x
        z = ref['R'][2] + src['R'][2]
        z = z - (z @ x) * x
        z /= np.linalg.norm(z)
        Rn = np.stack([x, np.cross(z, x), z])
        K = ref['K']
        Ki, Si = np.linalg.inv(K), np.linalg.inv(SH)
        # where do the reference image corners go? (pixel-centre coordinates)
        G = K @ Rn @ ref['R'].T @ Ki
        cor = np.array([[0, 0, 1.0], [W, 0, 1], [W, H, 1], [0, H, 1], [W / 2, H / 2, 1]]) @ G.T
        Wr, Hr, x0, y0 = W, H, 0.0, 0.0
        if (cor[:, 2] > 1e-6).all():
            uv = cor[:, :2] / cor[:, 2:3]
            lo, hi = uv[:4].min(0), uv[:4].max(0)
            Wr = int(min(np.ceil((hi[0] - lo[0]) / 32) * 32, np.floor(self.MAX_GROW * W / 32) * 32))
            Hr = int(min(np.ceil((hi[1] - lo[1]) / 32) * 32, np.floor(self.MAX_GROW * H / 32) * 32))
            Wr, Hr = max(Wr, W), max(Hr, H)
            # fits: centre the box; does not fit: centre on the image centre
            x0 = (lo[0] + hi[0]) / 2 - Wr / 2 if hi[0] - lo[0] <= Wr else uv[4, 0] - Wr / 2
            y0 = (lo[1] + hi[1]) / 2 - Hr / 2 if hi[1] - lo[1] <= Hr else uv[4, 1] - Hr / 2
        self.Wr, self.Hr = Wr, Hr
        self.K = Kn = K.copy()
        Kn[0, 2] -= x0
        Kn[1, 2] -= y0
        self.Href = Si @ (Kn @ Rn @ ref['R'].T @ Ki) @ SH
        Hsrc = Si @ (Kn @ Rn @ src['R'].T @ np.linalg.inv(src['K'])) @ SH
        L = cv2.warpPerspective(ref['rgb'], self.Href, (Wr, Hr), flags=cv2.INTER_LINEAR)
        R = cv2.warpPerspective(src['rgb'], Hsrc, (Wr, Hr), flags=cv2.INTER_LINEAR)
        v = cv2.warpPerspective(np.ones(src['rgb'].shape[:2], np.uint8), Hsrc, (Wr, Hr), flags=cv2.INTER_NEAREST)
        v = cv2.erode(v, np.ones((5, 5), np.uint8)) > 0
        self.L, self.R, self.Rvalid = (L[:, ::-1].copy(), R[:, ::-1].copy(), v[:, ::-1]) if self.flip else (L, R, v)
        vs, us = np.mgrid[0:H, 0:W].astype(np.float32)
        q = np.stack([us, vs, np.ones_like(us)], -1).reshape(-1, 3) @ self.Href.T
        self.qu = (q[:, 0] / q[:, 2]).reshape(H, W).astype(np.float32)
        self.qv = (q[:, 1] / q[:, 2]).reshape(H, W).astype(np.float32)
        self.qz = q[:, 2].reshape(H, W)
        self.disp = None

    def range_map(self):
        """Range (m) along each ORIGINAL reference pixel ray; NaN where undefined or matched outside the other image."""
        H, W, Hr, Wr = self.H, self.W, self.Hr, self.Wr
        ys, xs = np.mgrid[0:Hr, 0:Wr]
        xr = np.rint(xs - self.disp).astype(int)
        seen = (xr >= 2) & (xr < Wr - 2) & self.Rvalid[ys, np.clip(xr, 0, Wr - 1)]
        disp, seen = (self.disp[:, ::-1], seen[:, ::-1]) if self.flip else (self.disp, seen)
        rm = lambda a, mode: cv2.remap(a, self.qu, self.qv, mode, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        d, dn = rm(disp.astype(np.float32), cv2.INTER_LINEAR), rm(disp.astype(np.float32), cv2.INTER_NEAREST)
        s = rm(np.ascontiguousarray(seen).astype(np.uint8), cv2.INTER_NEAREST) > 0
        inside = (self.qu > 1) & (self.qu < Wr - 2) & (self.qv > 1) & (self.qv < Hr - 2) & (self.qz > 0)
        ok = inside & s & (d > 1.0) & (np.abs(d - dn) < 1.0)      # no interpolation across a disparity jump
        zrect = self.K[0, 0] * self.B / np.maximum(d, 1e-6)
        rr = np.stack([self.qu + 0.5, self.qv + 0.5, np.ones_like(self.qu)], -1).reshape(-1, 3) @ np.linalg.inv(self.K).T
        return np.where(ok, zrect * np.linalg.norm(rr, axis=1).reshape(H, W), np.nan)


def fuse(ranges, Bs, f, loose_mm=3.0, px_noise=0.25, sigma1=0.0015, sigma2=0.003):
    """Each pair's own precision: sigma = r^2 / (f B) * px_noise. Answer = precision-weighted mean of the pairs agreeing
    with the weighted median within max(1 mm, 0.4 %, 2 sigma). Tier 1: >= 2 agreeing pairs, combined sigma < 1.5 mm;
    tier 2: >= 2 pairs within loose_mm, sigma < 3 mm. Returns range, tier (0 = unknown), n valid pairs, sigma (m)."""
    R = np.stack(ranges)
    V = np.isfinite(R)
    n = V.sum(0)
    B = np.asarray(Bs, float)[:, None, None]
    R0 = np.where(V, R, 0.0)
    sig = np.where(V, R0 ** 2 / (f * B) * px_noise, np.inf)
    w = np.where(V, 1.0 / np.maximum(sig, 1e-5) ** 2, 0.0)
    Rinf = np.where(V, R, np.inf)
    o = np.argsort(Rinf, 0)
    Rs, ws = np.take_along_axis(Rinf, o, 0), np.take_along_axis(w, o, 0)
    cw = np.cumsum(ws, 0)
    j = np.argmax(cw >= 0.5 * cw[-1:], 0)
    med = np.take_along_axis(Rs, j[None], 0)[0]
    medz = np.where((n > 0) & np.isfinite(med), med, 1.0)
    ok1 = V & (np.abs(R0 - medz) < np.maximum(np.maximum(0.001, 0.004 * medz), 2 * sig))
    ok2 = V & (np.abs(R0 - medz) < loose_mm / 1000.0)

    def comb(ok):
        ww = np.where(ok, w, 0.0)
        s = ww.sum(0)
        return (ww * R0).sum(0) / np.maximum(s, 1e-12), 1.0 / np.sqrt(np.maximum(s, 1e-12)), ok.sum(0)
    r1, s1, c1 = comb(ok1)
    r2, s2, c2 = comb(ok2)
    t1 = (c1 >= 2) & (s1 < sigma1)
    t2 = ~t1 & (c2 >= 2) & (s2 < sigma2)
    rng = np.where(t1, r1, np.where(t2, r2, np.nan))
    return rng, np.where(t1, 1, np.where(t2, 2, 0)).astype(np.uint8), n, np.where(t1, s1, np.where(t2, s2, np.nan))


def estimate(stereo, ref, srcs, **fuse_args):
    """z-depth image (float32 metres along the optical axis, +inf = unknown) for `ref` from earlier views `srcs`."""
    H, W = ref['rgb'].shape[:2]
    ranges, Bs = [], []
    for s in srcs:
        try:
            p = Pair(ref, s)
            p.disp = stereo(p.L, p.R)
            ranges.append(p.range_map())
            Bs.append(p.B)
        except Exception:      # a degenerate pair must not lose the others
            continue
    z = np.full((H, W), np.inf, np.float32)
    info = {'pairs': len(ranges), 'baselines_mm': [round(b * 1000, 1) for b in Bs]}
    if len(ranges) < 2:
        return z, np.zeros((H, W), np.uint8), np.full((H, W), np.nan, np.float32), dict(info, known_fraction=0.0)
    rng, tier, n, sig = fuse(ranges, Bs, float(ref['K'][0, 0]), **fuse_args)
    vs, us = np.mgrid[0:H, 0:W]
    norm = np.linalg.norm(np.stack([us + 0.5, vs + 0.5, np.ones_like(us)], -1).reshape(-1, 3) @ np.linalg.inv(ref['K']).T, axis=1).reshape(H, W)
    ok = (tier > 0) & np.isfinite(rng)
    z[ok] = (rng / norm)[ok]
    return z, tier, (sig / norm).astype(np.float32), dict(info, known_fraction=float(ok.mean()), strict_fraction=float((tier == 1).mean()))
