"""Fixed-layer geometry for task tools: depth back-projection, mask clean-up, part geometry, uncertainty.

Pure NumPy/SciPy so it runs inside the offline sandbox. World frame and metres throughout; pixels are
original-image (u, v) with u to the right and v down. Camera convention is USD/OpenGL (+X right, +Y up,
-Z forward), matching sparse's calibration.
"""
import numpy as np
from scipy import ndimage

TABLE_Z = 0.765
MIN_OPENING_LEN_M = 0.003  # openings shorter than 3 mm are depth noise
_PART_POINTS = {}


def _register_points(pts, keep=64):
    import uuid
    key = uuid.uuid4().hex[:12]
    _PART_POINTS[key] = pts
    while len(_PART_POINTS) > keep:
        _PART_POINTS.pop(next(iter(_PART_POINTS)))
    return key


def part_points(part):
    """The part's own surface points (world, m) from the measurement that produced it, or None."""
    return _PART_POINTS.get((part or {}).get('points_ref'))


# ----------------------------------------------------------------------------- camera geometry
def pixel_rays(K, shape):
    h, w = shape
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    return (u - K[0][2]) / K[0][0], -(v - K[1][2]) / K[1][1]


def backproject(depth, K, c2w, mask=None):
    """World points (N,3) and their pixel indices (N,2 as v,u) for finite depth inside mask."""
    depth = np.asarray(depth, np.float64)
    ok = np.isfinite(depth) & (depth > 0)
    if mask is not None:
        ok &= mask
    v, u = np.nonzero(ok)
    d = depth[v, u]
    x = ((u + 0.5) - K[0][2]) / K[0][0] * d
    y = -((v + 0.5) - K[1][2]) / K[1][1] * d
    pc = np.stack([x, y, -d, np.ones_like(d)], 1)
    pw = pc @ np.asarray(c2w, np.float64).T
    return pw[:, :3], np.stack([v, u], 1)


def project(points, K, c2w):
    """(N,3) world -> (N,2) pixels (u,v) and depth; NaN for points behind the camera."""
    p = np.atleast_2d(np.asarray(points, np.float64))
    w2c = np.linalg.inv(np.asarray(c2w, np.float64))
    pc = np.c_[p, np.ones(len(p))] @ w2c.T
    d = -pc[:, 2]
    uv = np.stack([K[0][0] * pc[:, 0] / d + K[0][2], -K[1][1] * pc[:, 1] / d + K[1][2]], 1)
    uv[d <= 0] = np.nan
    return uv, d


def mm_per_pixel(K, depth_m):
    return 1000.0 * depth_m / K[0][0]


# ----------------------------------------------------------------------------- masks
def disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def erode(mask, r):
    return ndimage.binary_erosion(mask, structure=disk(r)) if r > 0 else mask.copy()


def dilate(mask, r):
    return ndimage.binary_dilation(mask, structure=disk(r)) if r > 0 else mask.copy()


def depth_edges(depth, jump_m=0.01):
    """Pixels next to a depth discontinuity > jump_m (mixed foreground/background pixels)."""
    d = np.where(np.isfinite(depth), depth, 1e3)
    gx = np.abs(np.diff(d, axis=1, prepend=d[:, :1]))
    gy = np.abs(np.diff(d, axis=0, prepend=d[:1, :]))
    return (gx > jump_m) | (gy > jump_m)


# ----------------------------------------------------------------------------- robust statistics
def robust_inliers(points, k=3.0, min_keep=0.5):
    """Keep points whose distance to the coordinate-wise median is within median + k*MAD."""
    if len(points) < 5:
        return np.ones(len(points), bool)
    med = np.median(points, 0)
    dist = np.linalg.norm(points - med, axis=1)
    mad = 1.4826 * np.median(np.abs(dist - np.median(dist))) + 1e-6
    keep = dist <= np.median(dist) + k * mad
    if keep.mean() < min_keep:  # the part is genuinely spread out; keep the nearest fraction instead
        keep = dist <= np.quantile(dist, min_keep)
    return keep


def grid_unique(points_xy, cell=0.002):
    """One representative per 2 mm cell, to remove pixel-density bias toward surfaces near the camera."""
    if len(points_xy) == 0:
        return points_xy
    keys = np.floor(points_xy / cell).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return points_xy[idx]


# ----------------------------------------------------------------------------- part geometry
def horizontal_pca(points_xy):
    c = points_xy.mean(0)
    if len(points_xy) < 3:
        return c, np.array([1.0, 0.0]), np.array([0.0, 1.0])
    cov = np.cov((points_xy - c).T)
    w, v = np.linalg.eigh(cov)
    major = v[:, np.argmax(w)]
    if major[0] < 0 or (abs(major[0]) < 1e-9 and major[1] < 0):  # deterministic sign
        major = -major
    minor = np.array([-major[1], major[0]])
    return c, major, minor


def extent_along(points_xy, origin, axis, lo=5, hi=95):
    s = (points_xy - origin) @ axis
    return float(np.percentile(s, hi) - np.percentile(s, lo)), s


def support_height(depth, K, c2w, mask, inner=8, outer=15, top_z=None):
    """Height of the surface the part rests on, from a ring of pixels around the mask.

    Ring = dilate(mask, outer) minus dilate(mask, inner); only points below the part's top are used, and
    the lower half of their heights (the supporting surface is the lowest thing touching the part).
    """
    ring = dilate(mask, outer) & ~dilate(mask, inner)
    pts, _ = backproject(depth, K, c2w, ring)
    if len(pts) < 20:
        return None, len(pts)
    z = pts[:, 2]
    if top_z is not None:
        z = z[z < top_z - 0.001]
    if len(z) < 20:
        return None, len(z)
    lower = z[z <= np.median(z)]
    # A real supporting surface is flat: if even the lower half of the ring is spread over > 4 mm
    # (part held in the air, ring falls on fingers / far background), report no support height.
    if np.percentile(lower, 75) - np.percentile(lower, 25) > 0.004:
        return None, len(z)
    return float(np.median(lower)), len(z)


def near_support_height(depth, K, c2w, mask, bottom_z, inner=2, outer=7, below_m=0.015, above_m=0.003,
                        min_frac=0.15, max_iqr_m=0.003, min_span_m=0.01):
    """Height of a flat surface touching the part just under its visible bottom (a lower block, a stand), or
    (None, n). Looks at the pixels right next to the silhouette; the surface must be horizontal (narrow height
    spread) and wide enough, so the part's own unmasked side wall does not count. A tall part standing on the
    table has only the table (far below its visible bottom) next to it: no near support."""
    ring = dilate(mask, outer) & ~dilate(mask, inner)
    pts, _ = backproject(depth, K, c2w, ring)
    if len(pts) < 20:
        return None, 0
    z = pts[:, 2]
    band = (z > bottom_z - below_m) & (z < bottom_z + above_m)
    if band.sum() < max(15, min_frac * len(z)):
        return None, int(band.sum())
    zb = z[band]
    if np.percentile(zb, 75) - np.percentile(zb, 25) > max_iqr_m:
        return None, int(band.sum())
    xy = pts[band, :2]
    if np.max(np.ptp(xy, axis=0)) < min_span_m:
        return None, int(band.sum())
    return float(np.median(zb)), int(band.sum())


def touches_border(mask, margin=2):
    return bool(mask[:margin].any() or mask[-margin:].any() or mask[:, :margin].any() or mask[:, -margin:].any())


def gripper_exclusion(points, arm_states):
    """Boolean (N,) for points on a gripper's fingers or hand, keeping the space between the fingers.

    Finger model in the grasp-reference frame (x=tool, y=jaw, z=tool x jaw): inner faces at |y| = g/2,
    where g is the largest opening consistent with the command and held-width estimate; fingers extend
    x in [-0.06, 0.02], 20 mm outward in y, +/-20 mm in z; the hand is the cylinder behind x < -0.04.
    """
    out = np.zeros(len(points), bool)
    for s in arm_states:
        o = np.asarray(s['grasp_point'])
        x = np.asarray(s['tool_axis']); y = np.asarray(s['jaw_axis']); z = np.cross(x, y)
        rng = s.get('collision_gap_range_mm') or [s.get('commanded_gap_mm', 0), s.get('commanded_gap_mm', 0)]
        g = max(float(rng[1]), float(s.get('held_width_estimate_mm') or 0)) / 1000.0
        d = points - o
        lx, ly, lz = d @ x, np.abs(d @ y), np.abs(d @ z)
        fingers = (lx > -0.06) & (lx < 0.02) & (ly > g / 2 - 0.001) & (ly < g / 2 + 0.02) & (lz < 0.02)
        hand = (lx < -0.04) & (lx > -0.40) & (np.hypot(ly, lz) < 0.085)  # hand, wrist camera and forearm
        out |= fingers | hand
    return out


def width_along(points, major, minor, origin, at_m, slab_m=0.003):
    """Local width (along minor) and local top height of a slice at distance at_m along the major axis."""
    s = (points[:, :2] - origin) @ major
    sel = np.abs(s - at_m) <= slab_m
    if sel.sum() < 5:
        return None
    t = (points[sel, :2] - origin) @ minor
    return {'at_mm': at_m * 1000, 'width_mm': float((np.percentile(t, 95) - np.percentile(t, 5)) * 1000),
            'top_z': float(np.percentile(points[sel, 2], 95)), 'n_points': int(sel.sum())}


def part_from_points(points, per_camera, support_z=None, support_n=0, mm_px=None):
    """Combine cleaned world points from one or more cameras into a PartGeometry dict.

    points      (N,3) merged inlier surface points
    per_camera  {camera: {'center': (3,), 'n': int, 'mm_px': float}}
    """
    out = {'valid': False, 'n_points': int(len(points)), 'unknowns': [], 'needs_agent': []}
    if len(points) < 30:
        out['needs_agent'].append(f'too few valid depth points ({len(points)}); view is occluded or part too small')
        return out
    xy = grid_unique(points[:, :2])
    centroid, major, minor = horizontal_pca(xy)
    len_major, s_major = extent_along(xy, centroid, major)
    len_minor, s_minor = extent_along(xy, centroid, minor)
    # Geometric centre = middle of the extents along the principal axes (what a grasp or a fixture
    # centre refers to); the area centroid is reported separately (mass-centre proxy for ranking grasps).
    c_xy = (centroid + major * (np.percentile(s_major, 5) + np.percentile(s_major, 95)) / 2
            + minor * (np.percentile(s_minor, 5) + np.percentile(s_minor, 95)) / 2)
    s_major = (xy - c_xy) @ major
    top_z = float(np.percentile(points[:, 2], 95))
    bottom_visible_z = float(np.percentile(points[:, 2], 5))
    # Uncertainty: spread of per-camera centres + finite-sample term + pixel footprint.
    centres = np.array([v['center'] for v in per_camera.values()])
    cam_spread = float(np.max(np.linalg.norm(centres[:, :2] - c_xy, axis=1))) if len(centres) > 1 else None
    px = max(v['mm_px'] for v in per_camera.values())
    sigma_xy_mm = float(np.sqrt((cam_spread * 1000 / 2 if cam_spread else px) ** 2 + px ** 2))
    sigma_top_mm = float(max(0.5 * px, 0.3))
    out.update(valid=True,
               center_xy=c_xy.tolist(), centroid_xy=centroid.tolist(), top_z=top_z, visible_bottom_z=bottom_visible_z,
               axes={'major': major.tolist(), 'minor': minor.tolist()},
               extent_mm={'major': len_major * 1000, 'minor': len_minor * 1000,
                          'visible_height': (top_z - bottom_visible_z) * 1000},
               cameras={k: {'n': v['n'], 'center': np.asarray(v['center']).tolist(), 'mm_per_px': v['mm_px']}
                        for k, v in per_camera.items()},
               camera_center_spread_mm=None if cam_spread is None else cam_spread * 1000,
               sigma={'center_xy_mm': sigma_xy_mm, 'top_z_mm': sigma_top_mm})
    # Endpoints along the major axis (for axis_endpoints features).
    out['major_endpoints'] = [(c_xy + major * np.percentile(s_major, 3)).tolist(),
                              (c_xy + major * np.percentile(s_major, 97)).tolist()]
    if support_z is not None:
        thick = top_z - support_z
        sig_t = float(np.hypot(sigma_top_mm, max(0.5 * px, 0.3)))
        out.update(support_z=support_z, thickness_mm=thick * 1000, support_n=support_n)
        out['sigma']['thickness_mm'] = sig_t
        out['center_z_est'] = support_z + thick / 2
        if thick * 1000 < 2 * sig_t:
            out['needs_agent'].append(f'thickness {thick * 1000:.1f} mm is within 2 sigma ({sig_t:.1f} mm): '
                                      'treat as a thin flat part; do not rely on a pinch height')
    else:
        out['unknowns'].append('support_z')
    # Width profile along the major axis (10 slices), for choosing a grasp segment.
    prof = []
    for f in np.linspace(0.08, 0.92, 10):
        at = np.percentile(s_major, 5) + f * (np.percentile(s_major, 95) - np.percentile(s_major, 5))
        w = width_along(points, major, minor, c_xy, at)
        if w:
            prof.append(w)
    out['width_profile'] = prof
    top_pts = points[points[:, 2] > top_z - 0.003, :2]
    if len(top_pts) >= 5:  # narrow top vs footprint = sloped sides (e.g. a lying triangular prism)
        out['top_width_mm'] = float((np.percentile((top_pts - c_xy) @ minor, 95) - np.percentile((top_pts - c_xy) @ minor, 5)) * 1000)
    return out


def complete_in_mask(depth, mask, min_known=0.15):
    """Fill unknown depth (non-finite) inside `mask` from the known pixels of the same mask: linear interpolation of
    inverse depth in image space (exact for a plane); pixels outside the hull of the known ones stay unknown.
    Returns (depth, known_fraction); the input is returned unchanged when nothing or too little is known."""
    depth = np.asarray(depth, np.float64)
    known = mask & np.isfinite(depth) & (depth > 0)
    frac = float(known.sum()) / max(1, int(mask.sum()))
    todo = mask & ~known
    if not todo.any() or known.sum() < 30 or frac < min_known:
        return depth, frac
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    kv, ku = np.nonzero(known)
    if len(kv) > 6000:
        idx = np.random.default_rng(0).choice(len(kv), 6000, replace=False)
        kv, ku = kv[idx], ku[idx]
    inv = 1.0 / depth[kv, ku]
    tv, tu = np.nonzero(todo)
    pts = np.stack([ku, kv], 1).astype(float)
    try:
        val = LinearNDInterpolator(pts, inv)(np.stack([tu, tv], 1).astype(float))
    except Exception:
        val = np.full(len(tv), np.nan)
    good = np.isfinite(val)          # outside the hull of the measured pixels: left unknown, not extrapolated
    out = depth.copy()
    out[tv[good], tu[good]] = 1.0 / np.maximum(val[good], 1e-6)
    return out, frac


LAST_KNOWN_FRACTION = {}


def camera_points(depth, K, c2w, mask, arm_states=None):
    """Back-project a mask, drop gripper points and background leaking through the mask edge.

    Rendered depth is exact per pixel (no mixed foreground/background pixels), so the mask is not eroded
    and depth edges are not cut: that would delete thin parts (key blades, plug prongs). Leakage is
    one-sided: a mask pixel that falls on the background is much FARTHER than the part, so only points
    beyond median + max(1 cm, 4 MAD) in camera depth are removed. Large masks get a 1 px erosion.
    """
    import os
    estimated = bool((~np.isfinite(np.asarray(depth)[mask])).any()) if mask.any() else False
    if estimated and os.environ.get('STEREO_FILL', '1') != '0':
        m = erode(mask, 2) if mask.sum() > 400 else mask
        depth, frac = complete_in_mask(depth, m)
        LAST_KNOWN_FRACTION['value'] = frac
    else:
        m = erode(mask, 1) if mask.sum() > 1500 else mask
    pts, pix = backproject(depth, K, c2w, m)
    if len(pts) and arm_states:
        keep = ~gripper_exclusion(pts, arm_states)
        pts, pix = pts[keep], pix[keep]
    if len(pts) < 5:
        return pts, pix, m
    d = depth[pix[:, 0], pix[:, 1]]
    med = np.median(d)
    mad = 1.4826 * np.median(np.abs(d - med))
    keep = d <= med + max(0.01, 4 * mad)
    return pts[keep], pix[keep], m


def drop_support(pts, support_z, top_z):
    """Remove points lying on the supporting surface (table pixels inside the mask). The margin is at most
    half the part's height, so a 1 mm coin keeps its top-surface points."""
    if support_z is None or len(pts) == 0:
        return pts
    margin = min(0.0015, 0.5 * max(top_z - support_z, 0.0))
    kept = pts[pts[:, 2] > support_z + margin]
    return kept if len(kept) >= 10 else pts


def find_openings(depth, K, c2w, host_mask, min_depth_drop_m=0.006, min_px=6, rim_px=4, top_band_m=0.04,
                  min_width_m=0.0005):
    """Openings (slots, holes, sockets) in the upper surface of a host part seen in one view.

    Opening pixels = pixels inside the host's filled silhouette whose surface is at least min_depth_drop below
    the surrounding top surface (or missing from the host mask but enclosed by it). Each connected component
    gets a rim height (median of a ring of host pixels around it), and its pixels are intersected with the rim
    plane along their viewing rays to give the opening's footprint: centre, long axis, length and width.
    Depth inside an opening belongs to whatever is behind it, so it is never used as the opening position.
    """
    filled = ndimage.binary_fill_holes(host_mask)
    P = np.full(depth.shape + (3,), np.nan)
    pts, pix = backproject(depth, K, c2w, filled)
    P[pix[:, 0], pix[:, 1]] = pts
    z = P[..., 2]
    host_z = z[host_mask & np.isfinite(z)]
    if host_z.size < 20:
        return []
    top = np.percentile(host_z, 95)
    upper = host_mask & np.isfinite(z) & (z > top - top_band_m)
    if upper.sum() < 20:
        return []
    # local surface height: median of upper-surface pixels in a window, extended over gaps
    surf = np.where(upper, z, np.nan)
    win = 15
    pad = np.pad(surf, win, constant_values=np.nan)
    from numpy.lib.stride_tricks import sliding_window_view
    coarse = surf[::3, ::3]
    cp = np.pad(coarse, win // 3, constant_values=np.nan)
    sw = sliding_window_view(cp, (2 * (win // 3) + 1, 2 * (win // 3) + 1))
    import warnings
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        local = np.nanmedian(sw.reshape(sw.shape[0], sw.shape[1], -1), axis=2)
    local = np.kron(local, np.ones((3, 3)))[:depth.shape[0], :depth.shape[1]]
    hull = dilate(ndimage.binary_fill_holes(upper), 2)
    # An opening lies BELOW the surrounding surface (or shows no depth). Pixels enclosed by the host silhouette but
    # not part of it count only when they too are lower: a hand or a held part in front of the host is nearer and
    # higher, and can produce a false wide "opening".
    lower = (~np.isfinite(z)) | (z < local - min_depth_drop_m)
    cand = hull & np.isfinite(local) & lower
    host_xy = P[upper][:, :2]
    _hc, _hmaj, _hmin = horizontal_pca(host_xy)
    host_major, _ = extent_along(host_xy, _hc, _hmaj, 2, 98)
    lab, n = ndimage.label(cand)
    out = []
    w2c = np.linalg.inv(np.asarray(c2w, float))
    cam_o = np.asarray(c2w, float)[:3, 3]
    for i in range(1, n + 1):
        comp = lab == i
        if comp.sum() < min_px:
            continue
        ring = dilate(comp, rim_px) & ~dilate(comp, 1) & upper
        if ring.sum() < 8:
            continue
        rim_z = float(np.median(z[ring]))
        v, u = np.nonzero(comp)
        rx = ((u + 0.5) - K[0][2]) / K[0][0]
        ry = -((v + 0.5) - K[1][2]) / K[1][1]
        dirs = np.stack([rx, ry, -np.ones_like(rx)], 1) @ np.asarray(c2w, float)[:3, :3].T
        t = (rim_z - cam_o[2]) / dirs[:, 2]
        ok = t > 0
        if ok.sum() < min_px:
            continue
        xy = (cam_o[None, :2] + t[ok, None] * dirs[ok, :2])
        c, major, minor = horizontal_pca(xy)
        L, s_major = extent_along(xy, c, major, 2, 98)
        W, _ = extent_along(xy, c, minor, 2, 98)
        # slivers / depth noise, or the whole top. Width floor 0.5 mm: power-strip slots are ~1.5 mm wide and were
        # dropped at a 1 mm floor
        if W < min_width_m or L < MIN_OPENING_LEN_M or L > 0.7 * host_major:
            continue
        out.append({'center': [float(c[0]), float(c[1]), rim_z], 'rim_z': rim_z, 'long_axis': [float(major[0]), float(major[1]), 0.0],
                    'length_mm': L * 1000, 'width_mm': W * 1000, 'n_px': int(comp.sum()),
                    'mm_per_px': mm_per_pixel(K, float(np.median(np.linalg.norm(np.c_[xy, np.full(len(xy), rim_z)] - cam_o, axis=1))))})
    if not out and min_depth_drop_m > SHALLOW_OPENING_DROP_M:
        # shallow sockets: narrow slots can show only ~2 mm of their length 6 mm below the face and appear
        # at a 3 mm drop but not at 6 mm
        return find_openings(depth, K, c2w, host_mask, SHALLOW_OPENING_DROP_M, min_px, rim_px, top_band_m, min_width_m)
    out.sort(key=lambda o: -o['n_px'])
    return out


SHALLOW_OPENING_DROP_M = 0.003  # second pass when nothing is found at the default 6 mm drop


HELD_NEAR_M = 0.03          # part points within this of a holding gripper's grasp point (+ half its held width)
ELEVATED_GAP_M = 0.012      # visible bottom this far above the measured support: the part does not rest on it
ELEVATED_MIN_VIS_M = 0.008  # ... and only when its side is seen (a top-only view cannot tell resting from raised)
AXIS3D_MIN_ELONGATION = 2.0  # sqrt(l1/l2) of the 3-D point cloud for a trusted 3-D long axis
AXIS3D_MIN_FLATNESS = 3.0    # sqrt(l2/l3) for a trusted plane normal


def _state_and_axes(out, pts, arm_states, axis_pts=None):
    """Resting / elevated / held state, support and thickness per state, and 3-D axes with reliability.

    Seen before this rule: a held part had a "thickness" of 168 mm, a held cup 239 mm, a tool head's
    centre lay below its own visible bottom, a tower block reported 165 mm: support_height had found the table far
    below. And upright held tubes/keys got a horizontal major axis, so tilt against the vertical was meaningless.
    """
    sup = out.get('support_z')
    top, vbot = out['top_z'], out['visible_bottom_z']
    vis_h = top - vbot
    ext = out.get('extent_mm') or {}
    state, holder = 'resting', None
    for s in arm_states or []:
        hw = float(s.get('held_width_estimate_mm') or 0) / 1000
        if hw <= 0:
            continue
        d = np.linalg.norm(pts - np.asarray(s['grasp_point'], float), axis=1)
        if len(d) and float(np.min(d)) < HELD_NEAR_M + hw / 2:
            state, holder = 'held', s
            break
    if state == 'resting' and out.get('stacked_on_z') is not None:
        state = 'elevated'   # locate_part found the surface it sits on just under its visible bottom
    elif state == 'resting' and sup is not None:
        th = (top - sup) * 1000
        if th > 30 and th > 3 * vis_h * 1000:
            # far thicker than anything seen of it: it stands on something hidden behind its own sides (a nut on a
            # bolt, a board on a same-size board) or hangs in the air (a tool's head); its own bottom is the
            # visible one (a tall part standing on the table shows most of its height, ratio <= ~2)
            state = 'elevated'
            out['stacked_on_z'] = vbot
            out['support_inferred'] = f'visible bottom: thickness to the surface around it was {th:.0f} mm, ' \
                                      f'> 3x the visible height {vis_h * 1000:.0f} mm'
    out['state'] = state
    if state in ('held', 'elevated') and sup is not None:
        out['support_below_z'] = sup  # the surface far below (table), kept for reference only
        out.setdefault('issues', [])
        if state == 'held':
            for k in ('support_z', 'thickness_mm', 'support_n'):
                out.pop(k, None)
            (out.get('sigma') or {}).pop('thickness_mm', None)
            out['center_z_est'] = (top + vbot) / 2
            out['unknowns'] = [u for u in out.get('unknowns', []) if u != 'support_z'] + ['support_z (held)']
            out['needs_agent'] = [n for n in out['needs_agent'] if 'thin flat part' not in n]
        else:  # elevated: it rests on the surface found right under its visible bottom (a lower block, a stand)
            zs = out['stacked_on_z']
            out['support_z'] = zs
            out['support_source'] = ('its visible bottom (' + out['support_inferred'] + ')') if out.get('support_inferred') \
                else 'surface just under the part (stacked / on a stand)'
            out['thickness_mm'] = (top - zs) * 1000
            out['sigma']['thickness_mm'] = max(out['sigma'].get('thickness_mm', 1.0), 2.0)
            out['center_z_est'] = (top + zs) / 2
    else:
        out['support_source'] = 'surrounding surface' if sup is not None else None
    # 3-D principal axes of the part's own points
    A = pts if axis_pts is None else axis_pts
    P = A[::max(1, len(A) // 4000)]
    ax3 = {'reliable_major': False, 'reliable_normal': False, 'n_points': int(len(P))}
    if len(P) >= 50:
        c3 = P.mean(0)
        w, V = np.linalg.eigh(np.cov((P - c3).T))
        w = np.maximum(w[::-1], 1e-12)
        V = V[:, ::-1]
        major3, normal3 = V[:, 0], V[:, 2]
        if normal3[2] < 0:
            normal3 = -normal3
        maj2 = np.r_[out['axes']['major'], 0.0]
        if major3 @ maj2 < 0 or (abs(major3 @ maj2) < 0.2 and major3[2] < 0):
            major3 = -major3
        elong, flat = float(np.sqrt(w[0] / w[1])), float(np.sqrt(w[1] / w[2]))
        rough = float(np.degrees(np.arctan2(np.sqrt(w[1]), np.sqrt(w[0]))) / np.sqrt(max(len(P), 1) / 30))
        s = (P - c3) @ major3
        ax3.update(major=major3.tolist(), normal=normal3.tolist(), elongation=round(elong, 2), flatness=round(flat, 2),
                   reliable_major=bool(elong >= AXIS3D_MIN_ELONGATION), reliable_normal=bool(flat >= AXIS3D_MIN_FLATNESS),
                   major_from_vertical_deg=round(float(np.degrees(np.arccos(min(1.0, abs(major3[2]))))), 1),
                   normal_from_vertical_deg=round(float(np.degrees(np.arccos(min(1.0, abs(normal3[2]))))), 1),
                   sigma_deg=round(float(np.clip(rough, 1.0, 30.0)), 1), center=c3.tolist(),
                   major_endpoints=[(c3 + major3 * np.percentile(s, 3)).tolist(), (c3 + major3 * np.percentile(s, 97)).tolist()])
        if state == 'held' and holder is not None:
            ax3['held_by_grasp_point'] = holder['grasp_point']
    out['axes3d'] = ax3


def locate_part(views, support=True, arm_states=None):
    """views: {camera: {'mask': HxW bool, 'depth': HxW float, 'K': 3x3, 'c2w': 4x4}} -> PartGeometry dict.

    Views whose mask touches the image border see a truncated part: they still contribute surface points
    (top height, support), but the horizontal centre and extents come from untruncated views when any exist.
    """
    all_pts, centre_pts, per_cam, sup, truncated = [], [], {}, [], []
    for cam, v in views.items():
        pts, pix, m = camera_points(v['depth'], v['K'], v['c2w'], v['mask'], arm_states=arm_states)
        if len(pts) < 10:
            continue
        d_med = float(np.median(v['depth'][pix[:, 0], pix[:, 1]]))
        trunc = touches_border(v['mask'])
        if trunc:
            truncated.append(cam)
        else:
            per_cam[cam] = {'center': np.r_[np.median(pts[:, :2], 0), np.percentile(pts[:, 2], 95)],
                            'n': int(len(pts)), 'mm_px': mm_per_pixel(v['K'], d_med)}
            centre_pts.append(pts)
        all_pts.append(pts)
    if not all_pts:
        return {'valid': False, 'n_points': 0, 'unknowns': ['geometry'],
                'needs_agent': ['part not measurable in any supplied view (no valid depth inside the mask)']}
    if not per_cam:  # every view truncated: use them, but say so
        for cam, v in views.items():
            pts, pix, m = camera_points(v['depth'], v['K'], v['c2w'], v['mask'], arm_states=arm_states)
            if len(pts) >= 10:
                per_cam[cam] = {'center': np.r_[np.median(pts[:, :2], 0), np.percentile(pts[:, 2], 95)],
                                'n': int(len(pts)), 'mm_px': mm_per_pixel(v['K'], float(np.median(v['depth'][pix[:, 0], pix[:, 1]])))}
        centre_pts = all_pts
    pts = np.concatenate(all_pts)
    cpts = np.concatenate(centre_pts)
    top_guess = float(np.percentile(pts[:, 2], 95))
    if support:
        for cam, v in views.items():
            if cam in per_cam:
                z, n = support_height(v['depth'], v['K'], v['c2w'], v['mask'], top_z=top_guess)
                if z is not None:
                    sup.append((z, n))
    support_z = float(np.average([z for z, _ in sup], weights=[n for _, n in sup])) if sup else None
    support_n = int(sum(n for _, n in sup))
    pts = drop_support(pts, support_z, top_guess)
    cpts = drop_support(cpts, support_z, top_guess)
    out = part_from_points(cpts, per_cam, support_z, support_n)
    if out.get('valid') and support and support_z is not None:
        # stacked / on a stand: a flat surface right under the part's visible bottom, next to its silhouette
        vbot = out['visible_bottom_z']
        near = [near_support_height(v['depth'], v['K'], v['c2w'], v['mask'], vbot) for cam, v in views.items()
                if cam in per_cam]
        near = [(z, n) for z, n in near if z is not None]
        if near:
            zn = float(np.average([z for z, _ in near], weights=[n for _, n in near]))
            if zn - support_z > ELEVATED_GAP_M:
                out['stacked_on_z'] = zn
    if out.get('valid'):
        # Heights use every view's points (a truncated close-up still sees the top surface well).
        out['top_z'] = float(np.percentile(pts[:, 2], 95))
        if support_z is not None:
            out['thickness_mm'] = (out['top_z'] - support_z) * 1000
            out['center_z_est'] = (out['top_z'] + support_z) / 2
    out['truncated_views'] = truncated
    if out.get('valid'):
        # 3-D axes from the untruncated views when they have enough points: a view cut by the image edge sees only
        # part of a long object (a cut wrist view shortens a held part's axis)
        _state_and_axes(out, pts, arm_states, axis_pts=cpts if len(cpts) >= 50 else pts)
    step = max(1, len(pts) // 3000)
    out['points_ref'] = _register_points(pts[::step])  # the part's own surface, kept out of the result dict
    spread = out.get('camera_center_spread_mm')
    ext = out.get('extent_mm') or {}
    if spread and spread > max(5.0, 0.5 * ext.get('minor', 0), 0.3 * ext.get('major', 0)):
        out['needs_agent'].append(f'camera centres disagree by {spread:.1f} mm: masks may cover different parts '
                                  'in different views')
    return out
