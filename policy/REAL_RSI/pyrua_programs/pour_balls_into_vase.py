import math
import numpy as np
from scipy import ndimage

TABLE_Z = POUR_FIT['table']
CUP_HT = CUP_HB = POUR_FIT['cup_height'] / 2
CUP_CTR_Z = TABLE_Z + CUP_HB
CUP_TOP_Z = CUP_CTR_Z + CUP_HT
GRASP_Z = CUP_CTR_Z + 0.005
R_RIM = POUR_FIT['rim_radius']
R_BOT = POUR_FIT['base_radius']
H_BOT = GRASP_Z - TABLE_Z
TIGHT_POUR = False
LIP_DZ = 0.013
SEEN_MIN = 1500
LIP_BACK = 0.010
CAM_ABOVE = 0.17
PRE_Z = 0.90
OPEN_APPROACH = 0.86
WRIST = {'left': 'cam_left_wrist', 'right': 'cam_right_wrist'}
OTHER = {'left': 'right', 'right': 'left'}
STEPS = [0]
LIMIT = [600]
BALL_R = POUR_FIT['ball_radius']
BALL_Z = TABLE_Z + BALL_R
BALL_TCP_Z = BALL_Z + 0.010
BALL_OFF = BALL_TCP_Z - BALL_Z

class Ended(Exception):
    pass

def r3(v):
    return tuple(round(float(a), 3) for a in v)

_CHAIN = (
    ((0.0, 0.0, 0.0605), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.02, 0.0, 0.04), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ((-0.264, 0.0, 0.0), (3.1416, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ((0.245, 0.0, -0.056), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ((0.06775, 0.0005, -0.0865), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.02895, 0.0, 0.0865), (-3.1416, 0.0, 0.0), (1.0, 0.0, 0.0)),
)
JLIM = np.array([(-3.1, 3.1), (-0.2, 3.1), (0.0, 3.1), (-1.75, 1.75), (-1.52, 1.52), (-3.1, 3.1)])
TCP = 0.145
TIP = 0.158

def rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])

def ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])

def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

def axang(axis, ang):
    x, y, z = axis
    c, s, t = math.cos(ang), math.sin(ang), 1.0 - math.cos(ang)
    return np.array([[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                     [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                     [t * x * z - s * y, t * y * z + s * x, t * z * z + c]])

def homog(R, p):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T

ORIG = [homog(rz(rpy[2]) @ ry(rpy[1]) @ rx(rpy[0]), xyz) for xyz, rpy, _ in _CHAIN]
AXES = [np.array(ax, float) for _, _, ax in _CHAIN]
BASE_T = {a: np.eye(4) for a in ('left', 'right')}

def frames(arm, q):
    T = BASE_T[arm]
    out = []
    for o, ax, ang in zip(ORIG, AXES, q):
        T = T @ o @ homog(axang(ax, float(ang)), (0.0, 0.0, 0.0))
        out.append(T)
    return out

def orient(pitch, yaw, roll):
    return rz(math.radians(90.0 + yaw)) @ ry(math.radians(pitch)) @ rx(math.radians(roll))

def rotvec(R):
    c = (np.trace(R) - 1.0) / 2.0
    ang = math.acos(max(-1.0, min(1.0, c)))
    if ang < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = math.sin(ang)
    if s < 1e-6:
        axis = np.sqrt(np.maximum(np.diag(R) + 1.0, 0.0) / 2.0)
        axis = axis * np.sign(w + (w == 0))
        return axis / np.linalg.norm(axis) * ang
    return w / (2 * s) * ang

def rot_err(a, b):
    c = (np.trace(a.T @ b) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))

def collides(arm, q):
    fr = frames(arm, q)
    for t in fr[1:]:
        p = t[:3, 3]
        if p[2] < TABLE_Z + 0.015:
            return True
    tip = fr[-1][:3, 3] + fr[-1][:3, 0] * TIP
    return bool(tip[2] < TABLE_Z + 0.002)

def ik_solve(arm, target, seed, iters=150):
    q = np.array(seed, float)
    for _ in range(iters):
        fr = frames(arm, q)
        end = fr[-1]
        point = end[:3, 3] + end[:3, 0] * TCP
        dp = target[:3, 3] - point
        dr = rotvec(target[:3, :3] @ end[:3, :3].T)
        if np.linalg.norm(dp) < 0.0005 and math.degrees(np.linalg.norm(dr)) < 0.25:
            break
        J = np.zeros((6, 6))
        for i, (t, ax) in enumerate(zip(fr, AXES)):
            a = t[:3, :3] @ ax
            J[:3, i] = np.cross(a, point - t[:3, 3])
            J[3:, i] = a
        err = np.concatenate([dp, 0.2 * dr])
        J[3:] *= 0.2
        step = J.T @ np.linalg.solve(J @ J.T + 0.0004 * np.eye(6), err)
        n = float(np.linalg.norm(step))
        if n > 0.25:
            step *= 0.25 / n
        q = np.clip(q + step, JLIM[:, 0], JLIM[:, 1])
    end = frames(arm, q)[-1]
    pe = float(np.linalg.norm(target[:3, 3] - (end[:3, 3] + end[:3, 0] * TCP)))
    re = rot_err(target[:3, :3], end[:3, :3])
    return q, (pe <= 0.002 and re <= 1.0), collides(arm, q)

def ik_best(arm, target, cur):
    cur = np.array(cur, float)
    seeds = [cur]
    for d in (math.pi, -math.pi):
        s = cur.copy()
        s[5] += d
        if JLIM[5, 0] <= s[5] <= JLIM[5, 1]:
            seeds.append(s)
    seeds.append(np.zeros(6))
    rng = np.random.default_rng(0)
    seeds.extend(cur + rng.normal(0.0, 0.6, size=6) for _ in range(6))
    good = []
    for s in seeds:
        q, ok, col = ik_solve(arm, target, s)
        if ok and not col:
            good.append(q)
    if not good:
        return None
    wts = np.array([2.0, 2.0, 1.5, 1.0, 1.0, 0.5])
    return min(good, key=lambda q: float(np.sum(wts * np.abs(q - cur))))

def line_ok(arm, q0, target):
    start = frames(arm, q0)[-1]
    p0 = start[:3, 3] + start[:3, 0] * TCP
    dist = float(np.linalg.norm(target[:3, 3] - p0))
    turn = rot_err(start[:3, :3], target[:3, :3])
    n = max(1, math.ceil(dist / 0.02), math.ceil(turn / 8.0))
    q = np.array(q0, float)
    rv = rotvec(start[:3, :3].T @ target[:3, :3])
    ang = float(np.linalg.norm(rv))
    for k in range(1, n + 1):
        t = k / n
        R = start[:3, :3] @ (axang(rv / ang, ang * t) if ang > 1e-9 else np.eye(3))
        way = homog(R, p0 + (target[:3, 3] - p0) * t)
        q2, ok, col = ik_solve(arm, way, q)
        if not ok or col or float(np.max(np.abs(q2 - q))) > 0.6:
            return None
        q = q2
    return q

def pose(xyz, pitch, yaw, roll):
    return homog(orient(pitch, yaw, roll), xyz)

def reach(arm, q, xyz, pitch, yaw, roll, line=False):
    tgt = pose(xyz, pitch, yaw, roll)
    q1 = ik_best(arm, tgt, q)
    if q1 is None:
        return None
    if line:
        ql = line_ok(arm, q, homog(frames(arm, q1)[-1][:3, :3], xyz))
        if ql is None:
            return None
        return ql
    return q1

def joints(arm):
    return np.array(robo.state().arm(arm).joints, float)

def mv(arm, xyz, pitch=0.0, yaw=0.0, roll=0.0, grip=0, path='line', tag='', quiet=False):
    m = robo.move_to([float(v) for v in xyz], arm=arm, gripper=grip, pitch=float(pitch), yaw=float(yaw),
                     roll=float(roll), path=path)
    STEPS[0] += m.steps_used
    if m.truncated:
        print(f'[{tag}] episode ended (step {STEPS[0]})')
        raise Ended()
    if (not m.reached or m.blocked) and not quiet:
        print(f'[{tag}] {arm} miss tgt={r3(xyz)} p/y/r={pitch:.0f}/{yaw:.0f}/{roll:.0f} fin={r3(m.final_xyz)} '
              f'd={m.dist_to_target_m:.3f} oe={m.orientation_error_deg:.1f} ik={m.ik_error} blk={m.blocked} '
              f'path={m.path} n={m.steps_used}')
    return m

def grip(arm, cmd, opening=None):
    g = robo.set_gripper(arm, cmd) if opening is None else robo.set_gripper(arm, cmd, opening=opening)
    STEPS[0] += g.steps_used
    if g.step is not None:
        STEPS[0] = max(STEPS[0], int(g.step))
    if g.step_limit:
        LIMIT[0] = int(g.step_limit)
    if g.truncated:
        print(f'[grip] episode ended (step {STEPS[0]})')
        raise Ended()
    return g

def go_home(arm):
    for _ in range(3):
        h = robo.home(arm)
        STEPS[0] += h.steps_used
        if h.truncated:
            print(f'[home] episode ended (step {STEPS[0]})')
            raise Ended()
        if h.reached:
            return True
    print(f'[home] {arm} not reached err={h.max_joint_error_rad:.3f}')
    return False

def cam(camera):
    m = robo.camera_meta(camera)
    return np.array(m['intrinsic_matrix'], float), np.array(m['extrinsic_matrix'], float)

def ray(camera, row, col):
    K, E = cam(camera)
    d = np.array([(col - K[0, 2]) / K[0, 0], -(row - K[1, 2]) / K[1, 1], -1.0])
    d = E[:3, :3] @ d
    return E[:3, 3].copy(), d / np.linalg.norm(d)

def ray_at_z(camera, row, col, z):
    o, d = ray(camera, row, col)
    if abs(d[2]) < 1e-6:
        return None
    t = (z - o[2]) / d[2]
    return o + t * d

def project(camera, P):
    K, E = cam(camera)
    loc = (np.asarray(P, float) - E[:3, 3]) @ E[:3, :3]
    d = -loc[2]
    return -K[1, 1] * loc[1] / d + K[1, 2], K[0, 0] * loc[0] / d + K[0, 2]

def masks(im):
    im = im.astype(float)
    R, G, B = im[..., 0], im[..., 1], im[..., 2]
    wood = (R > 1.22 * G) & (R > 1.35 * B) & (R > 45)
    yellow = (R > 90) & (G > 0.8 * R) & (B < 0.6 * G)
    return R, G, B, wood, yellow

def colour_blob_center(camera, guess_rc, cup=False):
    try:
        im = robo.image(camera)
    except Exception as exc:
        print('image failed', exc)
        return None
    R, G, B, wood, yellow = masks(im)
    cand = yellow if cup else ~wood & ~yellow
    rr, cc = np.mgrid[0:im.shape[0], 0:im.shape[1]]
    if camera != "cam_head":
        cand &= ~((rr > 250) & ((cc < 175) | (cc > 465)))
    cand = ndimage.binary_opening(cand, iterations=2)
    lab, n = ndimage.label(cand)
    best = None
    for k in range(1, n + 1):
        m = lab == k
        a = int(m.sum())
        if a < (60 if camera == 'cam_head' else 1000):
            continue
        m = ndimage.binary_fill_holes(m)
        m2 = ndimage.binary_opening(m, iterations=6)
        if m2.sum() > 0.5 * m.sum():
            m = m2
        ys, xs = np.nonzero(m)
        c = (float(ys.mean()), float(xs.mean()))
        d = math.hypot(c[0] - guess_rc[0], c[1] - guess_rc[1])
        if camera != 'cam_head' and d > 200:
            continue
        sc = a / (1.0 + (d / 120.0) ** 2)
        if best is None or sc > best[0]:
            best = (sc, c, float(xs.max() - xs.min()), float(ys.max() - ys.min()), a)
    if best is None:
        return None
    return best[1][0], best[1][1], best[2], best[3]

def stereo_mouth(head, wrist, head_cam, wrist_cam, mouth, guess):
    """Match circular wrist edges to a projected rim around the head-camera hint."""
    import cv2
    kh, eh = head_cam
    kw, ew = wrist_cam
    def rays(k, e, uv):
        d = np.linalg.solve(k, [*uv, 1]) * [1,-1,-1]
        return e[:3,3], e[:3,:3] @ d
    def pixels(k, e, pts):
        local = (pts-e[:3,3]) @ e[:3,:3] * [1,-1,-1]
        uv = local @ k.T
        return uv[:,:2] / uv[:,2,None]
    def grey(im):
        return cv2.cvtColor(np.ascontiguousarray(im, np.uint8), cv2.COLOR_RGB2GRAY)
    edge = cv2.Canny(cv2.GaussianBlur(grey(head),(3,3),0), 12, 35)
    dist = cv2.distanceTransform(255-edge, cv2.DIST_L2, 5)
    if abs(ew[2,2]) < .95:
        return None
    circles = cv2.HoughCircles(cv2.GaussianBlur(grey(wrist),(5,5),1), cv2.HOUGH_GRADIENT,
                               1, 3, param1=42, param2=28, minRadius=10,
                               maxRadius=min(wrist.shape[:2])//3)
    if circles is None:
        return None
    omega = np.arange(64) * (2*np.pi/64)
    ring = np.column_stack([np.cos(omega), np.sin(omega), np.zeros_like(omega)])
    view = pixels(kw, ew, np.asarray([guess]))[0]
    best = None
    for u,v,r in circles[0]:
        offset = math.hypot(u-view[0],v-view[1])
        if offset > max(20, .65*r):
            continue
        w, dw = rays(kw, ew, (u,v))
        for du in (-2,0,2):
            for dv in (-2,0,2):
                h, dh = rays(kh, eh, np.asarray(mouth)+[du,dv])
                th, tw = np.linalg.lstsq(np.column_stack([dh,-dw]),w-h,rcond=None)[0]
                centre = w + tw*dw
                gap = np.linalg.norm(centre - (h+th*dh))
                if min(th,tw)<=0 or gap>.007 or abs(centre[2]-guess[2])>.05:
                    continue
                radius = r*tw / kw[0,0]
                uv = pixels(kh,eh,centre + radius*ring)
                distances = ndimage.map_coordinates(dist, uv[:,::-1].T, order=1, mode='constant', cval=10)
                coverage = np.mean(distances < 1.5)
                if coverage < .55:
                    continue
                cost = np.mean(np.minimum(4,distances)) + gap*50 + .015*(abs(du)+abs(dv))
                if best is None or cost < best[0]:
                    best = (cost, centre, radius)
    return best


def cup_region(camera):
    try:
        im = robo.image(camera)
    except Exception as exc:
        print('image failed', exc)
        return None
    R, G, B, wood, yellow = masks(im)
    lab, n = ndimage.label(yellow)
    if n == 0:
        return None
    sizes = ndimage.sum(yellow, lab, range(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    if sizes[k - 1] < 20000:
        return None
    return ndimage.binary_erosion(ndimage.binary_fill_holes(lab == k), iterations=4)

def ball_pixels(camera, region):
    try:
        im = robo.image(camera)
    except Exception as exc:
        print('image failed', exc)
        return -1
    R, G, B, wood, yellow = masks(im)
    ball = (R > 20) & (R < 170) & (G < 0.8 * R) & (B > 0.12 * R) & region
    return int(ball.sum())

def view_xy(arm, x, y, z_obj, yaw=0.0):
    ux, uy = -math.sin(math.radians(yaw)), math.cos(math.radians(yaw))
    m = None
    tries = [(0.0, 0.0, d) for d in (0.0, -0.03, 0.03, -0.06, -0.09)]
    tries += [(dx, dy, d) for dy in (-0.05, -0.08) for dx in (0.0, -0.04 if x > 0 else 0.04) for d in (0.0, -0.04)]
    for dx, dy, dz in tries:
        zc = z_obj + CAM_ABOVE + dz
        tcp = (x + dx - 0.014 * ux, y + dy - 0.014 * uy, zc - 0.0775)
        m = mv(arm, tcp, pitch=60.0, yaw=yaw, roll=0.0, grip=0, path='auto', tag='view', quiet=True)
        if m.steps_used > 0 or m.reached:
            if dx or dy or dz < -0.035:
                print(f'[view] {arm} looks from offset ({dx:+.2f}, {dy:+.2f}, {dz:+.2f})')
            return m
    print(f'[view] {arm} cannot look down at {r3((x, y))}: {m.ik_error}')
    return None

def measure_from_above(arm, cup, z_plane, guess_xy, z_obj):
    camera = WRIST[arm]
    g = project(camera, (*guess_xy, z_obj))
    c = colour_blob_center(camera, g, cup=cup)
    if c is None or max(c[2:]) > 400:
        return None
    pt = ray_at_z(camera, c[0], c[1], z_plane)
    if pt is None or np.linalg.norm(pt[:2] - guess_xy) > 0.10:
        return None
    k, e = cam(camera)
    radius = max(c[2:]) * (e[2, 3] - z_plane) / (2*k[0,0])
    return pt[:2], radius

def refine(arm, cup, guess_xy, z_obj, z_plane, yaw=0.0):
    xy = np.array(guess_xy, float)
    rad = None
    found = False
    for it in range(2):
        m = view_xy(arm, xy[0], xy[1], z_obj, yaw)
        if m is None:
            break
        res = measure_from_above(arm, cup, z_plane, xy, z_obj)
        if res is None:
            break
        new, rad = res
        found = True
        shift = float(np.linalg.norm(new - xy))
        xy = new
        if shift < 0.012:
            break
    return (xy if found else None), rad

LUM = np.array([0.299, 0.587, 0.114])

def ray_passes(o, d, cx, cy, z0, z1, rad):
    if abs(d[2]) < 1e-6:
        return False
    ta, tb = (z1 - o[2]) / d[2], (z0 - o[2]) / d[2]
    for t in np.linspace(min(ta, tb), max(ta, tb), 14):
        p = o + t * d
        if math.hypot(p[0] - cx, p[1] - cy) < rad:
            return True
    return False

def head_ball_candidates(vase_xy, mouth_r, cups, quiet=False):
    try:
        im0 = robo.image('cam_head', step=0).astype(float)
        im1 = robo.image('cam_head').astype(float)
    except Exception as exc:
        print('head image failed', exc)
        return []
    L0, L1 = im0 @ LUM, im1 @ LUM
    R0, G0, B0 = im0[..., 0], im0[..., 1], im0[..., 2]
    R1, G1 = im1[..., 0], im1[..., 1]
    cand = (R0 > 1.15 * G0) & (R0 > 1.25 * B0) & (L0 > 50) & (L1 < L0 - 28) & (L1 < 85) & (R1 > 1.15 * G1)
    lab, n = ndimage.label(cand)
    o, _ = ray('cam_head', 240, 320)
    out = []
    for k, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None:
            continue
        hh, ww = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        m = lab[sl] == k
        a = int(m.sum())
        if a < 3 or a > 80 or hh > 11 or ww > 11:
            continue
        if float(L1[sl][m].min()) > 62:
            continue
        ys, xs = np.nonzero(m)
        r, c = sl[0].start + float(ys.mean()), sl[1].start + float(xs.mean())
        _, d = ray('cam_head', r, c)
        p = o + (BALL_Z - o[2]) / d[2] * d
        if ray_passes(o, d, vase_xy[0], vase_xy[1], VASE_TOP - 0.04, VASE_TOP + 0.01, mouth_r + 0.012):
            continue
        if math.hypot(p[0] - vase_xy[0], p[1] - vase_xy[1]) < 0.03:
            continue
        if any(ray_passes(o, d, q[0], q[1], TABLE_Z, CUP_TOP_Z + 0.005, 0.05) for q in cups):
            continue
        dl = float((L0[sl][m] - L1[sl][m]).mean())
        out.append((float(p[0]), float(p[1]), a, dl, (round(r), round(c))))
    merged = []
    for c in sorted(out, key=lambda v: -v[2] * v[3]):
        if all(math.hypot(c[0] - q[0], c[1] - q[1]) > 0.02 for q in merged):
            merged.append(c)
    if not quiet:
        print('table ball candidates (head): ' + (' '.join(f'({c[0]:.3f},{c[1]:.3f}) a={c[2]} dL={c[3]:.0f} rc={c[4]}'
                                                            for c in merged[:8]) or 'none'))
    return merged

def round_ball(im, guess, diameter):
    import cv2
    radius = diameter / 2
    margin = int(4*radius)
    r0, c0 = np.maximum(0, np.rint(guess).astype(int) - margin)
    patch = np.ascontiguousarray(im[r0:int(guess[0])+margin+1, c0:int(guess[1])+margin+1], dtype=np.uint8)
    if min(patch.shape[:2]) < diameter:
        return None
    grey = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    circles = cv2.HoughCircles(grey, cv2.HOUGH_GRADIENT, 1, radius,
                               param1=35, param2=12, minRadius=max(2, int(.72*radius)),
                               maxRadius=int(1.35*radius)+1)
    if circles is None:
        return None
    angle = np.arange(16) * (2*np.pi/16)
    rays = np.array([np.cos(angle), np.sin(angle)])
    best = None
    for x, y, rad in circles[0]:
        inner = np.rint(np.array([[x], [y]]) + .78*rad*rays).astype(int)
        outer = np.rint(np.array([[x], [y]]) + 1.32*rad*rays).astype(int)
        if (outer < 0).any() or (outer[0] >= grey.shape[1]).any() or (outer[1] >= grey.shape[0]).any():
            continue
        contrast = grey[outer[1], outer[0]].astype(float) - grey[inner[1], inner[0]]
        rgb = patch[inner[1], inner[0]].mean(axis=0)
        if (contrast > 8).sum() < 10 or not (rgb[0] > 1.15*rgb[1] and rgb[1] > rgb[2]):
            continue
        row, col = float(r0+y), float(c0+x)
        dist = math.hypot(row-guess[0], col-guess[1])
        if best is None or dist < best[0]:
            best = (dist, row, col, round(np.pi*rad**2))
    return best


def ball_in_wrist(arm, guess_xy):
    camera = WRIST[arm]
    try:
        im = robo.image(camera).astype(float)
    except Exception as exc:
        print('image failed', exc)
        return None
    R, G = im[..., 0], im[..., 1]
    L = im @ LUM
    dark = (L < 75) & (R > 1.2 * G) & (R > 15)
    rr, cc = np.mgrid[0:im.shape[0], 0:im.shape[1]]
    dark &= ~((rr > 250) & ((cc < 175) | (cc > 465)))
    dark = ndimage.binary_opening(dark, iterations=1)
    lab, n = ndimage.label(dark)
    g = project(camera, (guess_xy[0], guess_xy[1], BALL_Z))
    K, E = cam(camera)
    dia = K[0, 0] * 2 * BALL_R / max(0.03, E[2, 3] - BALL_Z)
    a_exp = 0.785 * dia * dia
    best = None
    for k, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None:
            continue
        hh, ww = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        m = lab[sl] == k
        a = int(m.sum())
        if a < 0.3 * a_exp or a > 2.2 * a_exp or max(hh, ww) > 1.8 * dia or max(hh, ww) > 2.2 * min(hh, ww):
            continue
        if a < 0.45 * hh * ww or float(L[sl][m].min()) > 55:
            continue
        ys, xs = np.nonzero(m)
        r, c = sl[0].start + float(ys.mean()), sl[1].start + float(xs.mean())
        dist = math.hypot(r - g[0], c - g[1])
        if dist > 140:
            continue
        if best is None or dist < best[0]:
            best = (dist, r, c, a)
    if best is None:
        best = round_ball(im, g, dia)
    if best is None:
        print(f'  [{camera}] no ball near rc=({g[0]:.0f},{g[1]:.0f}) (expected ~{a_exp:.0f} px)')
        return None
    p = ray_at_z(camera, best[1], best[2], BALL_Z)
    print(f'  [{camera}] ball at rc=({best[1]:.0f},{best[2]:.0f}) {best[3]} px ({best[0]:.0f} px from the guess)'
          f' -> {r3(p[:2])}')
    return np.array(p[:2])

def plan_ball_grasp(arm, q, bx, by):
    nat = natural_yaw(arm, bx, by)
    for yw in (nat, nat - 90.0, nat + 90.0):
        yw = (yw + 180.0) % 360.0 - 180.0
        q1 = reach(arm, q, (bx, by, 0.83), 90.0, yw, 0.0)
        if q1 is None:
            continue
        if reach(arm, q1, (bx, by, BALL_TCP_Z), 90.0, yw, 0.0, line=True) is not None:
            return yw
    return None

def plan_drop(arm, q, mx, my):
    nat = natural_yaw(arm, mx, my)
    yaws = sorted(range(-90, 91, 15), key=lambda v: abs(v - nat))[:7]
    for pitch in (90.0, 75.0, 60.0, 45.0, 30.0):
        for yw in (yaws[:1] if pitch == 90.0 else yaws):
            dvec = orient(pitch, yw, 0.0)[:, 0]
            tcp = np.array([mx, my, VASE_TOP + 0.024]) - BALL_OFF * dvec
            q1 = reach(arm, q, tcp + np.array([0.0, 0.0, 0.03]), pitch, yw, 0.0)
            if q1 is None:
                continue
            if reach(arm, q1, tcp, pitch, yw, 0.0, line=True) is None:
                continue
            return pitch, float(yw), tcp
    return None

def fetch_ball(arm, xy, vase_xy):
    x, y = float(xy[0]), float(xy[1])
    if plan_ball_grasp(arm, joints(arm), x, y) is None:
        print(f'[ball] {arm} cannot point down at {r3((x, y))}')
        return 'unreachable'
    p = None
    for it in range(2):
        if view_xy(arm, x, y, BALL_Z) is None:
            return 'unreachable'
        p = ball_in_wrist(arm, (x, y))
        if p is None:
            return 'unseen'
        shift = math.hypot(p[0] - x, p[1] - y)
        x, y = float(p[0]), float(p[1])
        if shift < 0.015:
            break
    for attempt in range(2):
        yw = plan_ball_grasp(arm, joints(arm), x, y)
        if yw is None:
            print(f'[ball] {arm} cannot point down at the refined {r3((x, y))}')
            return 'unreachable'
        grip(arm, robo.CLOSE)
        grip(arm, robo.OPEN, 0.25)
        mv(arm, (x, y, 0.83), 90.0, yw, 0.0, grip=robo.KEEP, path='auto', tag='ball-pre')
        mv(arm, (x, y, BALL_TCP_Z), 90.0, yw, 0.0, grip=robo.KEEP, path='line', tag='ball-down')
        g = grip(arm, robo.CLOSE)
        print(f'[ball] {arm} grasp at {r3((x, y))} yaw {yw:.0f}: holding={g.holding} w={g.width_m}')
        if g.holding and g.width_m is not None and 0.8 * BALL_R < g.width_m < 3.2 * BALL_R:
            break
        grip(arm, robo.OPEN, 0.25)
        mv(arm, (x, y, 0.83), 90.0, yw, 0.0, grip=robo.KEEP, path='line', tag='ball-up-miss')
        if attempt == 1:
            return 'missed'
        grip(arm, robo.OPEN, OPEN_APPROACH)
        if view_xy(arm, x, y, BALL_Z) is None:
            return 'missed'
        p = ball_in_wrist(arm, (x, y))
        if p is None:
            return 'missed'
        x, y = float(p[0]), float(p[1])
    else:
        return 'missed'
    mv(arm, (x, y, 0.80), 90.0, yw, 0.0, grip=robo.CLOSE, path='line', tag='ball-lift')
    st = robo.state().arm(arm)
    if st.gripper < 0.025:
        print(f'[ball] lost on the lift (opening {st.gripper:.3f})')
        return 'lost'
    mv(arm, (x, y, 0.87), 90.0, yw, 0.0, grip=robo.CLOSE, path='line', tag='ball-lift2')
    plan = plan_drop(arm, joints(arm), vase_xy[0], vase_xy[1])
    if plan is None:
        print(f'[ball] {arm} cannot hold the ball over the vase')
        return 'nodrop'
    pitch, yw2, tcp = plan
    m = mv(arm, tcp + np.array([0.0, 0.0, 0.03]), pitch, yw2, 0.0, grip=robo.CLOSE, path='auto', tag='ball-over')
    m = mv(arm, tcp, pitch, yw2, 0.0, grip=robo.CLOSE, path='line', tag='ball-drop')
    st = robo.state().arm(arm)
    print(f'[ball] over the mouth at {r3(st.tcp_pos)} pitch {pitch:.0f} yaw {yw2:.0f}, opening {st.gripper:.3f}')
    grip(arm, robo.OPEN)
    mv(arm, (tcp[0], tcp[1], tcp[2] + 0.04), pitch, yw2, 0.0, grip=robo.OPEN, path='line', tag='ball-away')
    return 'dropped' if st.gripper >= 0.025 else 'lost'

def recover_balls(vase_xy, vase_r, cups):
    tried = []
    for rnd in range(4):
        if LIMIT[0] - STEPS[0] < 75:
            print(f'[recover] {LIMIT[0] - STEPS[0]} steps left: stop')
            return
        cands = head_ball_candidates(vase_xy, min(vase_r, 0.06), cups)
        todo = [c for c in cands if sum(1 for t in tried if math.hypot(c[0] - t[0], c[1] - t[1]) < 0.02) < 2]
        if not todo:
            print('[recover] no ball left to try')
            return
        for c in todo[:3]:
            if LIMIT[0] - STEPS[0] < 75:
                break
            tried.append((c[0], c[1]))
            order = ['left', 'right'] if c[0] < 0 else ['right', 'left']
            for arm in order:
                s0 = STEPS[0]
                res = fetch_ball(arm, (c[0], c[1]), vase_xy)
                print(f'[recover] round {rnd}: ball at {r3(c[:2])} with {arm}: {res} (step {STEPS[0]})')
                if STEPS[0] > s0:
                    go_home(arm)
                if res != 'unreachable':
                    break
            if res == 'dropped':
                break
        grip('left', robo.OPEN)
        grip('right', robo.OPEN)
        go_home('left')
        go_home('right')
        grip('left', robo.OPEN)
        print(f'[recover] round {rnd} done, still running (step {STEPS[0]})')

GRASP_PITCHES = (0.0, 15.0, 30.0)

def natural_yaw(arm, x, y):
    bx, by = BASE_T[arm][:2, 3]
    return math.degrees(math.atan2(-(x - bx), y - by))

def corridor_clear(cx, cy, yaw, vase_xy, vase_r):
    ux, uy = -math.sin(math.radians(yaw)), math.cos(math.radians(yaw))
    vx, vy = vase_xy[0] - cx, vase_xy[1] - cy
    along = -(vx * ux + vy * uy)
    across = abs(vx * uy - vy * ux)
    if -0.04 < along < 0.12:
        return across > 0.09 + vase_r + 0.01
    if 0.12 <= along < 0.32:
        return across > 0.05 + vase_r
    return True

def carry_z():
    return VASE_TOP + 0.016 + H_BOT + 0.01

def plan_grasp(arm, cx, cy, q, vase_xy, vase_r):
    nat = natural_yaw(arm, cx, cy)
    cands = sorted(range(-90, 91, 10), key=lambda y: abs(y - nat))
    for pitch in GRASP_PITCHES:
        for yaw in cands:
            if not corridor_clear(cx, cy, yaw, vase_xy, vase_r):
                continue
            q1 = reach(arm, q, (cx, cy, PRE_Z), pitch, yaw, 0)
            if q1 is None:
                continue
            q2 = reach(arm, q1, (cx, cy, GRASP_Z), pitch, yaw, 0, line=True)
            if q2 is None:
                continue
            q3 = reach(arm, q2, (cx, cy, carry_z()), pitch, yaw, 0, line=True)
            if q3 is None:
                continue
            return (pitch, yaw), q3
    return None, None

def cup_model(pitch, yaw, tcp_xyz, cup_ctr):
    Rg = orient(pitch, yaw, 0.0)
    return Rg.T @ (np.array(cup_ctr, float) - np.array(tcp_xyz, float)), Rg.T @ np.array([0.0, 0.0, 1.0])

def cup_points(R, model):
    c_loc, a_loc = model
    a = R @ a_loc
    ctr = R @ c_loc
    n = np.array([0.0, 0.0, 1.0]) - a[2] * a
    nn = float(np.linalg.norm(n))
    n = n / nn if nn > 1e-6 else np.zeros(3)
    lip = ctr + CUP_HT * a - R_RIM * n
    blow = ctr - CUP_HB * a - R_BOT * n
    return lip, blow, a

def roll_for_tilt(pitch, theta):
    sp2 = math.sin(math.radians(pitch)) ** 2
    cp2 = 1.0 - sp2
    c = (math.cos(math.radians(theta)) - sp2) / cp2
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))

STAGES = [(45, None, 0), (72, None, 0), (80, LIP_DZ + 0.003, 1), (85, LIP_DZ, 3), (90, LIP_DZ, 3),
          (95, LIP_DZ, 2), (102, LIP_DZ, 2), (112, LIP_DZ, 1), (125, LIP_DZ + 0.002, 1), (140, LIP_DZ + 0.004, 1)]

def stage_points(model, pitch, mx, my, yaw, s):
    clearance = 0.018 - (BALL_R if TIGHT_POUR else 0)
    out = []
    w = None
    for theta, dz, checks in STAGES:
        rho = s * roll_for_tilt(pitch, theta)
        R = orient(pitch, yaw, rho)
        lip, blow, a = cup_points(R, model)
        h = np.array([a[0], a[1]])
        if w is None:
            w = h / max(1e-6, float(np.linalg.norm(h)))
        tx, ty = mx - LIP_BACK * w[0], my - LIP_BACK * w[1]
        if dz is None:
            cz = VASE_TOP + clearance - blow[2]
        else:
            cz = max(VASE_TOP + dz - (BALL_R if TIGHT_POUR else 0) - lip[2], VASE_TOP + clearance - blow[2])
        out.append(((tx - lip[0], ty - lip[1], cz), rho, theta, checks))

    R0 = orient(pitch, yaw, 0.0)
    lip0, blow0, a0 = cup_points(R0, model)
    p1 = out[0][0]
    out.insert(0, ((p1[0], p1[1], max(VASE_TOP + clearance - blow0[2], carry_z())), 0.0, 0, 0))
    return out

def plan_pour(arm, q, model, pitch, mx, my, yaw_g):
    cands = sorted([(y, s) for y in range(-80, 81, 10) for s in (1, -1)], key=lambda t: abs(t[0] - yaw_g))
    for yaw, s in cands:
        pts = stage_points(model, pitch, mx, my, yaw, s)
        qq = reach(arm, q, pts[0][0], pitch, yaw, 0.0, line=True)
        if qq is None:
            continue
        ok = True
        for p, rho, theta, checks in pts[1:]:
            qq = reach(arm, qq, p, pitch, yaw, rho, line=True)
            if qq is None:
                ok = False
                break
        if ok:
            return yaw, s, pts
    return None, None, None

def choose(cup_xy, vase_xy, vase_r, q):
    order = ['left', 'right'] if cup_xy[0] < 0 else ['right', 'left']
    for arm in order:
        g, q_lift = plan_grasp(arm, cup_xy[0], cup_xy[1], q[arm], vase_xy, vase_r)
        if g is None:
            print(f'plan: {arm} cannot grasp the cup')
            continue
        pitch, yaw_g = g
        model = cup_model(pitch, yaw_g, (cup_xy[0], cup_xy[1], GRASP_Z), (cup_xy[0], cup_xy[1], CUP_CTR_Z))
        yaw_p, s, pts = plan_pour(arm, q_lift, model, pitch, vase_xy[0], vase_xy[1], yaw_g)
        if yaw_p is None:
            print(f'plan: {arm} grasps at pitch {pitch} yaw {yaw_g} but cannot pour')
            continue
        return arm, pitch, yaw_g, yaw_p, s
    return None

def vase_rgb_points(image):
    import cv2
    _, _, _, wood, yellow = masks(image)
    cup = ndimage.binary_dilation(yellow, iterations=2)
    for attempt in range(2):
        if attempt:
            size = max(3, image.shape[1] // 40) | 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            wood = cv2.morphologyEx(wood.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
        islands = ndimage.binary_fill_holes(wood) & ~wood & ~cup
        labels, count = ndimage.label(islands)
        if not count:
            continue
        region = labels == np.argmax(np.bincount(labels.ravel())[1:]) + 1
        rows, cols = np.nonzero(region)
        if rows.size < 60 or np.ptp(cols) > 3 * max(1, np.ptp(rows)):
            continue
        upper = rows <= np.percentile(rows, 15)
        return [[np.mean(cols[upper]), np.mean(rows[upper])],
                [np.median(cols), np.percentile(rows, 80)]]
    return None


def main():
    global VASE_TOP, TIGHT_POUR
    print(robo.task)
    st0 = robo.state()
    for arm in BASE_T:
        st = st0.arm(arm)
        base_to_flange = frames(arm, st.joints)[-1]
        flange = homog(orient(st.pitch, st.yaw, st.roll), st.eef_pos)
        BASE_T[arm] = flange @ np.linalg.inv(base_to_flange)

    height, width = robo.image('cam_head').shape[:2]
    cup = colour_blob_center('cam_head', (height/2, width/2), cup=True)
    if cup is None:
        print('yellow cup not visible')
        return
    cup_xy = ray_at_z('cam_head', *cup[:2], (CUP_CTR_Z + CUP_TOP_Z)/2)[:2]
    cup_xy0 = cup_xy.copy()
    pixels = VASE_PIXELS
    if pixels is None:
        pixels = vase_rgb_points(robo.image('cam_head'))
        if pixels is None:
            return
    mouth, foot = pixels
    vase_xy = ray_at_z('cam_head', *foot[::-1], TABLE_Z)[:2]
    origin, direction = ray('cam_head', *mouth[::-1])

    def mouth_height(xy):
        t = np.dot(xy-origin[:2], direction[:2]) / max(1e-9, np.dot(direction[:2], direction[:2]))
        return origin[2] + t*direction[2]

    VASE_TOP = mouth_height(vase_xy)
    if not TABLE_Z < VASE_TOP < origin[2]:
        print('inconsistent vase landmarks')
        return
    vase_xy = ray_at_z('cam_head', *mouth[::-1], VASE_TOP)[:2]
    vase_r = R_RIM
    rim = None
    first = 'left' if vase_xy[0] < 0 else 'right'
    for viewer in (first, OTHER[first]):
        grip(viewer, robo.OPEN, OPEN_APPROACH)
        vxy, vrad = refine(viewer, False, vase_xy, VASE_TOP, (TABLE_Z + VASE_TOP)/2)
        if vxy is not None:
            print(f'vase from above ({viewer}): {r3(vxy)} (head said {r3(vase_xy)}) radius ~{vrad:.3f}')
            refined_top = mouth_height(vxy)
            if abs(refined_top - VASE_TOP) < 0.05:
                VASE_TOP = refined_top
            vase_xy = ray_at_z('cam_head', *mouth[::-1], VASE_TOP)[:2]
            print(f'vase mouth xyz {r3((*vase_xy, VASE_TOP))}')
            vase_r = min(0.095, max(0.04, vrad))
            wrist = WRIST[viewer]
            rim = stereo_mouth(robo.image('cam_head', step=0), robo.image(wrist), cam('cam_head'),
                               cam(wrist), mouth, (*vase_xy, VASE_TOP))
            if rim is not None:
                print(f'stereo rim centre {r3(rim[1])} radius {rim[2]:.3f} m')
        go_home(viewer)
        if vxy is not None:
            break

    first = 'left' if cup_xy[0] < 0 else 'right'
    cup_viewer = None
    for viewer in (first, OTHER[first]):
        grip(viewer, robo.OPEN, OPEN_APPROACH)
        cxy, _ = refine(viewer, True, cup_xy, CUP_TOP_Z, CUP_TOP_Z)
        if cxy is not None:
            print(f'cup from above ({viewer}): {r3(cxy)} (head said {r3(cup_xy)})')
            cup_xy = cxy
            cup_viewer = viewer
            break
        go_home(viewer)

    q_now = {a: joints(a) for a in ('left', 'right')}
    plan = choose(cup_xy, vase_xy, vase_r, q_now)
    if plan is None:
        print('no plan; retry with a smaller vase radius')
        plan = choose(cup_xy, vase_xy, 0.035, q_now)
    if plan is None:
        print('no plan')
        if cup_viewer is not None:
            go_home(cup_viewer)
        return
    if rim is not None and rim[2] < R_RIM and plan[1] > 0:
        old_top = VASE_TOP
        VASE_TOP = float(rim[1][2])
        TIGHT_POUR = True
        adjusted = choose(cup_xy, rim[1][:2], vase_r, q_now)
        if adjusted is None:
            VASE_TOP = old_top
            TIGHT_POUR = False
        else:
            vase_xy, plan = rim[1][:2], adjusted
            print('using stereo mouth for narrow pour')
    arm, pitch, yaw_g, yaw_p, s = plan
    print(f'plan: {arm} grasps pitch {pitch} yaw {yaw_g}, pours yaw {yaw_p} roll sign {s:+d}')
    if cup_viewer is not None and cup_viewer != arm:
        go_home(cup_viewer)
        grip(arm, robo.OPEN, OPEN_APPROACH)
    elif cup_viewer is None:
        grip(arm, robo.OPEN, OPEN_APPROACH)

    cx, cy = float(cup_xy[0]), float(cup_xy[1])
    held = False
    for attempt in range(2):
        mv(arm, (cx, cy, PRE_Z), pitch, yaw_g, 0, grip=0, path='auto', tag='pre')
        mv(arm, (cx, cy, GRASP_Z), pitch, yaw_g, 0, grip=0, path='line', tag='down')
        g = grip(arm, robo.CLOSE)
        print(f'grasp {arm} at {r3((cx, cy, GRASP_Z))} pitch {pitch} yaw {yaw_g}: holding={g.holding} w={g.width_m}')
        if g.holding and g.width_m is not None and 1.7 * R_BOT < g.width_m < 2.3 * R_RIM:
            held = True
            break
        grip(arm, robo.OPEN, OPEN_APPROACH)
        mv(arm, (cx, cy, PRE_Z), pitch, yaw_g, 0, grip=0, path='line', tag='up-miss')
        c2 = colour_blob_center('cam_head', project('cam_head', (cx, cy, CUP_CTR_Z)), cup=True)
        if c2 is not None:
            cx, cy = ray_at_z('cam_head', *c2[:2], (CUP_TOP_Z + CUP_CTR_Z)/2)[:2]
    if not held:
        print('no grasp')
        go_home(arm)
        return
    st = robo.state().arm(arm)
    tcp_now = np.array(st.tcp_pos, float)
    est = np.array([cx, cy, CUP_CTR_Z])
    yax = orient(pitch, yaw_g, 0.0)[:, 1]
    est = est - float(np.dot(est - tcp_now, yax)) * yax
    model = cup_model(pitch, yaw_g, tcp_now, est)
    print(f'cup in hand: centre {r3(est)} tcp {r3(tcp_now)}')
    mv(arm, (cx, cy, carry_z()), pitch, yaw_g, 0, grip=robo.CLOSE, tag='lift')
    region = cup_region(WRIST[arm])
    n0 = ball_pixels(WRIST[arm], region) if region is not None else -1
    print(f'lifted, roll {robo.state().arm(arm).roll:.1f} (step {STEPS[0]}); cup region '
          f'{int(region.sum()) if region is not None else 0} px, ball px {n0}')

    yp, sp, pts = plan_pour(arm, joints(arm), model, pitch, vase_xy[0], vase_xy[1], yaw_g)
    if yp is None:
        print('no pour plan from here; using the first plan')
        pts = stage_points(model, pitch, vase_xy[0], vase_xy[1], yaw_p, s)
    else:
        yaw_p, s = yp, sp
    print(f'pour: yaw {yaw_p} sign {s:+d}; stages ' + ' '.join(f'{th}:{r3(p)}/{rho:.0f}' for p, rho, th, c in pts))
    p0 = pts[0][0]
    m = mv(arm, p0, pitch, yaw_p, 0, grip=robo.CLOSE, tag='carry')
    if m.steps_used == 0:
        cur = robo.state().arm(arm).tcp_pos
        mid = ((cur[0] + p0[0]) / 2, (cur[1] + p0[1]) / 2, max(cur[2], p0[2]) + 0.05)
        mv(arm, mid, pitch, yaw_p, 0, grip=robo.CLOSE, tag='carry-mid')
        mv(arm, p0, pitch, yaw_p, 0, grip=robo.CLOSE, tag='carry2')
    trace = []
    empty_run = 0
    seen = 0
    done = False
    for rep in range(2):
        for p, rho, theta, checks in pts[1:]:
            m = mv(arm, p, pitch, yaw_p, rho, grip=robo.CLOSE, tag=f't{theta}')
            if m.steps_used == 0 and not m.reached:
                m = mv(arm, p, pitch, yaw_p, rho, grip=robo.CLOSE, path='auto', tag=f't{theta}-auto')
            if checks == 0:
                continue
            if region is None:
                for _ in range(checks):
                    grip(arm, robo.CLOSE)
                continue
            for k in range(checks + 1):
                if k > 0:
                    grip(arm, robo.CLOSE)
                nb = ball_pixels(WRIST[arm], region)
                trace.append((theta, nb))
                seen = max(seen, nb)
                empty_run = empty_run + 1 if 0 <= nb < 60 else 0
                if empty_run >= 2 and theta >= 85 and seen >= SEEN_MIN:
                    break

            if empty_run >= 2 and theta >= 95 and seen >= SEEN_MIN:
                done = True
                break
        if not done and seen < SEEN_MIN and rep == 0:
            print(f'balls never seen in the cup (max {seen} px): full tilt done, pouring once more')
            continue
        if done or region is None:
            break
        print(f'balls still in the cup after the pour (trace {trace[-3:]}): pouring again')
    print(f'poured (step {STEPS[0]}); ball px by tilt: {trace}')

    for p, rho, theta, checks in reversed(pts[1:]):
        if theta in (102, 72):
            mv(arm, (p[0], p[1], p[2] + 0.02), pitch, yaw_p, rho, grip=robo.CLOSE, tag=f'back{theta}')
    mv(arm, (p0[0], p0[1], p0[2] + 0.01), pitch, yaw_p, 0, grip=robo.CLOSE, tag='upright')

    mv(arm, (cx, cy, carry_z() + 0.01), pitch, yaw_g, 0, grip=robo.CLOSE, tag='back')
    mv(arm, (cx, cy, GRASP_Z + 0.004), pitch, yaw_g, 0, grip=robo.CLOSE, tag='set')
    grip(arm, robo.OPEN)
    grip(arm, robo.OPEN)
    mv(arm, (cx, cy, PRE_Z + 0.03), pitch, yaw_g, 0, grip=robo.OPEN, tag='release-up')
    print(f'cup put down (step {STEPS[0]})')
    go_home(arm)
    go_home(OTHER[arm])
    grip(OTHER[arm], robo.OPEN)
    print(f'homed (step {STEPS[0]} of {LIMIT[0]}): the check has not passed')

    recover_balls(vase_xy, vase_r, [cup_xy0, (cx, cy)])
    print(f'end of program, step {STEPS[0]}')

try:
    main()
except Ended:
    pass
