import math
import time
import numpy as np
import cv2
from scipy.spatial.transform import Rotation

T0 = time.time()
TABLE_Z = FIT['table_z']
PLATE_MID_Z = FIT['plate_z']
TUBE_TOP = FIT['length']
CAP_R = FIT['cap_radius']
CAP_RIM = TUBE_TOP - FIT['band']
G_GRASP = 0.72 * TUBE_TOP
TIP_RELEASE_Z = (TABLE_Z + PLATE_MID_Z) / 2
SEATED_TOP = TABLE_Z + TUBE_TOP
TAMP_ABOVE = SEATED_TOP + CAP_R
UNLOAD = 0.003
CARRY_Z = PLATE_MID_Z + TUBE_TOP + 0.055
UP_PITCH = 2.0
BASE = {arm: np.asarray(xy) for arm, xy in BASE.items()}
STEPS = [0]

def say(*a):
    print(*a)

def deg(r):
    return math.degrees(r)

def axis_z(g):
    return FIT['z'] + (g - TUBE_TOP / 2) * math.sin(FIT['tilt'])

def cam(c):

    calibration = CAMERAS[c]
    if 'T' in calibration:
        transform = np.asarray(calibration['T'])
    else:
        arm = robo.state().arm('left' if c == 'cam_left_wrist' else 'right')
        w, x, y, z = arm.eef_quat
        flange = np.eye(4)
        flange[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
        flange[:3, 3] = arm.eef_pos
        transform = flange @ calibration['mount']
    return np.asarray(calibration['K']), transform

def to_plane(K, T, rows, cols, z):
    rows = np.asarray(rows, float)
    cols = np.asarray(cols, float)
    d = np.stack([(cols - K[0, 2]) / K[0, 0], -(rows - K[1, 2]) / K[1, 1],
                  -np.ones_like(rows)], -1) @ T[:3, :3].T
    t = (z - T[2, 3]) / d[..., 2]
    return T[:2, 3] + d[..., :2] * t[..., None]

def to_pix(K, T, P):
    q = (np.asarray(P, float) - T[:3, 3]) @ T[:3, :3]
    dep = -q[..., 2]
    return K[1, 2] - K[1, 1] * q[..., 1] / dep, K[0, 2] + K[0, 0] * q[..., 0] / dep

def hsv_masks(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    H = hsv[..., 0].astype(int)
    S = hsv[..., 1].astype(int)
    V = hsv[..., 2].astype(int)
    blue = (H >= 92) & (H <= 112) & (S >= 45) & (V >= 110)
    white = (S <= 45) & (V >= 185)
    orange = (H >= 8) & (H <= 25) & (S >= 60) & (V >= 190)
    return blue, white, orange

TH_REF = -1.0
TH_GRID = np.arange(-16.0, 10.01, 0.25)
DG_GRID = np.arange(-0.025, 0.0081, 0.001)
_ANG = np.linspace(0, 2 * math.pi, 48, endpoint=False)

def cap_rows_obs(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    H = hsv[..., 0].astype(int)
    S = hsv[..., 1].astype(int)
    V = hsv[..., 2].astype(int)
    m = ((H >= 5) & (H <= 25) & (S >= 35) & (V >= 185)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    best = None
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 8000 or not (x <= 300 and x + w >= 340):
            continue
        if best is None or a > best[1]:
            best = (i, a)
    if best is None:
        return None
    comp = lab == best[0]
    tops, bots = [], []
    for c in range(306, 335, 2):
        idx = np.nonzero(comp[:, c])[0]
        if len(idx) < 30:
            continue
        tops.append(idx[0])
        bots.append(idx[-1])
    if len(tops) < 6:
        return None
    return float(np.median(tops)), float(np.median(bots)), int(best[1])

def cap_rows_model(K, T, tcp, yaw_deg, g, to_pix):
    y = math.radians(yaw_deg)
    h = np.array([-math.sin(y), math.cos(y), 0.0])
    fl = np.array([-math.cos(y), -math.sin(y), 0.0])
    tcp = np.asarray(tcp, float)
    a = np.radians(TH_GRID)[:, None]
    ax = np.cos(a) * np.array([0.0, 0.0, 1.0]) + np.sin(a) * np.cross(fl, [0.0, 0.0, 1.0])
    e1 = np.cos(a) * h + np.sin(a) * np.cross(fl, h)
    ring = CAP_R * (np.cos(_ANG)[None, :, None] * e1[:, None, :] + np.sin(_ANG)[None, :, None] * fl[None, None, :])
    hs = np.stack([TUBE_TOP - (g + DG_GRID), CAP_RIM - (g + DG_GRID)], 0)
    P = (tcp + ax[None, :, None, None, :] * hs[:, None, :, None, None]
         + ring[None, :, None, :, :])
    r, _ = to_pix(K, T, P)
    return r.min(axis=(0, 3)), r.max(axis=(0, 3))

def fit_tilt(obs, K, T, tcp, yaw_deg, g, to_pix):
    mt, mb = cap_rows_model(K, T, tcp, yaw_deg, g, to_pix)
    e = (mt - obs[0]) ** 2 + (mb - obs[1]) ** 2
    i, j = np.unravel_index(int(np.argmin(e)), e.shape)
    return float(TH_GRID[i]), float(DG_GRID[j]), float(math.sqrt(e[i, j]))

def find_rack(img, K, T):
    blue, _, _ = hsv_masks(img)
    blue = blue.astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(blue, 8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    plate = (lab == k).astype(np.uint8)
    cnts, _ = cv2.findContours(plate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    filled = np.zeros_like(plate)
    cv2.fillPoly(filled, [hull], 1)
    holes = (filled & (1 - plate)).astype(np.uint8)
    n2, lab2, _, _ = cv2.connectedComponentsWithStats(holes, 4)
    # Reject edge cut-outs and apertures narrower than the measured tube body.
    pts = []
    for i in range(1, n2):
        rr, cc = np.nonzero(lab2 == i)
        if len(rr) < 5:
            continue
        xy = to_plane(K, T, rr, cc, PLATE_MID_Z)
        _, singular, _ = np.linalg.svd(xy - xy.mean(0), full_matrices=False)
        radius = 2 * singular[-1] / np.sqrt(len(xy))
        if FIT['body_radius'] * 0.74 < radius < CAP_R * 1.8:
            pts.append(xy.mean(0))
    return {'holes': np.asarray(pts), 'mask': filled} if pts else None

def hole_xy(rack, i):
    return rack['holes'][i]

def tube_from_points(P, is_orange):
    ctr = P.mean(0)
    _, _, vt = np.linalg.svd(P - ctr, full_matrices=False)
    u = vt[0]
    proj = (P - ctr) @ u
    if proj[is_orange].mean() < 0:
        u, proj = -u, -proj
    lo, hi = np.percentile(proj, 0.5), np.percentile(proj, 99.5)
    perp = (P - ctr) @ np.array([-u[1], u[0]])
    return {'tip': ctr + lo * u, 'u': u / np.linalg.norm(u), 'len': float(hi - lo),
            'wid': float(np.percentile(perp, 95) - np.percentile(perp, 5)), 'norange': int(is_orange.sum())}

def centre(t):
    return t['tip'] + 0.5 * t['len'] * t['u']

def find_tubes_head(img, K, T, rack):
    _, white, orange = hsv_masks(img)
    m = (white | orange).astype(np.uint8)
    m[rack['mask'] != 0] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 250:
            continue
        rr, cc = np.nonzero(lab == i)
        orr = orange[rr, cc]
        if orr.sum() < 20:
            continue
        P = to_plane(K, T, rr, cc, FIT['z'])
        t = tube_from_points(P, orr)
        t['area'] = int(st[i, cv2.CC_STAT_AREA])
        if plausible_tube(t):
            out.append(t)
        else:
            # When the white housing touches the tube, the coloured cap and the
            # adjacent white shaft still give its position and pointing direction.
            cap = np.median(P[orr], axis=0)
            offset = P - cap
            radius = np.linalg.norm(offset, axis=1)
            shaft = offset[(~orr) & (radius > 1.3 * CAP_R) & (radius < 2.6 * CAP_R)]
            if len(shaft) < 20:
                continue
            direction = -shaft.mean(axis=0)
            if np.linalg.norm(direction) < CAP_R:
                continue
            u = direction / np.linalg.norm(direction)
            out.append(dict(tip=cap - (TUBE_TOP - FIT['band']/2) * u, u=u,
                            len=TUBE_TOP, wid=2 * FIT['body_radius'], norange=int(orr.sum()),
                            area=int(st[i, cv2.CC_STAT_AREA])))
    return out

def find_tubes_cam(camn):

    img = robo.image(camn)
    K, T = cam(camn)
    _, white, orange = hsv_masks(img)
    m = (white | orange).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 300:
            continue
        rr, cc = np.nonzero(lab == i)
        orr = orange[rr, cc]
        if orr.sum() < 20:
            continue
        P = to_plane(K, T, rr, cc, FIT['z'])
        t = tube_from_points(P, orr)
        if plausible_tube(t):
            t['area'] = int(st[i, cv2.CC_STAT_AREA])
            out.append(t)
    return out

def plausible_tube(t):
    return 0.65 * TUBE_TOP < t['len'] < 1.45 * TUBE_TOP and FIT['body_radius'] < t['wid'] < 3 * CAP_R

def tube_quality(t):
    return abs(t['len'] - TUBE_TOP) + 2 * abs(t['wid'] - 2 * FIT['body_radius'])

def find_tube_wrist(arm, expect):
    camn = 'cam_left_wrist' if arm == 'left' else 'cam_right_wrist'
    img = robo.image(camn)
    K, T = cam(camn)
    _, white, orange = hsv_masks(img)
    m = (white | orange).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    best = None
    ectr = centre(expect)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 1500:
            continue
        rr, cc = np.nonzero(lab == i)
        orr = orange[rr, cc]
        if orr.sum() < 5:
            continue
        P = to_plane(K, T, rr, cc, FIT['z'])
        t = tube_from_points(P, orr)
        dist = float(np.linalg.norm(centre(t) - ectr))
        cosang = abs(float(t['u'] @ expect['u']))
        if dist < 0.04 and cosang > 0.94 and plausible_tube(t):
            if best is None or dist < best[0]:
                best = (dist, t)
    return None if best is None else best[1]

def mv(arm, xyz, pitch=None, yaw=None, grip=0, path='line', tag=''):
    m = robo.move_to([float(xyz[0]), float(xyz[1]), float(xyz[2])], arm=arm, gripper=grip,
                     pitch=pitch, yaw=yaw, path=path)
    STEPS[0] += m.steps_used
    if not m.reached or m.blocked or m.ik_error or m.dist_to_target_m > 0.004:
        say('  mv %s %s: reached %s blocked %s dist %.4f err %s' % (
            tag, arm, m.reached, m.blocked, m.dist_to_target_m, (m.ik_error or m.note or '')[:70]))
    return m

def exact(m, tol=0.003):
    return m.reached and m.dist_to_target_m <= tol

def grip(arm, cmd, opening=None):
    g = robo.set_gripper(arm, cmd, opening=opening) if opening is not None else robo.set_gripper(arm, cmd)
    STEPS[0] += g.steps_used
    return g

def heading(yaw_deg):
    a = math.radians(yaw_deg)
    return np.array([-math.sin(a), math.cos(a)])

def yaw_of(h):
    return deg(math.atan2(-h[0], h[1]))

def tcp(arm):
    return np.array(robo.state().arm(arm).tcp_pos)

def conflict(arm, hxy, occupied):

    hd = (hxy - BASE[arm]) / np.linalg.norm(hxy - BASE[arm])
    f = np.array([hd[1], -hd[0]])
    for o in occupied:
        d = o - hxy
        if -0.09 < d @ hd < 0.01 and abs(d @ f) < 0.085:
            return True
    return False

def pick_and_insert(arm, tube, hxy):
    u = tube['u']
    yaw_g = yaw_of(u)

    grip(arm, robo.OPEN, opening=0.55)
    hov = g_used = None
    for g in G_GRASP * np.array([1.0, 0.88, 0.76, 0.65]):
        P = tube['tip'] + g * u
        for clearance in (0.10, 0.08, 0.06):
            hz = TABLE_Z + clearance
            m = mv(arm, [P[0], P[1], hz], pitch=90, yaw=yaw_g, grip=0, path='auto', tag='hover')
            if exact(m):
                hov, g_used = hz, g
                break
        if hov is not None:
            break
    if hov is None:
        say('  no hover pose for this tube')
        return 'nohover'
    w = find_tube_wrist(arm, tube)
    if w is not None:
        dtip = w['tip'] - tube['tip']
        dang = deg(math.atan2(u[0] * w['u'][1] - u[1] * w['u'][0], u @ w['u']))
        say('  wrist refine: dtip (%.1f, %.1f) mm, dang %.1f deg, len %.3f' % (dtip[0] * 1000, dtip[1] * 1000, dang, w['len']))
        tube = dict(tube)
        tube['tip'], tube['u'] = w['tip'], w['u']
        u = tube['u']
        yaw_g = yaw_of(u)
    else:
        say('  wrist refine: tube not found, head estimate kept')
    P = tube['tip'] + g_used * u
    zg = axis_z(g_used) + 0.0005
    m = mv(arm, [P[0], P[1], hov], pitch=90, yaw=yaw_g, grip=0, tag='realign')
    if not exact(m):
        hov = TABLE_Z + 0.06
        mv(arm, [P[0], P[1], hov], pitch=90, yaw=yaw_g, grip=0, tag='realign2')
    mv(arm, [P[0], P[1], zg], pitch=90, yaw=yaw_g, grip=0, tag='descend')
    zr = tcp(arm)[2]
    g = grip(arm, robo.CLOSE)
    say('  grasp g %.3f yaw %.1f at (%.3f, %.3f): tcp z %.4f, holding %s width %s' % (
        g_used, yaw_g, P[0], P[1], zr, g.holding, g.width_m))
    if not g.holding:
        grip(arm, robo.OPEN)
        mv(arm, [P[0], P[1], hov], grip=-1, tag='up-empty')
        return 'miss'
    d_off = zr - axis_z(g_used)

    lifted = None
    for zl in (hov, TABLE_Z + 0.08, TABLE_Z + 0.06, TABLE_Z + 0.045):
        if zl > hov + 1e-6:
            continue
        m = mv(arm, [P[0], P[1], zl], grip=1, tag='lift')
        if exact(m, 0.004):
            lifted = zl
            break
    if lifted is None:
        lifted = tcp(arm)[2]

    rad = (P - BASE[arm]) / np.linalg.norm(P - BASE[arm])
    yaw_r = yaw_of(rad)
    mv(arm, [P[0], P[1], lifted], pitch=90, yaw=yaw_r, grip=1, tag='turn')
    up = None
    for dr, clearance in ((0.0, 0.13), (0.0, 0.10), (-0.03, 0.13), (0.04, 0.13), (0.08, 0.125)):
        zu = PLATE_MID_Z + clearance
        Q = P + dr * rad
        if dr != 0.0:
            m = mv(arm, [Q[0], Q[1], lifted], pitch=90, yaw=yaw_r, grip=1, tag='shift')
            if not exact(m, 0.005):
                continue
        m = mv(arm, [Q[0], Q[1], zu], pitch=UP_PITCH, yaw=yaw_r, grip=1, tag='upright')
        if m.reached:
            up = (Q, zu)
            break
    if up is None:
        say('  could not turn the tube upright')
        return 'noup'
    if robo.state().arm(arm).gripper < 0.05:
        say('  lost the tube while turning it upright')
        return 'lost'

    hd = (hxy - BASE[arm]) / np.linalg.norm(hxy - BASE[arm])
    yaw_i = yaw_of(hd)
    tgt = hxy - d_off * hd
    m = mv(arm, [tgt[0], tgt[1], CARRY_Z], pitch=UP_PITCH, yaw=yaw_i, grip=1, tag='carry')
    if not m.reached:
        cur = tcp(arm)
        m1 = mv(arm, [cur[0], cur[1], cur[2]], pitch=UP_PITCH, yaw=yaw_i, grip=1, tag='carry-turn')
        if m1.reached:
            m = mv(arm, [tgt[0], tgt[1], CARRY_Z], pitch=UP_PITCH, yaw=yaw_i, grip=1, tag='carry-move')
        if not m.reached:
            mid = (tcp(arm)[:2] + tgt) / 2
            mv(arm, [mid[0], mid[1], CARRY_Z], grip=1, tag='carry-mid')
            m = mv(arm, [tgt[0], tgt[1], CARRY_Z], pitch=UP_PITCH, yaw=yaw_i, grip=1, tag='carry-end')
    if not m.reached:
        say('  could not carry the tube over the hole')
        return 'nocarry'
    if robo.state().arm(arm).gripper < 0.05:
        say('  lost the tube while carrying it')
        return 'lost'

    dg_used = 0.0
    camn = 'cam_left_wrist' if arm == 'left' else 'cam_right_wrist'
    for it in range(3):
        st = robo.state().arm(arm)
        o = cap_rows_obs(robo.image(camn))
        if o is None:
            say('  tilt: cap not found in the wrist image')
            break
        Kw, Tw = cam(camn)
        th, dg, e = fit_tilt(o, Kw, Tw, st.tcp_pos, st.yaw, g_used, to_pix)
        say('  tilt %d: rows %.0f/%.0f -> th %.2f dg %.0f mm (fit %.1f px), pitch %.1f' % (it, o[0], o[1], th, dg * 1000, e, st.pitch))
        if e > 5.0 or th <= TH_GRID[0] + 0.1 or th >= TH_GRID[-1] - 0.1:
            break
        dg_used = dg if abs(dg) >= 0.003 else 0.0
        if abs(th - TH_REF) <= (1.75 if it == 0 else 1.0):
            break
        newp = st.pitch + (TH_REF - th)
        m2 = mv(arm, [tgt[0], tgt[1], CARRY_Z], pitch=newp, yaw=yaw_i, grip=1, tag='untilt')
        if not m2.reached:
            say('  untilt not reached')
            break
    zrel = TIP_RELEASE_Z + g_used + dg_used
    m = mv(arm, [tgt[0], tgt[1], zrel], grip=1, tag='lower')
    o2 = cap_rows_obs(robo.image(camn))
    if o2 is not None:
        st = robo.state().arm(arm)
        Kw, Tw = cam(camn)
        th2, dg2, e2 = fit_tilt(o2, Kw, Tw, st.tcp_pos, st.yaw, g_used, to_pix)
        say('  lowered: rows %.0f/%.0f -> th %.2f dg %.0f mm (fit %.1f px)' % (o2[0], o2[1], th2, dg2 * 1000, e2))

    cur = tcp(arm)
    mv(arm, [tgt[0], tgt[1], cur[2] + UNLOAD], grip=1, tag='unload')
    now = tcp(arm)
    say('  release: hole (%.4f, %.4f) tcp (%.4f, %.4f, %.4f) yaw %.1f d_off %.1f mm blocked %s' % (
        hxy[0], hxy[1], now[0], now[1], now[2], yaw_i, d_off * 1000, m.blocked))
    grip(arm, robo.OPEN)
    back = now[:2] - 0.06 * hd
    mv(arm, [back[0], back[1], now[2] + 0.01], grip=-1, tag='back')
    zs = seat_z(arm, hxy)
    if zs is not None and zs[1] >= 0.45 and zs[0] > TAMP_ABOVE:

        say('  tube stuck high: taking it again and pushing it down')
        zg2 = zs[0] - (TUBE_TOP - g_used)
        mv(arm, [back[0], back[1], zg2], grip=-1, tag='re-height')
        mv(arm, [tgt[0], tgt[1], zg2], grip=-1, tag='re-approach')
        g2 = grip(arm, robo.CLOSE)
        if g2.holding:
            m = mv(arm, [tgt[0], tgt[1], zg2 - (zs[0] - SEATED_TOP) - 0.003], grip=1, tag='push')
            cur = tcp(arm)
            mv(arm, [tgt[0], tgt[1], cur[2] + UNLOAD], grip=1, tag='unload2')
        grip(arm, robo.OPEN)
        now = tcp(arm)
        mv(arm, [back[0], back[1], now[2] + 0.01], grip=-1, tag='back2')
        seat_z(arm, hxy)
    mv(arm, [back[0], back[1], CARRY_Z - 0.01], grip=-1, tag='up')
    return 'ok'

def seat_z(arm, hxy):

    camn = 'cam_left_wrist' if arm == 'left' else 'cam_right_wrist'
    img = robo.image(camn)
    K, T = cam(camn)
    _, _, orange = hsv_masks(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    m = ((hsv[..., 0] >= 5) & (hsv[..., 0] <= 25) & (hsv[..., 1] >= 35) & (hsv[..., 2] >= 185)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    best = None
    for z in np.arange(SEATED_TOP - CAP_R, PLATE_MID_Z + TUBE_TOP + CAP_R, 0.002):
        P = np.vstack([np.column_stack([hxy[0] + CAP_R * np.cos(_ANG), hxy[1] + CAP_R * np.sin(_ANG), np.full(len(_ANG), zz)])
                       for zz in np.linspace(z - FIT['band'], z, 5)])
        r, c = to_pix(K, T, P)
        ok = (r >= 0) & (r < 480) & (c >= 0) & (c < 640)
        if ok.sum() < 50:
            continue
        hull = cv2.convexHull(np.column_stack([c[ok], r[ok]]).astype(np.float32)).astype(np.int32)
        pm = np.zeros_like(m)
        cv2.fillPoly(pm, [hull], 1)
        near = m & cv2.dilate(pm, np.ones((41, 41), np.uint8))
        iou = float((pm & m).sum()) / max(1.0, float((pm | near).sum()))
        if best is None or iou > best[1]:
            best = (float(z), iou)
    say('  seat: cap top %s' % ('%.3f (overlap %.2f)' % best if best else 'not seen'))
    return best

def cap_pixels(img, K, T, hxy):

    _, _, orange = hsv_masks(img)
    r, c = to_pix(K, T, [hxy[0], hxy[1], SEATED_TOP])
    r, c = int(round(float(r))), int(round(float(c)))
    win = orange[max(0, r - 8):r + 9, max(0, c - 8):c + 9]
    return int(win.sum())

say('task:', robo.task)
img0 = robo.image('cam_head')
Kh, Th = cam('cam_head')
rack = find_rack(img0, Kh, Th)
if rack is None:
    raise ValueError('No usable opening in rack RGB')
say('visible holes', rack['holes'].round(4))
tubes = find_tubes_head(img0, Kh, Th, rack)
if len(tubes) < 3:
    say('WARNING: %d tubes found in the head image, looking with the wrist cameras' % len(tubes))
    for camn in ('cam_left_wrist', 'cam_right_wrist'):
        try:
            for t in find_tubes_cam(camn):
                if all(np.linalg.norm(centre(t) - centre(x)) > 0.04 for x in tubes):
                    say('  %s adds a tube' % camn)
                    tubes.append(t)
        except Exception as e:
            say('  wrist look failed', repr(e)[:120])
if len(tubes) > 3:
    tubes = sorted(tubes, key=tube_quality)[:3]
for t in tubes:
    say('tube tip (%.4f, %.4f) axis %.1f deg len %.3f wid %.3f area %d orange %d' % (
        t['tip'][0], t['tip'][1], deg(math.atan2(t['u'][1], t['u'][0])), t['len'], t['wid'], t.get('area', 0), t['norange']))

def nearest_arm(t):
    return min(BASE, key=lambda arm: np.linalg.norm(centre(t) - BASE[arm]))

left = sorted([t for t in tubes if nearest_arm(t) == 'left'], key=lambda t: -centre(t)[0])
right = sorted([t for t in tubes if nearest_arm(t) == 'right'], key=lambda t: centre(t)[0])

# Prefer the accessible row and spread targets to leave room for the grippers.
holes = rack['holes']
_, _, axes = np.linalg.svd(holes - holes.mean(0), full_matrices=False)
across = axes[-1]
if across[1] < 0:
    across = -across
depth = holes @ across
front = np.flatnonzero(depth <= depth.min() + CAP_R)
selected = []
for _ in tubes:
    remaining = [i for i in front if i not in selected]
    if not remaining:
        remaining = [i for i in range(len(holes)) if i not in selected]
    if not remaining:
        break
    if selected:
        idx = max(remaining, key=lambda i: min(np.linalg.norm(holes[i]-holes[j]) for j in selected))
    else:
        idx = min(remaining, key=lambda i: holes[i,0])
    selected.append(idx)
selected.sort(key=lambda i: holes[i,0])
pending = list(zip(['left'] * len(left), left, reversed(selected[:len(left)])))
pending += list(zip(['right'] * len(right), right, selected[len(left):]))
occupied = []
spent = set()
retries = 0

def spare_hole(arm):
    occ_xy = [hole_xy(rack, j) for j in occupied]
    planned = [hole_xy(rack, j) for _, _, j in pending if j is not None]
    cands = []
    for j in range(len(holes)):
        if j in spent or j in occupied:
            continue
        hxy = hole_xy(rack, j)
        near = min([np.linalg.norm(hxy - o) for o in occ_xy + planned] + [1.0])
        if near < 0.06 or conflict(arm, hxy, occ_xy):
            continue
        cands.append((j not in front, -near, j))
    return min(cands)[2] if cands else None

while pending:
    arm, t, hi = pending.pop(0)
    if STEPS[0] > 450:
        say('budget: stop at step', STEPS[0])
        break
    if hi is None:

        if STEPS[0] > 390:
            say('retry skipped: budget (step %d)' % STEPS[0])
            continue
        img = robo.image('cam_head')
        others = [centre(y) for _, y, _ in pending]
        again = [x for x in find_tubes_head(img, Kh, Th, rack)
                 if all(np.linalg.norm(centre(x) - c) > 0.03 for c in others)]
        if not again:
            say('retry: no tube found on the table')
            continue
        t = min(again, key=lambda x: np.linalg.norm(centre(x) - centre(t)))
        arm = nearest_arm(t)
        hi = spare_hole(arm)
        if hi is None:
            say('retry: no free hole without a conflict')
            continue
        say('retry: tube tip (%.3f, %.3f) with the %s arm' % (t['tip'][0], t['tip'][1], arm))
    hxy = hole_xy(rack, hi)
    say('== %s -> hole %d (%.3f, %.3f) (step %d, %.0f s)' % (arm, hi, hxy[0], hxy[1], STEPS[0], time.time() - T0))
    spent.add(hi)
    res = 'error'
    try:
        res = pick_and_insert(arm, t, hxy)
    except Exception as e:
        say('  error:', repr(e)[:200])
    if robo.state().arm(arm).gripper < 0.9:
        grip(arm, robo.OPEN)
    img = robo.image('cam_head')
    cap = cap_pixels(img, Kh, Th, hxy)
    say('  result %s, cap pixels %d, step %d' % (res, cap, STEPS[0]))
    if cap >= 60:
        occupied.append(hi)
    elif retries < 2:
        retries += 1
        pending.append((arm, t, None))
    if any(target is not None for _, _, target in pending):
        STEPS[0] += robo.home(arm).steps_used

for a in ('left', 'right'):
    if robo.state().arm(a).gripper < 0.9:
        grip(a, robo.OPEN)
h = robo.home('both')
say('final: home %s, seated %s, steps ~%d, %.0f s' % (h.reached, occupied, STEPS[0], time.time() - T0))
