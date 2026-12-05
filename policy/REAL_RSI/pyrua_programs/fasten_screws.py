import numpy as np
import math
import cv2

from scipy.spatial.transform import Rotation

NUT_TOP = FIT['nut_top']
ZMID = {'nut': FIT['nut_mid'], 'bolt': FIT['bolt_mid']}
TALL = (FIT['bolt_top'] + NUT_TOP) / 2 - FIT['table_z']
COLOURS = ['red', 'blue', 'yellow', 'pink', 'white']
OPEN, CLOSE, KEEP = robo.OPEN, robo.CLOSE, robo.KEEP
SUM = []
STEP = [0]

def say(*a):
    print(*a)

def summ(*a):
    s = ' '.join(str(x) for x in a)
    SUM.append(s)
    print(s)

def f3(p):
    return '(%.4f,%.4f,%.4f)' % (p[0], p[1], p[2])

def f2(p):
    return '(%.4f,%.4f)' % (p[0], p[1])

def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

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

def ray(K, T, r, c):
    d = np.array([(c - K[0, 2]) / K[0, 0], -(r - K[1, 2]) / K[1, 1], -1.0])
    d = T[:3, :3] @ d
    return T[:3, 3].copy(), d / np.linalg.norm(d)

def ray_z(K, T, r, c, z):
    o, d = ray(K, T, r, c)
    return o + d * ((z - o[2]) / d[2])

def project(K, T, p):
    pc = T[:3, :3].T @ (np.asarray(p, float) - T[:3, 3])
    dd = -pc[2]
    return (K[1, 2] - K[1, 1] * pc[1] / dd, K[0, 2] + K[0, 0] * pc[0] / dd)

def cmasks(img):
    I = img.astype(np.int16)
    R, G, B = I[..., 0], I[..., 1], I[..., 2]
    mx = np.maximum(np.maximum(R, G), B)
    mn = np.minimum(np.minimum(R, G), B)
    m = {
        'red': (R > 110) & (R - G > 80) & (R - B > 80),
        'blue': (B > 90) & (B - R > 50) & (B - G > 50),
        'yellow': (R > 120) & (G > 100) & (G - B > 70) & (R - B > 80) & (np.abs(R - G) < 70),
        'pink': (R > 140) & (B > 140) & (R - G > 15) & (B - G > 15) & (np.abs(R - B) < 60),
        'white': (mn > 150) & (mx - mn < 22),
    }

    pk = cv2.dilate(m['pink'].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    m['white'] = m['white'] & ~pk
    return m

def blobs(mask, min_area=20):
    m = mask.astype(np.uint8)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = [int(v) for v in stats[i]]
        if a < min_area:
            continue
        out.append(dict(area=a, box=(x, y, w, h), cen=(float(cents[i][1]), float(cents[i][0])), lab=i))
    return out, lab

def table_mask(img):
    r, g, b = img.astype(float).transpose(2, 0, 1)
    wood = ((r > 1.15 * g) & (g > 1.12 * b) & (g > 35)).astype(np.uint8)
    contours = cv2.findContours(wood, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    region = np.zeros_like(wood)
    if contours:
        hull = cv2.convexHull(max(contours, key=cv2.contourArea))
        cv2.fillConvexPoly(region, hull, 1)
    return region.astype(bool), wood

def hole_px(lab, b):
    x, y, w, h = b['box']
    sub = (lab[y:y + h, x:x + w] == b['lab']).astype(np.uint8)
    cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    fill = np.zeros_like(sub)
    cv2.drawContours(fill, cnts, -1, 1, -1)
    return int(fill.sum()) - int(sub.sum())

def arm_pixels(K, T):
    st = robo.state()
    pts = []
    for a in ('left', 'right'):
        s = st.arm(a)
        p0 = np.array(s.tcp_pos, float)
        p1 = np.array(s.eef_pos, float)
        for t in np.linspace(-0.15, 1.3, 12):
            p = p0 + t * (p1 - p0)
            try:
                pts.append(project(K, T, p))
            except Exception:
                pass
    return pts

def head_detect(tag):
    img = robo.image('cam_head')
    K, T = cam('cam_head')
    ms = cmasks(img)
    roi, wood = table_mask(img)
    apx = arm_pixels(K, T)
    found = {}
    for c in COLOURS:
        bl, lab = blobs(ms[c] & roi, 20)
        good = []
        for b in bl:
            r, cc = b['cen']
            x, y, w, h = b['box']
            if c == 'white':
                marked = any(x <= u < x + w and y <= v < y + h for u, v in WHITE_PIXELS)
                # Broad robot housings can extend onto the detected wood surface.
                footprint = dist(ray_z(K, T, r, x, NUT_TOP), ray_z(K, T, r, x + w, NUT_TOP))
                pad = max(w, h) // 2
                surround = wood[max(0, y-pad):y+h+pad, max(0, x-pad):x+w+pad]
                if not marked and (surround.mean() < 0.4 or w >= 3 * h):
                    continue
                if footprint > 2 * (FIT['bolt_top'] - ZMID['bolt']) or (not marked and any(
                        math.hypot(r - pr, cc - pc) < 28 for pr, pc in apx)):
                    continue
            pn = ray_z(K, T, r, cc, ZMID['nut'])
            pb = ray_z(K, T, r, cc, ZMID['bolt'])
            ri, ci = int(round(r)), int(round(cc))
            solid = bool(lab[min(max(ri, 0), 479), min(max(ci, 0), 639)] == b['lab'])
            b.update(dict(xyn=(float(pn[0]), float(pn[1])), xyb=(float(pb[0]), float(pb[1])), solid=solid,
                          hpx=h, wpx=w, hole=hole_px(lab, b), src=tag))
            good.append(b)
        good.sort(key=lambda b: -b['area'])
        found[c] = good
    return found

def sam_locate(prompts, camera='cam_head', box=None, hmin=None, hmax=None):
    best = None
    for p in prompts:
        try:
            r = robo.locate(p, camera)
        except Exception as e:
            say('  locate err', p, repr(e)[:80])
            continue
        if not r.found or r.center_xyz is None:
            continue
        if box is not None:
            rr, cc = r.centroid
            x, y, w, h = box
            if not (x - 4 <= cc <= x + w + 4 and y - 4 <= rr <= y + h + 4):
                continue
        if hmin is not None and r.views >= 2 and r.height_m is not None and r.height_m < hmin:
            continue
        if hmax is not None and r.views >= 2 and r.height_m is not None and r.height_m > hmax:
            continue
        key = (r.views, r.score or 0)
        if best is None or key > best[0]:
            best = (key, r, p)
    return None if best is None else (best[1], best[2])

def merge_rounds(f1, f2):
    out = {}
    for c in COLOURS:
        lst = list(f2[c])
        for b in f1[c]:
            near = [o for o in lst if dist(b['xyn'], o['xyn']) <= 0.03]
            if not near:
                lst.append(b)
            elif all(o['area'] < 0.5 * b['area'] for o in near):

                lst = [o for o in lst if o not in near] + [b]
        lst.sort(key=lambda b: -b['area'])
        out[c] = lst
    return out

def classify(found):
    tot = {c: sum(b['area'] for b in found[c][:2]) for c in COLOURS}
    present = [c for c in sorted(COLOURS, key=lambda c: -tot[c]) if tot[c] >= 60]
    out = {}
    for c in present:
        cand = [b for b in found[c] if b['area'] >= 40][:3] or found[c][:1]
        solidc = [o for o in cand if o['hole'] < 6]

        def upright(b):

            return b['hole'] < 6 and b['area'] >= max(o['area'] for o in solidc)

        def bscore(b):
            s = 0.0
            if upright(b):
                s += 3.0
            s += 0.2 * (b['hpx'] - 21)
            s += 0.6 if b['solid'] else -0.6
            if b.get('h') is not None:
                s += 4.0 if b['h'] >= TALL else -4.0
            return s

        for b in cand:
            res = sam_locate(['%s bolt' % c, '%s nut' % c], box=b['box']) if b['src'] == 'look' else None
            b['h'] = None
            if res is not None and res[0].views >= 2 and res[0].height_m is not None:
                b['h'] = float(res[0].height_m)
                b['sam'] = (float(res[0].center_xyz[0]), float(res[0].center_xyz[1]))
        # A broad solid silhouette beside a much smaller same-colour part is
        # direct evidence even if a word prompt segments the adjacent nut.
        distinct = [b for b in cand if upright(b) and all(
            b is o or b['area'] > 1.35 * o['area'] for o in cand)]
        cs = sorted(cand, key=lambda b: (b in distinct, bscore(b)), reverse=True)
        bolt = cs[0] if (upright(cs[0]) or (cs[0].get('h') or 0) >= TALL) else None
        nut = None
        rest = [b for b in cs if b is not bolt and not (bolt is not None and dist(b['xyn'], bolt['xyn']) < 0.03)]
        if rest:

            nut = max(rest, key=lambda b: b['area'])
        if bolt is None and len(cs) == 1:
            nut = cs[0]
        out[c] = {'bolt': bolt, 'nut': nut}
    return present, out

def wrist_nut_xy(arm, colour, guess_xy):
    camname = 'cam_%s_wrist' % arm
    img = robo.image(camname)
    K, T = cam(camname)
    ms = cmasks(img)
    bl, lab = blobs(ms[colour], 200)
    if not bl:
        return None, 'no blob'
    pr, pc = project(K, T, [guess_xy[0], guess_xy[1], NUT_TOP])
    best = None
    for b in bl:
        d = math.hypot(b['cen'][0] - pr, b['cen'][1] - pc)
        if best is None or d < best[0]:
            best = (d, b)
    d, b = best
    if d > 120:
        return None, 'blob far %.0f px' % d
    m = (lab == b['lab']).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cn = max(cnts, key=cv2.contourArea)
    fill = np.zeros_like(m)
    cv2.drawContours(fill, [cn], -1, 1, -1)
    ys, xs = np.nonzero(fill)
    r, c = float(ys.mean()), float(xs.mean())
    p = ray_z(K, T, r, c, ZMID['nut'])
    return (float(p[0]), float(p[1])), 'blob a=%d d=%.0f' % (int(fill.sum()), d)

def wrist_bolt_xy(arm, colour, guess):
    camera = 'cam_%s_wrist' % arm
    K, T = cam(camera)
    mask = cmasks(robo.image(camera))[colour].astype(np.uint8)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    z = FIT['bolt_top']
    origin = T[:2, 3]
    direction = np.asarray(guess) - origin
    direction /= max(np.linalg.norm(direction), 1e-8)
    candidates = []
    for contour in contours:
        if len(contour) < 30:
            continue
        # The tip projects beyond the base, away from the wrist camera's
        # vertical projection. Fit a circle to that visible arc in its own plane.
        uv = contour[:, 0]
        rays = np.stack(((uv[:, 0]-K[0, 2])/K[0, 0], -(uv[:, 1]-K[1, 2])/K[1, 1],
                         -np.ones(len(uv))), axis=1) @ T[:3, :3].T
        xy = origin + rays[:, :2] * ((z - T[2, 3]) / rays[:, 2:3])
        along = xy @ direction
        arc = xy[along >= along.max() - 0.27 * np.ptp(along)]
        if len(arc) < 10:
            continue
        mean = arc.mean(axis=0)
        centered = arc - mean
        params = np.linalg.lstsq(np.c_[2*centered, np.ones(len(arc))],
                                 np.sum(centered**2, axis=1), rcond=None)[0]
        centre = mean + params[:2]
        radii = np.linalg.norm(arc - centre, axis=1)
        radius = radii.mean()
        error = np.linalg.norm(centre - guess)
        if (0.25 * FIT['nut_radius'] < radius < FIT['nut_radius'] and
                radii.std() < 0.0015 and error < 0.025):
            candidates.append((error, tuple(centre)))
    return min(candidates)[1] if candidates else None

def mv(arm, xyz, pitch=90.0, yaw=None, grip=KEEP, path='line', tag=''):
    m = robo.move_to([float(xyz[0]), float(xyz[1]), float(xyz[2])], arm=arm, gripper=grip, pitch=pitch,
                     yaw=None if yaw is None else float(yaw), path=path)
    if (not m.reached) or m.blocked or m.ik_error:
        say('  mv[%s] %s t=%s yaw=%s -> f=%s y=%.0f R=%d B=%d s=%d ik=%s' % (
            tag, arm, f3(xyz), None if yaw is None else round(yaw), f3(m.final_xyz), m.yaw, m.reached,
            m.blocked, m.steps_used, (m.ik_error or '')[:50]))
    return m

def grip(arm, cmd, opening=None):
    if opening is None:
        g = robo.set_gripper(arm, cmd)
    else:
        g = robo.set_gripper(arm, cmd, opening=float(opening))
    if g.step is not None:
        STEP[0] = g.step
    return g

def mv_held(arm, xyz, yaw=None, tag=''):
    m = mv(arm, xyz, yaw=yaw, grip=CLOSE, path='line', tag=tag)
    if m.ik_error:
        m = mv(arm, xyz, yaw=yaw, grip=CLOSE, path='auto', tag=tag + '-auto')
    return m

def tcp(arm):
    return np.array(robo.state().arm(arm).tcp_pos, float)

def other(arm):
    return 'right' if arm == 'left' else 'left'

def go_home(arm):
    if robo.state().arm(arm).gripper < 0.95:
        grip(arm, OPEN)
    for _ in range(2):
        h = robo.home(arm)
        if h.reached:
            return True
    return False

def grasp_yaws(xy, others):
    cands = []
    for yaw in (0.0, 60.0, 120.0):
        u = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
        clear = 1.0
        for o in others:
            for s in (-1, 1):
                fp = np.array(xy) + s * 0.034 * u
                clear = min(clear, float(np.linalg.norm(fp - np.array(o))) - FIT['nut_radius'])
        cands.append((min(clear, 0.010), -yaw if yaw == 0.0 else -yaw - 1.0, yaw, clear))
    cands.sort(reverse=True)
    return [(c[2], c[3]) for c in cands]

def pick_nut(arm, colour, xy, others):
    grip(arm, OPEN, opening=0.5)
    moved = False
    retried = False
    for yaw, clear in grasp_yaws(xy, others):
        m = mv(arm, [xy[0], xy[1], 0.865], yaw=yaw, path='auto', tag='above-nut')
        if m.steps_used > 0:
            moved = True
        if not m.reached or m.ik_error:
            continue
        nxy, why = wrist_nut_xy(arm, colour, xy)
        if nxy is None or dist(nxy, xy) > 0.03:
            say('  wrist refine failed:', why, nxy)
            nxy = xy
        elif dist(nxy, xy) > 0.004:
            mv(arm, [nxy[0], nxy[1], 0.865], yaw=yaw, tag='re-above')
            n2, why2 = wrist_nut_xy(arm, colour, nxy)
            if n2 is not None and dist(n2, nxy) < 0.01:
                nxy = n2
        m = mv(arm, [nxy[0], nxy[1], FIT['grasp_z']], yaw=yaw, tag='grasp-down')
        if m.ik_error:
            continue
        g = grip(arm, CLOSE)
        ok = g.holding and abs(g.opening - FIT['grasp_opening']) <= 0.08
        say('  grasp %s %s nut %s yaw=%.0f w=%s step=%s' % (arm, colour, f2(nxy), yaw, g.width_m, STEP[0]))
        if not ok:
            grip(arm, OPEN, opening=0.5)
            up = mv(arm, [nxy[0], nxy[1], 0.87], tag='up')
            if not retried and up.reached:
                fresh, _ = wrist_nut_xy(arm, colour, nxy)
                if fresh is not None and dist(fresh, nxy) < 0.03:
                    say('  retry grasp at wrist centre', f2(fresh))
                    xy = fresh
                    retried = True
                    continue
            return False, None, nxy, yaw, True
        gt = tcp(arm)
        mv(arm, [gt[0], gt[1], 0.875], grip=CLOSE, tag='lift')
        return True, (float(gt[0]), float(gt[1])), nxy, yaw, True
    return False, None, None, None, moved

def place_on_table(arm, xy):
    mv_held(arm, [xy[0], xy[1], 0.875], yaw=0.0, tag='to-H')
    mv(arm, [xy[0], xy[1], NUT_TOP + 0.002], grip=CLOSE, tag='H-down')
    grip(arm, OPEN)
    mv(arm, [xy[0], xy[1], 0.875], tag='H-up')

def turn_down(arm, x, y, yaw0, z0, z1, yaw1=-170.0, step=45.0):
    n = max(1, int(math.ceil((yaw0 - yaw1) / step)))
    yl = yaw0
    for i in range(1, n + 1):
        yw = yaw0 + (yaw1 - yaw0) * i / n
        z = z0 + (z1 - z0) * i / n
        m = mv(arm, [x, y, z], yaw=yw, grip=CLOSE, tag='turn')
        if m.ik_error:
            break
        yl = float(m.yaw)
    return yl

def rotate_to(arm, xyz, yaw_from, yaw_to, grip_cmd=KEEP, tag='rot'):
    n = max(1, int(math.ceil(abs(yaw_to - yaw_from) / 90.0)))
    m = None
    for i in range(1, n + 1):
        yw = yaw_from + (yaw_to - yaw_from) * i / n
        m = mv(arm, xyz, yaw=yw, grip=grip_cmd, tag=tag)
        if m.ik_error:
            break
    return m

def thread(arm, colour, bolt_xy, grasp_xy, nut_xy, yaw0):
    bx, by = bolt_xy
    dx, dy = nut_xy[0] - grasp_xy[0], nut_xy[1] - grasp_xy[1]
    u = np.array([math.cos(math.radians(yaw0)), math.sin(math.radians(yaw0))])
    v = np.array([-u[1], u[0]])
    off = (dx * v[0] + dy * v[1]) * v
    if np.linalg.norm(off) > 0.006:
        off = off / np.linalg.norm(off) * 0.006
    tx, ty = bx - off[0], by - off[1]
    mv_held(arm, [tx, ty, 0.875], yaw=yaw0, tag='to-bolt')
    mv(arm, [tx, ty, FIT['bolt_top'] + 0.025], grip=CLOSE, tag='bolt-down')
    m = mv(arm, [tx, ty, FIT['bolt_top'] + 0.006], grip=CLOSE, tag='contact')
    zc = float(m.final_xyz[2])
    yl = turn_down(arm, tx, ty, yaw0, FIT['bolt_top'] + 0.002, NUT_TOP + 0.012)
    mp = mv(arm, [tx, ty, NUT_TOP + 0.001], grip=CLOSE, tag='push')
    zp = float(mp.final_xyz[2])
    info = 'contact=%.4f push=%.4f yaw=%.0f' % (zc, zp, yl)
    grip(arm, OPEN, opening=0.6)
    mv(arm, [tx, ty, 0.855], tag='release-up')
    tops = []
    for k in range(3):
        grip(arm, OPEN, opening=FIT['grasp_opening'] - 0.05)
        mv(arm, [bx, by, 0.855], tag='tap-above')
        m = mv(arm, [bx, by, NUT_TOP + 0.010], tag='tap')
        tops.append(float(m.final_xyz[2]) - 0.013)
        mv(arm, [bx, by, 0.855], tag='tap-up')
        if k == 2:
            break
        grip(arm, CLOSE)
        m = mv(arm, [bx, by, NUT_TOP + 0.001], grip=CLOSE, tag='push-closed')
        tops.append(float(m.final_xyz[2]) - 0.013)
        grip(arm, OPEN, opening=0.6)
        mv(arm, [bx, by, 0.855], tag='up')
    info += ' | taps ' + ' '.join('%.4f' % t for t in tops)
    grip(arm, OPEN)
    mv(arm, [bx, by, 0.87], tag='final-up')
    return info, zp

def free_spot(arm, avoid, home_mid):
    sx = -1.0 if arm == 'left' else 1.0
    pts = [p for p in avoid if p is not None]
    ym = float(np.mean([p[1] for p in pts])) if pts else home_mid[1]
    best = None
    for x in home_mid[0] + np.linspace(-0.12, 0.12, 13):
        for y in ym + np.linspace(-0.10, 0.10, 21):
            d = min([dist((x, y), p) for p in pts] or [1.0])
            sc = min(d, 0.07) - 0.05 * abs(x - home_mid[0] - 0.03 * sx) - 0.02 * abs(y - ym)
            if best is None or sc > best[0]:
                best = (sc, (float(x), float(y)), d)
    say('  hand-over spot (%.3f,%.3f) clearance %.3f' % (best[1][0], best[1][1], best[2]))
    return best[1]

def main():
    say('task:', robo.task)
    hd1 = head_detect('home')

    home = {arm: tcp(arm) for arm in ('left', 'right')}
    home_mid = (home['left'] + home['right']) / 2
    visible = [b['xyn'] for group in hd1.values() for b in group if b['area'] >= 40]
    for a in ('left', 'right'):
        side = [xy for xy in visible if (xy[0] < home_mid[0]) == (a == 'left')]
        # Look towards the observed parts while keeping each wrist near its reachable home column.
        target = np.median(side, axis=0) if side else home[a][:2]
        look = home[a][:2] + np.clip(target - home[a][:2], -0.06, 0.06)
        grip(a, OPEN, opening=0.5)
        mv(a, [*look, FIT['bolt_top'] + 0.10], yaw=0.0, path='auto', tag='look')
    hd2 = head_detect('look')
    found = merge_rounds(hd1, hd2)
    for c in COLOURS:
        if found[c]:
            say('blobs %s: %s' % (c, ' '.join('[%s a=%d n=(%.3f,%.3f) h=%d w=%d s=%d o=%d]' % (
                b['src'][0], b['area'], b['xyn'][0], b['xyn'][1], b['hpx'], b['wpx'], b['solid'], b['hole']) for b in found[c][:4])))
    present, pairs = classify(found)
    say('present:', present)
    objs = {}
    for c in present:
        pb, pn = pairs[c]['bolt'], pairs[c]['nut']
        bxy = nxy = None
        if pb is not None:
            if pb.get('sam') is not None and pb.get('h') is not None and pb['h'] >= TALL:
                bxy = pb['sam']
            else:
                res = sam_locate(['%s bolt' % c, '%s screw' % c], box=pb['box'] if pb['src'] == 'look' else None, hmin=TALL)
                if res is not None and dist((res[0].center_xyz[0], res[0].center_xyz[1]), pb['xyb']) < 0.02:
                    bxy = (float(res[0].center_xyz[0]), float(res[0].center_xyz[1]))
                else:
                    bxy = pb['xyb']
        if pn is not None:
            res = sam_locate(['%s nut' % c, '%s hex nut' % c], box=pn['box'] if pn['src'] == 'look' else None, hmax=TALL)
            if res is not None and dist((res[0].center_xyz[0], res[0].center_xyz[1]), pn['xyn']) < 0.02:
                nxy = (float(res[0].center_xyz[0]), float(res[0].center_xyz[1]))
            else:
                nxy = pn['xyn']
        objs[c] = {'bolt': bxy, 'nut': nxy}
        summ('OBJ %s bolt=%s nut=%s' % (c, 'None' if bxy is None else f2(bxy), 'None' if nxy is None else f2(nxy)))
    order = []
    for c in present:
        o = objs[c]
        if o['bolt'] is None or o['nut'] is None:
            summ('PAIR %s: missing %s' % (c, 'bolt' if o['bolt'] is None else 'nut'))
            continue
        arm = 'left' if o['bolt'][0] < home_mid[0] else 'right'
        cross = (o['nut'][0] > home_mid[0] + 0.03) if arm == 'left' else (o['nut'][0] < home_mid[0] - 0.03)
        order.append((1 if cross else 0, abs(o['bolt'][0]), c, arm))
    order.sort()
    for _, _, c, arm in order:
        o = objs[c]
        bxy = o['bolt']

        go_home(other(arm))
        grip(arm, OPEN, opening=0.5)
        for it in range(2):
            mv(arm, [bxy[0], bxy[1], 0.89], yaw=0.0, path='auto', tag='above-bolt')
            nb = wrist_bolt_xy(arm, c, bxy)
            if nb is None and it == 0:
                view = mv(arm, [bxy[0], bxy[1], 0.915], yaw=0.0, path='auto', tag='bolt-second-view')
                if view.reached:
                    nb = wrist_bolt_xy(arm, c, bxy)
                    say('  second wrist view:', c, f2(nb) if nb is not None else 'no arc')
            if nb is None:
                say('  bolt %s: no visible tip arc near %s' % (c, f2(bxy)))
                break
            moved = dist(nb, bxy)
            bxy = nb
            if moved < 0.006:
                break
        o['bolt'] = bxy
        others = [objs[k]['bolt'] for k in present if objs[k]['bolt'] is not None] + \
                 [objs[k]['nut'] for k in present if k != c and objs[k]['nut'] is not None]
        ok, gxy, nxy, yaw0, moved = pick_nut(arm, c, o['nut'], others)
        via = 'direct'
        if not ok:
            if moved:
                p = tcp(arm)
                mv(arm, [p[0], p[1], 0.89], tag='clear')
            b = other(arm)
            okb, gxyb, nxyb, yb, mb = pick_nut(b, c, o['nut'], others)
            if not okb:
                summ('PAIR %s: could not pick nut with either arm' % c)
                go_home(b)
                continue
            H = free_spot(arm, others, home_mid)
            place_on_table(b, H)
            go_home(b)
            o['nut'] = H
            ok, gxy, nxy, yaw0, moved = pick_nut(arm, c, H, others)
            via = 'handover'
            if not ok:
                summ('PAIR %s: pick after handover failed' % c)
                go_home(arm)
                continue
        info, zp = thread(arm, c, bxy, gxy, nxy, yaw0)
        summ('PAIR %s arm=%s %s bolt=(%.4f,%.4f) %s step=%s' % (c, arm, via, bxy[0], bxy[1], info, STEP[0]))
        go_home(arm)
    grip('left', OPEN)
    grip('right', OPEN)
    for _ in range(3):
        h = robo.home('both')
        if h.reached:
            break

try:
    main()
finally:
    try:
        st = robo.state()
        say('END step=%s trunc=%s grippers L=%.2f R=%.2f' % (st.step, st.truncated, st.left.gripper, st.right.gripper))
    except BaseException as e:
        say('END state err', repr(e)[:80])
    for s in SUM:
        print('SUMMARY', s)
