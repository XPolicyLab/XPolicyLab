import numpy as np
import math
import time
import cv2

T0 = time.time()
TZ, HP, BT, PT, RH = (TOWER_FIT[k] for k in ('table', 'pillar', 'board', 'plate', 'roof'))
TX, TY = None, None
TABLE_X = TOWER_FIT['table_bounds']['x']
TABLE_Y = TOWER_FIT['table_bounds']['y']
BOARDS = []
SPLIT_AREA = 1250
L, R = 'left', 'right'
OPEN, CLOSE, KEEP = robo.OPEN, robo.CLOSE, robo.KEEP
STEP = [0]

def f3(v):
    return '(' + ','.join('%.3f' % float(a) for a in v) + ')'

def say(*a):
    print('[%3.0fs s%d] ' % (time.time() - T0, STEP[0]) + ' '.join(str(v) for v in a))

def arm_state(arm):
    st = robo.state()
    return st.left if arm == L else st.right

def near_yaw(target, arm):
    cur = arm_state(arm).yaw
    best = None
    for k in range(-3, 4):
        c = target + 180.0 * k
        if -179.0 <= c <= 179.0 and (best is None or abs(c - cur) < abs(best - cur)):
            best = c
    return best

def mv(xyz, arm, gripper=KEEP, pitch=None, yaw=None, path='auto', tag=''):
    r = robo.move_to([float(v) for v in xyz], arm=arm, gripper=gripper, pitch=pitch, yaw=yaw, path=path)
    STEP[0] += r.steps_used
    if not r.reached:
        say('MISS', tag, arm, f3(xyz), '->', f3(r.final_xyz), 'd=%.3f' % r.dist_to_target_m,
            'ik=%s' % (r.ik_error[:70] if r.ik_error else None), 'blk' if r.blocked else '')
    return r

def grip(arm, cmd, opening=None):
    if opening is None:
        g = robo.set_gripper(arm, cmd)
    else:
        g = robo.set_gripper(arm, cmd, opening=opening)
    STEP[0] += g.steps_used
    if g.step is not None:
        STEP[0] = g.step
    return g

def mv_down(xyz, arm, gripper=KEEP, yaw=None, path='auto', tag='', floor=0.80):
    x, y, z = xyz
    tries = [z] + [z - dz for dz in (0.015, 0.03, 0.045) if z - dz >= floor]
    r = None
    for zz in tries:
        r = mv([x, y, zz], arm, gripper=gripper, pitch=90, yaw=yaw, path=path, tag=tag)
        if r.reached or r.steps_used > 0:
            return r
    return r

def mv_exact(xyz, arm, gripper=KEEP, yaw=None, path='line', tag=''):
    r = None
    for p in (90, 82, 75):
        r = mv(xyz, arm, gripper=gripper, pitch=p, yaw=yaw, path=path, tag=tag)
        if r.reached or r.steps_used > 0:
            return r
    return r

def home_arm(arm):
    h = None
    for _ in range(3):
        h = robo.home(arm)
        STEP[0] += h.steps_used
        if h.reached:
            return h
    say('HOME not reached', arm, '%.3f' % h.max_joint_error_rad)
    return h

def cam_KE(cam):
    m = robo.camera_meta(cam)
    return np.array(m['intrinsic_matrix'], float), np.array(m['extrinsic_matrix'], float)

def pix_to_z(KE, row, col, z):
    K, E = KE
    d = np.array([(col - K[0, 2]) / K[0, 0], -(row - K[1, 2]) / K[1, 1], -1.0])
    d = E[:3, :3] @ d
    o = E[:3, 3]
    s = (z - o[2]) / d[2]
    return o + s * d

def white_blobs(exclude=()):
    img = robo.image('cam_head').astype(int)
    mn = img.min(axis=2)
    mx = img.max(axis=2)
    m = ((mn > 135) & (mx - mn < 24)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m, 8)
    KE = cam_KE('cam_head')
    out = []
    for i in range(1, n):
        a = int(stats[i, 4])
        if a < 120 or a > 2600:
            continue
        parts = [(float(cents[i, 1]), float(cents[i, 0]), a, False)]
        if a > SPLIT_AREA:

            ys, xs = np.nonzero(lab == i)
            pts = np.stack([ys, xs], axis=1).astype(np.float32)
            crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
            _, lb, cc = cv2.kmeans(pts, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
            lb = lb.ravel()
            parts = []
            for k in range(2):
                sel = pts[lb == k]
                if len(sel) < 100:
                    continue
                parts.append((float(sel[:, 0].mean()), float(sel[:, 1].mean()), int(len(sel)), True))
        for r, c, aa, sp in parts:
            p = pix_to_z(KE, r, c, TZ + HP / 2)
            x, y = float(p[0]), float(p[1])
            if not (TABLE_X[0] <= x <= TABLE_X[1] and TABLE_Y[0] <= y <= TABLE_Y[1]):
                continue

            if any(abs(x - bx) < bl / 2 + 0.02 and abs(y - by) < bw / 2 + 0.02 for bx, by, bl, bw in BOARDS):
                continue
            if any(math.hypot(x - ex, y - ey) < 0.05 for ex, ey in exclude):
                continue
            out.append({'x': x, 'y': y, 'area': aa, 'rc': (int(r), int(c)), 'split': sp, 'big': a})
    out.sort(key=lambda b: -b['area'])
    merged = []
    for b in out:
        if all(math.hypot(b['x'] - o['x'], b['y'] - o['y']) > 0.035 for o in merged):
            merged.append(b)
    return merged

def loc(prompt, cam='cam_head', target=None):
    from types import SimpleNamespace
    rgb = robo.image(cam).astype(int)
    r, g, b = rgb.transpose(2, 0, 1)
    board = 'board' in prompt or 'plank' in prompt
    if board:
        mask = (r > 170) & (g > 160) & (r-b > 15) & (r-b < 70) & (r-g < 25)
        height = BT
    elif 'white' in prompt:
        mask = (rgb.min(2) > 145) & (rgb.max(2)-rgb.min(2) < 20)
        height = HP
    elif 'green' in prompt:
        mask = (g > r+12) & (g > b+25)
        height = RH / 2
    else:
        mask = (r > 150) & (g > 110) & (r-g > 16) & (r-g < 60) & (g-b > 34)
        height = PT
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    KE = cam_KE(cam)
    candidates = []
    for contour in contours:
        if cv2.contourArea(contour) < 60:
            continue
        xy = np.float32([pix_to_z(KE, v, u, TZ + height)[:2] for u,v in contour[:,0]])
        center, dims, angle = cv2.minAreaRect(xy)
        length, width = max(dims), min(dims)
        if width < 0.008 or length > 0.55 or (board and length < 2 * width):
            continue
        if not (TABLE_X[0] <= center[0] <= TABLE_X[1] and TABLE_Y[0] <= center[1] <= TABLE_Y[1]):
            continue
        yaw = (angle + (90 if dims[0] >= dims[1] else 0) + 90) % 180 - 90
        obj = SimpleNamespace(center_xyz=(*center, TZ + height), grasp_yaw=yaw, views=1,
                              length_m=length, width_m=width, score=None, note='RGB', camera=cam)
        if target is not None:
            rank = math.dist(center, target)
        elif board:
            rank = length if 'short' in prompt else -length
        elif ASTRA_CAPS and cam == 'cam_head':
            u,v = ASTRA_CAPS[int('green' in prompt)]
            rank = -cv2.pointPolygonTest(contour, (float(u),float(v)), True)
        else:
            rank = -cv2.contourArea(contour)
        candidates.append((rank, obj))
    return min(candidates, key=lambda pair: pair[0])[1] if candidates else None

def ang_diff(a, b, period=180.0):
    d = (a - b + period / 2.0) % period - period / 2.0
    return abs(d)

def side_ok(s, zhi):
    if s is None:
        return False
    x, y, z = s.center_xyz
    return TABLE_X[0] <= x <= TABLE_X[1] and TABLE_Y[0] <= y <= TABLE_Y[1] and z < zhi

def find_side_obj(prompt, zhi, kind):
    s = loc(prompt)
    if side_ok(s, zhi):
        return s
    say(kind, 'head reading implausible', None if s is None else f3(s.center_xyz),
        None if s is None else s.note)
    for arm in (L, R):
        sgn = -1.0 if arm == L else 1.0
        mv([sgn * 0.37, -0.12, 0.88], arm, pitch=60, tag=kind + '-look')
        best = None
        for cam in ('cam_%s_wrist' % arm, 'cam_head'):
            t = loc(prompt, cam)
            if side_ok(t, zhi) and (t.center_xyz[0] < 0) == (arm == L):
                best = t
                break
        home_arm(arm)
        if best is not None:

            say(kind, 'found by the', arm, 'look', f3(best.center_xyz), best.camera)
            return best
    return None

def grasp(arm, x, y, top, yaw, prompt, gz, kind, lift_to, opening=None, width_ok=(0.02, 0.105),
          yaw_prior=None, yaw_tol=35.0, refine=True, max_shift=0.04, need_wrist=False, accept=None):
    grip(arm, OPEN, opening)
    yaw = near_yaw(yaw, arm)
    r = mv_down([x, y, top + 0.075], arm, yaw=yaw, tag=kind + '-above')
    if r is None or (not r.reached and r.steps_used == 0):
        return None
    if refine:
        s = loc(prompt, 'cam_%s_wrist' % arm, target=(x,y))
        if s is not None:
            cx, cy = s.center_xyz[0], s.center_xyz[1]
            d = math.hypot(cx - x, cy - y)
            okpos = d < max_shift and (accept is None or accept(cx, cy))
            if okpos:
                x, y = cx, cy
                gy = s.grasp_yaw
                if gy is not None and (yaw_prior is None or ang_diff(gy, yaw_prior) <= yaw_tol):
                    yaw = gy
                say(kind, 'wrist', f3((cx, cy)), 'gy=%s' % (None if gy is None else round(gy, 1)),
                    'd=%.3f v=%d' % (d, s.views))
            else:
                say(kind, 'wrist reading rejected', f3((cx, cy)), 'd=%.3f' % d,
                    's=%s' % (None if s.score is None else round(s.score, 2)), s.note or '')
                if need_wrist:
                    return None
        else:
            say(kind, 'wrist: not found')
            if need_wrist:
                return None
    yaw = near_yaw(yaw, arm)
    r = mv([x, y, gz], arm, pitch=90, yaw=yaw, path='line', tag=kind + '-descend')
    if not r.reached and r.steps_used == 0:
        r = mv([x, y, gz], arm, pitch=90, yaw=yaw, path='auto', tag=kind + '-approach')
    if not r.reached and r.steps_used == 0:
        return None
    g = grip(arm, CLOSE)
    w = g.width_m if g.width_m is not None else 0.0
    if not g.holding or not (width_ok[0] <= w <= width_ok[1]):
        say(kind, 'grasp failed holding=%s w=%.3f' % (g.holding, w))
        grip(arm, OPEN)
        mv([x, y, top + 0.06], arm, gripper=OPEN, path='line', tag=kind + '-retreat')
        return None
    mv_down([x, y, lift_to], arm, gripper=CLOSE, path='line',
            floor=top + 0.012, tag=kind + '-lift')
    st = arm_state(arm)
    say(kind, 'grasped', f3((x, y, gz)), 'yaw=%.1f w=%.3f open=%.2f' % (yaw, w, st.gripper))
    return {'x': x, 'y': y, 'yaw': yaw, 'w': w, 'gz': gz}

def place(arm, x, y, gz, yaw, carry, kind, side_wp=None):
    gz += min(0.009, 0.05 * max(0.0, gz - TZ))
    yaw = near_yaw(yaw, arm)
    if side_wp is not None:
        wx, wy = side_wp
        mv_down([wx, wy, carry], arm, gripper=CLOSE, yaw=yaw, tag=kind + '-wp')
    mv_exact([x, y, carry], arm, gripper=CLOSE, yaw=yaw, path='auto', tag=kind + '-carry')
    r = mv_exact([x, y, gz], arm, gripper=CLOSE, yaw=yaw, path='line', tag=kind + '-lower')
    fin = r.final_xyz
    grip(arm, OPEN)
    mv_down([x, y, gz + 0.05], arm, gripper=OPEN, yaw=yaw, path='line',
            floor=gz + 0.012, tag=kind + '-up')
    say(kind, 'placed', f3(fin), 'target', f3((x, y, gz)), 'blocked' if r.blocked else '')
    return fin

def lift_clear(arm, z):
    st = arm_state(arm)
    x, y, zc = st.tcp_pos
    if zc < z:
        mv_down([x, y, z], arm, gripper=OPEN, path='line', floor=zc, tag='clear')

def step_aside(arm, dx):
    st = arm_state(arm)
    x, y, z = st.tcp_pos
    mv([x + dx, y, z], arm, gripper=OPEN, path='line', tag='aside')

placed = []
used = []
taken = []
PILLARS = {L: [], R: []}

def verify_blob(b):
    arm = L if b['x'] < 0 else R
    xy = (b['x'], b['y'])
    obj = loc('white block', 'cam_%s_wrist' % arm, target=xy)
    return obj is not None and math.dist(xy, obj.center_xyz[:2]) < 0.045

def survey_pillars():
    blobs = white_blobs()
    out = []
    for b in blobs:
        v = verify_blob(b) if b['area'] >= 150 else False
        b['ok'] = v
        out.append(b)
    for arm in (L, R):
        side = [b for b in out if (b['x'] < 0) == (arm == L)]
        side.sort(key=lambda b: (0 if b['ok'] is True else (1 if b['ok'] is None else 2), -b['area']))
        PILLARS[arm] = side
    say('pillars', [(round(b['x'], 3), round(b['y'], 3), b['area'], b['ok'], 'S' if b['split'] else '')
                    for b in out])

def next_pillars(side, target):
    cands = [c for c in PILLARS[side]
             if all(math.hypot(c['x'] - u[0], c['y'] - u[1]) > 0.03 for u in used)]
    cands.sort(key=lambda c: (0 if c['ok'] is True else (1 if c['ok'] is None else 2),
                              math.hypot(c['x'] - target[0], c['y'] - target[1]) if c['ok'] is True
                              else -c['area']))
    if len(cands) == 0:

        for b in white_blobs(exclude=placed + taken):
            if (b['x'] < 0) == (side == L) and verify_blob(b):
                b['ok'] = True
                cands.append(b)
        say('re-survey', side, [(round(c['x'], 3), round(c['y'], 3)) for c in cands])
    return cands

def move_pillar(arm, tx, ty, support_top, carry, tag):
    prior = 0.0
    retry = None
    for attempt in range(3):
        cands = [retry] if retry is not None else next_pillars(arm, (tx, ty))
        retry = None
        if not cands:
            say(tag, 'no pillar seen on the', arm)
            return False
        c = cands[0]
        used.append((c['x'], c['y']))

        if c['ok'] is True:
            shift = 0.02 if c.get('split') else 0.04
        else:
            shift = 0.075

        def acc(px, py, _arm=arm):

            if (px < 0) != (_arm == L) or not (TABLE_X[0] <= px <= TABLE_X[1] and TABLE_Y[0] <= py <= TABLE_Y[1]):
                return False
            if any(math.hypot(px - u[0], py - u[1]) < 0.05 for u in placed):
                return False
            return all(math.hypot(px - u[0], py - u[1]) > 0.025 for u in taken)
        g = grasp(arm, c['x'], c['y'], TZ + HP, prior, 'white block', TZ + HP - 0.016, tag, carry,
                  opening=0.8, width_ok=(0.03, 0.072), yaw_prior=None,
                  need_wrist=(c['ok'] is not True), max_shift=shift, accept=acc)
        if g is None:
            if c['ok'] and attempt < 2:
                home_arm(arm)
                nearby = [b for b in white_blobs(exclude=placed + taken)
                          if acc(b['x'], b['y']) and math.hypot(b['x']-c['x'], b['y']-c['y']) < 0.10
                          and verify_blob(b)]
                if nearby:
                    retry = min(nearby, key=lambda b: math.hypot(b['x']-c['x'], b['y']-c['y']))
                    retry['ok'] = True
            continue
        taken.append((g['x'], g['y']))

        others = [o for o in PILLARS[arm] if o is not c
                  and all(math.hypot(o['x'] - u[0], o['y'] - u[1]) > 0.03 for u in used)]
        if others:
            o = min(others, key=lambda o: math.hypot(o['x'] - g['x'], o['y'] - g['y']))
            if math.hypot(o['x'] - g['x'], o['y'] - g['y']) < 0.6 * math.hypot(c['x'] - g['x'], c['y'] - g['y']):
                used.remove((c['x'], c['y']))
                used.append((o['x'], o['y']))
                say(tag, 'grasp was the sibling candidate', f3((o['x'], o['y'])))

        pyaw = 0.0 if g['w'] < 0.05 else 90.0
        off = g['gz'] - TZ
        place(arm, tx, ty, support_top + off + 0.003, pyaw, carry, tag)
        placed.append((tx, ty))
        return True
    return False

def board_ok(s):
    return s is not None and TABLE_X[0] <= s.center_xyz[0] <= TABLE_X[1] and TABLE_Y[0] <= s.center_xyz[1] <= TABLE_Y[1] \
        and s.center_xyz[2] < TZ + 0.04 and (s.length_m or 0) >= 0.08

def find_boards():
    b0 = loc('long wooden board')
    b7 = loc('short wooden board')
    for s, k in ((b0, 'long'), (b7, 'short')):
        say('board', k, None if s is None else f3(s.center_xyz), None if s is None else
            'L=%.3f W=%.3f v=%d %s' % (s.length_m or 0, s.width_m or 0, s.views, s.note or ''))
    if board_ok(b0) and board_ok(b7) and math.dist(b0.center_xyz[:2], b7.center_xyz[:2]) > 0.04 \
            and (b0.length_m or 0) >= (b7.length_m or 0) - 0.01:
        BOARDS[:] = [(s.center_xyz[0], s.center_xyz[1], s.length_m or 0, s.width_m or 0) for s in (b0, b7)]
        return list(b0.center_xyz[:2]), list(b7.center_xyz[:2])

    pool = []
    for p in ('long wooden board', 'short wooden board', 'wooden board', 'wooden plank', 'long wooden plank',
              'short wooden plank', 'flat wooden board in the middle'):
        s = loc(p)
        if board_ok(s) and \
                all(math.dist(s.center_xyz[:2], q.center_xyz[:2]) > 0.04 for q in pool):
            pool.append(s)
    pool.sort(key=lambda s: -(s.length_m or 0))
    say('board pool', [(f3(s.center_xyz), round(s.length_m or 0, 3)) for s in pool])
    if len(pool) >= 2:
        BOARDS[:] = [(s.center_xyz[0], s.center_xyz[1], s.length_m or 0, s.width_m or 0) for s in pool[:2]]
        return list(pool[0].center_xyz[:2]), list(pool[1].center_xyz[:2])
    return None, None

def run():
    global TX, TY
    say('task:', robo.task)
    B0, B7 = find_boards()
    if B0 is None:
        say('ABORT: boards not found')
        return
    TX, TY = B0
    say('boards', f3(B0), f3(B7))
    long_grip, short_grip = [(0.6 * width, 1.4 * width) for _, _, _, width in BOARDS]
    PX1, PX2 = [length / 3 for _, _, length, _ in BOARDS]
    survey_pillars()
    plate = find_side_obj('brown rectangular wooden block', TZ + PT + 0.02, 'plate')
    roof = find_side_obj('green triangular block', TZ + RH + 0.02, 'roof')
    say('plate', None if plate is None else f3(plate.center_xyz), None if plate is None else plate.grasp_yaw,
        'roof', None if roof is None else f3(roof.center_xyz), None if roof is None else roof.grasp_yaw)

    g = grasp(L, B0[0], B0[1], TZ + BT, 90.0, 'long wooden board', TZ + BT - 0.003, 'park', TZ + BT + 0.06,
              opening=None, width_ok=long_grip, yaw_prior=90.0, yaw_tol=10.0, max_shift=0.03)
    P0 = [B7[0], B7[1]]
    if g is None:
        say('ABORT: long board not grasped')
        return
    TX, TY = g['x'], g['y']
    fin = place(L, B7[0], B7[1], TZ + BT + (g['gz'] - TZ) + 0.004, 90.0, TZ + BT + 0.06, 'park')
    P0 = [fin[0], fin[1]]
    lift_clear(L, 0.86)

    move_pillar(L, TX - PX1, TY, TZ, 0.86, 'base-L')
    home_arm(L)
    move_pillar(R, TX + PX1, TY, TZ, 0.86, 'base-R')

    top1 = TZ + HP
    g = grasp(R, P0[0], P0[1], TZ + 2 * BT, 90.0, 'long wooden board', TZ + 2 * BT - 0.003, 'board0',
              top1 + 0.06, opening=None, refine=False, width_ok=long_grip)
    if g is None:
        say('ABORT: long board not grasped from the park')
        return
    off = g['gz'] - (TZ + BT)
    place(R, TX, TY, top1 + off + 0.003, 90.0, top1 + off + 0.035, 'board0')
    lift_clear(R, 0.88)

    short = loc('short wooden board', target=B7)
    if board_ok(short):
        B7 = list(short.center_xyz[:2])
    axis = np.asarray(B7) - [TX, TY]
    distance = np.linalg.norm(axis)
    if distance > 0:
        staging = np.asarray(B7) + axis / distance * BOARDS[1][3]
        if TABLE_X[0] < staging[0] < TABLE_X[1] and TABLE_Y[0] < staging[1] < TABLE_Y[1]:
            parked = grasp(L, *B7, TZ + BT, 90.0, 'short wooden board',
                           TZ + BT - 0.003, 'stage-short', TZ + BT + 0.05,
                           width_ok=short_grip, refine=False)
            if parked:
                fin = place(L, *staging, parked['gz'] + 0.004, 90.0,
                            TZ + BT + 0.05, 'stage-short')
                B7 = list(fin[:2])
                home_arm(L)

    top2 = top1 + BT
    move_pillar(R, TX + PX2, TY, top2, 0.885, 'mid-R')
    home_arm(R)
    move_pillar(L, TX - PX2, TY, top2, 0.885, 'mid-L')

    top3 = top2 + HP
    g = grasp(L, B7[0], B7[1], TZ + BT, 90.0, 'short wooden board', TZ + BT - 0.003, 'board7',
              top3 + 0.05, opening=None, width_ok=short_grip, yaw_prior=90.0, yaw_tol=10.0, max_shift=0.03)
    if g is None:
        say('ABORT: short board not grasped')
        return
    off = g['gz'] - TZ
    fin = place(L, TX, TY, top3 + off + 0.003, 90.0, top3 + off + 0.03, 'board7')
    B7T = [fin[0], fin[1]]
    home_arm(L)

    top4 = top3 + BT
    P3 = [B7T[0], B7T[1]]
    if plate is None:
        plate = find_side_obj('brown rectangular wooden block', TZ + PT + 0.02, 'plate')
    if plate is None:
        say('ABORT: plate not found')
        return
    px, py = plate.center_xyz[0], plate.center_xyz[1]
    arm = L if px < 0 else R
    sgn = -1.0 if arm == L else 1.0
    gy = plate.grasp_yaw if plate.grasp_yaw is not None else 0.0
    if ang_diff(gy, 0.0) > 12:
        gy = 0.0
    carry = top4 + 0.017 + 0.02
    g = grasp(arm, px, py, TZ + PT, gy, 'brown rectangular wooden block', TZ + PT + 0.003, 'plate', carry,
              width_ok=(0.035, 0.105), yaw_prior=0.0, yaw_tol=15.0, max_shift=0.025)
    if g is None:

        home_arm(arm)
        p2 = find_side_obj('brown rectangular wooden block', TZ + PT + 0.02, 'plate')
        if p2 is not None:
            px, py = p2.center_xyz[0], p2.center_xyz[1]
            arm = L if px < 0 else R
            sgn = -1.0 if arm == L else 1.0
            say('plate retry at', f3(p2.center_xyz))
            g = grasp(arm, px, py, TZ + PT, gy, 'brown rectangular wooden block', TZ + PT + 0.003, 'plate2',
                      carry, width_ok=(0.035, 0.105), refine=False)
    if g is None:
        say('ABORT: plate not grasped')
        return
    pyaw = 90.0 if g['w'] < 0.075 else 0.0
    fin = place(arm, P3[0], P3[1], top4 + (g['gz'] - TZ) + 0.003, pyaw, carry, 'plate',
                side_wp=(TX + sgn * 0.14, TY))
    P3 = [fin[0], fin[1]]
    step_aside(arm, sgn * 0.10)
    home_arm(arm)

    top5 = top4 + PT
    if roof is None:
        roof = find_side_obj('green triangular block', TZ + RH + 0.02, 'roof')
    if roof is None:
        say('ABORT: roof not found')
        return
    rx, ry = roof.center_xyz[0], roof.center_xyz[1]
    arm = L if rx < 0 else R
    sgn = -1.0 if arm == L else 1.0
    gy = roof.grasp_yaw if roof.grasp_yaw is not None else 90.0
    if ang_diff(gy, 90.0) > 25:
        gy = 90.0
    carry = top5 + 0.021 + 0.012
    g = grasp(arm, rx, ry, TZ + RH, gy, 'green triangular block', TZ + 0.021, 'roof', carry,
              width_ok=(0.038, 0.06), yaw_prior=90.0, yaw_tol=25.0)
    if g is None:
        say('ABORT: roof not grasped')
        return
    place(arm, P3[0], P3[1], top5 + (g['gz'] - TZ) + 0.003, 90.0, carry, 'roof', side_wp=(TX + sgn * 0.14, TY))
    step_aside(arm, sgn * 0.10)

try:
    run()
except BaseException as e:
    say('EXC', repr(e)[:200])
try:
    grip(L, OPEN)
    grip(R, OPEN)
    home_arm(L)
    home_arm(R)
    h = robo.home('both')
    st = robo.state()
    say('end: grippers %.2f %.2f home %s' % (st.left.gripper, st.right.gripper, h.reached))
except BaseException as e:
    say('end:', repr(e)[:150])
