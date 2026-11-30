import math
import time
import numpy as np
import cv2

T_START = time.time()
TABLE_Z = PACK['table']
WALL_TOP = TABLE_Z + PACK['height']
WALL_OFF = PACK['width'] / 2
BOX_HW = WALL_OFF + 0.015  # routing clearance outside cardboard
BOX_IN = WALL_OFF - 0.003  # release margin inside rim
BOX_HL = PACK['flap_half_span'] + 0.015
OPEN, CLOSE, KEEP = robo.OPEN, robo.CLOSE, robo.KEEP
STEPS = [0]
LIMIT = [1300]
WIND = [0.0]
PAIR = [False]

def say(*a):
    print(*a)

def wrap(a):
    return (a + 180.0) % 360.0 - 180.0

def dirv(deg):
    return np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])

def arm_st(arm):
    return robo.state().arm(arm)

def mv(arm, xyz, pitch=None, yaw=None, grip=KEEP, path='line', roll=0.0, quiet=False):
    # Near vertical, Euler yaw and roll are individually ambiguous. Use the
    # observed physical finger axis when raising or translating a held object.
    if pitch == 90 and yaw is None and grip == CLOSE:
        yaw = fyaw(arm)
    xyz = [float(v) for v in xyz]
    try:
        m = robo.move_to(xyz, arm=arm, gripper=grip, pitch=pitch, yaw=yaw, roll=roll, path=path)
    except ValueError as e:
        say('  mv ValueError', e)
        return None
    STEPS[0] += m.steps_used
    if not m.reached and not quiet:
        say(f'  mv {arm[0]} ({xyz[0]:+.3f},{xyz[1]:+.3f},{xyz[2]:.3f}) p{pitch} y{yaw} {path}: d={m.dist_to_target_m:.3f} '
            f'o={m.orientation_error_deg:.0f} blk={int(m.blocked)} st={m.steps_used} ik={(m.ik_error or "")[:70]}')
    return m

def fyaw(arm):
    st = arm_st(arm)
    if st.pitch < 75:
        return st.yaw
    w, x, y, z = [float(v) for v in st.eef_quat]
    return math.degrees(math.atan2(-(1 - 2 * (x * x + z * z)), -(2 * (x * y - z * w))))

def ok(m):
    return m is not None and m.reached

def grip(arm, cmd, opening=None):
    g = robo.set_gripper(arm, cmd, opening=opening) if opening is not None else robo.set_gripper(arm, cmd)
    STEPS[0] += g.steps_used
    if g.step is not None:
        STEPS[0] = int(g.step)
    if g.step_limit:
        LIMIT[0] = int(g.step_limit)
    return g

def home(arm):
    h = robo.home(arm)
    STEPS[0] += h.steps_used
    if not h.reached:
        h = robo.home(arm)
        STEPS[0] += h.steps_used
    return h

def ee_frame(arm):
    st = arm_st(arm)
    w, x, y, z = st.eef_quat
    pose = np.eye(4)
    pose[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                    [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                    [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    pose[:3, 3] = st.eef_pos
    return pose

def tcp_pos(arm):
    pose = ee_frame(arm)
    return pose[:3, 3] + PACK['tcp'] * pose[:3, 0]

def cam(name):
    camera = PACK['cameras'][name]
    pose = (ee_frame('left' if name == 'cam_left_wrist' else 'right') @ camera['mount']
            if 'mount' in camera else np.array(camera['T']))
    return np.array(camera['K']), pose

def on_plane(K, E, rows, cols, z):
    rows = np.asarray(rows, float) + 0.5
    cols = np.asarray(cols, float) + 0.5
    d = np.stack([(cols - K[0, 2]) / K[0, 0], -(rows - K[1, 2]) / K[1, 1], -np.ones(len(rows))], 1) @ E[:3, :3].T
    s = (z - E[2, 3]) / d[:, 2]
    return E[:3, 3][None, :] + d * s[:, None]

def box_mask(im):
    im = im.astype(np.int32)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    return (r > 80) & (g * 100 > 66 * r) & (g - b > 25) & (r - g < 70) & (r - g > 5)

PROMPTS = {
    'car': ['toy car', 'car', 'model car'],
    'brush': ['electric toothbrush', 'toothbrush'],
    'hammer': ['hammer'],
    'shoe': ['shoe', 'sneaker'],
}
PARTS_WRIST = {
    'hammer': [('the head of the hammer', 1.0)],
    'brush': [('the bristles of the toothbrush', 1.0)],
    'shoe': [('the opening of the shoe', -1.0), ('the toe of the shoe', 1.0)],
    'car': [('the windshield of the toy car', 1.0), ('the front bumper of the toy car', 0.3),
            ('the headlights of the toy car', 0.3), ('the taillights of the toy car', -0.3),
            ('the rear window of the toy car', -0.3)],
}
PARTS_HEAD = {
    'hammer': [('the head of the hammer', 1.0)],
    'brush': [('the bristles of the toothbrush', 1.0)],
    'shoe': [('the toe of the shoe', 0.5)],
    'car': [],
}

def locate_cat(cat, camera, near=None, maxd=0.08):
    best = None
    for p in PROMPTS[cat]:
        try:
            s = robo.locate(p, camera=camera)
        except Exception:
            continue
        if not (s.found and s.center_xyz is not None and s.long_axis_deg is not None):
            continue
        if near is not None and math.hypot(s.center_xyz[0] - near[0], s.center_xyz[1] - near[1]) > maxd:
            continue
        if best is None or (s.score or 0) > (best.score or 0):
            best = s
        if (s.score or 0) > 0.85:
            break
    return best

def part_votes(cat, camera, cx, cy, ax, L, h, table, observed=None):
    K, E = cam(camera)
    u = dirv(ax)
    zc = TABLE_Z + 0.5 * h
    tot, txt = 0.0, []
    seen = {}
    for prompt, w in table[cat]:
        try:
            g = robo.segment(prompt, camera=camera)
        except Exception:
            continue
        if not g.found or g.centroid is None:
            continue
        p = on_plane(K, E, [g.centroid[0]], [g.centroid[1]], zc)[0]
        d = float(np.dot(p[:2] - np.array([cx, cy]), u))
        lat = float(abs(np.dot(p[:2] - np.array([cx, cy]), np.array([-u[1], u[0]]))))
        if abs(d) > 0.7 * L or lat > 0.08:
            txt.append(f'{prompt.split()[1][:5]}:far')
            continue
        if observed is not None and prompt=='the opening of the shoe' and g.score and g.score>.5:
            observed['visible_collar_distance']=abs(d)
        v = w * (g.score or 0.0) * max(-1.0, min(1.0, d / 0.02))
        if 'windshield' in prompt:
            WIND[0] = float(g.score or 0.0)
        seen[prompt.split()[1]] = (d, v)
        tot += v
        txt.append(f'{prompt.split()[1][:5]}:{d * 100:+.1f}/{g.score:.2f}')
    PAIR[0] = (cat == 'car' and 'windshield' in seen and 'rear' in seen and seen['windshield'][0] * seen['rear'][0] < 0
               and abs(seen['windshield'][0] - seen['rear'][0]) > 0.02)
    if cat == 'car' and 'windshield' in seen and 'rear' in seen and abs(seen['windshield'][0] - seen['rear'][0]) < 0.01:

        tot -= seen['windshield'][1] + seen['rear'][1]
        WIND[0] = 0.0
        txt.append('(wind=rear: dropped)')
    return tot, ' '.join(txt)

def j1_deg(arm, x, y):
    bx, by = BASES[arm]
    return math.degrees(math.atan2(bx - x, y - by))

def grasp_h(o):
    fraction = 0.55
    if o.get('low_grasp'):
        # A thin handle that slips on lift needs purchase farther below its
        # silhouette. The calibrated jaw/table clearance remains the lower bound.
        fraction = 0.38 if o['cat'] in ('car','hammer','brush') else 0.70
    min_clearance = PACK['tip_extension'] + 0.005  # table margin and IK tolerance
    height = float(np.clip(fraction * o['h'], min_clearance, 0.045))
    if o['cat']=='shoe':
        lower,upper=PACK['observed_shoe_height_bounds_m']
        # Lower the retry after a verified empty lift. A tall collar can
        # inflate even a multiview height, while the toe remains low.
        retries=min(2,o.get('low_grasp',0))
        tall = o['h']>2*upper
        initial=float(np.clip(.55*o['h'],min_clearance,(lower+upper)/2 if tall else upper))
        floor=min(initial,lower)
        height=max(floor,initial+(.5*retries)*(lower-upper))
    contact = PACK['observed_pickup_height_m'].get(o['cat'])
    if contact is not None:
        # Public grip logs measure contact height. A raised tool head or the
        # roof of a toy car can otherwise bias the silhouette height upward.
        extra = 0. if o['cat']=='hammer' or o.get('missed_handle') or o.get('low_grasp') else .004
        height = max(min_clearance,min(height,contact+extra))
    return height

def grasp_offset(o):
    if o['cat']=='shoe' and o.get('visible_collar_distance') and not o.get('low_grasp'):
        # During a long translation along the shoe, the centered pinch can
        # slide off its smooth upper. Move partway toward the visible collar.
        along = abs((-.28-o['y'])*dirv(o['front'])[1])
        if along > o['L']:
            return -.5*min(.30*o['L'],o['visible_collar_distance'])
    if o['cat']=='shoe' and o.get('low_grasp',0):
        # After a slip on the smooth upper, progress toward the detected
        # collar. Its distance is measured along this shoe's visible axis.
        collar=o.get('visible_collar_distance',.2*o['L'])
        step=min(1.,.5*o['low_grasp'])
        return -step*min(.30*o['L'],collar)
    return o['L'] * {'hammer': 0.12, 'brush': -0.16}.get(o['cat'], 0.0)

def lane_point(box, u, v):
    c = np.array([box['x'], box['y']])
    return c + u * dirv(box['axis'] - 90.0) + v * dirv(box['axis'])

def clear_of(p, others, r):
    return all(math.hypot(p[0] - q['x'], p[1] - q['y']) >= r for q in others)

def dark_offset(camname, o):
    K, E = cam(camname)
    im = robo.image(camname)
    rr, cc = np.mgrid[0:im.shape[0]:2, 0:im.shape[1]:2]
    P = on_plane(K, E, rr.ravel(), cc.ravel(), TABLE_Z + 0.5 * o['h'])
    u = dirv(o['ax'])
    n = np.array([-u[1], u[0]])
    d = P[:, :2] - np.array([o['x'], o['y']])
    along, across = d @ u, d @ n
    inside = (np.abs(along) < 0.5 * o['L']) & (np.abs(across) < 0.5 * max(o['W'], 0.04))
    mx = im[::2, ::2].reshape(-1, 3).max(1)
    dark = inside & (mx < 60)
    if inside.sum() < 200 or dark.sum() < 30:
        return 0.0, 0.0
    return float(along[dark].mean() / (0.5 * o['L'])), float(dark.sum() / inside.sum())

def landmark_ends(camname,key,height):
    mark=robo.segment(key,camera=camname)
    if not mark.found or mark.box is None or mark.centroid is None:
        return None
    a=np.asarray(mark.centroid[::-1],float)
    b=np.asarray(mark.box,float).reshape(2,2).sum(axis=0)-a
    pts=np.stack([a,b])
    K,E=cam(camname)
    return on_plane(K,E,pts[:,1],pts[:,0],height)[:,:2]

def landmark_sign(o,camname,key):
    ends=landmark_ends(camname,key,TABLE_Z+.5*o['h'])
    if ends is None:
        return None
    delta=ends[0]-ends[1]
    length=np.linalg.norm(delta)
    projection=float(delta @ dirv(o['ax']))
    if (abs(projection)>.65*length and .4*o['L']<length<1.6*o['L']
            and np.linalg.norm(ends.mean(axis=0)-[o['x'],o['y']])<.4*o['L']):
        return math.copysign(1.,projection)
    return None

def look_and_refine(o, arm):
    o.pop('front_camera',None)
    zt = max(o['top'], TABLE_Z + 0.03) + 0.10
    m = go(arm, [o['x'], o['y'] - 0.014, zt], pitch=60, yaw=0.0, grip=OPEN)
    if not ok(m):
        return False
    camname = 'cam_left_wrist' if arm == 'left' else 'cam_right_wrist'
    s = locate_cat(o['cat'], camname, near=(o['x'], o['y']), maxd=0.07)
    if s is not None:
        o['x'], o['y'] = s.center_xyz[0], s.center_xyz[1]
        if abs(wrap(2 * (s.long_axis_deg - o['ax']))) < 60 or o['L'] < 0.05 or s.views >= 2:
            o['ax'] = s.long_axis_deg
        if s.views >= 2 and s.height_m and 0.01 < s.height_m < 0.12:
            # A shoe's tall collar can dominate a close wrist silhouette.
            # Prefer the lower of two multi-view estimates for its first pinch.
            o['h'] = min(s.height_m, o['h']) if o['cat'] == 'shoe' and o.get('multiview') else s.height_m
            o['top'] = s.top_z
        o['L'] = max(o['L'], s.length_m or 0.0)
        if s.width_m:
            o['W'] = s.width_m
    WIND[0] = 0.0
    PAIR[0] = False
    v, txt = part_votes(o['cat'], camname, o['x'], o['y'], o['ax'], o['L'], o['h'], PARTS_WRIST, o)
    o['wind_score'] = WIND[0]
    o['wr_pair'] = PAIR[0]
    if o['cat'] == 'car':

        off, frac = dark_offset(camname, o)
        ws = o.get('wind_score', 0.0)
        txt += f' dark:{off:+.2f}/{frac:.2f}'
        pair = o.get('wr_pair', False)
        if not pair and (ws < .55 or abs(off) < .12 or abs(v) < .8):
            sign = landmark_sign(o,camname,'pack: identify car nose')
            if abs(off) > 0.05 and frac >= 0.12:
                v = -max(-1.0, min(1.0, off / 0.15))
                txt += ' (dark vote)'
            if sign is not None:
                v=sign
                txt += ' (Astra bumper order)'
    o['front_camera']=camname
    o['vote_w'] = v
    o['vote_txt_w'] = txt
    return True

def slant_pick(o,arm):
    # A high vertical hover may be out of reach between the arms. Keep the
    # closing axis across the handle and bring a verified grasp back upright.
    offset=grasp_offset(o)
    xy=np.array([o['x'],o['y']])+offset*dirv(o['front'])
    base=np.asarray(BASES[arm])
    inward=base-xy
    length=np.linalg.norm(inward)
    retreat=xy+inward*min(.12/max(length,.001),.5)
    hz=grasp_h(o)
    for pitch in (65,75):
        heading=o['ax']
        if dirv(heading) @ (xy-base) < 0:
            heading=wrap(heading+180)
        yaw=wrap(heading-90.)
        kw=dict(pitch=pitch,yaw=yaw)
        # The direct diagonal from home can cross a box already holding cargo.
        # Follow the same observed-box detour used by upright pickups.
        hover=go(arm,[*xy,TABLE_Z+hz+.055],grip=OPEN,**kw)
        if not ok(hover): continue
        down=mv(arm,[*xy,TABLE_Z+max(hz,.015)],grip=KEEP,quiet=True,**kw)
        if down is None or down.dist_to_target_m > .012:
            continue
        g=grip(arm,CLOSE)
        direction=ee_frame(arm)[:3,:3].T @ np.r_[dirv(o['front']),0.]
        if not g.holding:
            grip(arm,OPEN)
            continue
        if o['cat'] in ('hammer','brush','shoe'):
            # Slide toward the shoulder before lifting the slender handle.
            # At the far reach limit, a vertical lift sent the visible hammer
            # spinning out of the jaws. The table supports its weight here.
            o['oblique_contact'] = True
            back=mv(arm,[*retreat,TABLE_Z+hz+.018],grip=CLOSE,quiet=True,**kw)
            if not ok(back) or arm_st(arm).gripper < .035:
                return False
            raised=mv(arm,[*retreat,TABLE_Z+hz+.075],grip=CLOSE,quiet=True,**kw)
            if not ok(raised) or arm_st(arm).gripper < .035:
                return False
        else:
            raised=mv(arm,[*xy,TABLE_Z+hz+.065],grip=CLOSE,quiet=True,**kw)
            if not ok(raised) or arm_st(arm).gripper < .035:
                grip(arm,OPEN)
                continue
            back=mv(arm,[*retreat,TABLE_Z+hz+.075],grip=CLOSE,quiet=True,**kw)
            if not ok(back) or arm_st(arm).gripper < .035:
                break
        at=tcp_pos(arm)
        vertical=mv(arm,at,pitch=90,yaw=yaw,grip=CLOSE,quiet=True)
        if not ok(vertical) or arm_st(arm).gripper < .035:
            break
        o.update(held_off=offset,held_w=o['W'],held_open=arm_st(arm).gripper,front_in_gripper=direction)
        sync_front(o,arm)
        o.pop('oblique_contact',None)
        say('  oblique pickup',o['cat'],arm,pitch,'opening',round(o['held_open'],3))
        return True
    return False

def decide_front(o):
    v = o.get('vote_h', 0.0) + o.get('vote_w', 0.0)
    if abs(v)<.22 and o['cat'] in ('shoe','brush','hammer'):
        item='toothbrush' if o['cat']=='brush' else o['cat']
        sign=landmark_sign(o,o.get('front_camera','cam_head'),'pack: uncertain front '+item)
        if sign is not None:
            v=sign
            say('  RGB endpoint fallback',o['cat'])
    if abs(v) < .22 and 'front' in o:
        v = math.cos(math.radians(o['ax']-o['front']))
    o['front'] = o['ax'] if v >= 0 else wrap(o['ax'] + 180.0)
    say(f"FRONT {o['cat']} ax={o['ax']:+.0f} vote={v:+.2f} -> front={o['front']:+.0f} | head {o.get('vote_txt_h', '')} | wrist {o.get('vote_txt_w', '')}")

def find_objects():
    found = {}
    for cat in ['car', 'shoe', 'brush', 'hammer']:
        s = locate_cat(cat, 'cam_head')
        if s is not None and all(math.hypot(s.center_xyz[0] - q.center_xyz[0], s.center_xyz[1] - q.center_xyz[1]) > 0.04
                                 for q, _ in found.values()):
            found[cat] = (s, 'cam_head')
    missing = [c for c in ['car', 'shoe', 'brush', 'hammer'] if c not in found]
    if missing:
        say('head camera missed', missing)
        for arm, pose in (('left', [-0.30, -0.19, 1.00]), ('right', [0.30, -0.19, 1.00])):
            if not missing:
                break
            m = mv(arm, pose, pitch=60, yaw=0.0, grip=OPEN, path='auto')
            camname = 'cam_left_wrist' if arm == 'left' else 'cam_right_wrist'
            for cat in list(missing):
                s = locate_cat(cat, camname)
                if s is not None and all(math.hypot(s.center_xyz[0] - q.center_xyz[0], s.center_xyz[1] - q.center_xyz[1]) > 0.04
                                         for q, _ in found.values()):
                    found[cat] = (s, camname)
                    missing.remove(cat)
            home(arm)
    objs = []
    for cat in ['car', 'shoe', 'brush', 'hammer']:
        if cat not in found:
            # Thin tools can disappear against a dark mat in all three SAM
            # searches. Use the same one-per-episode visual fallback, then
            # refine the support-plane estimate from the wrist before grasp.
            if cat in ('brush','hammer'):
                item='toothbrush' if cat=='brush' else cat
                ends=landmark_ends('cam_head','pack: uncertain front '+item,TABLE_Z)
                if ends is not None:
                    center=ends.mean(axis=0)
                    delta=ends[0]-ends[1]
                    length=float(np.linalg.norm(delta))
                    separated=all(np.linalg.norm(center-np.asarray(det.center_xyz[:2]))>.04
                                  for det,camera in found.values())
                    if .035<length<.32 and separated and clear_of(center,objs,.035):
                        angle=math.degrees(math.atan2(delta[1],delta[0]))
                        axis=(angle+90.)%180.-90.
                        peers=[det for name,(det,_) in found.items() if name in ('brush','hammer')]
                        heights=[det.height_m for det in peers if det.height_m]
                        widths=[det.width_m for det in peers if det.width_m]
                        h=float(np.median(heights)) if heights else PACK['tip_extension']+.005
                        w=float(np.median(widths)) if widths else 2*h
                        objs.append(dict(cat=cat,x=center[0],y=center[1],ax=axis,L=length,
                                         W=w,h=h,top=TABLE_Z+h,multiview=False,
                                         vote_h=math.cos(math.radians(angle-axis)),
                                         vote_txt_h='paired RGB endpoints'))
                        say('OBJ recovered from RGB endpoints',cat,np.round(center,3))
                        continue
            say('OBJ', cat, 'not found')
            continue
        s, camname = found[cat]
        o = dict(cat=cat, multiview=s.views >= 2, x=s.center_xyz[0], y=s.center_xyz[1], ax=s.long_axis_deg, L=s.length_m or 0.1,
                 W=s.width_m or 0.03, h=s.height_m or 0.03, top=s.top_z or TABLE_Z + 0.03)
        if o['h'] < 0.012 or o['h'] > 0.12:
            o['h'] = 0.03
            o['top'] = TABLE_Z + o['h']
        if camname == 'cam_head':
            v, txt = part_votes(cat, 'cam_head', o['x'], o['y'], o['ax'], o['L'], o['h'], PARTS_HEAD)
            o['vote_h'], o['vote_txt_h'] = v, txt
        objs.append(o)
        say(f"OBJ {cat} ({o['x']:+.3f},{o['y']:+.3f}) ax={o['ax']:+.0f} L={o['L']:.3f} h={o['h']:.3f} v={s.views} sc={s.score:.2f} {camname}")
    return objs

def box_from_locate(sb):
    a = sb.long_axis_deg % 180.0
    if a > 90.0:
        a -= 180.0
    return dict(x=float(sb.center_xyz[0]), y=float(sb.center_xyz[1]), axis=180.0 + a, span=0.0)

def measure_box_all():
    sb = None
    try:
        sb = robo.locate('cardboard box')
    except Exception:
        pass
    have = sb is not None and sb.found and sb.center_xyz is not None and sb.long_axis_deg is not None
    if not have:
        return None
    b0 = box_from_locate(sb)
    say(f"BOX head locate ({b0['x']:+.3f},{b0['y']:+.3f}) ax={sb.long_axis_deg:+.0f} v={sb.views}")
    arm = 'right' if b0['x'] >= 0 else 'left'
    for z in (1.00, 0.97, 0.94):
        m = mv(arm, [b0['x'], b0['y'] - 0.014, z], pitch=60, yaw=0.0, grip=OPEN, path='auto', quiet=True)
        if ok(m):
            break
    if ok(m):
        camname = 'cam_left_wrist' if arm == 'left' else 'cam_right_wrist'
        try:
            sw = robo.locate('cardboard box', camera=camname)
        except Exception:
            sw = None
        if sw is not None and sw.found and sw.center_xyz is not None and sw.long_axis_deg is not None and \
                math.hypot(sw.center_xyz[0] - b0['x'], sw.center_xyz[1] - b0['y']) < 0.15:
            b1 = box_from_locate(sw)
            say(f"BOX wrist locate ({b1['x']:+.3f},{b1['y']:+.3f}) ax={sw.long_axis_deg:+.0f} v={sw.views} h={sw.height_m}")
            if abs(wrap(2 * (sw.long_axis_deg - sb.long_axis_deg))) > 40:
                b1['axis'] = b0['axis']
            b1['src'] = 'wrist'
            home(arm)
            return b1
    home(arm)
    b0['src'] = 'head'
    return b0

def to_pixel(K, E, P):
    Pc = (np.asarray(P, float) - E[:3, 3]) @ E[:3, :3]
    col = K[0, 2] + K[0, 0] * Pc[0] / -Pc[2] - 0.5
    row = K[1, 2] - K[1, 1] * Pc[1] / -Pc[2] - 0.5
    return row, col

def lowest_points(comp, K, E):
    cols = np.nonzero(comp.any(0))[0]
    if len(cols) < 20:
        return None
    low = np.array([np.nonzero(comp[:, c])[0].max() for c in cols])
    P = on_plane(K, E, low, cols, TABLE_Z)[:, :2]
    return P[np.argsort(P[:, 0])]

def fit3(P, min_span):
    if P is None or len(P) < 20:
        return None
    n = len(P)
    rng = np.random.default_rng(0)
    L = []
    for it in range(400):
        i, j = rng.choice(n, 2, replace=False)
        if abs(P[j, 0] - P[i, 0]) < 0.03:
            continue
        a = (P[j, 1] - P[i, 1]) / (P[j, 0] - P[i, 0])
        if not np.isfinite(a):
            continue
        b = P[i, 1] - a * P[i, 0]
        xs = P[np.abs(P[:, 1] - (a * P[:, 0] + b)) / math.sqrt(1 + a * a) < 0.004, 0]
        if len(xs) < 10:
            continue
        cut = np.nonzero(np.diff(xs) > 0.015)[0]
        st = np.r_[0, cut + 1]
        en = np.r_[cut, len(xs) - 1]
        k = int(np.argmax(xs[en] - xs[st]))
        L.append((float((xs[en[k]] - xs[st[k]]) * math.hypot(1, a)), a, b, float(xs[st[k]]), float(xs[en[k]])))
    if not L:
        return None
    def midy(t):
        return t[1] * 0.5 * (t[3] + t[4]) + t[2]
    pool = [t for t in L if 0.88 * PACK['length'] <= t[0] <= 1.15 * PACK['length']] or [t for t in L if min_span <= t[0] < 0.88 * PACK['length']]
    if not pool:
        return None
    ymin = min(midy(t) for t in pool)
    sp, a, b, x0, x1 = max([t for t in pool if midy(t) < ymin + 0.01], key=lambda t: t[0])
    m = (P[:, 0] >= x0) & (P[:, 0] <= x1) & (np.abs(P[:, 1] - (a * P[:, 0] + b)) < 0.004)
    if m.sum() >= 10:
        a, b = np.linalg.lstsq(np.c_[P[m, 0], np.ones(m.sum())], P[m, 1], rcond=None)[0]
    ang = math.degrees(math.atan(a))
    u = dirv(ang)
    nrm = np.array([-u[1], u[0]])
    p0 = np.array([x0, a * x0 + b])
    p1 = np.array([x1, a * x1 + b])
    span = float(np.linalg.norm(p1 - p0))
    mid = 0.5 * (p0 + p1)
    c = mid + WALL_OFF * nrm
    return dict(x=float(c[0]), y=float(c[1]), axis=wrap(ang + 180.0), span=span)

def box_from_rim(K, E, points):
    if points is not None:
        pixels = np.array(sorted(points), float)
        ends = on_plane(K, E, pixels[:, 1], pixels[:, 0], WALL_TOP)[:, :2]
        along = ends[1] - ends[0]
        span = float(np.linalg.norm(along))
        if 0.75 * PACK['length'] < span < 1.25 * PACK['length']:
            axis = along / span
            center = ends.mean(axis=0) + WALL_OFF * np.array([-axis[1], axis[0]])
            return dict(x=center[0], y=center[1], axis=wrap(math.degrees(math.atan2(axis[1], axis[0])) + 180),
                        span=span, how='astra', src='wall')

def edge_box(im, K, E, rect=None, prior=None):
    """Match the four rim segments and the two visible front wall corners in RGB."""
    gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines = lsd.detect(gray)[0]
    if lines is None:
        return None
    lines = lines.reshape(-1, 2, 2)
    length = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1)
    lines = lines[length > 14]
    if rect is not None:
        mid = lines.mean(axis=1)
        x0, y0, x1, y1 = rect
        lines = lines[(mid[:,0]>=x0-3)&(mid[:,0]<=x1+3)&(mid[:,1]>=y0-3)&(mid[:,1]<=y1+3)]
    if not len(lines):
        return None
    edges = np.zeros(gray.shape, np.uint8)
    for a,b in lines.round().astype(int):
        cv2.line(edges, tuple(a), tuple(b), 255, 1)
    dist = cv2.distanceTransform(255-edges, cv2.DIST_L2, 3)
    length = PACK['length']
    width = PACK['width']
    rows, cols = lines[:,:,1].ravel(), lines[:,:,0].ravel()
    tops = on_plane(K,E,rows,cols,WALL_TOP)[:,:2].reshape(-1,2,2)
    feet = on_plane(K,E,rows,cols,TABLE_Z)[:,:2].reshape(-1,2,2)
    candidates = []
    for pairs,z in ((tops,WALL_TOP),(feet,TABLE_Z)):
        for a,b in pairs:
            span=np.linalg.norm(b-a)
            if not 0.62*length < span < 1.22*length:
                continue
            axis=(b-a)/span
            # Use consistent left-to-right endpoints to label the near face.
            if axis[0]<0:
                axis=-axis
            normal=np.array([-axis[1],axis[0]])
            mid=(a+b)/2
            for side in ((1,-1) if z==WALL_TOP else (1,)):
                for shift in (0, (length-span)/2, -(length-span)/2):
                    candidates.append((mid+side*normal*width/2+shift*axis,axis,normal))
    if not candidates:
        return None
    ctr,ax,norm=np.transpose(np.asarray(candidates),(1,0,2))
    def project(xy, z):
        pts=np.concatenate([xy,np.full((*xy.shape[:-1],1),z)],axis=-1)
        pc=(pts-E[:3,3]) @ E[:3,:3]
        col=K[0,2]-K[0,0]*pc[...,0]/pc[...,2]-.5
        row=K[1,2]+K[1,1]*pc[...,1]/pc[...,2]-.5
        return np.stack([col,row],axis=-1)
    front=ctr-width/2*norm
    back=ctr+width/2*norm
    fl,fr=front-length/2*ax,front+length/2*ax
    bl,br=back-length/2*ax,back+length/2*ax
    FL,FR,BL,BR=[project(p,WALL_TOP) for p in (fl,fr,bl,br)]
    lf,rf=[project(p,TABLE_Z) for p in (fl,fr)]
    t=np.linspace(.05,.95,20)[None,:,None]
    def support(a,b):
        coords=np.rint(a[:,None,:]*(1-t)+b[:,None,:]*t).astype(int)
        x,y=coords[:,:,0],coords[:,:,1]
        valid=(x>=0)&(y>=0)&(x<im.shape[1])&(y<im.shape[0])
        d=dist[y.clip(0,im.shape[0]-1),x.clip(0,im.shape[1]-1)]
        return np.mean(valid*np.exp(-.5*(d/2.5)**2),axis=1)
    evidence=np.stack([support(a,b) for a,b in ((FL,FR),(BL,BR),(FL,BL),(FR,BR),(lf,rf),(lf,FL),(rf,FR))],axis=1)
    score=evidence @ np.array([.22,.17,.15,.15,.16,.075,.075])
    # The opposite ends carry flaps. Even when the near-square opening
    # admits a quarter-turn match, a visible raised end distinguishes its axis.
    tip_z = WALL_TOP + PACK['flap_rise']
    tip_extent = PACK['flap_half_span']
    end_scores=[]
    for side, foot_front, foot_back in ((-1,FL,BL),(1,FR,BR)):
        tip_front=project(front+side*tip_extent*ax,tip_z)
        tip_back=project(back+side*tip_extent*ax,tip_z)
        end_scores.append((support(tip_front,tip_back)+support(foot_front,tip_front)+support(foot_back,tip_back))/3)
    flap=np.maximum(*end_scores)
    score=.85*score+.15*flap
    if prior is not None:
        previous = np.deg2rad(prior['axis'])
        similarity = np.abs(ax @ np.array([np.cos(previous),np.sin(previous)]))
        displacement = np.linalg.norm(ctr - [prior['x'],prior['y']],axis=1)
        # Prefer the previous long edge when the almost-square opening has
        # two equally plausible axes. Box displacement still follows the RGB.
        score -= .33 * (1 - similarity) * np.exp(-.5*(displacement/.12)**2)
    i=int(np.argmax(score))
    if score[i]<.55 or np.count_nonzero(evidence[i]>.4)<4:
        return None
    return dict(x=float(ctr[i,0]), y=float(ctr[i,1]), axis=wrap(math.degrees(math.atan2(ax[i,1],ax[i,0]))+180), span=length, src='wall',how='edges',edge_score=float(score[i]))

def measure_box3(first=True):
    K, E = cam('cam_head')
    im = robo.image('cam_head')
    prior = None if first else BOXREF[0]
    try:
        sg = robo.segment('cardboard box')
    except Exception:
        sg = None
    region = sg.box if sg is not None and sg.found else None
    mask_xy = None
    if region is not None and sg.centroid is not None and (sg.score or 0.) > .6:
        r,c = sg.centroid
        mask_xy = on_plane(K,E,[r],[c],TABLE_Z+PACK['height']/2)[0,:2]
    def with_anchor(b):
        if mask_xy is not None:
            b['mask_xy'] = mask_xy.tolist()
        return b
    shifted = bool(mask_xy is not None and prior is not None and 'mask_xy' in prior
                   and np.linalg.norm(mask_xy - prior['mask_xy']) > .06)
    perimeter = edge_box(im, K, E, rect=region, prior=prior)
    if perimeter is not None and perimeter['edge_score'] >= 0.72:
        if first or BOXREF[0] is None or math.hypot(perimeter['x']-BOXREF[0]['x'], perimeter['y']-BOXREF[0]['y']) < 0.12:
            return with_anchor(perimeter)
    if first:
        edge = robo.segment('pack: initial rim', camera='cam_head')
        if edge.found and edge.centroid is not None and edge.box is not None:
            start = np.array(edge.centroid[::-1], float)
            end = np.array(edge.box).reshape(2, 2).sum(axis=0) - start
            marked = box_from_rim(K, E, [start.tolist(), end.tolist()])
            if marked:
                return with_anchor(marked)
    if sg is None and not first:
        try:
            sg = robo.segment('cardboard box')
        except Exception:
            pass
    rect = None
    if sg is not None and sg.found and sg.box is not None:
        c0, r0, c1, r1 = [float(v) for v in sg.box]
        rect = (max(0.0, c0), max(0.0, r0), min(639.0, c1), min(479.0, r1))
    hint = sg.centroid if (sg is not None and sg.found) else None

    def inside(b):
        if rect is None:
            return True
        r, c = to_pixel(K, E, [b['x'], b['y'], TABLE_Z + PACK['height'] / 2])
        return rect[0] - 10 <= c <= rect[2] + 10 and rect[1] - 10 <= r <= rect[3] + 10

    if rect is not None:
        confirmed = edge_box(im, K, E, rect, prior=prior)
        if confirmed is not None and inside(confirmed):
            confirmed['verified'] = confirmed['edge_score'] >= 0.64
            if confirmed['verified'] or not shifted:
                return with_anchor(confirmed)

    if not first and prior is not None and prior.get('how') in ('edges','astra','mask_shift'):
        # The contents can obscure several edges at once. Recheck the visible
        # rim once after the independent edge fits have stopped agreeing.
        edge = robo.segment('pack: remeasure shifted rim', camera='cam_head')
        if edge.found and edge.centroid is not None and edge.box is not None:
            start = np.asarray(edge.centroid[::-1],float)
            end = np.asarray(edge.box).reshape(2,2).sum(axis=0) - start
            new = box_from_rim(K,E,[start.tolist(),end.tolist()])
            if new is not None:
                return with_anchor(new)
        if shifted:
            # Translate the last measured center by the observed mask motion.
            # This remains available when the model abstains or its call was used.
            xy = np.array([prior['x'],prior['y']]) + mask_xy - prior['mask_xy']
            return with_anchor(dict(prior,x=float(xy[0]),y=float(xy[1]),how='mask_shift',verified=True))

    def sane(b):
        if b is None or not inside(b):
            return False
        last = BOXREF[0]
        return first or last is None or last.get('how') != 'edges' or (math.hypot(b['x']-last['x'], b['y']-last['y']) < 0.035 and abs(wrap(2*(b['axis']-last['axis']))) < 65)

    m = cv2.morphologyEx(box_mask(im).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stt, cen = cv2.connectedComponentsWithStats(m, 8)
    best = None
    for i in range(1, n):
        a = stt[i, cv2.CC_STAT_AREA]
        if a < 7000 or a > 26000:
            continue
        d = 0.0 if hint is None else math.hypot(cen[i][1] - hint[0], cen[i][0] - hint[1])
        key = a - 20.0 * d
        if best is None or key > best[0]:
            best = (key, i)
    if best is not None:
        b = fit3(lowest_points(lab == best[1], K, E), 0.70 * PACK['length'])
        if sane(b):
            b['src'] = 'wall'
            b['how'] = 'colour'
            return b
        if b is not None:
            say(f"  colour fit rejected ({b['x']:+.3f},{b['y']:+.3f}) ax={b['axis']:+.0f} span={b['span']:.3f}")
    if not first and BOXREF[0] is not None and BOXREF[0].get('how') == 'astra':
        prev = BOXREF[0]
        if rect is not None and not inside(prev):
            edge = robo.segment('pack: remeasure shifted rim', camera='cam_head')
            if edge.found and edge.centroid is not None and edge.box is not None:
                start = np.array(edge.centroid[::-1], float)
                end = np.array(edge.box).reshape(2, 2).sum(axis=0) - start
                return box_from_rim(K, E, [start.tolist(), end.tolist()])
        return None
    if rect is not None and rect[2] - rect[0] > 20 and rect[3] - rect[1] > 20:
        x0, y0 = int(max(0, rect[0] - 4)), int(max(0, rect[1] - 4))
        x1, y1 = int(min(639, rect[2] + 4)), int(min(479, rect[3] + 4))
        mk = np.zeros(im.shape[:2], np.uint8)
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(np.ascontiguousarray(im[:, :, ::-1]), mk, (x0, y0, x1 - x0, y1 - y0), bgd, fgd, 5,
                        cv2.GC_INIT_WITH_RECT)
            fg = cv2.morphologyEx(((mk == 1) | (mk == 3)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n2, lab2, stt2, _ = cv2.connectedComponentsWithStats(fg, 8)
            if n2 >= 2:
                i2 = 1 + int(np.argmax(stt2[1:, cv2.CC_STAT_AREA]))
                b = fit3(lowest_points(lab2 == i2, K, E), 0.85 * PACK['length'])
                if sane(b):
                    b['src'] = 'wall'
                    b['how'] = 'cut'
                    return b
                if b is not None:
                    say(f"  cut fit rejected ({b['x']:+.3f},{b['y']:+.3f}) ax={b['axis']:+.0f} span={b['span']:.3f}")
        except Exception as e:
            say('  grabcut failed', repr(e)[:80])
    if not first:
        return None
    b = measure_box_all()
    if b is not None:
        b['how'] = 'locate'
    return b

BOXREF = [None]
LANE_U = {'shoe': 0.50, 'car': -0.15, 'hammer': -0.30, 'brush': -0.40}
U_FRONT = -BOX_HW - 0.06

def box_local(box, u, v):
    c = np.array([box['x'], box['y']])
    return c + u * dirv(box['axis'] - 90.0) + v * dirv(box['axis'])

def to_local(box, p):
    d = np.array([p[0] - box['x'], p[1] - box['y']])
    return float(d @ dirv(box['axis'] - 90.0)), float(d @ dirv(box['axis']))

def clearance(q, box):
    u, v = to_local(box, q)
    return math.hypot(max(abs(u) - BOX_HW, 0.0), max(abs(v) - BOX_HL, 0.0))

def seg_route_needed(p0, p1, box, margin):
    if box is None:
        return False
    cs = [clearance((1 - t) * np.array(p0[:2], float) + t * np.array(p1[:2], float), box) for t in np.linspace(0, 1, 21)]
    return min(cs) < margin and min(cs) < min(cs[0], cs[-1]) - 0.01

def seg_clear(p0, p1, box, margin):
    if box is None:
        return True
    for t in np.linspace(0.0, 1.0, 21):
        q = (1 - t) * np.array(p0[:2], float) + t * np.array(p1[:2], float)
        u, v = to_local(box, q)
        dx = max(abs(u) - BOX_HW, 0.0)
        dy = max(abs(v) - BOX_HL, 0.0)
        if math.hypot(dx, dy) < margin:
            return False
    return True

def corridor_y(box):
    if box is None:
        return -0.24
    ys = [box_local(box, -BOX_HW, v)[1] for v in (-BOX_HL, 0.0, BOX_HL)]
    return min(min(ys) - 0.10, -0.22)

def go(arm, xyz, pitch=None, yaw=None, roll=0.0, grip=KEEP, holding=False, into_box=False):
    box = BOXREF[0]
    p = tcp_pos(arm)
    legs = [list(xyz)]
    if box is not None and not into_box and seg_route_needed(p, xyz, box, 0.06):
        yc = corridor_y(box)
        z = max(p[2], xyz[2], 0.90)
        legs = []
        if p[1] > yc + 0.01:
            legs.append([p[0], yc, z])
        legs.append([xyz[0], yc, z])
        legs.append(list(xyz))
    m = None
    for k, w in enumerate(legs):
        last = k == len(legs) - 1
        m = mv(arm, w, pitch=pitch, yaw=yaw, grip=grip, path='line', roll=roll, quiet=True)
        if ok(m):
            continue
        if m is not None and m.steps_used > 0 and m.dist_to_target_m < 0.03 and not last:
            continue
        q = tcp_pos(arm)
        if (m is None or m.steps_used == 0) and not holding and seg_clear(q, w, box, 0.07):
            m = mv(arm, w, pitch=pitch, yaw=yaw, grip=grip, path='auto', roll=roll, quiet=True)
            if ok(m):
                continue
        say(f"  go {arm[0]} leg {k + 1}/{len(legs)} to ({w[0]:+.3f},{w[1]:+.3f},{w[2]:.3f}) failed: "
            f"{'none' if m is None else (m.ik_error or '')[:60]} d={'-' if m is None else round(m.dist_to_target_m, 3)}")
        return m
    return m

def other(arm):
    return 'left' if arm == 'right' else 'right'

def place_arm_for(box):
    return 'right' if box['x'] >= 0.0 else 'left'

def target_dev(box):
    dev = wrap(box['axis'] - 180.0)
    # The public instruction specifies front sides facing left. Limit the
    # adjustment for packing along a rim that has rotated during contact.
    dev = dev if box.get('src') == 'wall' else .5*dev
    return float(np.clip(dev,-15.,15.))

def pick(o, arm, prefer_s, retry=True):
    hz = grasp_h(o)
    off = grasp_offset(o)
    f = dirv(o['front'])
    gx, gy = o['x'] + off * f[0], o['y'] + off * f[1]
    yaw_g = wrap(o['front'] - 90.0) if prefer_s > 0 else wrap(o['front'] + 90.0)
    opening = 1.0 if o['cat'] in ('shoe', 'car') else 0.7
    box = BOXREF[0]
    if box and clearance([gx,gy],box) < .5*o['L']:
        o['near_flap'] = True
        jaw = PACK['aperture_fit']
        need = .5*o['W'] + .012
        opening = max(.70,float(np.interp(need,jaw['tip_radius_m'],jaw['openings'])))
        # Choose the equivalent grasp with the calibrated wrist-camera housing
        # farther from the box. The camera offset is observed in flange coordinates.
        mount = np.asarray(PACK['cameras']['cam_'+arm+'_wrist']['mount'])
        def camera_space(angle):
            xy = np.array([gx,gy]) + mount[2,3]*dirv(angle+90.) - mount[1,3]*dirv(angle)
            return clearance(xy,box)
        # A change smaller than the RGB calibration margin cannot establish
        # which wrist orientation is safer near a flap. Keep the nominal grip.
        if camera_space(wrap(yaw_g+180)) > camera_space(yaw_g) + jaw['margin_m']:
            yaw_g = wrap(yaw_g+180)
    grip(arm, OPEN, opening=opening)
    ztop = max(o['top'], TABLE_Z + 0.03) + 0.07
    m = go(arm, [gx, gy, ztop], pitch=90, yaw=yaw_g, grip=KEEP)
    if not ok(m) and m is not None and m.steps_used > 0 and m.dist_to_target_m < 0.015:
        say(f"  hover above {o['cat']} {m.dist_to_target_m:.3f} short: going on")
    elif not ok(m):
        say(f"  {arm} cannot get above {o['cat']} ({gx:+.3f},{gy:+.3f})")
        return False
    def yaw_err():
        e = abs(wrap(fyaw(arm) - yaw_g)) % 180.0
        return min(e, 180.0 - e)
    if yaw_err() > 8:
        say(f"  {arm} yaw {fyaw(arm):+.0f} vs asked {yaw_g:+.0f}: turning again")
        mv(arm, [gx, gy, ztop], pitch=90, yaw=yaw_g, grip=KEEP, path='line', quiet=True)
        if yaw_err() > 8:
            mv(arm, [gx, gy, ztop], pitch=90, yaw=wrap(yaw_g + 180.0), grip=KEEP, path='line', quiet=True)
        if yaw_err() > 8:
            say(f"  {arm} cannot take the grasp yaw")
            return False
    ycur = fyaw(arm)
    m = mv(arm, [gx, gy, TABLE_Z + hz], pitch=90, yaw=ycur, grip=KEEP, path='line')
    if m is None or m.dist_to_target_m > 0.02:
        say(f"  {arm} descent onto {o['cat']} stopped {0 if m is None else m.dist_to_target_m:.3f} short")
        mv(arm, [gx, gy, ztop], pitch=90, grip=KEEP, path='line', quiet=True)
        return False
    g = grip(arm, CLOSE)
    st = arm_st(arm)
    say(f"  grasp {o['cat']} {arm} at ({gx:+.3f},{gy:+.3f},{TABLE_Z + hz:.3f}) yaw={fyaw(arm):+.0f} (asked {yaw_g:+.0f}) "
        f"hold={g.holding} opening={st.gripper:.2f}")
    if not g.holding:
        o['missed_handle'] = True
        grip(arm, OPEN)
        mv(arm, [gx, gy, ztop], pitch=90, grip=OPEN, path='line', quiet=True)
        return False
    o['front_in_gripper'] = ee_frame(arm)[:3,:3].T @ np.r_[dirv(o['front']),0.]
    o['held_w'] = o['W']
    o['held_off'] = off
    mv(arm, [gx, gy, max(TABLE_Z + hz + 0.10, 0.88)], pitch=90, grip=CLOSE, path='line')
    op = arm_st(arm).gripper
    o['held_open'] = op
    if op < 0.045:

        say(f"  {o['cat']} slipped out on the lift (opening {op:.2f})")
        o['low_grasp'] = o.get('low_grasp', 0) + 1
        grip(arm, OPEN)
        if not retry:
            return False

        old = o['front']
        if look_and_refine(o, arm):
            o['front'] = o['ax'] if math.cos(math.radians(o['ax'] - old)) > 0 else wrap(o['ax'] + 180.0)
            say(f"  re-grasp {o['cat']} at ({o['x']:+.3f},{o['y']:+.3f}) ax={o['ax']:+.0f} front={o['front']:+.0f}")
            return pick(o, arm, prefer_s, retry=False)
        return False
    return True

def s_of(o, arm):
    y = fyaw(arm)
    return 1 if math.cos(math.radians(o['front'] - (y + 90.0))) > 0 else -1

def turn_to(o, arm, yaw_target):
    st = arm_st(arm)
    p = tcp_pos(arm)
    y0 = fyaw(arm)
    j6 = math.degrees(st.joints[5])
    delta = wrap(yaw_target - y0)
    if abs(j6 - delta) > 172:
        delta = delta - 360.0 if delta > 0 else delta + 360.0
    n = max(1, int(math.ceil(abs(delta) / 45.0)))
    for k in range(1, n + 1):
        mm = mv(arm, p, pitch=90, yaw=wrap(y0 + delta * k / n), grip=CLOSE, path='line')
        if not ok(mm):
            mm = mv(arm, p, pitch=90, yaw=wrap(y0 + delta * k / n), grip=CLOSE, path='auto')
            if not ok(mm):
                break
    yend = fyaw(arm)
    o['front'] = wrap(o['front'] + (yend - y0))
    say(f"  turned {o['cat']}: yaw {y0:+.0f}->{yend:+.0f} (want {wrap(yaw_target):+.0f}) j6 {j6:+.0f}->"
        f"{math.degrees(arm_st(arm).joints[5]):+.0f} front now {o['front']:+.0f}")
    return abs(wrap(yend - yaw_target)) < 8

def turn_spot(arm):
    p = tcp_pos(arm)
    if arm == 'right':
        return [min(0.30, max(0.05, p[0])), -0.28, 0.90]
    return [max(-0.30, min(-0.05, p[0])), -0.28, 0.90]

def low_off(o, tilt_deg):
    hz = grasp_h(o)
    w = max(o.get('held_w', 0.03), 0.012)
    if o['cat'] == 'hammer':
        w = max(o['W'], w)
    t = math.radians(tilt_deg)
    return hz * math.cos(t) + 0.5 * w * math.sin(t)

def tilt(o, arm, pitch, d, roll, where):
    m = mv(arm, where, pitch=pitch, yaw=d, roll=roll, grip=CLOSE, path='line')
    if not ok(m):
        m = mv(arm, where, pitch=pitch, yaw=d, roll=roll, grip=CLOSE, path='auto')
    return ok(m)

def carry_place(o, arm, box, F):
    # Keep the lower jaw and the lower edge of the cargo above the near wall.
    # The visible jaw radius is measured in the wrist camera at known openings.
    d = wrap(F - 180.)
    roll = -90. if s_of(o, arm) > 0 else 90.
    fdir = dirv(F)
    offset = o.get('held_off', 0.) * fdir
    near = box_local(box, U_FRONT, 0.) + offset
    lane = o.get('lane_m', 0.)
    jaw = PACK['aperture_fit']
    opening = min(1., arm_st(arm).gripper + .32)
    radius = np.interp(opening, jaw['openings'], jaw['tip_radius_m']) + jaw['margin_m']
    risky = o.get('near_flap') or box.get('disturbed')
    for pitch in ((60,45,75) if risky else (75,60,45)):
        rad = math.radians(pitch)
        extent = PACK['tip_extension'] * math.sin(rad) + radius * math.cos(rad)
        height = WALL_TOP + max(extent, low_off(o, 90-pitch)) + .009
        transit = height + (PACK['flap_rise']+.012 if risky else 0.)
        kw = dict(pitch=pitch, yaw=d, roll=roll)
        point = tcp_pos(arm)
        if not tilt(o, arm, pitch, d, roll, [point[0], min(near[1]-.04, -.25), max(.92, transit)]):
            continue
        if not ok(mv(arm, [*near, transit+.01], grip=CLOSE, quiet=True, **kw)):
            continue
        for u in (lane, .6*lane, 0.):
            dest = box_local(box, u, 0.) + offset
            move = mv(arm, [*dest, transit], grip=CLOSE, quiet=True, **kw)
            at = tcp_pos(arm)
            if move is None or np.linalg.norm(at[:2]-dest) > .009 or at[2] < transit-.004:
                if move and move.steps_used:
                    mv(arm, [*near, transit+.01], grip=CLOSE, quiet=True, **kw)
                continue
            if risky:
                lower = mv(arm,[*dest,height],grip=CLOSE,quiet=True,**kw)
                at = tcp_pos(arm)
                if lower is None or np.linalg.norm(at[:2]-dest) > .01 or at[2] > height+.015:
                    mv(arm,[*dest,transit],grip=CLOSE,quiet=True,**kw)
                    continue
            if arm_st(arm).gripper < .035:
                o['empty_carry'] = True
                say('  slipped before tilted release',o['cat'])
                return False
            grip(arm, OPEN, opening=opening)
            # Let the object separate before the wrist moves back over the wall.
            grip(arm, OPEN, opening=opening)
            mv(arm, [*dest,max(height+.035,transit)], grip=KEEP, quiet=True, **kw)
            retreat_z = max(transit+.01,tcp_pos(arm)[2])
            mv(arm, [*near,retreat_z], grip=KEEP, quiet=True, **kw)
            grip(arm, OPEN)
            say('  above-rim tilted release', o['cat'], pitch, np.round(at,3), round(opening,2))
            return True
    say('  no reachable above-rim release', o['cat'])
    return False

def transfer_spot(objs, o, box):
    best = None
    half = 0.5 * max(o.get('L', 0.15), 0.12) + 0.01
    for tx in (0.0, 0.04, -0.04, 0.08, -0.08):
        for ty in (-0.235, -0.26):
            axis = dirv(o['front'])
            seg = [(tx + d*axis[0], ty + d*axis[1]) for d in np.linspace(-half, half, 7)]
            clear = 1.0
            for q in objs:
                if q is o or q.get('done'):
                    continue
                rq = 0.5 * max(q.get('L', 0.12), 0.06)
                clear = min(clear, min(math.hypot(a - q['x'], b - q['y']) for a, b in seg) - rq)
            yb = corridor_y(box) + 0.10
            clear = min(clear, yb - max(y for x,y in seg) - .5*o['W'] - .01)
            key = clear - 0.2 * abs(tx) - 0.1 * abs(ty + 0.235)
            if best is None or key > best[0]:
                best = (key, (tx, ty), clear)
    say(f"  transfer spot ({best[1][0]:+.2f},{best[1][1]:+.3f}) clearance {best[2]:.3f}")
    return best[1]

def put_down(o, arm, t):
    hz = grasp_h(o)
    m = go(arm, [t[0], t[1], 0.88], pitch=90, grip=CLOSE, holding=True)
    if not ok(m):
        say('  transfer spot unreachable for', arm)
        return False
    mv(arm, [t[0], t[1], TABLE_Z + hz + 0.006], pitch=90, grip=CLOSE, path='line')
    grip(arm, OPEN)
    mv(arm, [t[0], t[1], TABLE_Z + hz + 0.09], pitch=90, grip=OPEN, path='line')
    return True

def take_over(o, arm, t, F, prefer_s):
    o['front'] = F
    o['ax'] = F if abs(F) <= 90 else wrap(F + 180.0)
    off = o.get('held_off', 0.0)
    fdir = dirv(F)
    o['x'], o['y'] = t[0] - off * fdir[0], t[1] - off * fdir[1]
    o['top'] = TABLE_Z + max(o['h'], 0.02)
    camname = 'cam_left_wrist' if arm == 'left' else 'cam_right_wrist'
    for attempt in range(2):
        yaw_look = wrap(o['front'] - 90.0) if prefer_s > 0 else wrap(o['front'] + 90.0)
        m = go(arm, [o['x'], o['y'], o['top'] + 0.09], pitch=90, yaw=yaw_look, grip=OPEN)
        if ok(m):
            s = locate_cat(o['cat'], camname, near=(o['x'], o['y']), maxd=0.08)
            if s is None and o['cat']=='shoe':
                # An unsupported shoe can slide when the first wrist opens.
                # Locate the whole shoe before repeating a blind central grasp.
                head = locate_cat('shoe','cam_head')
                if head is not None and (head.score or 0.) > .6:
                    gap = math.hypot(head.center_xyz[0]-o['x'],head.center_xyz[1]-o['y'])
                    if gap > o['L']:
                        o['empty_carry'] = True
                        return False
                    s = head
            if s is not None:
                o['x'], o['y'] = s.center_xyz[0], s.center_xyz[1]
                a = s.long_axis_deg
                if abs(wrap(2 * (a - o['ax']))) < 70:
                    o['ax'] = a
                    o['front'] = a if math.cos(math.radians(a - o['front'])) > 0 else wrap(a + 180.0)
                    say(f"  take-over sees {o['cat']} at ({o['x']:+.3f},{o['y']:+.3f}) ax={a:+.0f} front={o['front']:+.0f}")
                else:
                    o['ax'] = a
                    if s.length_m:
                        o['L'] = max(o['L'], s.length_m)
                    say(f"  take-over sees {o['cat']} turned: ax={a:+.0f}; looking again")
                    o['vote_h'], o['vote_txt_h'] = 0.0, ''
                    look_and_refine(o, arm)
                    decide_front(o)
        if pick(o, arm, prefer_s):
            return True
        home(arm)
    return False

def sync_front(o, arm):
    local = o.get('front_in_gripper')
    if local is not None:
        world = ee_frame(arm)[:3,:3] @ local
        if np.linalg.norm(world[:2]) > .7:
            o['front'] = wrap(math.degrees(math.atan2(world[1],world[0])))

def retain_box_motion(previous, observed):
    moved = math.hypot(observed['x']-previous['x'], observed['y']-previous['y'])
    rotation = abs(wrap(observed['axis']-previous['axis']))
    observed['disturbed'] = bool(previous.get('disturbed') or moved > .015 or rotation > 8)
    return observed

def refresh_before_entry(box):
    # A nearby pickup can nudge the box. A shifted segmentation centroid alone
    # is unreliable under arm occlusion. Require strong support from rim edges.
    K,E = cam('cam_head')
    est = edge_box(robo.image('cam_head'),K,E,prior=box)
    if est is None or est['edge_score'] < .77:
        return
    delta = np.array([est['x']-box['x'], est['y']-box['y']])
    if np.linalg.norm(delta) > PACK['width']*.65:
        return
    retain_box_motion(box,est)
    if 'mask_xy' in box:
        est['mask_xy'] = (np.asarray(box['mask_xy'])+delta).tolist()
    say('  pre-entry rim motion',np.round(delta,3),'angle',round(wrap(est['axis']-box['axis']),1))
    box.update(est)
    BOXREF[0] = box

def place_any(o, arm, box, F):
    if arm_st(arm).gripper < .035:
        o['empty_carry'] = True
        say('  object slipped before box entry',o['cat'])
        return False
    sync_front(o,arm)
    # Leave room for the whole observed silhouette at a modest yaw error.
    # The center allowance rounds up the historical rim reprojection error.
    margin = .5*(o['W'] + o['L']*math.sin(math.radians(15))) + .008
    limit = max(0., WALL_OFF-margin)
    o['lane_m'] = float(np.clip(o.get('lane_m',0.),-limit,limit))
    refresh_before_entry(box)
    F = wrap(180. + target_dev(box))
    delta = wrap(F - o['front'])
    if abs(delta) > 8:
        turn_to(o, arm, wrap(fyaw(arm) + delta))
        if arm_st(arm).gripper < .035:
            o['empty_carry'] = True
            say('  empty grasp after turn',o['cat'])
            return False
    if o['cat'] in ('brush','hammer'):
        # Projection of a flat handle alone misses the wrist and jaw. The
        # replay shows a loaded hammer moving the box 13 cm during entry.
        o['near_flap'] = True
    if o.get('near_flap') or box.get('disturbed'):
        return carry_place(o,arm,box,F)
    offset = o.get('held_off', 0.0) * dirv(F)
    near = box_local(box, U_FRONT, 0.) + offset
    lane = o.get('lane_m', BOX_IN * LANE_U[o['cat']])
    yaw = fyaw(arm)
    bulky = o['cat'] in ('car','shoe')
    cargo_extent = min(.5*o['L'],max(o['W'],o['h'])) if bulky else grasp_h(o)
    clear = WALL_TOP + max(PACK['tip_extension'],cargo_extent) + .012
    if o['cat']=='car':
        clear += PACK['flap_rise']
    release = WALL_TOP + PACK['tip_extension'] + .006
    approach = go(arm,[*near,clear],pitch=90,yaw=yaw,grip=CLOSE,holding=True,into_box=True)
    if ok(approach):
        for u in (lane, .6*lane, 0.):
            dest = box_local(box,u,0.) + offset
            move = mv(arm,[*dest,clear],pitch=90,yaw=yaw,grip=CLOSE)
            if not ok(move):
                continue
            mv(arm,[*dest,release],pitch=90,yaw=yaw,grip=CLOSE)
            at = tcp_pos(arm)
            if at[2] < WALL_TOP + PACK['tip_extension'] or np.linalg.norm(at[:2]-dest) > .012:
                continue
            held=arm_st(arm).gripper
            if held < .035:
                o['empty_carry'] = True
            grip(arm,OPEN)
            # Return over the near wall while the jaws are clear of both the
            # box and the object. Close them only after leaving the opening.
            grip(arm,OPEN)
            mv(arm,[*dest,max(clear,release+.035)],pitch=90,yaw=yaw,grip=OPEN)
            retreat_z = max(clear,tcp_pos(arm)[2])
            mv(arm,[*near,retreat_z],pitch=90,yaw=yaw,grip=OPEN)
            say('  rim release',o['cat'],'at',np.round(at,3),'opening before',round(held,3))
            return held >= .035
        mv(arm,[*near,clear],pitch=90,yaw=yaw,grip=CLOSE)
    if bulky:
        o['near_flap'] = True
    return carry_place(o,arm,box,F)

def handle(o, objs, box):
    F = wrap(180.0 + target_dev(box))
    pa = place_arm_for(box)
    side = 'left' if o['x'] < 0 else 'right'
    home(other(side))
    if not look_and_refine(o, side):
        say(f'  look from {side} failed')
    decide_front(o)
    pref = {'right': 1, 'left': -1}
    picked = None
    order = [side, other(side)]
    if o.pop('retry_from_box_arm',False):
        order = [pa, other(pa)]
    elif side != pa and np.linalg.norm(np.array([o['x'],o['y']])-BASES[pa]) < PACK['shoulder_span']:
        order = [pa, side]
    for attempt in range(2):
        for arm in order:
            home(other(arm))
            if pick(o, arm, pref[arm] if arm == pa else pref[arm]):
                picked = arm
                break
            home(arm)
        if picked or attempt == 1:
            break
        home('both')
        if o['cat'] in ('hammer','brush','car','shoe'):
            # Only after the ordinary grasps have failed. For a bulky shoe,
            # approach from the nearer shoulder before crossing the midline.
            first_oblique=side if o['cat']=='shoe' else pa
            for arm in (first_oblique,other(first_oblique)):
                if slant_pick(o,arm):
                    picked=arm
                    break
                grip(arm,OPEN)
                home(arm)
                if o.pop('oblique_contact',False):
                    # A slip after contact changes the scene. Reobserve before
                    # asking the other arm to approach an obsolete coordinate.
                    break
        if picked: break
        # Use fresh observed geometry after a miss; the item may have shifted.
        actual=locate_cat(o['cat'],'cam_head')
        if actual is None: break
        o.update(x=actual.center_xyz[0],y=actual.center_xyz[1],ax=actual.long_axis_deg)
        look_and_refine(o,side)
        decide_front(o)
    if not picked:
        say('  pick failed', o['cat'])
        home('both')
        return False

    p = tcp_pos(picked)
    mv(picked, [p[0], -0.28, 0.90], pitch=90, grip=CLOSE, path='line')
    spot = turn_spot(picked)
    go(picked, spot, pitch=90, grip=CLOSE, holding=True)
    sync_front(o,picked)
    if picked == pa:
        s = s_of(o, picked)
        d = wrap(F - 180.0)
        ypre = wrap(90.0 + d) if s > 0 else wrap(d - 90.0)

        ytarget = wrap(fyaw(picked) + wrap(F - o['front']))
        turn_to(o, picked, ytarget)
        say(f"  pre-tilt yaw {fyaw(picked):+.0f} (s={s:+d}, expected {ypre:+.0f})")
        placed = place_any(o, picked, box, F)
        home(picked)
        return placed

    # Preserve the grasping arm's current orientation through the handoff.
    # Align to the box once with the receiving arm in its own turning area.
    handoff_front = o['front']
    t = transfer_spot(objs, o, box)
    transferred = put_down(o, picked, t)
    if not transferred and o['cat']=='brush' and arm_st(picked).gripper >= .035:
        # At the turning point a flat handle can be aligned to a joint
        # configuration observed to cross the center of the table.
        current_yaw = fyaw(picked)
        if abs(current_yaw) > 60:
            turn_to(o,picked,math.copysign(60,current_yaw))
            sync_front(o,picked)
            handoff_front = o['front']
            t = transfer_spot(objs,o,box)
            if arm_st(picked).gripper >= .035:
                transferred = put_down(o,picked,t)
    if not transferred:
        p = tcp_pos(picked)
        mv(picked, [p[0], p[1], TABLE_Z + grasp_h(o) + 0.006], pitch=90, grip=CLOSE, path='line')
        grip(picked, OPEN)
        home(picked)
        return False
    home(picked)
    if not take_over(o, pa, t, handoff_front, pref[pa]):
        say('  take-over failed')
        home(pa)
        return False
    # After a shoe handoff, public head RGB shows the toe can hang below
    # the nominal grasp plane. Cross the wall at calibrated flap height.
    if o['cat'] == 'shoe':
        o['near_flap'] = True
    go(pa, turn_spot(pa), pitch=90, grip=CLOSE, holding=True)
    placed = place_any(o, pa, box, F)
    home(pa)
    return placed

def survey(box, objs):
    arm = place_arm_for(box)
    camname = 'cam_left_wrist' if arm == 'left' else 'cam_right_wrist'
    m = None
    for z in (1.02, 0.99, 0.96, 0.93):
        m = go(arm, [box['x'], box['y'] - 0.014, z], pitch=60, yaw=0.0, grip=OPEN)
        if ok(m):
            break
    if not ok(m):
        say('SURVEY unreachable')
        home(arm)
        return
    for o in objs:
        s = locate_cat(o['cat'], camname, near=(box['x'], box['y']), maxd=0.20)
        if s is None:
            say(f"SURVEY {o['cat']}: not seen")
            continue
        u, v = to_local(box, s.center_xyz[:2])
        ax = s.long_axis_deg
        rel = abs(wrap(2 * (ax - box['axis']))) / 2
        q = dict(o)
        q.update(x=s.center_xyz[0], y=s.center_xyz[1], ax=ax, L=s.length_m or o['L'], W=s.width_m or o['W'],
                 h=s.height_m or o['h'])
        vt, txt = part_votes(o['cat'], camname, q['x'], q['y'], ax, q['L'], q['h'], PARTS_WRIST)
        fr = ax if vt >= 0 else wrap(ax + 180)
        say(f"SURVEY {o['cat']}: u={u:+.3f} v={v:+.3f} ax={ax:+.0f} rel={rel:.0f} front={fr:+.0f} top={s.top_z} sc={s.score:.2f} | {txt}")
    home(arm)

REPAIR_MIN = 130
PARK = {'left': [-0.30, -0.207, 1.10], 'right': [0.30, -0.207, 1.10]}

def head_find(cat, parked):
    s = locate_cat(cat, 'cam_head')
    if s is None:
        return None
    x, y = s.center_xyz[0], s.center_xyz[1]
    if parked and min(math.hypot(x-p[0], y-p[1]) for p in PARK.values()) < 0.10 and (s.top_z or 0) > TABLE_Z + 0.15:
        return None
    return s

def repair_candidates(order, objs, box, parked, categories=('shoe','car','hammer','brush')):
    from dataclasses import replace
    out = []
    K,E = cam('cam_head')
    hull_points = []
    for u in (-WALL_OFF, WALL_OFF):
        for v in (-PACK['length']/2, PACK['length']/2):
            xy = box_local(box,u,v)
            for z in (TABLE_Z,WALL_TOP):
                r,c = to_pixel(K,E,[*xy,z])
                hull_points.append((c,r))
    silhouette = cv2.convexHull(np.asarray(hull_points,np.float32))
    cats_known = {o['cat']: o for o in objs}
    for cat in categories:
        o = cats_known.get(cat)
        if o is not None and o.get('rtries', 0) >= 2:
            continue
        s = head_find(cat, parked)
        if s is None:
            if o is None or not o.get('done'):
                say(f"REPAIR {cat}: not seen ({'parked' if parked else 'home'})")
            continue
        x, y = s.center_xyz[0], s.center_xyz[1]
        u, v = to_local(box, [x, y])
        done = o is not None and o.get('done')
        pad = 0.045 if done else 0.025
        margin_u, margin_v = WALL_OFF + pad, PACK['length'] / 2 + pad
        if s.centroid is not None:
            row,col = s.centroid
            # The whole box (from the floor to its rim) must miss the measured
            # image centroid before trying to recover an object from the table.
            if cv2.pointPolygonTest(silhouette,(float(col),float(row)),True) >= -5:
                continue
            height = o['h'] if o is not None else min(s.height_m or 0.03,0.07)
            z = TABLE_Z + height/2
            pos = on_plane(K,E,[row],[col],z)[0]
            s = replace(s,center_xyz=tuple(float(k) for k in pos))
            x,y = pos[:2]
            u,v = to_local(box,[x,y])
        elif abs(u) < margin_u and abs(v) < margin_v:
            continue
        if done and (s.score or 0) < 0.30:
            continue
        out.append((cat, s, u, v))
        say(f"REPAIR {cat}: at ({x:+.3f},{y:+.3f}) u={u:+.3f} v={v:+.3f} sc={s.score:.2f} done={bool(done)}")
    return out

def recover_unseen_tool(objs,box):
    for o in objs:
        if o['cat'] not in ('brush','hammer') or o.get('done') or not o.get('empty_carry') or o.get('queried_drop'):
            continue
        o['queried_drop']=True
        item='toothbrush' if o['cat']=='brush' else 'hammer'
        ends=landmark_ends('cam_head','pack: uncertain front '+item,TABLE_Z+.5*o['h'])
        if ends is None:
            continue
        xy=ends.mean(axis=0)
        delta=ends[0]-ends[1]
        length=float(np.linalg.norm(delta))
        if not .55*o['L']<length<1.6*o['L']:
            continue
        u,v=to_local(box,xy)
        if abs(u)<WALL_OFF+.025 and abs(v)<PACK['length']/2+.025:
            continue
        angle=math.degrees(math.atan2(delta[1],delta[0]))
        axis=(angle+90)%180-90
        o.update(x=xy[0],y=xy[1],L=length,ax=axis,front=angle,top=TABLE_Z+o['h'],
                 missed_handle=True,vote_h=math.cos(math.radians(axis-angle)),vote_txt_h='observed dropped tool')
        o.pop('vote_w',None)
        say('  recovered dropped tool endpoints',item,np.round(xy,3),'length',round(length,3))
        o['done']=handle(o,objs,box)
        home('both')
        return True
    return False

def repair(order, objs, box):
    for rnd in range(4):
        home('both')
        grip('left', OPEN)
        left = LIMIT[0] - STEPS[0]
        if left < REPAIR_MIN:
            say(f'REPAIR stop: {left} steps left')
            return
        cands = repair_candidates(order, objs, box, False)
        known = {o['cat'] for o in objs}
        missing = [c for c in ['shoe', 'car', 'hammer', 'brush']
                   if c not in [q[0] for q in cands] and not any(o['cat'] == c and o.get('done') for o in objs)]
        if not cands and missing and LIMIT[0] - STEPS[0] > REPAIR_MIN + 40:

            mv('left', PARK['left'], pitch=60, yaw=0.0, grip=OPEN, path='auto', quiet=True)
            mv('right', PARK['right'], pitch=60, yaw=0.0, grip=OPEN, path='auto', quiet=True)
            cands = repair_candidates(order, objs, box, True)
            home('both')
        if not cands and LIMIT[0]-STEPS[0]>REPAIR_MIN+40:
            if recover_unseen_tool(objs,box):
                continue
        if not cands:
            say(f'REPAIR round {rnd}: nothing to redo (steps {STEPS[0]}/{LIMIT[0]})')
            return

        pa = place_arm_for(box)
        cands.sort(key=lambda q: (0 if (q[1].center_xyz[0] > 0) == (pa == 'right') else 1))
        cat, s, u, v = cands[0]
        o = next((q for q in objs if q['cat'] == cat), None)
        if o is None:
            o = dict(cat=cat, x=0.0, y=0.0, ax=0.0, L=s.length_m or 0.1, W=s.width_m or 0.03,
                     h=s.height_m or 0.03)
            objs.append(o)
            order.append(o)
        o['rtries'] = o.get('rtries', 0) + 1
        x, y = s.center_xyz[0], s.center_xyz[1]
        o.update(x=x, y=y, ax=s.long_axis_deg, L=s.length_m or o['L'], W=s.width_m or o['W'])
        if s.height_m and 0.012 < s.height_m < 0.12:
            # A shoe's tall collar can dominate a close wrist silhouette.
            # Prefer the lower of two multi-view estimates for its first pinch.
            o['h'] = min(s.height_m, o['h']) if o['cat'] == 'shoe' and o.get('multiview') else s.height_m
            o['top'] = s.top_z or TABLE_Z + o['h']
        o.setdefault('top', TABLE_Z + o['h'])
        o.pop('vote_w', None)
        vt, txt = part_votes(o['cat'], 'cam_head', o['x'], o['y'], o['ax'], o['L'], o['h'], PARTS_HEAD)
        o['vote_h'], o['vote_txt_h'] = vt, txt
        say(f"== REPAIR {rnd} {cat} at ({x:+.3f},{y:+.3f}) (steps so far {STEPS[0]}/{LIMIT[0]})")
        try:
            o['done'] = handle(o, objs, box)
        except Exception as e:
            say('  error', repr(e)[:160])
        home('both')
        nb = measure_box3(first=False)
        if nb is not None and (nb.get('how') == 'astra' or nb.get('verified') or math.hypot(nb['x'] - box['x'], nb['y'] - box['y']) < (0.15 if nb.get('how') == 'colour' else 0.08)):
            box = retain_box_motion(box,nb)
            BOXREF[0] = box
        say(f"  repair {cat} -> done={o['done']} steps {STEPS[0]}")

def main():
    say('TASK', robo.task)
    box = measure_box3(first=True)
    if box is None:
        say('BOX not found')
        return
    BOXREF[0] = box
    say(f"BOX ({box['x']:+.3f},{box['y']:+.3f}) axis={box['axis']:.1f} span={box['span']:.3f} src={box['src']} how={box.get('how')}")
    objs = find_objects()
    order = [o for c in ['shoe', 'car', 'hammer', 'brush'] for o in objs if o['cat'] == c]
    # Assign the observed objects side-by-side across the visible interior.
    widths = [max(item['W'], 0.012) for item in order]
    usable = 2 * (BOX_IN - 0.012)  # keep centers clear of both walls when opening
    occupied = sum(widths)
    gap = max(0., (usable - occupied) / (len(widths) + 1))
    scale = min(1., usable / occupied) if occupied else 1.
    edge = usable / 2 - gap
    for item, width in zip(order, widths):
        item['lane_m'] = edge - scale * width / 2
        edge -= scale * width + gap
    # Keep the assigned lanes. If a wide shoe would be handed across a
    # parked car, pack the car first rather than releasing the shoe on it.
    if len(order)>=2 and order[0]['cat']=='shoe' and order[1]['cat']=='car':
        shoe,car=order[:2]
        pa=place_arm_for(box)
        shoe_arm='left' if shoe['x']<0 else 'right'
        if shoe_arm!=pa and np.linalg.norm(np.array([shoe['x'],shoe['y']])-BASES[pa])>=PACK['shoulder_span']:
            probe=dict(shoe,front=shoe['ax'])
            point=transfer_spot([q for q in objs if q is not shoe],probe,box)
            a,b=dirv(shoe['ax']),dirv(shoe['ax']+90)
            c,d=dirv(car['ax']),dirv(car['ax']+90)
            delta=np.asarray(point)-np.array([car['x'],car['y']])
            gap=max(abs(delta@v)-.5*(shoe['L']*abs(a@v)+shoe['W']*abs(b@v)+
                    car['L']*abs(c@v)+car['W']*abs(d@v)) for v in (a,b,c,d))
            if gap<PACK['aperture_fit']['margin_m']:
                order[0],order[1]=car,shoe
                say('  pack car before obstructed shoe handoff',round(gap,3))
    for o in order:
        if STEPS[0] > 1120:
            say('budget: stop before', o['cat'])
            break
        say(f"== {o['cat']} (steps so far {STEPS[0]}) place arm {place_arm_for(box)}")
        try:
            o['done'] = handle(o, objs, box)
        except Exception as e:
            say('  error', repr(e)[:160])
        home('both')
        nb = measure_box3(first=False)
        if nb is not None and (nb.get('how') == 'astra' or nb.get('verified') or math.hypot(nb['x'] - box['x'], nb['y'] - box['y']) < (0.15 if nb.get('how') == 'colour' else 0.08)):
            if math.hypot(nb['x'] - box['x'], nb['y'] - box['y']) > 0.005 or abs(wrap(nb['axis'] - box['axis'])) > 2:
                say(f"BOX now ({nb['x']:+.3f},{nb['y']:+.3f}) axis={nb['axis']:.1f} how={nb.get('how')}")
            box = retain_box_motion(box,nb)
            BOXREF[0] = box
        # A fully closed gripper after a loaded carry can mean a table drop.
        # Require a new visible mask outside the projected box before retrying.
        if o['cat']=='shoe' and not o.get('done') and o.pop('empty_carry', False) and LIMIT[0]-STEPS[0] > REPAIR_MIN:
            outside = repair_candidates(order,objs,box,False,(o['cat'],))
            if outside:
                _, seen, _, _ = outside[0]
                o.update(x=seen.center_xyz[0], y=seen.center_xyz[1], ax=seen.long_axis_deg)
                o['vote_h'], o['vote_txt_h'] = part_votes(o['cat'],'cam_head',o['x'],o['y'],o['ax'],o['L'],o['h'],PARTS_HEAD)
                o.pop('vote_w',None)
                o['retry_from_box_arm'] = True
                o['empty_shoe_carries']=o.get('empty_shoe_carries',0)+1
                o['low_grasp']=o.get('low_grasp',0)+1
                # The wide item has rotated during the slip. Its next approach
                # can use the observed axis directly from the placement arm.
                say('  visible table drop; retry',o['cat'],np.round([o['x'],o['y']],3))
                try:
                    o['done'] = handle(o,objs,box)
                except Exception as e:
                    say('  recovery error',repr(e)[:160])
                home('both')
                fresh=measure_box3(first=False)
                if fresh and (fresh.get('verified') or math.hypot(fresh['x']-box['x'],fresh['y']-box['y'])<.08):
                    box=retain_box_motion(box,fresh)
                    BOXREF[0]=box
    repair(order, objs, box)
    home('both')
    try:
        if STEPS[0] < LIMIT[0] - 60:
            survey(BOXREF[0] or box, objs)
    except Exception as e:
        say('survey error', repr(e)[:100])
    home('both')
    grip('left', OPEN)
    grip('right', OPEN)
    s = robo.state()
    say(f'END steps~{STEPS[0]} t={time.time() - T_START:.0f}s grip L{s.left.gripper:.2f} R{s.right.gripper:.2f}')

try:
    main()
except BaseException as e:
    print('STOPPED', repr(e)[:200])
