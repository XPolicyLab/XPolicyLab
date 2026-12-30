import math
import time

import cv2
import numpy as np

RES = .001
GX0, GX1 = -.55, .55
GY0, GY1 = -.40, .35
Z_FREE, Z_MAT = FIT['free'], FIT['mat']
MAT_X, MAT_Y = [], []
ANGLES = tuple(range(-90, 91, 3))

def unpack(data):
    out = {}
    for d, (hx, dy, dx) in data.items():
        b = np.unpackbits(np.frombuffer(bytes.fromhex(hx), np.uint8))[:6400].reshape(80, 80).astype(np.float32)
        out[d] = (b, (dy, dx))
    return out

TMPL = {"W": unpack({int(k):v for k,v in FIT['W'].items()}), "H": unpack({int(k):v for k,v in FIT['H'].items()})}
PREP = {}

def project(K, E, P):
    R = E[:3, :3]
    t = E[:3, 3]
    loc = (P - t) @ R
    d = -loc[:, 2]
    ds = np.where(np.abs(d) > 1e-9, d, 1e-9)
    col = K[0][0] * loc[:, 0] / ds + K[0][2]
    row = -K[1][1] * loc[:, 1] / ds + K[1][2]
    return row, col, d

def rectify(img, K, E, z):
    xs = np.arange(GX0, GX1 + 1e-9, RES)
    ys = np.arange(GY1, GY0 - 1e-9, -RES)
    X, Y = np.meshgrid(xs, ys)
    P = np.stack([X.ravel(), Y.ravel(), np.full(X.size, z)], -1)
    r, c, d = project(K, np.asarray(E, float), P)
    mr = r.reshape(X.shape).astype(np.float32)
    mc = c.reshape(X.shape).astype(np.float32)
    bad = d.reshape(X.shape) <= 0
    mr[bad] = -10
    mc[bad] = -10
    out = cv2.remap(img, mc, mr, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = (mr >= 1) & (mr <= img.shape[0] - 2) & (mc >= 1) & (mc <= img.shape[1] - 2)
    return out, valid

def g2xy(r, c):
    return GX0 + c * RES, GY1 - r * RES

def xy2g(x, y):
    return (GY1 - y) / RES, (x - GX0) / RES

def colour_masks(rect):
    h = cv2.cvtColor(rect, cv2.COLOR_RGB2HSV_FULL).astype(np.float32)
    H, S, V = h[..., 0] * (360.0 / 256.0), h[..., 1] / 255.0, h[..., 2] / 255.0
    blue = (H > 195) & (H < 265) & (S > 0.35) & (V > 0.18)
    yellow = (H > 38) & (H < 75) & (S > 0.45) & (V > 0.45)
    red = ((H < 28) | (H > 345)) & (S > 0.52) & (V > 0.66)
    gray = (S < 0.25) & (V > 0.12) & (V < 0.62)
    white = (S < 0.22) & (V > 0.62)
    pad = (H > 18) & (H < 48) & (S > 0.12) & (S < 0.5) & (V > 0.55)
    dark = (V < 0.12).astype(np.uint8)

    n, lab, st, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    big = np.zeros(dark.shape, bool)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 400:
            big |= lab == i
    return dict(blue=blue, yellow=yellow, red=red, gray=gray, white=white, pad=pad, dark=big)

def crop(m, cr, cc, half):
    r0, c0 = int(round(cr)) - half, int(round(cc)) - half
    out = np.zeros((2 * half, 2 * half), np.float32)
    H, W = m.shape
    a0, b0 = max(0, r0), max(0, c0)
    a1, b1 = min(H, r0 + 2 * half), min(W, c0 + 2 * half)
    if a1 > a0 and b1 > b0:
        out[a0 - r0:a1 - r0, b0 - c0:b1 - c0] = m[a0:a1, b0:b1]
    return out

def rot(img, deg):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D(((w - 1) / 2.0, (h - 1) / 2.0), deg, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)

def prepared(which):
    if which not in PREP:
        P = {}
        for d, (t, off) in TMPL[which].items():
            for a in ANGLES:
                P[(d, a)] = ((rot(t, a) > 0.5).astype(np.float32))[8:72, 8:72].copy()
        PREP[which] = P
    return PREP[which]

def match(blob80, which):
    b = (blob80 > 0.5).astype(np.float32)
    sb = float(b.sum())
    best = {}
    for (d, a), t in prepared(which).items():
        inter = cv2.matchTemplate(b, t, cv2.TM_CCORR)
        c = inter.shape[0] // 2
        reg = inter[c - 4:c + 5, c - 4:c + 5]
        iou = reg / (sb + float(t.sum()) - reg)
        k = int(np.argmax(iou))
        s = float(iou.flat[k])
        if d not in best or s > best[d][0]:
            best[d] = (s, a, k // 9 - 4, k % 9 - 4)
    return best

def digit_blobs(rect, valid, masks, which, min_area=200, max_area=3200):
    bad = cv2.dilate(((~valid) | masks["dark"]).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    out = []
    for hue in ("blue", "yellow", "red"):
        m = cv2.morphologyEx(masks[hue].astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            area = int(st[i, cv2.CC_STAT_AREA])
            x, y, w, h = (int(v) for v in st[i, :4])
            if area < min_area or area > max_area or max(w, h) > 70:
                continue
            comp = lab == i
            partial = bool((comp & bad).any()) or x <= 1 or y <= 1 or x + w >= lab.shape[1] - 1 or y + h >= lab.shape[0] - 1
            cr, cc = float(cen[i][1]), float(cen[i][0])
            sc = match(crop(comp.astype(np.float32), cr, cc, 40), which)
            ranked = sorted(sc.items(), key=lambda kv: -kv[1][0])
            d, (s, a, dr, dc) = ranked[0]
            off_r, off_c = TMPL[which][d][1]
            th = math.radians(a)
            orr = off_r * math.cos(th) - off_c * math.sin(th)
            occ = off_c * math.cos(th) + off_r * math.sin(th)
            ox, oy = g2xy(cr + dr + orr, cc + dc + occ)
            out.append(dict(x=ox, y=oy, area=area, partial=partial, src=which,
                            scores={k: v[0] for k, v in sc.items()}, angles={k: v[1] for k, v in sc.items()},
                            best=d, best_score=s, margin=s - ranked[1][1][0], yaw=float(a), colour=hue[0].upper()))
    return out

def classify_symbol(masks, cr, cc, R=26):
    W = masks["white"]
    r0, c0 = int(round(cr)), int(round(cc))
    if r0 - R < 0 or c0 - R < 0 or r0 + R > W.shape[0] or c0 + R > W.shape[1]:
        return None
    sub = W[r0 - R:r0 + R, c0 - R:c0 + R]
    yy, xx = np.mgrid[-R:R, -R:R]
    white = sub & ((yy ** 2 + xx ** 2) <= (R - 4) ** 2)
    m = cv2.morphologyEx(white.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    comps = sorted(((int(st[i, cv2.CC_STAT_AREA]), i) for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 6), reverse=True)
    if not comps:
        return None
    big = comps[0]
    ys, xs = np.nonzero(lab == big[1])
    w = int(xs.max() - xs.min() + 1)
    h = int(ys.max() - ys.min() + 1)
    by, bx = ys.mean(), xs.mean()
    bars = [c for c in comps if c[0] >= 0.5 * big[0]]
    if len(bars) >= 2:
        return "="
    dots = []
    for a, i in comps[1:]:
        if 0.06 * big[0] <= a < 0.5 * big[0]:
            cy, cx = cen[i][1], cen[i][0]
            if abs(cx - bx) < 8 and 5 < abs(cy - by) < 22:
                dots.append(i)
    if w > 2.2 * h:
        return "/" if dots else "-"
    dx = xs - bx
    dy = ys - by
    ratio = float(np.mean(np.minimum(np.abs(dx), np.abs(dy))) / (np.mean(np.maximum(np.abs(dx), np.abs(dy))) + 1e-6))
    return "*" if ratio > 0.45 else "+"

def find_discs(valid, masks, min_area=1200, max_area=4200):
    g = masks["gray"] & valid & ~masks["dark"]
    m = cv2.morphologyEx(g.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    m = np.zeros_like(m)
    cv2.drawContours(m, contours, -1, 1, thickness=-1)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        area = int(st[i, cv2.CC_STAT_AREA])
        x, y, w, h = (int(v) for v in st[i, :4])
        if area < min_area or area > max_area or not (40 <= w <= 75 and 40 <= h <= 75):
            continue
        if area / float(w * h) < 0.6:
            continue
        cr, cc = float(cen[i][1]), float(cen[i][0])
        X, Y = g2xy(cr, cc)
        out.append(dict(x=X, y=Y, symbol=classify_symbol(masks, cr, cc), area=area))
    return out

def camera(name):
    calibration = RIG[name]
    if name == 'cam_head':
        pose = np.array(calibration['T'])
    else:
        arm = robo.state().arm('left' if name == 'cam_left_wrist' else 'right')
        w, x, y, z = np.array(arm.eef_quat) / np.linalg.norm(arm.eef_quat)
        flange = np.eye(4)
        flange[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                           [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                           [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]]
        flange[:3, 3] = arm.eef_pos
        pose = flange @ np.array(calibration['mount'])
    return np.array(calibration['K']), pose


def visible_pads(mask, rect):
    # Select the collinear row of round, pale components in this view.
    clean = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    contours = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    circles = []
    for contour in contours:
        if len(contour) < 5:
            continue
        (cx,cy),(a,b),_ = cv2.fitEllipse(contour)
        area = cv2.contourArea(contour)
        if not 25 < min(a,b) <= max(a,b) < 145 or min(a,b)/max(a,b) < .75:
            continue
        if .8 < area/(math.pi*a*b/4) < 1.2:
            circles.append((cx,cy,(a+b)/4))
    # A thin wooden bridge can join neighboring contours. Vote on visible
    # circular edges and require most of the inner rim to be pale pad pixels.
    if circles:
        radii = [r for _,_,r in circles]
        radius = np.median(radii)
        gray = cv2.cvtColor(rect,cv2.COLOR_RGB2GRAY)
        arcs = cv2.HoughCircles(gray,cv2.HOUGH_GRADIENT,1.2,radius*1.5,
                                param1=70,param2=26,minRadius=max(8,int(.8*radius)),
                                maxRadius=int(1.2*radius))
        theta = np.linspace(0,2*np.pi,80,endpoint=False)
        for cx,cy,r in ([] if arcs is None else arcs[0]):
            u = np.rint(cx + .87*r*np.cos(theta)).astype(int)
            v = np.rint(cy + .87*r*np.sin(theta)).astype(int)
            if (u<0).any() or (v<0).any() or (u>=mask.shape[1]).any() or (v>=mask.shape[0]).any(): continue
            if mask[v,u].mean()>.53 and all(math.hypot(cx-x,cy-y)>radius for x,y,_ in circles):
                circles.append((cx,cy,r))
    if not circles:
        return []
    rows = [[q for q in circles if abs(q[1]-c[1]) < c[2]*.55 and .75 < q[2]/c[2] < 1.3] for c in circles]
    return [(*g2xy(y,x),r*RES) for x,y,r in sorted(max(rows,key=len))]

def analyse(img, K, E, which, want=("free", "mat")):
    res = dict(free=[], mat=[], discs=[], mdiscs=[], pads={})
    if "free" in want:
        rect, valid = rectify(img, K, E, Z_FREE)
        mk = colour_masks(rect)
        res["free"] = digit_blobs(rect, valid, mk, which)
        res["discs"] = find_discs(valid, mk)
    if "mat" in want:
        rect, valid = rectify(img, K, E, Z_MAT)
        mk = colour_masks(rect)
        res["mat"] = digit_blobs(rect, valid, mk, which)
        res["mdiscs"] = find_discs(valid, mk)
        res["mat_masks"] = (rect, valid, mk)
    return res

def joint_mat_digits(views, which="W"):
    if len(views) < 2:
        return []
    (r1, v1, m1), (r2, v2, m2) = views[:2]
    both = v1 & v2
    mk = dict(m1)
    for hue in ("blue", "yellow", "red"):
        mk[hue] = np.where(both, m1[hue] & m2[hue], m1[hue] | m2[hue])
    mk["dark"] = m1["dark"] | m2["dark"]
    return digit_blobs(r1, v1 | v2, mk, which)

STEPS = [0]
LOG = []

def say(*a):
    print(*a)

def spent(n):
    STEPS[0] += int(n or 0)

def left_budget():
    return 300 - STEPS[0]

def mv(xyz, arm, **kw):
    m = robo.move_to([float(v) for v in xyz], arm=arm, **kw)
    spent(m.steps_used)
    if not m.reached or m.note or m.ik_error or m.blocked:
        say("  move %s %s -> reached=%s final=%s err=%s note=%s blocked=%s steps=%d" % (
            arm, [round(float(v), 3) for v in xyz], m.reached, [round(v, 3) for v in m.final_xyz],
            m.ik_error, (m.note or "")[:60], m.blocked, m.steps_used))
    return m

def grip(arm, cmd, opening=None):
    g = robo.set_gripper(arm, cmd, opening=opening) if opening is not None else robo.set_gripper(arm, cmd)
    spent(g.steps_used)
    return g

def home(arm="both"):
    for _ in range(3):
        h = robo.home(arm)
        spent(h.steps_used)
        if h.reached:
            return h
    return h

def other(arm):
    return "left" if arm == "right" else "right"

def calc(a, op, b):
    if op == "+":
        return a + b
    if op == "-":
        return a - b if a - b >= 0 else None
    if op == "*":
        return a * b
    if op == "/":
        return a // b if b != 0 and a % b == 0 else None
    return None

def acceptable(eq, has5, missing):
    space = ["+", "-", "*", "/"] if missing == 1 else list(range(10))
    out = []
    for v in space:
        e = dict(eq)
        e[missing] = v
        if e.get(1) not in ("+", "-", "*", "/") or any(type(e.get(k)) is not int for k in ((0,2,4,5) if has5 else (0,2,4))):
            continue
        pred = calc(e[0], e[1], e[2])
        if pred is None:
            continue
        ans = e[4] * 10 + e[5] if has5 else e[4]
        if pred == ans:
            out.append(v)
    return out

def x_reach_right(y):
    pts = [(-0.30, -0.15), (-0.15, -0.10), (0.0, 0.10)]
    if y <= pts[0][0]:
        return pts[0][1]
    for (y0, x0), (y1, x1) in zip(pts, pts[1:]):
        if y <= y1:
            return x0 + (x1 - x0) * (y - y0) / (y1 - y0)
    return pts[-1][1]

def reachable(arm, x, y, margin=0.03):
    if arm == "right":
        return x >= x_reach_right(y) + margin
    return -x >= x_reach_right(y) + margin

def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0

def finger_yaw(arm):
    w, x, y, z = robo.state().arm(arm).eef_quat
    jx = 2.0 * (x * y - w * z)
    jy = 1.0 - 2.0 * (x * x + z * z)
    return math.degrees(math.atan2(-jy, -jx))

def down(arm, xyz, yaw, pitch=90.0, **kw):
    return mv(xyz, arm, pitch=pitch, yaw=yaw, roll=0.0, **kw)

OVERVIEW = {"right": (0.24, -0.22, 1.11), "left": (-0.24, -0.22, 1.11)}
ALTS = {}
MIN_SCORE = {"W": 0.75, "H": 0.62}

def merge_free(dets, tol=0.02):
    def rank(d):
        return (d["src"] != "W", d["partial"], -d["best_score"])
    clusters = []
    for d in sorted(dets, key=rank):
        for c in clusters:
            if math.hypot(c[0]["x"] - d["x"], c[0]["y"] - d["y"]) < tol:
                c.append(d)
                break
        else:
            clusters.append([d])
    return clusters

def recover_operator_pad(geometry, discs):
    if len(geometry) not in (4, 5):
        return geometry
    gaps = np.diff([x for x, y, r in geometry])
    pitch = np.median(gaps)
    i = int(np.argmax(gaps))
    if not 1.5 * pitch < gaps[i] < 2.5 * pitch:
        return geometry
    a,b = geometry[i:i+2]
    mx,my = (a[0]+b[0])/2, (a[1]+b[1])/2
    seen = [(d["x"],d["y"]) for d in discs if d["symbol"] in ("+","-","*","/","=")
            and math.hypot(d["x"]-mx,d["y"]-my) < .25*pitch]
    if not seen:
        return geometry
    x,y = map(float,np.median(seen,axis=0))
    say("operator covers pad at", x,y)
    return geometry[:i+1] + [(x,y,(a[2]+b[2])/2)] + geometry[i+1:]

def read_scene():
    t0 = time.time()
    head = robo.image("cam_head", step=0)
    Kh, Eh = camera("cam_head")
    for arm in ("right", "left"):
        m = down(arm, OVERVIEW[arm], 0.0, pitch=60.0)
        say("overview %s reached=%s yaw=%.1f steps=%d" % (arm, m.reached, finger_yaw(arm), m.steps_used))
    views = []
    for arm in ("right", "left"):
        cam = "cam_%s_wrist" % arm
        K, E = camera(cam)
        views.append(("W", analyse(robo.image(cam), K, E, "W")))
    views.append(("H", analyse(head, Kh, Eh, "H")))
    free, matd, discs, mdiscs, pads = [], [], [], [], {}
    for src, r in views:
        free += [d for d in r["free"] if d["best_score"] >= MIN_SCORE[src]]
        discs += [dict(d, src=src) for d in r["discs"]]
        if src == "W":
            matd += r["mat"]
            mdiscs += r["mdiscs"]
    # Read the pad row from the head image. Match wrist contours back to
    # those detections to refine each center without completing missing slots.
    head_rect, head_valid = rectify(head, Kh, Eh, FIT['pad'])
    geometry = visible_pads(colour_masks(head_rect)['pad'] & head_valid,head_rect)
    geometry = recover_operator_pad(geometry, mdiscs + discs)
    if len(geometry) not in (5,6):
        raise ValueError('Cannot see a complete equation row: %s' % (geometry,))
    MAT_X[:] = [x for x,y,r in geometry]
    MAT_Y[:] = [y for x,y,r in geometry]
    pads = {i:1.0 for i in range(len(geometry))}
    wrist_pads = []
    for arm in ('right','left'):
        cam = 'cam_%s_wrist' % arm
        K,E = camera(cam)
        rect, valid = rectify(robo.image(cam), K,E,FIT['pad'])
        wrist_pads.extend(visible_pads(colour_masks(rect)['pad'] & valid,rect))
    for k,(x,y,radius) in enumerate(geometry):
        candidates = [(px,py) for px,py,r in wrist_pads if math.hypot(x-px,y-py)<radius*.45]
        if candidates:
            MAT_X[k], MAT_Y[k] = map(float,np.median(candidates,axis=0))
    say('pad observations',list(zip(MAT_X,MAT_Y)))
    content = {}
    ALTS.clear()
    for k, x in enumerate(MAT_X):
        on = [d for d in matd if math.hypot(d["x"] - x, d["y"] - MAT_Y[k]) < geometry[k][2]*.65 and d["best_score"] >= 0.6]
        whole = [d for d in on if not d["partial"]]
        on = whole or on
        on_d = [d for d in mdiscs if math.hypot(d["x"] - x, d["y"] - MAT_Y[k]) < geometry[k][2]*.65 and d["symbol"]]
        if on_d and (not on or k in (1, 3)):
            syms = [d["symbol"] for d in on_d]
            content[k] = max(set(syms), key=syms.count)
        elif on:
            votes = {}
            for d in on:
                for dg, s in d["scores"].items():
                    votes[dg] = votes.get(dg, 0.0) + s
            content[k] = max(votes, key=votes.get)
            ALTS[k] = sorted(((v / len(on), dg) for dg, v in votes.items()), reverse=True)
        else:
            content[k] = None

    has5 = (pads.get(5) or 0.0) > 0.25
    free = [d for d in free if not (any(math.hypot(d["x"]-x,d["y"]-y)<r for x,y,r in geometry))]
    clusters = merge_free(free)
    spare = [d for d in discs if all(math.hypot(d["x"]-x,d["y"]-y)>r for x,y,r in geometry) and d["symbol"] in ("+", "-", "*", "/")]
    sp = []
    for d in sorted(spare, key=lambda d: d["src"] != "W"):
        if all(math.hypot(d["x"] - e["x"], d["y"] - e["y"]) > 0.03 for e in sp):
            sp.append(d)
    say("pads", {k: round(v, 2) for k, v in pads.items()}, "content", content, "t=%.1f" % (time.time() - t0))
    say("free", " ".join("%s%d:%.2f/%.2f@(%.3f,%.3f)y%.0f%s" % (c[0]["src"], c[0]["best"], c[0]["best_score"], c[0]["margin"],
                                                         c[0]["x"], c[0]["y"], c[0]["yaw"], "p" if c[0]["partial"] else "")
                         for c in clusters))
    say("spare", " ".join("%s@(%.3f,%.3f)" % (d["symbol"], d["x"], d["y"]) for d in sp))
    return content, pads, clusters, sp

APPROACH_Z = 0.86
GRASP_Z = FIT['disc_table'] + FIT['clearance']
CARRY_Z = 0.86
PLACE_Z = GRASP_Z + FIT['pad']-FIT['disc_table'] + .003

def look(arm, x, y, z=Z_FREE, near=0.035, discs=False):
    cam = "cam_%s_wrist" % arm
    K, E = camera(cam)
    r = analyse(robo.image(cam), K, E, "W", want=("free",) if z == Z_FREE else ("mat",))
    if discs:
        pool = r["discs"] if z == Z_FREE else r["mdiscs"]
    else:
        pool = [d for d in (r["free"] if z == Z_FREE else r["mat"]) if d["best_score"] >= 0.6]
    cands = [d for d in pool if math.hypot(d["x"] - x, d["y"] - y) < near]
    if not cands:
        return None
    return min(cands, key=lambda d: math.hypot(d["x"] - x, d["y"] - y))

def grasp_here(arm, x, y, yaw, pitch, z=GRASP_Z, contact=None):
    # Short final descent reduces tracking lag without lowering the collision surface.
    if contact is None:
        down(arm, [x, y, z + FIT['clearance']/2], yaw, pitch=pitch, path="line")
    m = down(arm, [x, y, z], yaw, pitch=pitch, path="line")
    if contact is None and m.final_xyz[2] > z + 0.002:
        m = down(arm, [x, y, z], yaw, pitch=pitch, path="line")
    g = grip(arm, robo.CLOSE)
    say("  grasp %s at (%.3f,%.3f,%.3f) fingers %.1f: holding=%s width=%s" % (arm, x, y, m.final_xyz[2], finger_yaw(arm), g.holding, g.width_m))
    if contact is not None:
        contact.append((float(m.final_xyz[2]), g.holding, g.width_m))
    if not g.holding:
        grip(arm, robo.OPEN)
        down(arm, [x, y, APPROACH_Z], yaw, pitch=pitch, path="line")
        return None

    down(arm, [x, y, CARRY_Z], finger_yaw(arm), pitch=pitch, path="line", gripper=robo.CLOSE)
    st = robo.state().arm(arm)
    if st.gripper < 0.02:
        say("  lost it on the lift")
        return None
    return st.gripper

RECOVERY_COUNT = [0]

def recovery_turn(arm, label, reason):
    budget = left_budget()
    if budget < 75 or RECOVERY_COUNT[0] >= 2:
        return None
    RECOVERY_COUNT[0] += 1
    action = yield ('EQUATION_GRIP_REVIEW', int(robo.state().step), arm, str(label), reason, budget)
    say("Astra recovery", reason, "action", action, "remaining", left_budget())
    return action

AXIS = {2: 90.0}

def pick_digit(arm, d, val, accept, pitch=90.0, long_side=False):
    turn = AXIS.get(val, 0.0) if pitch >= 89 else 0.0
    if long_side and pitch >= 89:
        turn = 90.0
    x, y, yaw = d["x"], d["y"], d["angles"][val] + turn
    grip(arm, robo.OPEN, opening=0.7)
    m = down(arm, [x, y, APPROACH_Z], yaw, pitch=pitch)
    if m.dist_to_target_m > 0.02:
        return "unreachable", yaw
    c = look(arm, x, y)
    if c is not None:
        best_acc = max(accept, key=lambda v: c["scores"][v])
        say("  close look: %d %.2f/%.2f yaw %.0f at (%.3f,%.3f) %s; %d scores %.2f" % (
            c["best"], c["best_score"], c["margin"], c["yaw"], c["x"], c["y"], "p" if c["partial"] else "", best_acc, c["scores"][best_acc]))
        if c["best"] not in accept and c["scores"][c["best"]] - c["scores"][best_acc] > 0.05 and not c["partial"]:
            say("  not the digit wanted")
            return "wrong", yaw
        x, y, yaw = c["x"], c["y"], c["angles"][best_acc] + turn
        down(arm, [x, y, APPROACH_Z], yaw, pitch=pitch)
    if grasp_here(arm, x, y, yaw, pitch) is None:
        action = yield from recovery_turn(arm, val, "digit_grip")
        if action in (0,45,90):
            c = look(arm,x,y,near=.065)
            if c and c["best"] in accept:
                byaw = c["angles"][c["best"]]
                grip(arm,robo.OPEN)
                down(arm,[c["x"],c["y"],APPROACH_Z],byaw+turn+action,pitch=pitch)
                if grasp_here(arm,c["x"],c["y"],byaw+turn+action,pitch) is not None:
                    return "held", byaw
        return "missed", yaw - turn
    return "held", yaw - turn

def from_above(arm, x, y, yaw, pitch=90.0):
    m = down(arm, [x, y, APPROACH_Z + 0.04], yaw, pitch=pitch)
    if m.steps_used == 0 or m.dist_to_target_m > 0.02:
        return down(arm, [x, y, APPROACH_Z], yaw, pitch=pitch)
    m = down(arm, [x, y, APPROACH_Z], yaw, pitch=pitch, path="line")
    if m.dist_to_target_m > 0.02:
        m = down(arm, [x, y, APPROACH_Z], yaw, pitch=pitch)
    return m

def pick_disc(arm, x, y, yaw=90.0, near=0.035, above=False):
    grip(arm, robo.OPEN)
    if above:
        from_above(arm, x, y, yaw)
    else:
        down(arm, [x, y, APPROACH_Z], yaw)
    z = GRASP_Z
    for attempt in range(2):
        c = look(arm, x, y, discs=True, near=near)
        if c is not None:
            say("  close look disc %s at (%.3f,%.3f)" % (c["symbol"], c["x"], c["y"]))
            x, y = c["x"], c["y"]
            down(arm, [x, y, APPROACH_Z], yaw)
        elif attempt == 1:
            say("  no disc seen near (%.3f,%.3f)" % (x, y))
            return False
        contact = []
        if grasp_here(arm, x, y, yaw, 90.0, z=z, contact=contact) is not None:
            return True
        if left_budget() < 100:
            return False
        if attempt == 0 and contact and not contact[0][1]:
            # Recenter on RGB after the first empty closure.
            action = yield from recovery_turn(arm, "disc", "empty_transfer" if above else "empty_pick")
            if action == "stop":
                return False
            z -= min(0.001, max(0.0, contact[0][0] - z))
            yaw += action if action in (0,45,90) else 90
            down(arm,[x,y,APPROACH_Z],yaw)

        near = 0.06
    return False

def carry(arm, xyz, yaw, pitch=90.0):
    m = down(arm, xyz, yaw, pitch=pitch, gripper=robo.CLOSE, path="line")
    if m.steps_used == 0 or m.dist_to_target_m > 0.02:
        m = down(arm, xyz, yaw, pitch=pitch, gripper=robo.CLOSE)
    return m

def held(arm):
    return robo.state().arm(arm).gripper >= 0.02

def put_down(arm, x, y, yaw, pitch=90.0, z=PLACE_Z):
    m = carry(arm, [x, y, CARRY_Z], yaw, pitch=pitch)
    if m.dist_to_target_m > 0.02:
        say("  cannot carry there")
        return False
    if not held(arm):
        say("  dropped it on the way")
        return False
    down(arm, [x, y, z], yaw, pitch=pitch, gripper=robo.CLOSE, path="line")
    grip(arm, robo.OPEN)
    down(arm, [x, y, CARRY_Z], yaw, pitch=pitch, gripper=robo.OPEN, path="line")
    return True

def pad_arms(k):
    if k in (0, 1):
        return ["left"]
    if k in (4, 5):
        return ["right"]
    return ["right", "left"]

def check_and_fix(arm, k, val, pitch, is_disc):
    mx = MAT_X[k]
    state = "gone"
    for attempt in range(4):
        c = look(arm, mx, MAT_Y[k], z=Z_MAT, near=0.045, discs=is_disc)
        if c is None:
            say("  check: nothing seen on pad %d" % k)
            return "gone" if attempt == 0 else state
        err = math.hypot(c["x"] - mx, c["y"] - MAT_Y[k])
        yaw = 0.0 if is_disc else c["angles"].get(val, c["yaw"])
        say("  check pad %d: at (%.3f,%.3f) off %.1f mm yaw %.0f" % (k, c["x"], c["y"], err * 1000, yaw))
        state = "ok" if (err < 0.012 and abs(yaw) < 30) else "off"
        if (err < 0.009 and abs(yaw) < 25) or attempt == 3 or left_budget() < 55:
            return state

        fy = finger_yaw(arm)
        gy = yaw + (180.0 if abs(wrap180(fy - yaw)) > 90 else 0.0)
        if is_disc:
            gy = fy
        gz = GRASP_Z + FIT['pad'] - FIT['disc_table']
        grip(arm, robo.OPEN)
        m = down(arm, [c["x"], c["y"], CARRY_Z], gy, pitch=pitch)
        if m.dist_to_target_m > 0.02 or m.steps_used == 0:
            return "unreach" if state == "off" else state
        if m.dist_to_target_m > 0.006 and pitch < 89:

            down(arm, [mx, MAT_Y[k], CARRY_Z], gy, pitch=pitch)
            return "unreach" if state == "off" else state
        down(arm, [c["x"], c["y"], gz], gy, pitch=pitch, path="line")
        g = grip(arm, robo.CLOSE)
        if not g.holding:
            grip(arm, robo.OPEN)
            down(arm, [c["x"], c["y"], CARRY_Z], gy, pitch=pitch, path="line")
            return state
        fy = finger_yaw(arm)
        down(arm, [c["x"], c["y"], CARRY_Z], fy, pitch=pitch, gripper=robo.CLOSE, path="line")
        ty = wrap180(fy - yaw)
        target = np.array([mx,MAT_Y[k]])
        if attempt:
            # Apply part of the last observed release error after a repeated slip.
            delta = target - np.array([c["x"],c["y"]])
            target += delta * min(.65, FIT['clearance']/max(err,1e-6))
        down(arm, [*target,CARRY_Z], ty, pitch=pitch, gripper=robo.CLOSE, path="line")
        down(arm, [*target,gz], ty, pitch=pitch, gripper=robo.CLOSE, path="line")
        grip(arm, robo.OPEN)
        down(arm, [mx, MAT_Y[k], CARRY_Z], ty, pitch=pitch, gripper=robo.OPEN, path="line")
    return state

def mat_arm(k, bx):
    if k in (0, 1):
        return "left"
    if k in (4, 5):
        return "right"
    return "right" if bx >= 0 else "left"

def spot(objs, xr, yr):
    best = None
    for x in np.linspace(xr[0], xr[1], 9):
        for y in np.linspace(yr[0], yr[1], 9):
            dmin = min([math.hypot(x - ox, y - oy) - r for ox, oy, r in objs] + [1.0])
            # Prefer shared reach once there is room to set down the piece.
            overlap = -abs(x) - x_reach_right(y)
            dmin = min(dmin, overlap)
            if best is None or dmin > best[0]:
                best = (dmin, float(x), float(y))
    return best[1], best[2]

def finish():
    for arm in ("left", "right"):
        st = robo.state().arm(arm)
        if st.gripper < 0.85:
            grip(arm, robo.OPEN)
    for arm in ("left", "right"):
        st = robo.state().arm(arm)
        if st.tcp_pos[2] < 0.84:
            mv([st.tcp_pos[0], st.tcp_pos[1], 0.86], arm, path="line", gripper=robo.OPEN)
    h = home("both")
    say("home reached=%s err=%.3f steps total %d" % (h.reached, h.max_joint_error_rad, STEPS[0]))

def rescan(acc, discs=False):
    home("both")
    Kh, Eh = camera("cam_head")
    r = analyse(robo.image("cam_head"), Kh, Eh, "H")
    def on_pad(d):
        return min(math.hypot(d["x"] - x, d["y"] - y) for x,y in zip(MAT_X,MAT_Y)) < (0.03 if discs else 0.02)
    if discs:
        out = [d for d in r["discs"] + r["mdiscs"] if d["symbol"] in acc and not on_pad(d)]
        say("  rescan discs:", [(d["symbol"], round(d["x"], 3), round(d["y"], 3)) for d in out])
        return out
    out = []
    for d in r["free"] + r["mat"]:
        if on_pad(d):
            continue
        best_acc = max(acc, key=lambda v: d["scores"][v])
        if d["scores"][best_acc] >= 0.55:
            out.append((d["scores"][best_acc], d, best_acc))
    out.sort(key=lambda t: -t[0])
    say("  rescan:", [(round(s, 2), v, round(d["x"], 3), round(d["y"], 3)) for s, d, v in out[:4]])
    return out

def place_operator(acc, spare, objs):
    cands = sorted([d for d in spare if d["symbol"] in acc], key=lambda d: d["x"])
    say("operator candidates", [(d["symbol"], round(d["x"], 3), round(d["y"], 3)) for d in cands])
    tries = 0
    while cands and tries < 3:
        d = cands.pop(0)
        tries += 1
        if left_budget() < 80:
            return
        arm = "left" if d["x"] < 0 else "right"
        home(other(arm))
        if not (yield from pick_disc(arm, d["x"], d["y"])):
            home(arm)
            continue
        if arm == "right":
            busy = [(ox, oy, r) for ox, oy, r in objs if math.hypot(ox - d["x"], oy - d["y"]) > 0.02]
            hx, hy = spot(busy, (-0.10, -0.07), (-0.21, -0.14))
            say("  hand-over at (%.3f,%.3f)" % (hx, hy))
            if not put_down("right", hx, hy, finger_yaw("right"), z=GRASP_Z + 0.003):
                if held("right"):
                    hx, hy = -0.07, -0.17
                    if not put_down("right", hx, hy, finger_yaw("right"), z=GRASP_Z + 0.003):
                        return
            home("right")
            if not (yield from pick_disc("left", hx, hy, near=0.06, above=True)):
                if left_budget() < 80:
                    return
                cands = rescan(acc, discs=True)[:2]
                continue
        if not put_down("left", MAT_X[1], MAT_Y[1], finger_yaw("left")):
            cands = rescan(acc, discs=True)[:2]
            continue
        st = check_and_fix("left", 1, None, 90.0, True)
        if st != "gone":
            return
        cands = rescan(acc, discs=True)[:2]

def pick_and_hold(k, d, val, acc, objs):
    tarm = mat_arm(k, d["x"])
    if k == 2:
        parm = tarm if reachable(tarm, d["x"], d["y"]) else other(tarm)
        tarm = parm
    else:
        parm = tarm if reachable(tarm, d["x"], d["y"]) else other(tarm)
    pitch = 75.0 if (k == 2 and parm == tarm) else 90.0
    home(other(parm))
    ho = parm != tarm
    status, byaw = yield from pick_digit(parm, d, val, acc, pitch=pitch, long_side=(ho and val == 1))
    if status == "missed" and left_budget() > 110:

        c = look(parm, d["x"], d["y"], near=0.05)
        if c is not None:
            say("  retry the grasp")
            status, byaw = yield from pick_digit(parm, c, val, acc, pitch=pitch, long_side=(ho and val == 1))
    if status != "held":
        home(parm)
        return None, status
    fy = finger_yaw(parm)
    say("  holding %d: block yaw %.1f, fingers %.1f" % (val, byaw, fy))
    if parm != tarm:
        busy = [(ox, oy, r) for ox, oy, r in objs if math.hypot(ox - d["x"], oy - d["y"]) > 0.02]
        hx, hy = spot(busy, (-0.05, 0.05), (-0.22, -0.11))
        say("  hand-over at (%.3f,%.3f)" % (hx, hy))
        if not put_down(parm, hx, hy, wrap180(fy - byaw), z=GRASP_Z + 0.003):
            home(parm)
            return None, "dropped"
        home(parm)
        grip(tarm, robo.OPEN, opening=0.7)
        pitch = 75.0 if k == 2 else 90.0
        from_above(tarm, hx, hy, 0.0, pitch=pitch)
        c = look(tarm, hx, hy, near=0.05)
        if c is None:
            say("  lost the block at the hand-over point")
            return None, "dropped"
        status, byaw = yield from pick_digit(tarm, c, val, acc, pitch=pitch)
        if status == "missed" and left_budget() > 100:
            c = look(tarm, c["x"], c["y"], near=0.05)
            if c is not None:
                say("  retry the grasp")
                status, byaw = yield from pick_digit(tarm, c, val, acc, pitch=pitch)
        if status != "held":
            home(tarm)
            return None, "dropped"
    return (tarm, byaw, pitch), "held"

def place_digit(k, acc, clusters, objs):
    cands = []
    for c in clusters:
        d = c[0]
        best_acc = max(acc, key=lambda v: d["scores"][v])
        s = d["scores"][best_acc]
        conf = s - max(d["scores"][v] for v in range(10) if v not in acc) if len(acc) < 10 else 1.0
        cands.append((conf + (0.0 if d["src"] == "W" and not d["partial"] else -0.05), d, best_acc))
    cands.sort(key=lambda t: -t[0])
    say("digit candidates", [(round(cf, 3), b, round(d["x"], 3), round(d["y"], 3)) for cf, d, b in cands[:4]])
    queue = [(d, val) for conf, d, val in cands[:3]]
    rescans = 0
    while queue:
        if left_budget() < 90:
            return
        d, val = queue.pop(0)
        got, status = yield from pick_and_hold(k, d, val, acc, objs)
        if got is None:
            if status in ("dropped", "missed") and rescans < 2 and left_budget() > 100:
                rescans += 1
                new = rescan(acc)
                queue = [(e, v) for s, e, v in new[:2]] + queue
            continue
        tarm, byaw, pitch = got
        fy = finger_yaw(tarm)
        if not put_down(tarm, MAT_X[k], MAT_Y[k], wrap180(fy - byaw), pitch=pitch):
            st = "gone"
        else:
            st = check_and_fix(tarm, k, val, pitch, False)
            if st == "unreach" and k == 2 and left_budget() > 60:

                oarm = other(tarm)
                home(tarm)
                down(oarm, [MAT_X[k], MAT_Y[k], CARRY_Z], 0.0, pitch=pitch)
                check_and_fix(oarm, k, val, pitch, False)
                return
        if st != "gone":
            return
        if rescans >= 2 or left_budget() < 100:
            return
        rescans += 1
        new = rescan(acc)
        queue = [(e, v) for s, e, v in new[:2]] + queue

def run():
    say("task:", robo.task)
    content, pads, clusters, spare = read_scene()
    has5 = (pads.get(5) or 0.0) > 0.25
    need = [0, 1, 2, 4] + ([5] if has5 else [])
    missing = [k for k in need if content.get(k) is None]
    eq = {k: content.get(k) for k in need}
    say("equation", eq, "has5", has5, "missing", missing)
    uncertain = any(choices[0][0]-choices[1][0] < .045 for choices in ALTS.values() if len(choices)>1)
    if uncertain or len(missing)!=1 or not acceptable(eq,has5,missing[0]):
        reading = yield
        if reading and len(reading) == len(MAT_X):
            eq = {j:reading[j] for j in need}
            missing = [j for j in need if eq[j] is None]
    if len(missing) != 1:
        say("cannot read the equation")
        return
    k = missing[0]
    acc = acceptable(eq, has5, k)
    if not acc:

        tries = []
        for j, alts in ALTS.items():
            if j == k or j not in eq or len(alts) < 2:
                continue
            for s2, dg in alts[1:3]:
                gap = alts[0][0] - s2
                if gap < 0.06:
                    e2 = dict(eq)
                    e2[j] = dg
                    a2 = acceptable(e2, has5, k)
                    if a2:
                        tries.append((gap, j, dg, a2))
        if tries:
            gap, j, dg, acc = min(tries)
            say("re-read pad %d as %d (gap %.3f)" % (j, dg, gap))
    say("missing pad", k, "acceptable", acc)
    if not acc:
        return
    objs = [(c[0]["x"], c[0]["y"], 0.04) for c in clusters] + [(d["x"], d["y"], 0.065) for d in spare]
    if k == 1:
        yield from place_operator(acc, spare, objs)
    else:
        yield from place_digit(k, acc, clusters, objs)

def advance(reading=None):
    try:
        request = game.send(reading)
        if request is None:
            say('EQUATION_RGB_REVIEW')
        else:
            say(*request)
        return
    except StopIteration:
        pass
    except Exception as exc:
        say('ERROR',repr(exc)[:300])
    finish()

game = run()
advance()
