import math
import numpy as np
import cv2

TOP = 0.896
BREAD_LENGTH = 0.105
BREAD_HEIGHT = 0.107
TOASTER_TOP = 0.926
BODY_LENGTH, BODY_WIDTH = 0.210, 0.146
HALF_T = 0.010 / 2
PITCH = [0.025]
PITCH_SEEN = []
OPEN_G = 0.22
REL_OPEN = 0.50
FREE_OPENING = [0.0, 0.22, 0.26, 0.28, 0.3, 0.5, 0.616, 1.0]
FREE_GAP_M = [0.001035, 0.003412, 0.006254, 0.007429, 0.008861, 0.026845, 0.040626, 0.079333]
DEPTH = 0.016
RIGHT_MIN_X = -0.15
T0 = time.time()
GAIN = np.ones(3)
SUMMARY = []

def P(*a):
    print(*a)

def f3(v):
    return "(%.3f,%.3f,%.3f)" % tuple(float(x) for x in v[:3])

KEY_TAGS = ("descend", "fdescend", "lower", "seat", "lev-press", "fupright")

def mv(arm, xyz, pitch=None, yaw=None, roll=None, grip=0, path="auto", tag=""):
    global REMAINING
    before = REMAINING
    REMAINING = None
    xyz = [float(v) for v in xyz]
    try:
        r = robo.move_to(xyz, arm=arm, gripper=grip, pitch=pitch, yaw=yaw, roll=roll, path=path)
    except ValueError as e:
        P("mv", tag, "ValueError", e)
        return None
    if before is not None and isinstance(r.steps_used, int) and r.steps_used >= 0:
        REMAINING = max(0, before - r.steps_used)
    if r.reached and not r.blocked and tag not in KEY_TAGS:
        return r
    P("mv %s %s %s p%s y%s: ok=%s d=%.3f z=%.3f blk=%s %s st=%d%s" % (
        tag, arm[0], f3(xyz), pitch, None if yaw is None else round(yaw, 1), int(r.reached),
        r.dist_to_target_m, r.final_xyz[2], int(r.blocked), r.path, r.steps_used,
        (" ik=" + r.ik_error[:50]) if r.ik_error else ""))
    return r

def moved(r, tol=0.03):
    return r is not None and r.path is not None and r.dist_to_target_m < tol

def cam_mats(camera):
    m = robo.camera_meta(camera)
    return np.array(m["intrinsic_matrix"], float), np.array(m["extrinsic_matrix"], float)

def to_plane(rows, cols, K, E, z):
    rows = np.asarray(rows, float)
    cols = np.asarray(cols, float)
    d = np.stack([(cols - K[0, 2]) / K[0, 0], -(rows - K[1, 2]) / K[1, 1], -np.ones(len(rows))], 1) @ E[:3, :3].T
    o = E[:3, 3]
    t = (z - o[2]) / d[:, 2]
    return o[None, :] + d * t[:, None]

def balanced(img):
    return np.clip(img.astype(np.float32) * GAIN[None, None, :], 0, 255)

def bread_mask(img, balance=True):
    a = balanced(img) if balance else img.astype(np.float32)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    return ((G - B) > 28) & (G > 130) & (R > 150) & (R - G < 70)

def white_mask(img, sat=28, vmin=95):
    a = balanced(img)
    mx, mn = a.max(2), a.min(2)
    return ((mx - mn) < sat) & (mx > vmin), mx

def ang(v):
    return math.degrees(math.atan2(v[1], v[0]))

def wrap90(d):
    while d > 90:
        d -= 180
    while d <= -90:
        d += 180
    return d

def yaw_of_heading(v):
    return math.degrees(math.atan2(-v[0], v[1]))

def unit(a_deg):
    a = math.radians(a_deg)
    return np.array([math.cos(a), math.sin(a)])

def heading_of_yaw(yaw):
    a = math.radians(yaw)
    return np.array([-math.sin(a), math.cos(a)])

ALT_BREAD = []

def head_rough():
    global GAIN
    img = robo.image("cam_head")
    K, E = cam_mats("cam_head")
    GAIN = np.ones(3)
    try:
        sg = robo.segment("toaster", "cam_head")
        if sg.found and sg.box is not None:
            b = [int(round(float(v))) for v in list(sg.box)[:4]]
            c0, r0, c1, r1 = b
            if c1 - c0 > 8 and r1 - r0 > 8:
                dc, dr = (c1 - c0) // 5, (r1 - r0) // 5
                reg = img[r0 + dr:r1 - dr, c0 + dc:c1 - dc].reshape(-1, 3).astype(np.float32)
                mxr = reg.max(1)
                sel = reg[(mxr > 120) & (mxr < 252)]
                ref = np.median(sel, axis=0) if len(sel) > 50 else None

                if ref is not None and (ref.max() - ref.min()) < 0.3 * ref.max():
                    GAIN = np.clip(225.0 / np.maximum(ref, 1.0), 0.6, 2.5)
                    GAIN = GAIN / max(1.0, GAIN.min())
    except Exception as e:
        P("segment toaster failed", e)
    P("white balance gains", np.round(GAIN, 2))
    hints = ASTRA_TOAST
    if hints and STATE["bread"] is None:
        projected = [to_plane([v], [u], K, E, z)[0, :2]
                     for (u, v), z in zip(hints, (TOP, TOASTER_TOP))]
        P("Astra rough centres", projected)
        return projected[0], projected[1], TOASTER_TOP
    m = bread_mask(img)
    bread = None
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    best = None
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 60:
            continue
        rr, cc = np.nonzero(lab == i)
        W = to_plane(rr, cc, K, E, TOP)
        c = np.median(W[:, :2], 0)
        sc = len(rr)
        if sc > 6000:
            continue
        if best is None or sc > best[0]:
            best = (sc, c)
    if best is not None:
        bread = best[1]
    sam = None
    for prompt in ("slices of bread in a toast rack", "bread slices", "bread", "toast rack", "slices of toast"):
        try:
            sg = robo.segment(prompt, "cam_head")
            if sg.found and sg.centroid is not None:
                v, u = sg.centroid
                sam = to_plane([v], [u], K, E, TOP)[0, :2]
                break
        except Exception as e:
            P("segment bread failed", e)
    P("bread colour blob", None if bread is None else np.round(bread, 3), "sam", None if sam is None else np.round(sam, 3))
    ALT_BREAD[:] = []
    if sam is not None and (bread is None or np.linalg.norm(bread - sam) > 0.06):
        if bread is not None:
            ALT_BREAD.append(bread)
        bread = sam
    toaster, ztop = None, None
    for prompt in ("toaster", "white toaster", "bread toaster"):
        try:
            s = robo.locate(prompt, "cam_head")
        except Exception as e:
            P("locate failed", prompt, e)
            continue
        if not s.found or s.center_xyz is None:
            continue
        c = np.array(s.center_xyz[:2], float)
        P("locate %s: c (%.3f,%.3f) top %s L %s W %s views %s score %s" % (
            prompt, c[0], c[1], s.top_z, s.length_m, s.width_m, s.views, s.score))
        toaster, ztop = c, s.top_z
        break
    if toaster is None:
        mask, _ = white_mask(img)
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        candidates = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 1500
                      and 0 not in stats[i, :2] and not on_border(labels == i)]
        if candidates:
            rr, cc = np.nonzero(labels == max(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA]))
            toaster = np.median(to_plane(rr, cc, K, E, TOASTER_TOP)[:, :2], axis=0)
    P("head rough: bread", None if bread is None else np.round(bread, 3), "toaster",
      None if toaster is None else np.round(toaster, 3), "top guess", ztop)
    return bread, toaster, ztop

def sam_box(prompt, cam, grow=0.12):
    try:
        sg = robo.segment(prompt, cam)
    except Exception as e:
        P("segment failed", prompt, e)
        return None
    if not sg.found or sg.box is None:
        return None
    c0, r0, c1, r1 = [float(v) for v in list(sg.box)[:4]]
    if c1 - c0 < 10 or r1 - r0 < 10:
        return None
    gc, gr = grow * (c1 - c0), grow * (r1 - r0)
    return (int(max(0, c0 - gc)), int(max(0, r0 - gr)), int(min(640, c1 + gc)), int(min(480, r1 + gr)), float(sg.score or 0))

def lab_of(img):
    return cv2.cvtColor(np.ascontiguousarray(img[..., :3]).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)

def table_model(lab, mx):
    sel = mx > 60
    px = lab[sel].astype(np.float64)[::7]
    mu = np.median(px, axis=0)
    d0 = np.hypot(px[:, 1] - mu[1], px[:, 2] - mu[2]) + 0.2 * np.abs(px[:, 0] - mu[0])
    keep = d0 <= np.percentile(d0, 35)
    icov = np.eye(3)
    for _ in range(4):
        q = px[keep]
        if len(q) < 200:
            break
        mu = q.mean(axis=0)
        cov = np.cov((q - mu).T) + np.diag([4.0, 1.0, 1.0])
        icov = np.linalg.inv(cov)
        d = px - mu
        md = np.sqrt(np.einsum("ij,jk,ik->i", d, icov, d))
        keep = md < 2.8
    return mu, icov

def on_border(mask):
    return int(mask[0, :].sum() + mask[-1, :].sum() + mask[:, 0].sum() + mask[:, -1].sum())

def pix_of(K, E, xyz):
    rr, cc, ok = project(K, E, np.array([xyz], float))
    if not ok[0]:
        return None
    return int(round(float(rr[0]))), int(round(float(cc[0])))

def wide_opening(lb2, st2, n2, bodylike, comp, area_f, K, E, z):
    um = np.zeros(lb2.shape, np.uint8)
    for i in range(1, n2):
        a = st2[i, cv2.CC_STAT_AREA]
        if a < 0.02 * area_f:
            continue
        hm = (lb2 == i).astype(np.uint8)
        ring = cv2.dilate(hm, np.ones((13, 13), np.uint8)).astype(bool) & ~hm.astype(bool)
        if float((bodylike & ring).sum()) / max(1.0, float(ring.sum())) < 0.8:
            continue
        um |= hm
    if um.sum() < 0.08 * area_f or um.sum() > 0.6 * area_f:
        return None
    pts = cv2.findNonZero(um)
    hull = cv2.convexHull(pts)
    hp = hull.reshape(-1, 2)
    if ((hp[:, 0] <= 2) | (hp[:, 0] >= 637) | (hp[:, 1] <= 2) | (hp[:, 1] >= 477)).any():
        return None
    hmask = np.zeros(lb2.shape, np.uint8)
    cv2.fillConvexPoly(hmask, hull, 1)
    W = to_plane(hp[:, 1], hp[:, 0], K, E, z)[:, :2]
    (cxm, cym), (w, h), angd = cv2.minAreaRect((W * 1000).astype(np.float32))
    v1 = unit(angd)
    v2 = np.array([-v1[1], v1[0]])

    cc_, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cb = max(cc_, key=cv2.contourArea).reshape(-1, 2)
    Wb = to_plane(cb[:, 1], cb[:, 0], K, E, z)[:, :2]
    (_, _), (wb, hb), angb = cv2.minAreaRect((Wb * 1000).astype(np.float32))
    vb = unit(angb)
    lb_dir = vb if wb >= hb else np.array([-vb[1], vb[0]])
    if abs(float(v1 @ lb_dir)) >= abs(float(v2 @ lb_dir)):
        d, Lo, Wo = v1, w / 1000.0, h / 1000.0
    else:
        d, Lo, Wo = v2, h / 1000.0, w / 1000.0
    if Lo < 0.08 or Wo < 0.04 or Wo > 0.14:
        return None
    div = float((hmask.astype(bool) & bodylike).sum()) / max(1.0, float(hmask.sum()))
    dw = min(0.3, div) * Wo
    off = 0.25 * Wo + 0.25 * dw
    sd = np.array([-d[1], d[0]])
    c0 = np.array([cxm, cym]) / 1000.0
    mk = lambda sg: {"c": c0 + sg * off * sd, "L": Lo, "W": 0.5 * (Wo - dw), "d": d, "enc": 1.0, "px": int(um.sum() // 2)}
    return (int(um.sum()), mk(1.0), mk(-1.0), "wide %.3f x %.3f divider %.3f" % (Lo, Wo, dw))

def toaster_see(img, K, E, z, box=None, prior=None, dbg=None):
    lab = lab_of(img)
    mx = img[..., :3].max(2).astype(np.float32)
    tc, icov = table_model(lab, mx)
    dd = lab.reshape(-1, 3).astype(np.float64) - tc[None, :]
    md = np.sqrt(np.einsum("ij,jk,ik->i", dd, icov, dd)).reshape(mx.shape)
    dch = np.hypot(lab[..., 1] - tc[1], lab[..., 2] - tc[2])
    dl = lab[..., 0] - tc[0]

    obj = (md > 3.5) & ~((dl < 0) & (dch < 12)) & (mx > 70)
    m = cv2.morphologyEx(obj.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    seed = None
    if prior is not None:
        seed = pix_of(K, E, [prior["seed"][0], prior["seed"][1], z])
        if seed is None or not (12 <= seed[0] < 468 and 12 <= seed[1] < 628):
            return None
        r0, c0 = seed
        bc = np.median(lab[r0 - 10:r0 + 11, c0 - 10:c0 + 11].reshape(-1, 3), axis=0)
    else:

        rr_, cc_ = np.nonzero(m)
        if len(rr_) < 6000:
            return None
        sub = slice(None, None, max(1, len(rr_) // 20000))
        smp = lab[rr_[sub], cc_[sub]].astype(np.float32)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        cv2.setRNGSeed(1)
        _, _, cents = cv2.kmeans(smp, 3, None, crit, 2, cv2.KMEANS_PP_CENTERS)
        best = None
        for k in range(3):
            dk = np.linalg.norm(lab - cents[k][None, None, :], axis=2)
            mk = ((dk < 22) & m.astype(bool)).astype(np.uint8)
            mk = cv2.morphologyEx(mk, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            n, lb, stats, cent = cv2.connectedComponentsWithStats(mk)
            for i in range(1, n):
                area = stats[i, cv2.CC_STAT_AREA]
                if area < 6000:
                    continue
                cx, cy = cent[i]
                if box is not None:
                    inb = float((lb[box[1]:box[3], box[0]:box[2]] == i).sum())
                    sc = inb - 0.5 * (area - inb)
                else:
                    sc = area - 150 * math.hypot(cx - 320, cy - 240) - 40 * on_border(lb == i)
                if best is None or sc > best[0]:
                    best = (sc, np.median(lab[lb == i], axis=0))
        if best is None:
            return None
        bc = best[1]
    db = np.linalg.norm(lab - bc[None, None, :], axis=2)

    def body_of(thr_):
        bm = cv2.morphologyEx((db <= thr_).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n_, lb_, st_, ce_ = cv2.connectedComponentsWithStats(bm)
        bi, bs = 0, None
        if seed is not None:
            bi = int(lb_[seed[0], seed[1]])
        else:
            for i in range(1, n_):
                area = st_[i, cv2.CC_STAT_AREA]
                if area < 6000:
                    continue
                if box is not None:
                    inb = float((lb_[box[1]:box[3], box[0]:box[2]] == i).sum())
                    sc = inb - 0.5 * (area - inb)
                else:
                    sc = area - 150 * math.hypot(ce_[i][0] - 320, ce_[i][1] - 240) - 40 * on_border(lb_ == i)
                if bs is None or sc > bs:
                    bi, bs = i, sc
        if bi == 0:
            return None, None
        comp_ = (lb_ == bi).astype(np.uint8)
        cn, _ = cv2.findContours(comp_, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        fl = np.zeros_like(comp_)
        cv2.drawContours(fl, [max(cn, key=cv2.contourArea)], -1, 1, -1)
        return comp_, fl

    comp, filled = body_of(22.0)
    if comp is None:
        return None
    dv = np.clip(db[filled.astype(bool)], 0, 255).astype(np.uint8).reshape(-1, 1)
    thr, _ = cv2.threshold(dv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = float(min(max(thr, 12.0), 45.0))
    comp2, filled2 = body_of(thr)
    if comp2 is not None:
        comp, filled = comp2, filled2
    fb = filled.astype(bool)
    bodylike = comp.astype(bool)
    hole = (fb & ~bodylike).astype(np.uint8)
    hole = cv2.morphologyEx(hole, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    out = {"thr": thr, "cands": [], "pair": None, "cam": E[:3, 3].copy()}
    rr0, cc0 = np.nonzero(comp)
    out["body_c"] = np.median(to_plane(rr0[::7], cc0[::7], K, E, z)[:, :2], axis=0)
    if dbg is not None:
        dbg["comp"], dbg["bodylike"], dbg["hole"], dbg["filled"] = comp, bodylike, hole, fb
    if prior is None:
        n2, lb2, st2, ce2 = cv2.connectedComponentsWithStats(hole)
        area_f = float(fb.sum())
        cands = []
        for i in range(1, n2):
            a = st2[i, cv2.CC_STAT_AREA]
            if a < 0.012 * area_f or a > 0.3 * area_f:
                continue
            hm = (lb2 == i).astype(np.uint8)
            ring = cv2.dilate(hm, np.ones((13, 13), np.uint8)).astype(bool) & ~hm.astype(bool)
            enc = float((bodylike & ring).sum()) / max(1.0, float(ring.sum()))
            if enc < 0.8:
                continue
            hc, _ = cv2.findContours(hm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            hc = max(hc, key=cv2.contourArea).reshape(-1, 2)
            if ((hc[:, 0] <= 2) | (hc[:, 0] >= 637) | (hc[:, 1] <= 2) | (hc[:, 1] >= 477)).any():
                continue
            W = to_plane(hc[:, 1], hc[:, 0], K, E, z)[:, :2]
            (cxm, cym), (w, h), angd = cv2.minAreaRect((W * 1000).astype(np.float32))
            Lh, Wh = max(w, h) / 1000.0, min(w, h) / 1000.0
            if Wh < 0.008 or Lh < 2.2 * Wh or Lh < 0.06:
                continue
            v1 = unit(angd)
            d = v1 if w >= h else np.array([-v1[1], v1[0]])
            cands.append({"c": np.array([cxm, cym]) / 1000.0, "L": Lh, "W": Wh, "d": d, "enc": enc, "px": int(a)})
        out["cands"] = cands
        pair = None
        for i in range(len(cands)):
            for j in range(i + 1, len(cands)):
                a, b = cands[i], cands[j]
                if abs(float(a["d"] @ b["d"])) < 0.97:
                    continue
                if min(a["L"], b["L"]) < 0.7 * max(a["L"], b["L"]):
                    continue
                dc = b["c"] - a["c"]
                lat = abs(float(dc @ np.array([-a["d"][1], a["d"][0]])))
                lon = abs(float(dc @ a["d"]))
                if lat < 0.5 * (a["W"] + b["W"]) or lat > 0.12 or lon > 0.3 * max(a["L"], b["L"]):
                    continue
                sc = a["px"] + b["px"]
                if pair is None or sc > pair[0]:
                    pair = (sc, a, b)
        if pair is None:
            pair = wide_opening(lb2, st2, n2, bodylike, comp, area_f, K, E, z)
        if pair is None:
            return out
        a, b = pair[1], pair[2]
        u = a["d"] + (b["d"] if float(a["d"] @ b["d"]) > 0 else -b["d"])
        u = u / np.linalg.norm(u)
        cen = 0.5 * (a["c"] + b["c"])
        if (cen - np.asarray(HOME_TCP["right"][:2])) @ u < 0:
            u = -u
        out["pair"] = (a, b)
        if len(pair) > 3:
            out["cands"] = [a, b]
            out["wide"] = pair[3]
        sl_front = -0.5 * max(a["L"], b["L"])
        seed_xy = cen + (sl_front - 0.012) * u
        seed = pix_of(K, E, [seed_xy[0], seed_xy[1], z])
    else:
        u = np.asarray(prior["u"], float)
        cen = np.asarray(prior["cen"], float)
        sl_front = float(prior["sl_front"])
        seed_xy = np.asarray(prior["seed"], float)
    side = np.array([u[1], -u[0]])
    out["u"], out["side"], out["cen"], out["sl_front"], out["seed"] = u, side, cen, sl_front, seed_xy
    out["front"] = None
    out["tab"] = None
    if seed is None or not (0 <= seed[0] < 480 and 0 <= seed[1] < 640):
        return out

    inner = cv2.erode(filled, np.ones((9, 9), np.uint8)).astype(bool)
    top = (bodylike | (hole.astype(bool) & inner)).astype(np.uint8)
    top = cv2.morphologyEx(top, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n3, lb3, st3, ce3 = cv2.connectedComponentsWithStats(top)
    tid = int(lb3[seed[0], seed[1]])
    if tid == 0:
        return out
    rr, cc = np.nonzero(lb3 == tid)
    Wp = to_plane(rr, cc, K, E, z)[:, :2] - cen[None, :]
    s, t = Wp @ u, Wp @ side
    edges = np.arange(-0.25, 0.2501, 0.004)
    mid = 0.5 * (edges[:-1] + edges[1:])
    wid = np.zeros(len(mid))
    for k in range(len(mid)):
        sel = (s >= edges[k]) & (s < edges[k + 1])
        if sel.sum() > 15:
            wid[k] = np.percentile(t[sel], 97) - np.percentile(t[sel], 3)
    k0 = int(np.argmin(np.abs(mid - (sl_front - 0.012))))
    ref = wid[(mid > sl_front - 0.02) & (mid < sl_front + 0.06) & (wid > 0)]
    if len(ref) < 3 or wid[k0] <= 0:
        return out
    wmid = float(np.median(ref))
    kf = k0
    while kf - 1 >= 0 and wid[kf - 1] > 0.75 * wmid:
        kf -= 1
    kb = k0
    while kb + 1 < len(wid) and wid[kb + 1] > 0.75 * wmid:
        kb += 1
    sel = (s >= edges[kf] - 0.001) & (s <= edges[kf + 1] + 0.012) & (np.abs(t) < 0.3 * wmid)
    front = float(np.percentile(s[sel], 1.5)) if sel.sum() >= 30 else float(edges[kf])
    out["front"], out["back"], out["wmid"] = front, float(edges[kb + 1]), wmid
    out["W"] = wmid

    h, w = mx.shape
    gr, gc = np.mgrid[0:h:2, 0:w:2]
    gr, gc = gr.ravel(), gc.ravel()
    Wg = to_plane(gr, gc, K, E, z)[:, :2] - cen[None, :]
    sg, tg = Wg @ u, Wg @ side
    band = (sg > front - 0.055) & (sg < front - 0.003) & (mx[gr, gc] > 70)
    near = band & (np.abs(tg) < 0.45 * wmid)
    if near.sum() > 100:
        isl = m.astype(bool)[gr[near], gc[near]]
        sn, tn = sg[near][isl], tg[near][isl]
        if dbg is not None:
            tm = np.zeros((h, w), bool)
            tm[gr[near][isl], gc[near][isl]] = True
            dbg["tab"] = tm

        run = []
        for k in range(1, 27):
            lo, hi = front - 0.003 - 0.002 * k, front - 0.003 - 0.002 * (k - 1)
            q = (sn >= lo) & (sn < hi)
            nfull = int(((sg[near] >= lo) & (sg[near] < hi)).sum())
            wk = float(np.percentile(tn[q], 95) - np.percentile(tn[q], 5)) if q.sum() >= 8 else 0.0
            dense = q.sum() >= 0.5 * nfull * max(wk, 1e-6) / (0.9 * wmid) if nfull else False
            is_tab = 0.008 < wk < 0.6 * wmid and dense
            if is_tab:
                run.append((lo, hi, float(np.median(tn[q]))))
            elif run:
                break
            elif wk <= 0.008 and k > 8:
                break
        if len(run) >= 3 and abs(float(np.median([r[2] for r in run]))) < 0.25 * wmid:
            out["tab"] = {"near": run[0][1], "tip": run[-1][0], "t": float(np.median([r[2] for r in run]))}
    return out

CAM_FWD = {60: 0.014, 45: 0.035}
TIP = 0.013
TABLE_Z = 0.768

def toaster_look(center):
    for pitch, dy, z in ((45, -0.12, 1.08), (30, -0.15, 1.10), (45, -0.10, 1.04), (60, -0.05, 1.04)):
        r = mv("right", [center[0], center[1] + dy, z], pitch=pitch, yaw=0, roll=0, path="auto", tag="tlook")
        if moved(r):
            return True
    return False

def touch_top(xy, z0):
    command_gripper("right", robo.CLOSE)
    for pitch in (60, 45, 75):
        sp, cp = math.sin(math.radians(pitch)), math.cos(math.radians(pitch))
        g = np.asarray(xy, float) - TIP * cp * np.array([0.0, 1.0])
        z = z0 + 0.05 + TIP * sp
        r = mv("right", [g[0], g[1], z], pitch=pitch, yaw=0, roll=0, grip=1, path="auto", tag="touch-over")
        if not moved(r, 0.012):
            continue
        z = float(robo.state().right.tcp_pos[2])
        hit = None
        for _ in range(12):
            zt = z - 0.012
            mv("right", [g[0], g[1], zt], grip=1, path="line", tag="touch")
            z2 = float(robo.state().right.tcp_pos[2])
            if z2 > zt + 0.005:
                hit = z2
                break
            z = z2
        c = robo.state().right.tcp_pos
        mv("right", [c[0], c[1], c[2] + 0.06], grip=1, path="line", tag="touch-up")
        command_gripper("right", robo.OPEN)
        if hit is None:
            P("touch: nothing felt down to %.3f" % z)
            return None
        top = hit - TIP * sp - 0.002 * cp
        P("touch: stopped at tcp z %.3f (pitch %d) -> top %.3f" % (hit, pitch, top))
        return top
    command_gripper("right", robo.OPEN)
    return None

def see_log(tag, s):
    if s is None:
        P(tag, "nothing seen")
        return
    P("%s: holes %s front %s tab %s" % (
        tag, [(round(c["c"][0], 3), round(c["c"][1], 3), round(c["L"], 3), round(c["W"], 3)) for c in s["cands"]],
        None if s.get("front") is None else round(s["front"], 3),
        None if s.get("tab") is None else {k: round(v, 3) for k, v in s["tab"].items()}))

def head_slots(img, K, E, top, rough):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    rr, cc = np.indices(gray.shape)
    xy = to_plane(rr.ravel(), cc.ravel(), K, E, top)[:, :2].reshape(*gray.shape, 2)
    region = np.linalg.norm(xy - rough, axis=2) < 0.85 * BODY_LENGTH
    if not region.any():
        return None
    best = None
    for threshold in np.percentile(gray[region], [12, 20, 30, 40, 50]):
        contours, _ = cv2.findContours(((gray <= threshold) & region).astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        slots = []
        for contour in contours:
            if cv2.contourArea(contour) < 24:
                continue
            uv = contour[:, 0]
            pts = xy[uv[:, 1], uv[:, 0]].astype(np.float32)
            rect = cv2.minAreaRect(pts)
            box = cv2.boxPoints(rect)
            edges = np.roll(box, -1, axis=0) - box
            lens = np.linalg.norm(edges, axis=1)
            length, width = float(lens.max()), float(lens.min())
            if not (0.75 * BREAD_LENGTH < length < BODY_LENGTH and
                    HALF_T < width < 0.4 * length):
                continue
            fill = cv2.contourArea(pts) / (length * width)
            if fill > 0.55:
                slots.append(dict(c=np.array(rect[0]), L=length, W=width,
                                  d=edges[lens.argmax()] / length))
        for i, a in enumerate(slots):
            for b in slots[i + 1:]:
                delta = b["c"] - a["c"]
                gap = np.linalg.norm(delta)
                if (abs(a["d"] @ b["d"]) < 0.94 or abs(delta @ a["d"]) > 0.3 * gap or
                    min(a["L"], b["L"]) < 0.70 * max(a["L"], b["L"]) or
                    not max(a["W"], b["W"]) < gap < BODY_WIDTH / 2):
                    continue
                cen = (a["c"] + b["c"]) / 2
                error = np.linalg.norm(cen - rough) + abs(a["L"] - b["L"])
                if best is None or error < best[0]:
                    best = error, a, b, cen
    if best is None:
        return None
    _, a, b, cen = best
    u = a["d"].copy()
    if (cen - np.asarray(HOME_TCP["right"][:2])) @ u < 0:
        u = -u
    sl_front = -0.5 * max(a["L"], b["L"])
    return dict(u=u, side=np.array([u[1], -u[0]]), cen=cen, pair=(a, b),
                front=None, tab=None, sl_front=sl_front, seed=cen + (sl_front - 0.012) * u)


def wrist_slot_pair(img, K, E, height, rough):
    pair = head_slots(img, K, E, height, np.asarray(rough))
    if pair is None or np.linalg.norm(pair["cen"] - rough) >= BODY_WIDTH / 2:
        return None
    pair["cands"] = pair["pair"]
    pair["wrist_contrast"] = True
    return pair


def measure_toaster(rough, z_guess):
    center = np.array(rough, float)
    z0 = z_guess
    see = None
    shot = None
    for it in range(4):
        if not toaster_look(center):
            break
        img = robo.image("cam_right_wrist")
        K, E = cam_mats("cam_right_wrist")
        box = sam_box("toaster", "cam_right_wrist")
        if box is not None and (box[2] - box[0]) * (box[3] - box[1]) > 0.8 * 640 * 480:
            box = None
        s = toaster_see(img, K, E, z0, box)
        if (s is None or s["pair"] is None) and box is not None:
            s = toaster_see(img, K, E, z0, None)
        if TOAST_RANDOM and (s is None or s["pair"] is None):
            contrast = wrist_slot_pair(img, K, E, z0, rough)
            if contrast is not None:
                s = contrast
                P("slot pair recovered from wrist RGB contrast")
        see_log("toaster look %d (z %.3f, box %s)" % (it, z0, box), s)
        if s is None or s["pair"] is None:

            center = np.asarray(s["body_c"], float) if s is not None else center + np.array([0.0, -0.03])
            continue
        see, shot = s, (img, K, E, box)
        off = float(np.linalg.norm(s["cen"] - center))
        if off < 0.04:
            break
        center = s["cen"]
    if see is None:
        img = robo.image("cam_head")
        K, E = cam_mats("cam_head")
        see = head_slots(img, K, E, z0, np.asarray(rough))
        if see is None:
            return None
        shot = (img, K, E, None)
        P("slot pair recovered from head RGB")

    fr = see["front"] if see.get("front") is not None else -BODY_LENGTH / 2
    s_t = 0.5 * (see["sl_front"] + fr)
    top = touch_top(see["cen"] + s_t * see["u"], z0)
    if top is not None and abs(top - z0) < 0.07:
        s2 = toaster_see(shot[0], shot[1], shot[2], top, shot[3])
        if s2 is None or s2["pair"] is None:
            s2 = toaster_see(shot[0], shot[1], shot[2], top, None)
        if see.get("wrist_contrast") and (s2 is None or s2["pair"] is None):
            s2 = wrist_slot_pair(*shot[:3], top, rough)
        see_log("toaster at the touched height %.3f" % top, s2)
        if s2 is not None and s2["pair"] is not None:
            see = s2
    else:
        top = z0
        SUMMARY.append("top not touched")
    lever_sign = 0
    if ASTRA_TOAST and len(ASTRA_TOAST) >= 3:
        col, row = ASTRA_TOAST[2]
        K, E = cam_mats("cam_head")
        offset = to_plane([row], [col], K, E, top)[0, :2] - see["cen"]
        along = float(offset @ see["u"])
        if (0.55 * abs(see["sl_front"]) < abs(along) < BODY_LENGTH and
                abs(offset @ see["side"]) < 0.45 * BODY_WIDTH):
            lever_sign = np.sign(along)
    if lever_sign > 0 or (lever_sign == 0 and see.get("tab") is None):
        direction = -see["u"]
        opposite = {"u": direction, "cen": see["cen"], "sl_front": see["sl_front"],
                    "seed": see["cen"] + (see["sl_front"] - 0.012) * direction}
        opposite_view = toaster_see(*shot[:3], top, shot[3], prior=opposite)
        if lever_sign > 0 and (opposite_view is None or opposite_view.get("front") is None):
            opposite_view = dict(opposite, front=None, tab=None,
                                 side=np.array([direction[1], -direction[0]]))
        if opposite_view is not None and (lever_sign > 0 or opposite_view.get("tab") is not None):
            slots = see["pair"]
            see = opposite_view
            see["pair"] = slots
    u, side, cen = see["u"], see["side"], see["cen"]
    a, b = see["pair"]
    front = see["front"] if see.get("front") is not None else -BODY_LENGTH / 2
    back = see.get("back", -front)
    tab = see.get("tab")

    s_l = 0.5 * (tab["near"] + tab["tip"]) if tab is not None else front - 0.012
    for pitch in (60, 45):
        tgt = cen + s_l * u
        g = tgt - CAM_FWD[pitch] * np.array([0.0, 1.0])
        zc = top + 0.17 - (0.0775 if pitch == 60 else 0.070)
        r = mv("right", [g[0], g[1], zc], pitch=pitch, yaw=0, roll=0, path="auto", tag="tlook2")
        if not moved(r, 0.02):
            continue
        img = robo.image("cam_right_wrist")
        K, E = cam_mats("cam_right_wrist")
        s3 = toaster_see(img, K, E, top, None, prior={"u": u, "cen": cen, "sl_front": see["sl_front"], "seed": see["seed"]})
        see_log("toaster near end from above (cam %s)" % f3(E[:3, 3]), s3)
        if s3 is not None and s3.get("front") is not None:
            front = s3["front"]
            if s3.get("tab") is not None:
                tab = s3["tab"]
            elif tab is not None and see.get("front") is not None and abs(s3["front"] - see["front"]) > 0.012:
                tab = None
        break
    lx = -u
    ly = np.array([-lx[1], lx[0]])
    slots = sorted([np.asarray(a["c"], float), np.asarray(b["c"], float)], key=lambda q: q[0])
    fit = {"cen": cen, "u": u, "lx": lx, "ly": ly, "side": side, "slots": slots, "top": float(top),
           "front": float(front), "L": float(back - front), "W": float(see.get("W") or BODY_WIDTH),
           "slot_d": float(abs((slots[1] - slots[0]) @ side)), "tab": tab}
    if TOAST_RANDOM:
        fit["slot_width"] = min(a["W"], b["W"])
    if tab is not None:
        lat = tab["t"] if abs(tab["t"]) < 0.015 else 0.0

        fit["lever"] = cen + (tab["near"] + 0.4 * (tab["tip"] - tab["near"])) * u + lat * side
        fit["lever_seen"] = True
    else:
        fit["lever"] = cen + (front - 0.012) * u
        fit["lever_seen"] = False
    SUMMARY.append("toaster top %.3f L %.3f W %.3f slots %.3f apart, lever %s" % (
        fit["top"], fit["L"], fit["W"], fit["slot_d"], "seen" if tab is not None else "not seen"))
    P("toaster: centre (%.3f,%.3f) yaw %.1f top %.3f slots %s near end %.3f lever (%.3f,%.3f) seen=%s" % (
        cen[0], cen[1], ang(lx), top, [tuple(np.round(s, 3)) for s in slots], front,
        fit["lever"][0], fit["lever"][1], fit["lever_seen"]))
    return fit

PRESS = {"body": None, "table": None, "good": [], "n": {}, "pitches": [50, 35, 65], "side_tries": []}

def press_lever(fit, variant=0):
    u = np.asarray(fit["u"], float)
    side = np.asarray(fit["side"], float)
    yaw = yaw_of_heading(u)
    top = float(fit["top"])
    cen = np.asarray(fit["cen"], float)
    tab = fit.get("tab")
    lat = tab["t"] if (tab is not None and abs(tab["t"]) < 0.015) else 0.0
    front = float(fit["front"])
    tab_ray = None
    if ASTRA_TOAST and len(ASTRA_TOAST) >= 4:
        col, row = ASTRA_TOAST[3]
        K, E = cam_mats("cam_head")
        origin = E[:3, 3]
        ray = to_plane([row], [col], K, E, top)[0] - origin
        if abs(ray[:2] @ u) > 0.02:
            tab_ray = origin, ray
    command_gripper("right", robo.CLOSE)
    st = robo.state().right.tcp_pos
    if st[2] < 1.0:
        mv("right", [st[0], st[1], 1.0], grip=1, path="line", tag="lev-up0")

    off0, step = 0.012, 0.004
    if tab is not None:
        off0 = float(min(0.03, max(0.008, front - (0.65 * tab["near"] + 0.35 * tab["tip"]))))
        step = float(max(0.004, 0.25 * abs(tab["near"] - tab["tip"])))

    def next_off():
        b, t = PRESS["body"], PRESS["table"]
        good = [q for q in PRESS["good"] if PRESS["n"].get(q, 0) < 2]
        if good:
            return good[-1]
        if b is not None and t is not None:
            return 0.5 * (b + t) if t - b > 0.0015 else None
        if b is not None:
            return b + step
        if t is not None:
            return t - 0.004 if t - 0.004 > 0.002 else None
        return off0 + 0.003 * len(PRESS["n"])

    result = False
    for attempt in range(5):
        off = next_off()
        pitch0 = PRESS["pitches"][0]
        side_entry = (off is None and PRESS["body"] is not None and PRESS["table"] is not None
                      and pitch0 not in PRESS["side_tries"])
        if side_entry:
            PRESS["side_tries"].append(pitch0)
            off = max(0.0, PRESS["body"] - HALF_T)
        if off is None and len(PRESS["pitches"]) > 1:

            P("lever: no press point left between %.4f and %.4f at pitch %d" % (
                PRESS["body"], PRESS["table"], PRESS["pitches"][0]))
            PRESS["pitches"].pop(0)
            PRESS["body"], PRESS["table"] = None, None
            off = next_off()
        if off is None:
            P("lever: no press point left")
            break
        pressed = None
        pitches = tuple(PRESS["pitches"]) + tuple(q for q in (50, 60, 35) if q not in PRESS["pitches"])
        for pitch in pitches:
            sp, cp = math.sin(math.radians(pitch)), math.cos(math.radians(pitch))
            tipxy = cen + (front - off) * u + lat * side
            tab_z = None
            if tab_ray is not None:
                origin, ray = tab_ray
                point = origin + ray * ((tipxy - origin[:2]) @ u) / (ray[:2] @ u)
                if (TABLE_Z + 0.01 < point[2] < top and
                        abs((point[:2] - cen) @ side) < 0.3 * fit["W"]):
                    tipxy = point[:2]
                    tab_z = point[2]
            g = tipxy - TIP * cp * u
            z_start = top + 0.012 + TIP * sp
            a = g - 0.045 * u
            r = mv("right", [a[0], a[1], z_start + 0.03], pitch=pitch, yaw=yaw, roll=0, grip=1, path="auto",
                   tag="lev-a%d" % pitch)
            if not moved(r, 0.012):
                continue
            g = hover_fix("right", a, z_start + 0.03) + (g - a)
            if side_entry:
                z_entry = top - 0.20 * (top - TABLE_Z)
                if tab_z is not None:
                    z_entry = min(top, max(z_entry, tab_z + TIP))
                z_start = z_entry + TIP * sp
                r = mv("right", [a[0], a[1], z_start], grip=1, path="line", tag="lev-side")
                if not moved(r, 0.01):
                    continue
            r = mv("right", [g[0], g[1], z_start], grip=1, path="line", tag="lev-over")
            if not moved(r, 0.012):
                mv("right", [a[0], a[1], z_start + 0.03], grip=1, path="line", tag="lev-out")
                continue
            z = float(robo.state().right.tcp_pos[2])
            z_floor = TABLE_Z + 0.017
            stall = 0
            for _ in range(40):
                if z <= z_floor + 0.002 or stall >= 2:
                    break

                dz = 0.02 if z > z_start - 0.07 else 0.007
                rp = mv("right", [g[0], g[1], max(z_floor, z - dz)], grip=1, path="line", tag="lev-push")
                z2 = float(robo.state().right.tcp_pos[2])
                stall = stall + (2 if (rp is not None and rp.blocked) else 1) if z2 > z - 0.003 else 0
                z = min(z, z2)
            pressed = (pitch, z, z_start, g)
            break
        if pressed is None:
            P("lever: no reachable press pose (off %.3f)" % off)
            break
        pitch, z, z_start, g = pressed
        on_table = z < TABLE_Z + 0.025

        high = (z - TABLE_Z) > 0.65 * (top - TABLE_Z)
        P("lever press %d.%d: pitch %d off %.4f stopped at tcp z %.3f (start %.3f) -> %s" % (
            variant, attempt, pitch, off, z, z_start, "high" if high else ("table" if on_table else "down")))
        if high:
            c = robo.state().right.tcp_pos
            mv("right", [c[0], c[1], c[2] + 0.03], grip=1, path="line", tag="lev-up")
            PRESS["body"] = off if PRESS["body"] is None else max(PRESS["body"], off)
            if PRESS["good"] and off in PRESS["good"]:
                PRESS["good"].remove(off)
            continue

        straight = (not on_table) and len(PRESS["n"]) > 0 and sum(PRESS["n"].values()) % 2 == 1
        if straight:
            c = robo.state().right.tcp_pos
            mv("right", [c[0], c[1], c[2] + 0.05], grip=1, path="line", tag="lev-rise")
            mv("right", [c[0] - 0.03 * u[0], c[1] - 0.03 * u[1], c[2] + 0.07], grip=1, path="line", tag="lev-rise")
        else:
            for bk, pth in ((0.04, "line"), (0.025, "line"), (0.04, "auto"), (0.015, "line")):
                b = g - bk * u
                rb = mv("right", [b[0], b[1], z + 0.004], grip=1, path=pth, tag="lev-back")
                if moved(rb, 0.01):
                    break
        if on_table:
            c = robo.state().right.tcp_pos
            mv("right", [c[0], c[1], c[2] + 0.07], grip=1, path="line", tag="lev-up")
            PRESS["table"] = off if PRESS["table"] is None else min(PRESS["table"], off)
            if PRESS["good"] and off in PRESS["good"]:
                PRESS["good"].remove(off)
            continue
        if off not in PRESS["good"]:
            PRESS["good"].append(off)
        PRESS["n"][off] = PRESS["n"].get(off, 0) + 1

        command_gripper("right", robo.OPEN)
        result = True
        break
    c = robo.state().right.tcp_pos
    if c[2] < 0.98:
        mv("right", [c[0], c[1], 1.0], grip=1, path="line", tag="lev-up1")
    return result

def find_bands(Pxy):
    best = None
    for th in np.arange(-89.0, 91.0, 1.0):
        n = unit(th)
        s = Pxy @ n
        h, _ = np.histogram(s, bins=np.arange(s.min() - 0.002, s.max() + 0.003, 0.001))
        sc = float((h.astype(float) ** 2).sum())
        if best is None or sc > best[0]:
            best = (sc, th)
    th = best[1]
    n = unit(th)
    u = np.array([-n[1], n[0]])
    s = Pxy @ n
    t = Pxy @ u
    edges = np.arange(s.min() - 0.002, s.max() + 0.003, 0.001)
    h, _ = np.histogram(s, bins=edges)
    hs = np.convolve(h, np.ones(3) / 3.0, mode="same")
    on = hs > 0.22 * hs.max()
    bands = []
    i = 0
    while i < len(on):
        if on[i]:
            j = i
            while j + 1 < len(on) and on[j + 1]:
                j += 1
            lo, hi = edges[i], edges[j + 1]
            sel = (s >= lo) & (s <= hi)
            if hi - lo >= 0.004 and sel.sum() > 60:
                tc = t[sel]
                bands.append({"s": float(np.median(s[sel])), "lo": float(lo), "hi": float(hi),
                              "t0": float(np.percentile(tc, 3)), "t1": float(np.percentile(tc, 97)),
                              "n_px": int(sel.sum())})
            i = j + 1
        else:
            i += 1
    for b in bands:
        b["len"] = b["t1"] - b["t0"]
        b["w"] = b["hi"] - b["lo"]
    return th, n, u, s, t, bands

def look_at(arm, xy, H=0.11, shift_ok=False, before=None):
    side = 90.0 if arm == "right" else -90.0
    st = robo.state().arm(arm)
    if abs(st.gripper - OPEN_G) > 0.03:
        command_gripper(arm, robo.CLOSE)
        command_gripper(arm, robo.OPEN, opening=OPEN_G)
    if before is not None:
        camera = "cam_%s_wrist" % arm
        K, E = cam_mats(camera)
        before.append((robo.image(camera), E, K))
    for pitch, yaw, hh in ((60, side, H), (60, side, H - 0.025), (45, side, H), (60, 0.0, H), (45, 0.0, H)):
        hd = heading_of_yaw(yaw)
        if pitch == 60:
            g = np.asarray(xy) - 0.014 * hd
            z = TOP + hh - 0.0775
        else:
            g = np.asarray(xy) - 0.035 * hd
            z = TOP + hh - 0.070
        r = mv(arm, [g[0], g[1], z], pitch=pitch, yaw=yaw, roll=0, path="auto", tag="look")
        if moved(r, 0.02) and r.orientation_error_deg < 6:
            return "cam_%s_wrist" % arm

    sgn = 1.0 if arm == "left" else -1.0
    for dx in ((0.04, 0.07) if shift_ok else ()):
        for pitch, yaw, hh in ((60, side, H), (45, side, H)):
            hd = heading_of_yaw(yaw)
            q = np.asarray(xy, float) + np.array([sgn * dx, 0.0])
            g = q - (0.014 if pitch == 60 else 0.035) * hd
            z = TOP + hh - (0.0775 if pitch == 60 else 0.070)
            r = mv(arm, [g[0], g[1], z], pitch=pitch, yaw=yaw, roll=0, path="auto", tag="look-s")
            if moved(r, 0.02) and r.orientation_error_deg < 6:
                P("look: shifted %.2f toward the centre" % dx)
                return "cam_%s_wrist" % arm
    return None

FALLBACK = [False]

def box_bright_mask(img, cam):
    box = None
    for prompt in ("slices of bread", "bread", "toast"):
        box = sam_box(prompt, cam, grow=0.03)
        if box is not None:
            break
    if box is None:
        return None
    c0, r0, c1, r1 = box[:4]
    a = balanced(img)[r0:r1, c0:c1]
    g = a.max(2).astype(np.uint8)
    thr, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = np.zeros(img.shape[:2], bool)
    m[r0:r1, c0:c1] = g > thr
    P("view: box fallback", box[:4], "otsu", thr, "px", int(m.sum()))
    return m

def crust_row(img, K, E, centre, radius, remaining_side=None):
    a = balanced(img)
    rr, cc = np.nonzero(bread_mask(img))
    if len(rr) < 200:
        return None
    xy = to_plane(rr, cc, K, E, TOP)[:, :2]
    near = np.linalg.norm(xy - centre, axis=1) < radius
    xy, rr, cc = xy[near], rr[near], cc[near]
    if len(rr) < 200:
        return None
    chroma = np.clip(a[rr, cc, 0] - a[rr, cc, 2], 0, 255).astype(np.uint8)
    cutoff, _ = cv2.threshold(chroma, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    crust = xy[chroma > cutoff]
    if len(crust) < 200:
        return None
    th, n, u, s, t, bands = find_bands(crust)
    row = [b for b in bands if .7 * BREAD_LENGTH < b["len"] < 1.3 * BREAD_LENGTH and .004 <= b["w"] < .034]
    if len(row) < 3:
        return None
    spacing = np.diff([b["s"] for b in row])
    if np.any((spacing <= .018) | (spacing >= .032)):
        if remaining_side is None or len(row) != 3:
            return None
        end, adjacent, opposite = row if remaining_side < 0 else row[::-1]
        if not .018 < abs(adjacent["s"] - opposite["s"]) < .032:
            return None
        if not 2 * HALF_T < abs(end["s"] - adjacent["s"]) <= .018:
            return None
        tm = .5 * (end["t0"] + end["t1"])
        mid = np.abs(t - tm) < 3 * HALF_T
        sides = []
        for b, percentile in ((end, 1.5), (adjacent, 98.5)):
            sel = mid & (s >= b["lo"] - .002) & (s <= b["hi"] + .002)
            if sel.sum() < 60:
                return None
            sides.append(float(np.percentile(remaining_side * s[sel], percentile)))
        gap = sides[0] - sides[1]
        if not .002 < gap < .016:
            return None
        if not bands_near_target([end], centre, n, remaining_side):
            return None
        end["observed_gap_mid"] = remaining_side * .5 * sum(sides)
    if max(b["t0"] for b in row) >= min(b["t1"] for b in row) - .5 * BREAD_LENGTH:
        return None
    return th, n, u, s, t, row


def bands_near_target(bands, guess, n, side):
    gs = float(guess @ n)
    return [b for b in bands if -0.026 < side * (b["s"] - gs) < 0.035 and 0.005 < b["w"] < 0.032]


def view(cam, centre, radius, target_side=None):
    img = robo.image(cam)
    K, E = cam_mats(cam)
    m = bread_mask(img)
    rr, cc = np.nonzero(m)
    W = to_plane(rr, cc, K, E, TOP)[:, :2] if len(rr) else np.zeros((0, 2))
    W = W[np.linalg.norm(W - np.asarray(centre)[None, :], axis=1) < radius] if len(W) else W
    if len(W) < 200:
        P("view: few bread px", len(rr), len(W))
        m = box_bright_mask(img, cam)
        if m is None:
            return None
        rr, cc = np.nonzero(m)
        if len(rr) < 200:
            return None
        W = to_plane(rr, cc, K, E, TOP)[:, :2]
        W = W[np.linalg.norm(W - np.asarray(centre)[None, :], axis=1) < radius]
        if len(W) < 200:
            P("view: few px near centre", len(W))
            return None
    th, n, u, s, t, bands = find_bands(W)
    bands = [b for b in bands if b["len"] > 0.05 and b["w"] < 0.034]
    if not bands and not FALLBACK[0]:
        FALLBACK[0] = True
        try:
            m2 = box_bright_mask(img, cam)
            if m2 is not None:
                rr2, cc2 = np.nonzero(m2)
                if len(rr2) >= 200:
                    W2 = to_plane(rr2, cc2, K, E, TOP)[:, :2]
                    W2 = W2[np.linalg.norm(W2 - np.asarray(centre)[None, :], axis=1) < radius]
                    if len(W2) >= 200:
                        th, n, u, s, t, bands = find_bands(W2)
                        bands = [b for b in bands if b["len"] > 0.05 and b["w"] < 0.034]
        finally:
            FALLBACK[0] = False
    missing_target = (target_side is not None and bands and
                      not bands_near_target(bands, centre, n, target_side))
    if TOAST_RANDOM and (not bands or missing_target):
        row = crust_row(img, K, E, centre, radius, target_side if STATE.get("used") else None)
        if row is not None and (not missing_target or bands_near_target(row[-1], centre, row[1], target_side)):
            if missing_target:
                P("wrist RGB recovered row near requested slice")
            th, n, u, s, t, bands = row
            P("wrist RGB recovered parallel crust row", len(bands))
    camx = float(E[:3, 3][:2] @ n)
    P("view %s th %.1f cam_s %.3f bands(s,lo,hi,len)=%s" % (
        cam, th, camx, [(round(b["s"], 3), round(b["lo"], 3), round(b["hi"], 3), round(b["len"], 3)) for b in bands]))
    if not bands:
        return None
    return {"th": th, "n": n, "u": u, "s": s, "t": t, "bands": bands, "cam_s": camx}

def band_centre(v, b):
    return b["s"] * v["n"] + 0.5 * (b["t0"] + b["t1"]) * v["u"]

LEFT_LOOKED = [False]

def rectify(im,K,E,center,axis):
    v,u=np.indices((240,240))
    other=np.array([-axis[1],axis[0]])
    xy=center+(u[:,:,None]-119.5)*.00032*axis+(v[:,:,None]-119.5)*.00032*other
    pts=np.dstack((xy,np.full((240,240),TOP))).reshape(-1,3)
    pc=(pts-E[:3,3])@E[:3,:3];depth=-pc[:,2]
    x=(K[0,2]+K[0,0]*pc[:,0]/depth).reshape(240,240)
    y=(K[1,2]-K[1,1]*pc[:,1]/depth).reshape(240,240)
    return cv2.remap(im,x.astype('f'),y.astype('f'),cv2.INTER_LINEAR)

def sample_crust(img):
    h, w = img.shape[:2]
    patch = img[int(.50*h):int(.58*h), int(.49*w):int(.51*w)]
    values = crust_chroma(patch).reshape(-1, 2)
    mu = np.median(values, axis=0)
    inverse = np.linalg.pinv(np.cov(values.T))
    d = values - mu
    cutoff = np.quantile(np.einsum("...i,ij,...j->...", d, inverse, d), .975)
    return mu, inverse, cutoff

def crust_chroma(img):
    rgb = np.maximum(1., img.astype(float))
    return np.log(rgb[:, :, [0, 2]] / rgb[:, :, 1:2])

def wrist_agent_target(frames, prior, o):
    if len(frames) != 2 or "crust_sample" not in prior:
        return None
    if np.linalg.norm(frames[1][1][:3, 3] - frames[0][1][:3, 3]) < HALF_T:
        return None
    n, u = prior["n"], prior["u"]
    center = prior["T"] - o * PITCH[0] * n
    panels = [rectify(img, K, E, center, n) for img, E, K in frames]
    points = robo.review_toast_crust(panels)
    if points is None:
        return None
    centers = []
    mu, inverse, cutoff = prior["crust_sample"]
    for panel, point in zip(panels, points):
        x, y = np.rint(point).astype(int)
        if not (4 <= x < 236 and 14 <= y < 226):
            return None
        patch = panel[y-14:y+15, x-4:x+5]
        d = crust_chroma(patch) - mu
        support = np.mean(np.einsum("...i,ij,...j->...", d, inverse, d) <= cutoff)
        if support < .5:
            P("Astra wrist: insufficient observed crust", support)
            return None
        target = center + (point[0]-119.5)*.00032*n + (point[1]-119.5)*.00032*u
        inward = -o * float((target-prior["T"]) @ n)
        if not HALF_T < inward < 1.5 * PITCH[0]:
            return None
        centers.append(target)
    if np.linalg.norm(centers[0]-centers[1]) > HALF_T:
        return None
    target = np.mean(centers, axis=0)
    P("Astra wrist: matched fresh crust", target)
    return dict(prior, T=target, tm=float(target@u), sc=float(target@n))

def measure_target(arm, guess, o, th0=0.0, frames=None):
    th = th0
    res = None
    for it in range(2):
        n = unit(th)
        cam_xy = guess - o * 0.5 * PITCH[0] * n
        cam = look_at(arm, cam_xy, before=frames if frames is not None and not frames else None)
        if not cam:
            return res
        if frames is not None:
            K, E = cam_mats(cam)
            frames.append((robo.image(cam), E, K))
        v = view(cam, guess, 0.075, target_side=o)
        if v is None:
            return res
        n = v["n"]
        th = v["th"]
        cands = bands_near_target(v["bands"], guess, n, o)
        if not cands:
            P("target: no band near the guess")
            return res
        b = max(cands, key=lambda q: o * q["s"])
        sel = (v["s"] >= b["lo"] - 0.002) & (v["s"] <= b["hi"] + 0.002)
        ss = v["s"][sel]
        edge = float(np.percentile(ss, 98.5)) if o > 0 else float(np.percentile(ss, 1.5))
        sc = edge - o * HALF_T
        inner = float(np.percentile(ss, 1.5)) if o > 0 else float(np.percentile(ss, 98.5))
        nb = [q for q in v["bands"] if 0.012 < o * (sc - q["s"]) < 0.040]
        gap_w = None
        if nb:
            q = max(nb, key=lambda q: o * q["s"])
            sq = v["s"][(v["s"] >= q["lo"] - 0.002) & (v["s"] <= q["hi"] + 0.002)]
            nb_edge = float(np.percentile(sq, 98.5)) if o > 0 else float(np.percentile(sq, 1.5))
            pitch = o * (edge - nb_edge)
            if 0.018 < pitch < 0.032:
                PITCH_SEEN.append(pitch)
                PITCH[0] = float(np.median(PITCH_SEEN))
                P("slice spacing seen %.4f -> %.4f" % (pitch, PITCH[0]))
        g_t = sc - o * 0.5 * PITCH[0]
        g = g_t
        if nb:
            gap_w = o * (inner - nb_edge)
            g_seen = 0.5 * (inner + nb_edge)
            if 0.002 < gap_w < 0.016 and abs(g_seen - g_t) < 0.005:
                g = 0.5 * (g + g_seen) if gap_w > 0.010 else g_seen
        if "observed_gap_mid" in b:
            g = b["observed_gap_mid"]
            P("remaining rack: using observed gap between slice edges", round(g, 4))
        tm = 0.5 * (b["t0"] + b["t1"])
        T = sc * n + tm * v["u"]
        P("target %s: band [%.3f,%.3f] edge %.3f -> centre s %.3f, gap %s -> finger at s %.3f (cam_s %.3f) xy (%.3f,%.3f) len %.3f" % (
            arm, b["lo"], b["hi"], edge, sc, None if gap_w is None else round(gap_w, 4), g, v["cam_s"], T[0], T[1], b["len"]))
        res = {"T": T, "g": g, "sc": sc, "th": th, "n": n, "u": v["u"], "tm": tm, "len": b["len"]}
        if abs(v["cam_s"] - g) < 0.008:
            return res
        guess = T
    return res

GRASP_TRIES = ((0.0, 0.22, 0.016), (-0.0015, 0.26, 0.022), (0.0015, 0.26, 0.022), (-0.0025, 0.28, 0.026))
PULL = 0.012
REGULAR_LIFT_OPENING = 0.10
LAST_DEPTH = [DEPTH]

def set_open(arm, opening):
    st = robo.state().arm(arm)
    if abs(st.gripper - opening) > 0.03:
        command_gripper(arm, robo.CLOSE)
        gg = command_gripper(arm, robo.OPEN, opening=opening)
        P("opening now %.3f" % gg.opening)

def hover_fix(arm, G, z):
    G = np.asarray(G, float)[:2]
    cmd = G.copy()
    for _ in range(2):
        c = np.asarray(robo.state().arm(arm).tcp_pos[:2], float)
        err = G - c
        if float(np.linalg.norm(err)) < 0.0015:
            break
        nxt = cmd + err
        if float(np.linalg.norm(nxt - G)) > 0.01:
            break
        r = mv(arm, [nxt[0], nxt[1], z], path="line", tag="hover-fix")
        if r is None or r.path is None:
            break
        c2 = np.asarray(robo.state().arm(arm).tcp_pos[:2], float)
        if float(np.linalg.norm(G - c2)) < float(np.linalg.norm(err)):
            cmd = nxt
        else:
            mv(arm, [cmd[0], cmd[1], z], path="line", tag="hover-fix")
            break
    if float(np.linalg.norm(cmd - G)) > 0.0005:
        c = np.asarray(robo.state().arm(arm).tcp_pos[:2], float)
        P("hover: commanded %.1f mm off the target, now %.1f mm from it" % (
            1000 * float(np.linalg.norm(cmd - G)), 1000 * float(np.linalg.norm(G - c))))
    return cmd

def bread_between_jaws(arm):
    img = robo.image("cam_" + arm + "_wrist")
    height, width = img.shape[:2]
    jaws = img[int(.57 * height):int(.76 * height), int(.484 * width):int(.516 * width)]
    red, green, blue = jaws.astype(np.float32).transpose(2, 0, 1)
    warm = (red - blue > 24) & (red - green > 5) & (green > 65)
    return bread_mask(jaws, balance=False).mean() >= 0.5 or warm.mean() >= 0.7


def usable_contact(receipt, arm):
    if not receipt.holding or not 0.01 < receipt.opening <= 0.20:
        return False
    return receipt.opening >= 0.05 or bread_between_jaws(arm)


def hover_crust(arm):
    img = robo.image("cam_" + arm + "_wrist")
    h, w = img.shape[:2]
    red, green, blue = img.astype(np.float32).transpose(2, 0, 1)
    mask = (red - blue > 24) & (green - blue > 12) & (red > .91 * green) & (green > 63)
    centre = mask[int(.46*h):int(.53*h), int(.472*w):int(.528*w)]
    tips = mask[int(.50*h):int(.58*h), int(.49*w):int(.51*w)]
    return centre.mean(), tips.mean()


def grasp(arm, tgt, o, pitches, allow_pull=False, du=0.0, tries=None, watch=False, confirm=False):
    th = tgt["th"]
    n = tgt["n"]
    yaw = wrap90(th)
    weak = None
    pfirst = None
    previous_hover = None
    blocked_descents = 0
    tl = GRASP_TRIES if tries is None else tries
    for attempt, (delta, opn, depth) in enumerate(tl):
        sg = tgt["sc"] + o * delta
        G = sg * n + (tgt["tm"] + du) * tgt["u"]
        set_open(arm, opn)
        pused = None
        plist = pitches if pfirst is None else (pfirst,) + tuple(q for q in pitches if q != pfirst)
        for p in plist:
            r = mv(arm, [G[0], G[1], TOP + 0.022], pitch=p, yaw=yaw, roll=0, path="auto", tag="hover")
            if moved(r, 0.012) and r.orientation_error_deg < 4:
                pused = p
                break
        if pused is None:
            P("grasp: no reachable hover")
            return None
        pfirst = pused
        Gc = hover_fix(arm, G, TOP + 0.022)
        if watch or confirm:
            centre, tips = hover_crust(arm)
            pose = np.array(robo.state().arm(arm).tcp_pos)
            visible = centre >= .4 and tips >= .6
            if confirm and not visible:
                P("fresh rack target absent at grasp hover", centre, tips)
                return None
            if previous_hover is not None and centre < .10 and tips < .15:
                p0, c0 = previous_hover
                if pused == p0 and np.linalg.norm(pose[:2] - c0[:2]) <= .011 and abs(pose[2] - c0[2]) <= .006:
                    P("rack target left the open jaws", centre, tips)
                    return "rescan"
            if visible and watch:
                tgt["crust_sample"] = sample_crust(robo.image("cam_%s_wrist" % arm))
            previous_hover = (pused, pose) if visible else None
        r = mv(arm, [Gc[0], Gc[1], TOP - depth], path="line", tag="descend")
        LAST_GRASP[0] = (np.array(G, float), float(robo.state().arm(arm).tcp_pos[2]), pused, yaw)
        z = robo.state().arm(arm).tcp_pos[2]
        if z > TOP - 0.006:
            if r is not None and r.blocked:
                blocked_descents += 1
            P("grasp: blocked at %.3f (attempt %d)" % (z, attempt))
            if (TOAST_RANDOM and z <= TOP) or (attempt == len(tl) - 1 and z < TOP + 0.022):
                if bread_between_jaws(arm):
                    pinch = command_gripper(arm, robo.CLOSE)
                    if usable_contact(pinch, arm):
                        LAST_DEPTH[0] = TOP - z
                        WEAK[0] = True
                        P("wrist-confirmed shallow grip opening", pinch.opening, "TCP z", z)
                        return pused
                    command_gripper(arm, robo.OPEN, opening=opn)
            mv(arm, [G[0], G[1], TOP + 0.03], path="line", tag="back")
            continue
        g = command_gripper(arm, robo.CLOSE)
        P("grip %s p%d z %.3f att %d: holding=%s opening=%s" % (arm, pused, z, attempt, g.holding, g.opening))
        if usable_contact(g, arm):
            WEAK[0] = g.opening < REGULAR_LIFT_OPENING
            LAST_DEPTH[0] = depth
            return pused
        if allow_pull and g.holding and 0.01 < g.opening < 0.05:
            pl = G + o * PULL * n
            mv(arm, [pl[0], pl[1], z], grip=1, path="line", tag="pull")
            command_gripper(arm, robo.OPEN, opening=opn)
            st = robo.state().arm(arm)
            mv(arm, [st.tcp_pos[0], st.tcp_pos[1], TOP + 0.03], path="line", tag="pull-up")
            return "pulled"
        command_gripper(arm, robo.OPEN, opening=opn)
        mv(arm, [G[0], G[1], TOP + 0.03], path="line", tag="back")
    if (watch and not STATE.get("wrist_reviewed") and previous_hover is not None
            and blocked_descents == len(tl) and len(tl) >= 2):
        P("every descent blocked despite visible crust; review adjacent slice")
        return "blocked_review"
    return None

def project(K, E, Q):
    o = E[:3, 3]
    pc = (Q - o[None, :]) @ E[:3, :3]
    zc = -pc[:, 2]
    zc_s = np.where(zc > 1e-3, zc, 1e-3)
    cols = K[0, 2] + K[0, 0] * pc[:, 0] / zc_s
    rows = K[1, 2] - K[1, 1] * pc[:, 1] / zc_s
    ok = (zc > 0.01) & (cols >= 0) & (cols < 639.5) & (rows >= 0) & (rows < 479.5)
    return rows, cols, ok

WEAK = [False]

def lift(arm):
    st = robo.state().arm(arm)
    c = st.tcp_pos
    if WEAK[0]:
        z = c[2]
        while z < TOP + 0.064:
            z = min(TOP + 0.065, z + (0.005 if z < TOP + 0.01 else 0.012))
            mv(arm, [c[0], c[1], z], grip=1, path="line", tag="slift")
            if robo.state().arm(arm).gripper < 0.02:
                break
    else:
        mv(arm, [c[0], c[1], TOP + 0.065], grip=1, path="line", tag="lift")
    st = robo.state().arm(arm)
    P("after lift: opening %.3f tcp %s" % (st.gripper, f3(st.tcp_pos)))
    return st.gripper > 0.02 and st.tcp_pos[2] > TOP + 0.03

def slice_geometry(pg, pc):
    d = math.radians(pg - pc)
    cdist = BREAD_HEIGHT / 2 - LAST_DEPTH[0]
    off_h = cdist * math.sin(d)
    off_z = -cdist * math.cos(d)
    low = off_z - ((BREAD_LENGTH / 2) * abs(math.sin(d)) + BREAD_HEIGHT / 2 * math.cos(d))
    return off_h, off_z, low

def gentle(arm, xyz, pc, yaw, tag):
    st = robo.state().arm(arm)
    c = np.array(st.tcp_pos, float)
    t = np.array(xyz, float)
    k = int(math.ceil(np.linalg.norm(t - c) / 0.015))
    r = None
    for i in range(1, k + 1):
        q = c + (t - c) * (i / float(k))
        r = mv(arm, q, pitch=pc, yaw=yaw, roll=0, grip=1, path="line", tag=tag)
        if not moved(r, 0.02):
            return mv(arm, t, pitch=pc, yaw=yaw, roll=0, grip=1, path="auto", tag=tag + "a")
        if robo.state().arm(arm).gripper < 0.02:
            P("gentle: slice lost on the way")
            return r
    return r

REL_UP1 = 0.010

def release(arm, fit):
    command_gripper(arm, robo.OPEN, opening=REL_OPEN)
    st = robo.state().arm(arm)
    c = np.array(st.tcp_pos, float)
    mv(arm, [c[0], c[1], c[2] + REL_UP1], grip=0, path="line", tag="rel-up")
    wide = 1.0
    if len(STATE["used"]) > 0:
        hg = float(fit["slot_d"]) - 0.017
        wide = max(REL_OPEN, float(np.interp(2.0 * hg, FREE_GAP_M, FREE_OPENING)))
    if wide >= 0.99:
        command_gripper(arm, robo.OPEN)
    else:
        command_gripper(arm, robo.OPEN, opening=wide)
    st = robo.state().arm(arm)
    c1 = np.array(st.tcp_pos, float)
    pr = math.radians(float(st.pitch))
    hd = heading_of_yaw(float(st.yaw))
    pdir = np.array([math.cos(pr) * hd[0], math.cos(pr) * hd[1], -math.sin(pr)])
    r = mv(arm, c1 - 0.03 * pdir, grip=0, path="line", tag="rel-back")
    c2 = np.array(robo.state().arm(arm).tcp_pos, float)
    mv(arm, [c2[0], c2[1], max(c2[2] + 0.01, c[2] + 0.08)], grip=0, path="line", tag="away")
    command_gripper(arm, robo.OPEN)
    P("release: wide %.2f back-out %s" % (wide, "ok" if moved(r, 0.01) else "no"))

def tamp(arm, slot, fit):
    try:
        yaw = wrap90(ang(fit["ly"]))
        hd = heading_of_yaw(yaw)
        command_gripper(arm, robo.CLOSE)
        ok = False
        for pitch in (60, 45):
            sp, cp = math.sin(math.radians(pitch)), math.cos(math.radians(pitch))
            g = np.asarray(slot, float) - TIP * cp * hd
            z0 = float(fit["top"]) + 0.085 + TIP * sp
            r = mv(arm, [g[0], g[1], z0], pitch=pitch, yaw=yaw, roll=0, grip=1, path="auto", tag="tamp-over")
            if moved(r, 0.012):
                ok = True
                break
        if not ok:
            command_gripper(arm, robo.OPEN)
            return
        z_min = float(fit["top"]) + 0.004 + TIP * sp
        z = float(robo.state().arm(arm).tcp_pos[2])
        stall = 0
        for _ in range(12):
            if z <= z_min + 0.002 or stall >= 2:
                break
            zt = max(z_min, z - 0.02)
            mv(arm, [g[0], g[1], zt], grip=1, path="line", tag="tamp")
            z2 = float(robo.state().arm(arm).tcp_pos[2])
            stall = stall + 1 if z2 > z - 0.003 else 0
            z = min(z, z2)
        P("tamp: fingertips from %.3f down to %.3f (toaster top %.3f)" % (z0 - TIP * sp, z - TIP * sp, fit["top"]))
        c = robo.state().arm(arm).tcp_pos
        mv(arm, [c[0], c[1], c[2] + 0.07], grip=1, path="line", tag="tamp-up")
        command_gripper(arm, robo.OPEN)
    except ValueError as e:
        P("tamp failed", e)

def carried_center(arm, tcp, fit):
    xy = np.arange(-BREAD_LENGTH, BREAD_LENGTH, 0.004)
    z = np.arange(-1.25 * BREAD_HEIGHT, 0.25 * BREAD_HEIGHT, 0.004)
    points = np.array(np.meshgrid(xy, xy, z, indexing="ij")).reshape(3, -1).T
    for cam in ("cam_head", "cam_" + arm + "_wrist"):
        img = robo.image(cam)
        K, E = cam_mats(cam)
        mask = cv2.dilate(bread_mask(img).astype(np.uint8), np.ones((3, 3), np.uint8))
        rows, cols, ok = project(K, E, points + tcp)
        points = points[ok][mask[np.rint(rows[ok]).astype(int), np.rint(cols[ok]).astype(int)] > 0]
        if len(points) < 50:
            return None
    normal = np.asarray(fit["ly"])
    along = np.asarray(fit["u"])
    lateral = points[:, :2] @ normal
    longitudinal = points[:, :2] @ along
    h = np.percentile(points[:, 2], [5, 95])
    w = np.percentile(lateral, [5, 95])
    ends = np.percentile(longitudinal, [2, 98])
    if (h[1] - h[0] < 0.4 * BREAD_HEIGHT or w[1] - w[0] > 0.4 * BREAD_LENGTH or
            not 0.55 * BREAD_LENGTH < ends[1] - ends[0] < 1.35 * BREAD_LENGTH):
        return None
    offset = np.mean(w) * normal + np.mean(ends) * along
    if np.linalg.norm(offset) > 0.5 * BREAD_LENGTH:
        return None
    return offset


def wrist_stripe_offset(img):
    height, width = img.shape[:2]
    red, green, blue = img.astype(np.float32).transpose(2, 0, 1)
    mask = (red - blue > 18) & (green - blue > 10) & (green > 80) & (red > 95)
    centres = []
    for fraction in (0.35, 0.40, 0.45, 0.50):
        row = int(height * fraction)
        line = (mask[row - 2:row + 3].mean(axis=0) >= 0.6).astype(np.uint8)
        line = cv2.morphologyEx(line[None, :], cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8)).ravel()
        edges = np.flatnonzero(np.diff(np.r_[0, line, 0].astype(int)))
        candidates = [(left + right) / 2 for left, right in edges.reshape(-1, 2)
                      if 0.018 * width < right - left < 0.15 * width and left > 0.25 * width and right < 0.75 * width]
        if candidates:
            centre = min(candidates, key=lambda x: abs(x - width / 2))
            if abs(centre - width / 2) < 0.13 * width:
                centres.append(centre)
    if len(centres) < 3 or np.ptp(centres) > 0.035 * width:
        return None
    return float(np.median(centres) - width / 2)


def slot_edge_offset(arm, slot, fit):
    cam = "cam_" + arm + "_wrist"
    img = robo.image(cam)
    dx = wrist_stripe_offset(img)
    if dx is None:
        return None
    K, E = cam_mats(cam)
    h, w = img.shape[:2]
    z = robo.state().arm(arm).tcp_pos[2] + LAST_DEPTH[0]
    p = to_plane([0.425 * h], [0.5 * w + dx], K, E, z)[0, :2]
    return float((p - slot) @ fit["ly"])


def enter_second_slot(arm, g, slot, fit, low, target_z):
    half_width = fit["slot_width"] / 2
    rim = fit["top"] - low
    last = slot_edge_offset(arm, slot, fit)
    for z in (rim + half_width, max(target_z, rim - half_width)):
        st = robo.state().arm(arm)
        old_z = float(st.tcp_pos[2])
        if z >= old_z:
            continue
        mv(arm, [g[0], g[1], z], grip=1, path="line", tag="approach-rim")
        actual = robo.state().arm(arm)
        now = slot_edge_offset(arm, slot, fit)
        P("slot entry probe", z, actual.tcp_pos[2], last, now, actual.gripper)
        if actual.gripper < 0.02:
            return None
        if last is not None:
            if now is None:
                mv(arm, [g[0], g[1], old_z], grip=1, path="line", tag="recover-edge")
                return None
            if abs(now) > half_width - HALF_T and abs(now) - abs(last) > HALF_T:
                mv(arm, [g[0], g[1], old_z], grip=1, path="line", tag="clear-edge")
                g = g - float(np.clip(now, -half_width, half_width)) * fit["ly"]
                mv(arm, [g[0], g[1], old_z], grip=1, path="line", tag="center-edge")
                mv(arm, [g[0], g[1], z], grip=1, path="line", tag="return-to-edge")
                now = slot_edge_offset(arm, slot, fit)
        last = now
    return g


def slot_visibly_empty(arm, slot, fit):
    camera = "cam_" + arm + "_wrist"
    img = robo.image(camera)
    K, E = cam_mats(camera)

    def strip(length, offsets):
        along, across = np.meshgrid(np.linspace(-length, length, 15), offsets)
        xy = slot + along.reshape(-1, 1) * fit["lx"] + across.reshape(-1, 1) * fit["ly"]
        points = np.column_stack((xy, np.full(len(xy), fit["top"])))
        row, col, valid = project(K, E, points)
        if not valid.all():
            return None
        return img[np.rint(row).astype(int), np.rint(col).astype(int)].astype(float)

    cavity = strip(.042, [-.004, 0., .004])
    if cavity is None:
        return False
    red, green, blue = cavity.T
    warm = (red - blue > 24) & (red - green > 5) & (green > 65)
    if (cavity.max(1) < 95).mean() <= .8 or warm.mean() >= .05:
        return False
    brightness = []
    for side in (-1, 0, 1):
        pixels = strip(.038, np.array([-.002, 0., .002]) + side * .46 * fit["slot_d"])
        if pixels is None:
            return False
        brightness.append(float(np.median(pixels.max(1))))
    return min(brightness[0], brightness[2]) > brightness[1] + 35


def place(arm, slot, fit, pg, from_handover=False, preferred_pitch=None):
    ly = fit["ly"]
    yaw = wrap90(ang(ly))
    hd = heading_of_yaw(yaw)
    top_t = fit["top"]
    st = robo.state().arm(arm)
    cur = np.array(st.tcp_pos)
    yaw_g = st.yaw if st.pitch < 85 else None
    cands = [pg, 60, 45, 30, 20, 0] if arm == "left" else [pg, 60, 45, 30]
    if TOAST_RANDOM and preferred_pitch in cands:
        cands = [preferred_pitch] + cands
    seen = []
    for pc in cands:
        if pc in seen or pc > pg or (arm == "left" and pg - pc > 20):

            continue
        seen.append(pc)
        off_h, off_z, low = slice_geometry(pg, pc)
        g = np.asarray(slot) - off_h * hd
        zc = top_t + 0.018 - low
        if TOAST_RANDOM and not from_handover:
            corner = math.hypot(BREAD_HEIGHT, BREAD_LENGTH / 2)
            zc = max(zc, top_t + corner + 2 * HALF_T)
        zsafe = TOP + 0.02 - low
        if pc != pg:

            st = robo.state().arm(arm)
            c = st.tcp_pos
            r = mv(arm, [c[0], c[1], max(c[2], zsafe)], pitch=pc, yaw=wrap90(st.yaw) if st.pitch < 85 else None,
                   roll=0, grip=1, path="auto", tag="turn%d" % pc)
            if not moved(r, 0.02):
                continue
        st = robo.state().arm(arm)
        c = np.array(st.tcp_pos)
        zt = max(zc, zsafe)
        mid = 0.5 * (c[:2] + g)
        r = mv(arm, [c[0], c[1], max(c[2], min(zt, c[2] + 0.06))], grip=1, path="line", tag="rise")
        slow = WEAK[0] and pc == pg
        if slow:
            r = gentle(arm, [mid[0], mid[1], zt], pc, yaw, "mid%d" % pc)
        else:
            r = mv(arm, [mid[0], mid[1], zt], pitch=pc, yaw=yaw, roll=0, grip=1, path="auto", tag="mid%d" % pc)
        if from_handover and moved(r, 0.012):
            offset = carried_center(arm, np.array(robo.state().arm(arm).tcp_pos), fit)
            if offset is not None:
                P("carried slice relative to TCP (m)", offset)
                g = np.asarray(slot) - offset
        if slow:
            r = gentle(arm, [g[0], g[1], zc], pc, yaw, "over%d" % pc)
        else:
            r = mv(arm, [g[0], g[1], zc], pitch=pc, yaw=yaw, roll=0, grip=1, path="auto", tag="over%d" % pc)
        if not moved(r, 0.012):
            if TOAST_RANDOM and (arm == "left" or WEAK[0]):
                lateral = (np.array(robo.state().arm(arm).tcp_pos[:2]) - g) @ ly
                if abs(lateral) > HALF_T:
                    continue
            r = mv(arm, [g[0], g[1], zc - 0.02], pitch=pc, yaw=yaw, roll=0, grip=1, path="auto", tag="over%db" % pc)
            if not moved(r, 0.012):
                continue
        st = robo.state().arm(arm)
        if st.gripper < 0.02:
            P("place: slice lost during carry")
            return False
        g = hover_fix(arm, g, st.tcp_pos[2])
        zr = top_t - 0.06 - low
        zr = max(zr, top_t + (0.018 if pc >= 50 else 0.02))
        if TOAST_RANDOM and STATE["used"] and not from_handover and pc == pg:
            g = enter_second_slot(arm, g, slot, fit, low, zr)
            if g is None:
                return False
        r = mv(arm, [g[0], g[1], zr], grip=1, path="line", tag="lower")
        z = robo.state().arm(arm).tcp_pos[2]
        if z > zr + 0.005:

            lxv = fit["lx"]
            best = (z, g)
            if TOAST_RANDOM:
                across = float((g - np.asarray(robo.state().arm(arm).tcp_pos[:2])) @ ly)
                if (not from_handover and z + low <= top_t - 2 * HALF_T
                        and abs(across) < fit["slot_width"] / 2 and bread_between_jaws(arm)):
                    P("release after contact below the rim", z + low, top_t, across)
                    release(arm, fit)
                    return True
            probes = [(0.003, 0.0), (-0.003, 0.0), (0.006, 0.0), (-0.006, 0.0),
                      (0.0, 0.003), (0.0, -0.003), (0.009, 0.0), (-0.009, 0.0)]
            if TOAST_RANDOM and abs(across) > HALF_T / 2:
                limit = min(0.25 * fit["slot_d"], 0.5 * fit["slot_width"])
                probes.insert(0, (0., float(np.clip(across, -limit, limit))))
            for dv in probes:
                gg = g + dv[0] * lxv + dv[1] * ly
                clear_z = best[0] + 0.012
                if TOAST_RANDOM and not from_handover:
                    clear_z = max(zc, clear_z)
                mv(arm, [best[1][0], best[1][1], clear_z], grip=1, path="line", tag="nudge-up")
                mv(arm, [gg[0], gg[1], clear_z], grip=1, path="line", tag="nudge-side")
                r = mv(arm, [gg[0], gg[1], zr], grip=1, path="line", tag="nudge-down")
                z2 = robo.state().arm(arm).tcp_pos[2]
                if z2 < best[0] - 0.002:
                    best = (z2, gg)
                if z2 <= zr + 0.005:
                    break
            if abs(robo.state().arm(arm).tcp_pos[2] - best[0]) > 0.003:
                mv(arm, [best[1][0], best[1][1], best[0] + 0.012], grip=1, path="line", tag="nudge-up")
                mv(arm, [best[1][0], best[1][1], zr], grip=1, path="line", tag="nudge-best")
            z = robo.state().arm(arm).tcp_pos[2]
            g = best[1]
            P("nudged: z %.3f (target %.3f)" % (z, zr))

        if z <= zr + 0.02:
            zd = top_t + (0.004 if pc >= 50 else 0.008)
            if zd < z - 0.003:
                mv(arm, [g[0], g[1], zd], grip=1, path="line", tag="seat")
                z2 = robo.state().arm(arm).tcp_pos[2]
                mv(arm, [g[0], g[1], z2 + 0.003], grip=1, path="line", tag="unload")
                P("seated: z %.3f (lowest target %.3f)" % (z2, zd))
                z = z2 + 0.003
        P("release at z %.3f (target %.3f) pitch %d" % (z, zr, pc))
        release(arm, fit)
        if not TOAST_RANDOM and slot_visibly_empty(arm, slot, fit):
            P("wrist sees empty slot after withdrawal", slot)
            return None
        return True
    P("place: no reachable pose over the slot")
    return False

HOME_TCP = {}
LAST_GRASP = [None]

def left_place_pitch(slot, fit):
    ly = fit["ly"]
    yaw = wrap90(ang(ly))
    for p in (60, 45, 30):
        off_h, off_z, low = slice_geometry(p, p)
        zc = fit["top"] + 0.018 - low
        r = mv("left", [slot[0], slot[1], zc], pitch=p, yaw=yaw, roll=0, path="auto", tag="reach%d" % p)
        if moved(r, 0.012) and r.orientation_error_deg < 5:
            park_arm("left")
            return p
    park_arm("left")
    return None

def put_back(arm):
    if LAST_GRASP[0] is None:
        return
    G, z, p, yaw = LAST_GRASP[0]
    st = robo.state().arm(arm)
    c = st.tcp_pos
    mv(arm, [c[0], c[1], max(c[2], TOP + 0.08)], grip=1, path="line", tag="pb-up")
    mv(arm, [G[0], G[1], TOP + 0.08], pitch=p, yaw=yaw, roll=0, grip=1, path="auto", tag="pb-over")
    mv(arm, [G[0], G[1], z + 0.004], grip=1, path="line", tag="pb-down")
    command_gripper(arm, robo.OPEN, opening=0.26)
    st = robo.state().arm(arm)
    mv(arm, [st.tcp_pos[0], st.tcp_pos[1], TOP + 0.06], path="line", tag="pb-away")
    P("put the slice back")

def park_arm(arm):
    for a in (("left", "right") if arm == "both" else (arm,)):
        c = robo.state().arm(a).tcp_pos
        if c[2] < 1.0:
            mv(a, [c[0], c[1], min(1.05, c[2] + 0.08)], path="line", tag="park-lift")
        origin = HOME_TCP[a]
        # Withdraw above the near side of the workspace with the wrist facing down.
        target = [origin[0], origin[1], origin[2] + BREAD_HEIGHT]
        mv(a, target, pitch=60, yaw=0, roll=0, tag="park")

HANDOVER = True
HO_S = (-0.08, -0.17)
HO_DU = -0.045
HO_D_MIN = 0.042
HO_PL = (45, 60, 30)
HO_PR = 60
HO_REACH = {}


def left_slot_pitch(fit, used):
    free = [i for i in range(len(fit["slots"])) if i not in used]
    if not free:
        return None
    i = min(free, key=lambda j: fit["slots"][j][0])
    if i not in HO_REACH:
        HO_REACH[i] = left_place_pitch(fit["slots"][i], fit)
    return HO_REACH[i]

def ho_turn_back_and_put(pg, yaw_g):
    st = robo.state().arm("left")
    c = st.tcp_pos
    mv("left", [c[0], c[1], 1.0], grip=1, path="line", tag="ho-up2")
    mv("left", [c[0], c[1], 1.0], pitch=pg, yaw=yaw_g, roll=0, grip=1, path="line", tag="ho-unturn")
    put_back("left")

def ho_spot(fit):
    lx = np.asarray(fit["lx"], float)
    ly = np.asarray(fit["ly"], float)
    cen = np.asarray(fit["cen"], float)
    L = float(fit["L"])
    W = float(fit["W"])
    xmin = cen[0] - 0.5 * (L * abs(lx[0]) + W * abs(ly[0]))
    return (min(HO_S[0], xmin - 0.12), HO_S[1])

def handover(fit, tgt, used):
    o = 1.0
    S = ho_spot(fit)
    pg = None
    for rm in range(2):
        if rm == 1:

            tgt2 = measure_target("left", tgt["T"], o, tgt["th"])
            if tgt2 is None:
                return "nograsp"
            tgt = tgt2
        t0 = tgt["tm"] - 0.5 * tgt["len"]
        du = max(HO_DU, t0 + 0.006 - tgt["tm"])
        d_est = max(-du, HO_D_MIN)
        pg = grasp("left", tgt, o, HO_PL, allow_pull=False, du=du, tries=GRASP_TRIES[2 * rm:2 * rm + 2])
        if pg is not None:
            break
    if pg is None:
        return "nograsp"
    G, z_g, pused, yaw_g = LAST_GRASP[0]
    weak = WEAK[0]
    if not lift("left"):
        return "liftlost"
    depth_g = (TOP - 0.0015) - z_g

    c = robo.state().arm("left").tcp_pos
    zc = 1.0
    if weak:
        gentle("left", [c[0], c[1], zc], pg, yaw_g, "ho-up")
        gentle("left", [S[0], S[1], zc], pg, yaw_g, "ho-carry")
    else:
        mv("left", [c[0], c[1], zc], grip=1, path="line", tag="ho-up")
        mv("left", [S[0], S[1], zc], pitch=pg, yaw=yaw_g, roll=0, grip=1, path="line", tag="ho-carry")
    r = mv("left", [S[0], S[1], zc], pitch=pg, yaw=-90.0, roll=0, grip=1, path="line", tag="ho-turn")
    st = robo.state().arm("left")
    if st.gripper < 0.02:
        P("ho: slice lost on the carry")
        return "lost"
    if not moved(r, 0.015):
        P("ho: turn not reached")
        ho_turn_back_and_put(pg, yaw_g)
        return "back"

    below = BREAD_HEIGHT - depth_g
    zt = TABLE_Z + below
    mv("left", [S[0], S[1], zt + 0.02], grip=1, path="line", tag="ho-down")
    r = mv("left", [S[0], S[1], zt - 0.008], grip=1, path="line", tag="ho-set")
    st = robo.state().arm("left")
    lc = st.tcp_pos
    P("ho: left set at z %.3f (contact %.3f) opening %.3f yaw %.0f" % (lc[2], zt, st.gripper, st.yaw))
    if st.gripper < 0.02:
        P("ho: slice lost at the set-down")
        return "lost"

    ztop = TABLE_Z + BREAD_HEIGHT
    xg = lc[0] + d_est
    yg = lc[1]
    zg = ztop - 0.020
    set_open("right", 0.30)
    mv("right", [xg + 0.12, yg, 1.0], pitch=HO_PR, yaw=90.0, roll=0, path="auto", tag="ho-r-far")
    mv("right", [xg, yg, 1.0], pitch=HO_PR, yaw=90.0, roll=0, path="line", tag="ho-r-over")
    held = None
    for k, (dy, dz) in enumerate(((0.0, 0.0), (0.0, -0.006), (0.004, -0.004), (-0.004, -0.004))):
        r = mv("right", [xg, yg + dy, zg + 0.05], pitch=HO_PR, yaw=90.0, roll=0, path="line", tag="ho-r-hover")
        if not moved(r, 0.012):
            r = mv("right", [xg, yg + dy, zg + 0.05], pitch=HO_PR, yaw=90.0, roll=0, path="auto", tag="ho-r-hover2")
            if not moved(r, 0.012):
                P("ho: right hover not reached")
                break
        r = mv("right", [xg, yg + dy, zg + dz], path="line", tag="ho-r-down")
        zr = robo.state().arm("right").tcp_pos[2]
        g = command_gripper("right", robo.CLOSE)
        P("ho: right grip try %d z %.3f (target %.3f): holding=%s opening=%s" % (k, zr, zg + dz, g.holding, g.opening))
        if usable_contact(g, "right"):
            held = (g.opening, zr)
            break
        command_gripper("right", robo.OPEN, opening=0.30)
        mv("right", [xg, yg + dy, zg + 0.05], path="line", tag="ho-r-back")
    if held is None:
        command_gripper("right", robo.OPEN)
        park_arm("right")
        ho_turn_back_and_put(pg, yaw_g)
        return "back"

    command_gripper("left", robo.OPEN)
    c = robo.state().arm("left").tcp_pos
    mv("left", [c[0], c[1], c[2] + 0.04], path="line", tag="ho-l-up")
    mv("left", [c[0] - 0.10, c[1] - 0.02, c[2] + 0.07], path="line", tag="ho-l-back")
    mv("left", [-0.25, -0.20, 1.0], pitch=30, yaw=0, roll=0, path="auto", tag="ho-l-park")
    park_arm("left")
    LAST_DEPTH[0] = max(0.012, min(0.03, ztop - held[1]))
    WEAK[0] = held[0] < REGULAR_LIFT_OPENING
    if not lift("right"):
        P("ho: lost on the right lift")
        return "lost"
    free = [i for i in range(len(fit["slots"])) if i not in used]
    si = max(free, key=lambda i: fit["slots"][i][0])
    ok = place("right", fit["slots"][si], fit, HO_PR, from_handover=True)
    SUMMARY.append("ho right opening %.3f %s" % (held[0], "placed" if ok else "not placed"))
    if ok:
        used.append(si)
        return "placed"
    return "lost"

def slice_pass(fit, bread_xy, used, placed, rnd):

    cam = look_at("left", bread_xy, H=0.16, shift_ok=True)
    ov = view(cam, bread_xy, 0.15) if cam else None
    if ov is None:
        for alt in list(ALT_BREAD):
            P("no rack at (%.3f,%.3f): the other candidate (%.3f,%.3f)" % (bread_xy[0], bread_xy[1], alt[0], alt[1]))
            cam = look_at("left", alt, H=0.16, shift_ok=True)
            ov = view(cam, alt, 0.15) if cam else None
            if ov is not None:
                ALT_BREAD[:] = [np.asarray(bread_xy, float)]
                STATE["bread"] = np.asarray(alt, float)
                break
    park_arm("left")
    if ov is None:
        P("no rack view")
        return placed
    n = ov["n"]
    th = ov["th"]
    cents = sorted([band_centre(ov, b) for b in ov["bands"]], key=lambda c: float(c @ n))
    P("overview slices:", [tuple(np.round(c, 3)) for c in cents])

    while len(cents) > 2 and float((cents[-1] - cents[-2]) @ n) > 0.045:
        P("overview: drop the outlying band at", tuple(np.round(cents[-1], 3)))
        cents = cents[:-1]
    while len(cents) > 2 and float((cents[1] - cents[0]) @ n) > 0.045:
        P("overview: drop the outlying band at", tuple(np.round(cents[0], 3)))
        cents = cents[1:]
    if len(cents) >= 3:
        d = np.diff([float(c @ n) for c in cents])
        if 0.018 < float(np.median(d)) < 0.032:
            PITCH_SEEN.append(float(np.median(d)))
            PITCH[0] = float(np.median(PITCH_SEEN))
            P("overview slice spacing %.4f" % PITCH[0])
    ends = {"right": np.asarray(cents[-1], float), "left": np.asarray(cents[0], float)}
    taken = {"right": 0, "left": 0}
    failed = {}
    tries = 0
    k = placed
    far = float(ends["right"][0]) <= RIGHT_MIN_X
    while placed < 2 and tries < (5 if rnd == 0 else 4):
        order = []
        if float(ends["right"][0]) > RIGHT_MIN_X:
            order.append("right")
        order.append("left")
        if "right" not in order:
            order.append("right")
        if rnd >= 2:
            order = order[::-1]
        done = False
        for arm in order:
            if taken["right"] + taken["left"] >= 3:
                break
            if failed.get(arm, 0) >= 2:
                continue
            if rnd > 0 and steps_left() < RESERVE + PER_SLICE:
                P("repair: %d steps left, stop" % steps_left())
                return placed
            if arm == "left" and far and HANDOVER and failed.get("ho", 0) < 2 and left_slot_pitch(fit, used) is None:

                if steps_left() < RESERVE + 280:
                    P("ho: %d steps left, stop" % steps_left())
                    return placed
                tries += 1
                P("--- slice %d: hand-over, left arm takes the right end (%.3f,%.3f)" % (k, ends["right"][0], ends["right"][1]))
                tgt = measure_target("left", ends["right"], 1.0, th)
                if tgt is None:
                    failed["ho"] = failed.get("ho", 0) + 1
                    park_arm("left")
                    continue
                res = handover(fit, tgt, used)
                P("ho result:", res)
                SUMMARY.append("ho " + res)
                if res == "placed":
                    placed += 1
                    taken["left"] += 1
                    ends["right"] = tgt["T"] - PITCH[0] * tgt["n"]
                    park_arm("right")
                    k += 1
                    done = True
                    break
                command_gripper("left", robo.OPEN)
                park_arm("left")
                if res == "nograsp":
                    failed["ho"] = failed.get("ho", 0) + 1
                    continue
                if res in ("liftlost", "back"):
                    failed["ho"] = failed.get("ho", 0) + 1
                    done = True
                    break
                failed["ho"] = failed.get("ho", 0) + 1
                taken["left"] += 1
                ends["right"] = tgt["T"] - PITCH[0] * tgt["n"]
                command_gripper("right", robo.OPEN)
                park_arm("right")
                done = True
                break
            if arm == "left" and far and HANDOVER and failed.get("ho", 0) >= 2 and left_slot_pitch(fit, used) is None:
                continue
            tries += 1
            o = 1.0 if arm == "right" else -1.0
            guess = ends[arm]
            P("--- slice %d: %s arm, guess (%.3f,%.3f)" % (k, arm, guess[0], guess[1]))
            LEFT_LOOKED[0] = False
            tgt = measure_target(arm, guess, o, th)
            if LEFT_LOOKED[0]:
                park_arm("left")
            if tgt is None:
                failed[arm] = failed.get(arm, 0) + 2
                park_arm(arm)
                continue
            pitches = (60, 45, 75, 90)
            if arm == "left":
                free = [i for i in range(len(fit["slots"])) if i not in used]
                if free:
                    pl = left_slot_pitch(fit, used)
                    if pl is not None:
                        pitches = (pl,) + tuple(q for q in (60, 45, 75, 90, 30) if q != pl and q >= pl)
                        P("left arm: slot reachable at pitch %d -> grasp pitches %s" % (pl, pitches))
                    elif rnd > 0:

                        P("repair: left arm cannot reach a free slot, skip it")
                        failed["left"] = 2
                        tries -= 1
                        continue
            pg = grasp(arm, tgt, o, pitches, allow_pull=False, watch=TOAST_RANDOM)
            if pg in ("rescan", "blocked_review"):
                exhausted = pg == "blocked_review"
                pg = None
                if steps_left() >= RESERVE + PER_SLICE:
                    c = np.array(robo.state().arm(arm).tcp_pos)
                    clear = mv(arm, [c[0], c[1], c[2] + .025], path="line", tag="rescan-up")
                    if clear is not None and clear.reached and not clear.blocked:
                        guess = tgt["T"] - o * PITCH[0] * tgt["n"]
                        frames = []
                        fresh = measure_target(arm, guess, o, th, frames=frames)
                        inward = -o * float((fresh["T"]-tgt["T"]) @ tgt["n"]) if fresh is not None else 0.
                        if (exhausted or not HALF_T < inward < 1.5 * PITCH[0]) and not STATE.get("wrist_reviewed"):
                            fresh = None
                            if len(frames) >= 2:
                                STATE["wrist_reviewed"] = True
                                fresh = wrist_agent_target(frames[-2:], tgt, o)
                        if fresh is not None:
                            inward = -o * float((fresh["T"] - tgt["T"]) @ tgt["n"])
                            if HALF_T < inward < 1.5 * PITCH[0]:
                                P("fresh adjacent rack target", inward)
                                tgt = fresh
                                pg = grasp(arm, tgt, o, pitches, tries=GRASP_TRIES[1:], confirm=True)
            if pg == "pulled":
                tgt2 = measure_target(arm, tgt["T"] + o * 0.006 * tgt["n"], o, th)
                pg = grasp(arm, tgt2, o, pitches) if tgt2 is not None else None
                if tgt2 is not None:
                    tgt = tgt2
            if pg is None:
                failed[arm] = failed.get(arm, 0) + 1
                command_gripper(arm, robo.OPEN)
                park_arm(arm)
                continue
            if not lift(arm):
                P("lost after lift: retry the same slice")
                failed[arm] = failed.get(arm, 0) + 1
                command_gripper(arm, robo.OPEN)
                park_arm(arm)
                ends[arm] = tgt["T"]
                done = True
                break
            taken[arm] += 1
            ends[arm] = tgt["T"] - o * PITCH[0] * tgt["n"]
            free = [i for i in range(len(fit["slots"])) if i not in used]
            si = min(free, key=lambda i: fit["slots"][i][0]) if arm == "left" else max(free, key=lambda i: fit["slots"][i][0])
            tested_pitch = HO_REACH.get(si) if TOAST_RANDOM and arm == "left" else None
            ok = place(arm, fit["slots"][si], fit, pg, preferred_pitch=tested_pitch)
            if ok is False and robo.state().arm(arm).gripper > 0.02:
                put_back(arm)
                taken[arm] -= 1
                ends[arm] = tgt["T"]
                failed[arm] = failed.get(arm, 0) + 2
            park_arm(arm)
            if ok:
                placed += 1
                used.append(si)
            k += 1
            done = True
            break
        if not done:
            P("slice %d not taken" % k)
            break
    return placed

def main():
    P("task:", robo.task)
    for a in ("left", "right"):
        HOME_TCP[a] = tuple(robo.state(0).arm(a).tcp_pos)
    bread_xy, toaster_xy, ztop = head_rough()
    if bread_xy is None or toaster_xy is None:
        P("Could not locate bread and toaster in this frame")
        return
    z_guess = TOASTER_TOP if ztop is None or abs(ztop - TOASTER_TOP) > 0.07 else float(ztop)
    fit = measure_toaster(toaster_xy, z_guess)
    park_arm("right")
    if fit is None:
        P("no toaster")
        return
    STATE["fit"] = fit
    STATE["bread"] = bread_xy
    used = STATE["used"]
    placed = slice_pass(fit, bread_xy, used, 0, 0)
    P("slices placed:", placed)
    STATE["placed"] = placed

    for rnd in (1, 2):
        if STATE["placed"] >= 2:
            break
        command_gripper("right", robo.OPEN)
        command_gripper("left", robo.OPEN)
        park_arm("both")
        left = steps_left()
        if left < RESERVE + PER_SLICE:
            P("retry %d: only %d steps left" % (rnd, left))
            break
        P("=== retry %d: %d placed, %d steps left" % (rnd, STATE["placed"], left))
        bxy, _, _ = head_rough()
        if bxy is None:
            bxy = STATE["bread"]
        p0 = STATE["placed"]
        STATE["placed"] = slice_pass(fit, bxy, used, p0, rnd)
        SUMMARY.append("retry %d: %d -> %d placed" % (rnd, p0, STATE["placed"]))
    park_arm("left")
    ok = press_lever(fit)
    if not ok and (PRESS["body"] is not None or PRESS["table"] is not None) and steps_left() >= RESERVE:
        park_arm("right")
        ok = press_lever(fit, 1)
    SUMMARY.append("lever %s" % ("down" if ok else "not found"))
    command_gripper("right", robo.OPEN)

STATE = {"placed": 0, "fit": None, "used": [], "bread": None}
RESERVE = 130
PER_SLICE = 170
REMAINING = None

def command_gripper(*args, **kwargs):
    global REMAINING
    REMAINING = None
    receipt = robo.set_gripper(*args, **kwargs)
    if receipt.step is not None and receipt.step_limit is not None and 0 <= receipt.step <= receipt.step_limit:
        REMAINING = receipt.step_limit - receipt.step
    return receipt

def steps_left():
    return REMAINING if REMAINING is not None else 0

try:
    main()
except Exception as e:
    P("ERROR", repr(e)[:300])
finally:
    try:
        command_gripper("right", robo.OPEN)
        command_gripper("left", robo.OPEN)
    finally:
        robo.home("both")
