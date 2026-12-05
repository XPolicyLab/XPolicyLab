import itertools

import math

import time

import cv2

import numpy as np

TABLE_Z, PAD_TOP, DIGIT_PLANE = RGB_PLANES

GRASP_Z = DIGIT_PLANE + 0.005

LIVE_CENTERS = [(x, y) for _, x, y, _ in LIVE_READINGS]

FOOT_B = {}

ALPHA, TILT_AXIS, GRIP_W, GRIP_OFF, FACE = {}, {}, {}, {}, {}

RECOVERY_AXIS = {}

if RANDOM_VARIANT:
    CENTROID_GRIPS = set()
    FACE.update({d: np.asarray(c, float) for d, c in LIVE_FACE.items()})
else:
    SLENDER = {}

for digit in range(10):
    if digit in LIVE_GLYPHS:
        mask = np.unpackbits(np.frombuffer(bytes.fromhex(LIVE_GLYPHS[digit]), np.uint8)).reshape(128, 128)
    else:
        mask = np.zeros((128, 128), np.uint8)
        font = cv2.FONT_HERSHEY_SIMPLEX
        (w, h), _ = cv2.getTextSize(str(digit), font, 3.8, 15)
        cv2.putText(mask, str(digit), ((128 - w) // 2, (128 + h) // 2), font, 3.8, 1, 15)
    FOOT_B[digit] = mask.astype(np.float32)


def measure_grip(digit, mask):
    if RANDOM_VARIANT:
        costs, outer_costs, support_errors = {}, {}, {}
    else:
        costs, outer_costs = {}, {}
    for axis in range(-80, 91, 10):
        M = cv2.getRotationMatrix2D((63.5, 63.5), -axis, 1.0)
        view = cv2.warpAffine(mask, M, (128, 128), flags=cv2.INTER_NEAREST)
        best = None
        for row in range(47, 81, 2):
            band = view[row - 6 : row + 7]
            if not band.any(axis=1).all():
                continue
            left = np.argmax(band, axis=1)
            right = view.shape[1] - 1 - np.argmax(band[:, ::-1], axis=1)
            mid = (np.median(left) + np.median(right)) / 2
            width = np.median(right - left + 1)

            void = np.median(right - left + 1 - np.count_nonzero(band, axis=1))
            cost = left.std() + right.std() + 0.18 * np.hypot(row - 63.5, mid - 63.5) + 0.13 * width + 0.14 * void
            if best is None or cost < best[0]:
                best = cost, mid, row, width
        if best is None:
            rows, cols = np.nonzero(view)
            best = 100.0, cols.mean(), rows.mean(), cols.max() - cols.min() + 1
        cost, mid, row, width = best
        u, v = cv2.invertAffineTransform(M) @ np.array([mid, row, 1.0])
        GRIP_OFF[digit, axis] = ((u - 63.5) * 0.0005, (63.5 - v) * 0.0005)
        GRIP_W[digit, axis] = width * 0.0005
        costs[axis] = cost
        row = int(np.clip(row, 10, 117))
        band = view[row - 10 : row + 11]
        if band.any(axis=1).all():
            l = np.argmax(band, axis=1)
            r = view.shape[1] - 1 - np.argmax(band[:, ::-1], axis=1)
            torque = abs(np.mean(np.flatnonzero(l <= l.min() + 2)) - np.mean(np.flatnonzero(r >= r.max() - 2)))
            outer_costs[axis] = (np.ptp(l) + np.ptp(r)) * 0.45 + torque + 0.10 * (r.max() - l.min())
        if RANDOM_VARIANT:
            support = view[row - 12 : row + 13]
            if support.shape[0] == 25 and support.any(axis=1).all():
                left = np.argmax(support, axis=1)
                right = view.shape[1] - 1 - np.argmax(support[:, ::-1], axis=1)
                a = np.flatnonzero(left <= left.min() + 1).mean()
                b = np.flatnonzero(right >= right.max() - 1).mean()
                rc = np.nonzero(view)[0].mean()
                lever = max(abs(a - b), abs(row - 12 + (a + b) / 2 - rc))
                widening = right.max() - left.min() - np.median(right - left)
                support_errors[axis] = lever, widening
    ALPHA[digit] = min(costs, key=costs.get)
    TILT_AXIS[digit] = min((0, 90), key=costs.get)
    if not RANDOM_VARIANT:
        rows, cols = np.nonzero(mask)
        transverse_variance = np.linalg.eigvalsh(np.cov(np.stack((rows, cols))))[0]
        stroke_band = 4 * 0.0005 * math.sqrt(max(0.0, transverse_variance))
        SLENDER[digit] = stroke_band <= 2 * 0.01254
        if digit in TRAINING_CONTACT and SLENDER[digit]:
            yaw, dx_mm, dy_mm = TRAINING_CONTACT[digit]
            axis = int(10 * round(yaw / 10))
            matrix = cv2.getRotationMatrix2D((63.5, 63.5), -axis, 1.0)
            rows, cols = np.nonzero(mask)
            center = matrix @ [cols.mean() + 2 * dx_mm, rows.mean() - 2 * dy_mm, 1.0]
            rotated = cv2.warpAffine(mask, matrix, (128, 128), flags=cv2.INTER_NEAREST)
            row = int(np.clip(round(center[1]), 5, 122))
            band = rotated[row - 4 : row + 5]
            if band.any(axis=1).all():
                left = np.median(np.argmax(band, axis=1))
                right = np.median(127 - np.argmax(band[:, ::-1], axis=1))
                mid = (left + right) / 2
                if abs(mid - center[0]) < 14 and right - left >= 10:
                    u, v = cv2.invertAffineTransform(matrix) @ [mid, row, 1.0]
                    GRIP_OFF[digit, axis] = ((u - 63.5) * 0.0005, (63.5 - v) * 0.0005)
                    GRIP_W[digit, axis] = (right - left + 1) * 0.0005
                    ALPHA[digit] = axis
    alternatives = [k for k in outer_costs if abs((k - ALPHA[digit] + 90) % 180 - 90) >= 35]
    RECOVERY_AXIS[digit] = min(alternatives, key=outer_costs.get) if alternatives else ALPHA[digit]
    if RANDOM_VARIANT:
        primary, alternative = ALPHA[digit], RECOVERY_AXIS[digit]
        if primary in support_errors and alternative in support_errors:
            lever, growth = support_errors[primary]
            new_lever, new_growth = support_errors[alternative]
            width_px = GRIP_W[digit, primary] / 0.0005
            narrow_overhang = growth > 12 and lever > 0.18 * width_px
            displaced_contact = lever > max(12.0, 0.30 * width_px) and new_lever < 0.5 * lever and new_growth <= growth
            if displaced_contact or (
                (min(lever, growth) > 12 or narrow_overhang) and max(new_lever, new_growth) < 0.5 * min(lever, growth)
            ):
                ALPHA[digit], RECOVERY_AXIS[digit] = alternative, primary
        primary, alternate = ALPHA[digit], RECOVERY_AXIS[digit]
        yy, xx = np.nonzero(mask)
        centroid = np.array([xx.mean() - 63.5, 63.5 - yy.mean()]) * 0.0005
        primary_offset = np.linalg.norm(GRIP_OFF[digit, primary] - centroid)
        alternate_offset = np.linalg.norm(GRIP_OFF[digit, alternate] - centroid)
        CENTROID_GRIPS.discard(digit)
        if (
            primary_offset > 0.01254 / 2
            and alternate_offset < primary_offset / 2
            and GRIP_W[digit, alternate] - GRIP_W[digit, primary] > 0.01254
        ):
            ALPHA[digit], RECOVERY_AXIS[digit] = alternate, primary
            CENTROID_GRIPS.add(digit)


for digit, mask in FOOT_B.items():
    measure_grip(digit, mask)

HOVER_Z = round(DIGIT_PLANE + 0.065, 6)

CARRY_Z = round(DIGIT_PLANE + 0.075, 6)

PAD_APPROACH_Z = round(DIGIT_PLANE + 0.040, 6)

LOOK_H = 0.215

CAM_AHEAD = 0.014

CAM_UP = 0.0775

OVERVIEW = {"left": (-0.24, -0.22, 1.11), "right": (0.24, -0.22, 1.11)}

BUDGET = [700]

FINGER_POLYS = (
    [[525, 257], [639, 303], [639, 479], [598, 479], [538, 359], [514, 293]],
    [[114, 257], [125, 293], [101, 359], [41, 479], [0, 479], [0, 303]],
    [[138, 270], [140, 318], [105, 437], [87, 479], [0, 479], [0, 327]],
    [[505, 266], [639, 340], [639, 479], [567, 479], [512, 359], [495, 306]],
)

REACH_LO = (
    (-0.30, -0.19),
    (-0.25, -0.17),
    (-0.20, -0.14),
    (-0.15, -0.11),
    (-0.10, -0.07),
    (-0.07, -0.04),
    (-0.05, -0.02),
)

REACH_HI = (
    (-0.30, -0.15),
    (-0.25, -0.13),
    (-0.20, -0.10),
    (-0.15, -0.07),
    (-0.10, -0.02),
    (-0.07, 0.01),
    (-0.05, 0.04),
)

STEPS = [0]

OVER = [False]

T0 = time.time()


def say(*a):
    print(*a)


def spent(n):
    STEPS[0] += int(n or 0)


def left_budget():
    return BUDGET[0] - STEPS[0]


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def other(arm):
    return "left" if arm == "right" else "right"


def mv(xyz, arm, **kw):
    m = robo.move_to([float(v) for v in xyz], arm=arm, **kw)
    spent(m.steps_used)
    if m.truncated:
        OVER[0] = True
    if not m.reached or m.ik_error or m.blocked:
        say(
            "  move %s %s -> reached=%s final=%s err=%s note=%s blocked=%s steps=%d"
            % (
                arm,
                [round(float(v), 3) for v in xyz],
                m.reached,
                [round(v, 3) for v in m.final_xyz],
                (m.ik_error or "")[:80],
                (m.note or "")[:60],
                m.blocked,
                m.steps_used,
            )
        )
    return m


def grip(arm, cmd, opening=None):
    if opening is not None and opening < 0.999:
        g = robo.set_gripper(arm, cmd, opening=float(opening))
    else:
        g = robo.set_gripper(arm, cmd)
    spent(g.steps_used)
    if g.step is not None:
        STEPS[0] = max(STEPS[0], int(g.step))
    if g.step_limit is not None and int(g.step_limit) != BUDGET[0]:
        BUDGET[0] = int(g.step_limit)
        say("step limit %d" % BUDGET[0])
    if g.truncated:
        OVER[0] = True
    return g


def clearance_height():
    radius = PAD_GEOM.get("R") or max(DIGIT_PLANE - TABLE_Z, PAD_TOP - TABLE_Z)
    return max(PAD_TOP, DIGIT_PLANE) + 2 * radius


def retract_for_view(arm="both"):
    for side in ("left", "right") if arm == "both" else (arm,):
        st = robo.state().arm(side)
        safe = clearance_height()
        if st.tcp_pos[2] < safe:
            mv([st.tcp_pos[0], st.tcp_pos[1], safe], side, path="line")
        for xyz in OBSERVATION_SITES.get(side, ()):
            m = down(side, xyz, 0.0, pitch=60.0)
            if m.reached and m.dist_to_target_m <= 0.012:
                break


def finger_yaw(arm):
    w, x, y, z = robo.state().arm(arm).eef_quat
    jx = 2.0 * (x * y - w * z)
    jy = 1.0 - 2.0 * (x * x + z * z)
    return math.degrees(math.atan2(-jy, -jx))


def down(arm, xyz, yaw, pitch=90.0, **kw):
    return mv(xyz, arm, pitch=pitch, yaw=yaw, roll=0.0, **kw)


def xmin_right(y, table):
    pts = table
    if y <= pts[0][0]:
        return pts[0][1] + (pts[0][0] - y) * 0.4
    for (y0, x0), (y1, x1) in zip(pts, pts[1:]):
        if y <= y1:
            return x0 + (x1 - x0) * (y - y0) / (y1 - y0)
    return pts[-1][1] + (y - pts[-1][0]) * 1.5


def reaches(arm, x, y, high=True, margin=0.015):
    lo = xmin_right(y, REACH_HI if high else REACH_LO)
    return (x >= lo + margin) if arm == "right" else (-x >= lo + margin)


def camera(cam):
    meta = robo.camera_meta(cam)
    return np.asarray(meta["intrinsic_matrix"], float), np.asarray(meta["extrinsic_matrix"], float)


FINGER = None


def finger_mask():
    global FINGER
    if FINGER is None:
        m = np.zeros((480, 640), np.uint8)
        for p in FINGER_POLYS:
            cv2.fillPoly(m, [np.array(p, np.int32)], 1)
        m[446:, :] = 1
        FINGER = cv2.dilate(m, np.ones((15, 15), np.uint8))
    return FINGER


def project(K, E, P):
    R = E[:3, :3]
    t = E[:3, 3]
    loc = (P - t) @ R
    d = -loc[:, 2]
    ds = np.where(np.abs(d) > 1e-9, d, 1e-9)
    col = K[0][0] * loc[:, 0] / ds + K[0][2]
    row = -K[1][1] * loc[:, 1] / ds + K[1][2]
    return row, col, d


class Grid:
    def __init__(self, box, res):
        self.box, self.res = box, res
        self.W = int(round((box[1] - box[0]) / res)) + 1
        self.H = int(round((box[3] - box[2]) / res)) + 1

    def xy(self, r, c):
        return self.box[0] + c * self.res, self.box[3] - r * self.res

    def rc(self, x, y):
        return (self.box[3] - y) / self.res, (x - self.box[0]) / self.res


def rectify(img, K, E, z, grid, wrist):
    xs = grid.box[0] + np.arange(grid.W) * grid.res
    ys = grid.box[3] - np.arange(grid.H) * grid.res
    X, Y = np.meshgrid(xs, ys)
    P = np.stack([X.ravel(), Y.ravel(), np.full(X.size, z)], -1)
    r, c, d = project(K, E, P)
    mr = r.reshape(X.shape).astype(np.float32)
    mc = c.reshape(X.shape).astype(np.float32)
    bad = d.reshape(X.shape) <= 0
    mr[bad] = -10
    mc[bad] = -10
    out = cv2.remap(img, mc, mr, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = (mr >= 1) & (mr <= img.shape[0] - 2) & (mc >= 1) & (mc <= img.shape[1] - 2)
    if wrist:
        fm = cv2.remap(finger_mask(), mc, mr, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=1)
        valid &= fm == 0
    return out, valid


def difference(rect, valid, res, kernel_m=0.101):
    lab = cv2.cvtColor(rect, cv2.COLOR_RGB2LAB)
    if valid.any():
        fill = np.median(lab[valid], axis=0).astype(np.uint8)
        lab = lab.copy()
        lab[~valid] = fill
    k = int(round(kernel_m / res)) | 1
    bg = np.stack([cv2.medianBlur(np.ascontiguousarray(lab[..., i]), k) for i in range(3)], -1)
    d = lab.astype(np.float32) - bg.astype(np.float32)
    dist = np.sqrt((0.5 * d[..., 0]) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)
    dist[~valid] = 0.0
    return dist


TCACHE = {}


def template(d, a, res):
    key = (d, round(a, 2), res)
    if key in TCACHE:
        return TCACHE[key]
    f = FOOT_B[d]
    ys, xs = np.nonzero(f > 0.5)
    cy, cx = ys.mean(), xs.mean()
    scale = 0.0005 / res
    size = int(round(128 * scale)) + 16
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), float(a), float(scale))
    M[0, 2] += (size - 1) / 2.0 - cx
    M[1, 2] += (size - 1) / 2.0 - cy
    t = cv2.warpAffine(f, M, (size, size), flags=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR, borderValue=0)
    o = M @ np.array([63.5, 63.5, 1.0])
    out = ((t > 0.5).astype(np.float32), (float(o[1] - (size - 1) / 2.0), float(o[0] - (size - 1) / 2.0)))
    TCACHE[key] = out
    return out


def crop(m, cr, cc, half):
    r0, c0 = int(round(cr)) - half, int(round(cc)) - half
    out = np.zeros((2 * half, 2 * half), np.float32)
    H, W = m.shape
    a0, b0 = max(0, r0), max(0, c0)
    a1, b1 = min(H, r0 + 2 * half), min(W, c0 + 2 * half)
    if a1 > a0 and b1 > b0:
        out[a0 - r0 : a1 - r0, b0 - c0 : b1 - c0] = m[a0:a1, b0:b1]
    return out, r0, c0


def match_blob(blob, cr, cc, res, digits, angles, shift_m=0.006):
    shift = int(round(shift_m / res))
    size = template(0, 0.0, res)[0].shape[0]
    half = size // 2 + shift
    win, r0, c0 = crop(blob, cr, cc, half)
    sb = float(win.sum())
    best = {}
    for d in digits:
        for a in angles:
            t, (odr, odc) = template(d, a, res)
            inter = cv2.matchTemplate(win, t, cv2.TM_CCORR)
            iou = inter / (sb + float(t.sum()) - inter + 1e-6)
            k = int(np.argmax(iou))
            s = float(iou.flat[k])
            if d not in best or s > best[d][0]:
                dr, dc = divmod(k, iou.shape[1])
                best[d] = (s, float(a), r0 + dr + (size - 1) / 2.0 + odr, c0 + dc + (size - 1) / 2.0 + odc)
    return best


COARSE = tuple(range(-57, 58, 3))


def find_digits(dist, valid, grid, thr=25.0, near=None, max_dist=None):
    res = grid.res
    fg = (dist > thr).astype(np.uint8)
    k = 3 if res >= 0.0009 else 5
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(fg, connectivity=8)
    bad = cv2.dilate((~valid).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    px_area = (res * 1000.0) ** 2
    out = []
    for i in range(1, n):
        area = st[i, cv2.CC_STAT_AREA] * px_area
        w, h = st[i, 2] * res, st[i, 3] * res
        if area < 300 or area > 3600 or max(w, h) > 0.080:
            continue
        cr, cc = float(cen[i][1]), float(cen[i][0])
        bx, by = grid.xy(cr, cc)
        if near is not None and math.hypot(bx - near[0], by - near[1]) > max_dist:
            continue
        blob = (lab == i).astype(np.float32)
        x, y, ww, hh = (int(v) for v in st[i, :4])
        partial = (
            bool((blob.astype(bool) & bad).any())
            or x <= 1
            or y <= 1
            or x + ww >= lab.shape[1] - 1
            or y + hh >= lab.shape[0] - 1
        )
        sc = match_blob(blob, cr, cc, res, range(10), COARSE)
        ranked = sorted(sc.items(), key=lambda kv: -kv[1][0])
        d0, (s0, a0, orr, occ) = ranked[0]
        ox, oy = grid.xy(orr, occ)
        out.append(
            dict(
                x=ox,
                y=oy,
                bx=bx,
                by=by,
                area=area,
                partial=partial,
                best=d0,
                score=s0,
                margin=s0 - ranked[1][1][0],
                yaw=a0,
                scores={d: v[0] for d, v in sc.items()},
                angles={d: v[1] for d, v in sc.items()},
                origins={d: grid.xy(v[2], v[3]) for d, v in sc.items()},
                blob=(blob, cr, cc, grid),
            )
        )
    return out


def refine(det, d, step=1.0, span=3.0):
    if det.get("emap") is not None:
        g, grid = det["emap"]
        a0 = det["angles"].get(d, det["yaw"])
        ox, oy = det["origins"].get(d, (det["x"], det["y"]))
        b = edge_read(
            g,
            grid,
            ox,
            oy,
            half_m=0.055,
            angles=[a0 + k * step for k in range(-int(span / step), int(span / step) + 1)],
            digits=[d],
        )
        if not b:
            return det["scores"].get(d, 0.0), a0, ox, oy
        e, a, (x, y) = b[d]
        return e2s(e), a, x, y
    blob, cr, cc, grid = det["blob"]
    a0 = det["angles"][d]
    angles = [a0 + k * step for k in range(-int(span / step), int(span / step) + 1)]
    sc = match_blob(blob, cr, cc, grid.res, [d], angles, shift_m=0.004)[d]
    x, y = grid.xy(sc[2], sc[3])
    return sc[0], sc[1], x, y


ETC = {}


def _disc(r_m, res):
    k = 2 * max(1, int(round(r_m / res))) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def edge_t(d, a, res):
    key = (d, round(a, 2), res)
    if key in ETC:
        return ETC[key]
    t, o = template(d, a, res)
    pad = int(round(0.006 / res)) + 2
    tp = np.pad(t, pad).astype(np.uint8)
    E = (cv2.dilate(tp, _disc(0.0015, res)) - cv2.erode(tp, _disc(0.0015, res))).astype(np.float32)
    I = cv2.erode(tp, _disc(0.003, res)).astype(np.float32)
    O = (cv2.dilate(tp, _disc(0.006, res)) - cv2.dilate(tp, _disc(0.0025, res))).astype(np.float32)
    out = (E / E.sum(), I / max(1.0, float(I.sum())), O / O.sum(), o, tp.shape)
    ETC[key] = out
    return out


def gradmap(rect, valid, res):
    lab = cv2.cvtColor(rect, cv2.COLOR_RGB2LAB).astype(np.float32)
    if valid.any():
        lab[~valid] = np.median(lab[valid], axis=0)
    lab = cv2.GaussianBlur(lab, (0, 0), 0.0007 / res)
    g = np.zeros(lab.shape[:2], np.float32)
    for i in range(3):
        gx = cv2.Sobel(lab[..., i], cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(lab[..., i], cv2.CV_32F, 0, 1)
        g += gx * gx + gy * gy
    g = np.sqrt(g)
    if valid.any():
        g = np.minimum(g, np.percentile(g[valid], 99))
    g[~valid] = np.nan
    return g


def _escore(z, d, a, res):
    E, I, O, o, shp = edge_t(d, a, res)
    s = (
        cv2.matchTemplate(z, E, cv2.TM_CCORR)
        - 0.5 * cv2.matchTemplate(z, I, cv2.TM_CCORR)
        - 0.5 * cv2.matchTemplate(z, O, cv2.TM_CCORR)
    )
    return s, o, shp


def edge_read(g, grid, x, y, half_m=0.062, angles=None, digits=range(10)):
    if angles is None:
        angles = COARSE
    res = grid.res
    r, c = grid.rc(x, y)
    h = int(round(half_m / res))
    r, c = int(round(r)), int(round(c))
    H, W = g.shape
    win = np.full((2 * h, 2 * h), np.nan, np.float32)
    a0, b0, a1, b1 = max(0, r - h), max(0, c - h), min(H, r + h), min(W, c + h)
    if a1 <= a0 or b1 <= b0:
        return None
    win[a0 - (r - h) : a1 - (r - h), b0 - (c - h) : b1 - (c - h)] = g[a0:a1, b0:b1]
    nanm = np.isnan(win)
    if nanm.mean() > 0.3:
        return None
    win[nanm] = np.nanmedian(win)
    win = (win - win.mean()) / (win.std() + 1e-6)
    best = {}
    for d in digits:
        for a in angles:
            s, o, shp = _escore(win, d, a, res)
            if s.size == 0:
                continue
            k = int(np.argmax(s))
            v = float(s.flat[k])
            if d not in best or v > best[d][0]:
                dr, dc = divmod(k, s.shape[1])
                cr = r - h + dr + (shp[0] - 1) / 2.0 + o[0]
                cc = c - h + dc + (shp[1] - 1) / 2.0 + o[1]
                best[d] = (v, float(a), grid.xy(cr, cc))
    return best or None


def e2s(e):

    if e <= 1.5:
        return float(max(0.0, 0.85 + 0.25 * (e - 1.5)))
    return float(0.98 - 0.13 * math.exp(-(e - 1.5) / 0.8))


def edge_det(b, g, grid, src):
    rk = sorted(b.items(), key=lambda kv: -kv[1][0])
    d0, (e0, a0, (ox, oy)) = rk[0]
    e1 = rk[1][1][0] if len(rk) > 1 else 0.0
    return dict(
        x=ox,
        y=oy,
        bx=ox,
        by=oy,
        area=0.0,
        partial=False,
        best=d0,
        score=e2s(e0),
        margin=e2s(e0) - e2s(e1),
        yaw=a0,
        scores={d: e2s(v[0]) for d, v in b.items()},
        angles={d: v[1] for d, v in b.items()},
        origins={d: v[2] for d, v in b.items()},
        blob=None,
        emap=(g, grid),
        e=e0,
        e_margin=e0 - e1,
        src=src,
    )


def edge_dense(g, grid, angles=tuple(range(-54, 55, 6))):
    res = grid.res
    m = np.isnan(g)
    g2 = g.copy()
    g2[m] = float(np.nanmedian(g)) if (~m).any() else 0.0
    k = int(round(0.06 / res)) | 1
    mu = cv2.blur(g2, (k, k))
    sd = np.sqrt(np.maximum(cv2.blur(g2 * g2, (k, k)) - mu * mu, 1e-6))
    z = ((g2 - mu) / sd).astype(np.float32)
    z[m] = 0.0
    best = np.full(z.shape, -9.0, np.float32)
    for d in range(10):
        for a in angles:
            s, o, shp = _escore(z, d, a, res)
            r0, c0 = (shp[0] - 1) // 2, (shp[1] - 1) // 2
            sub = best[r0 : r0 + s.shape[0], c0 : c0 + s.shape[1]]
            np.maximum(sub, s, out=sub)
    best[cv2.blur(m.astype(np.float32), (41, 41)) > 0.2] = -9.0
    return best


def edge_peaks(best, grid, n=16, sep_m=0.035):
    b = best.copy()
    out = []
    rad = int(round(sep_m / grid.res))
    for _ in range(n):
        k = int(np.argmax(b))
        r, c = divmod(k, b.shape[1])
        if b[r, c] < -1:
            break
        out.append(grid.xy(r, c))
        b[max(0, r - rad) : r + rad, max(0, c - rad) : c + rad] = -9.0
    return out


EDGE_OV = []


def edge_at(x, y):
    cam_x = {"left": -0.24, "right": 0.24}
    best = None
    for arm, g, grid, _lab in sorted(EDGE_OV, key=lambda t: abs(cam_x[t[0]] - x)):
        b = edge_read(g, grid, x, y)
        if b is None:
            continue
        d = edge_det(b, g, grid, arm + "-edge")
        if math.hypot(d["x"] - x, d["y"] - y) > 0.035:
            continue
        if best is None or d["e"] > best["e"] + 0.1:
            best = d
        if best is not None:
            break
    return best


def face_lab(lab, grid, d, a, x, y):
    t, o = template(d, a, grid.res)
    rr, cc = grid.rc(x, y)
    rr, cc = rr - o[0], cc - o[1]
    h = t.shape[0] // 2
    r0, c0 = int(round(rr)) - h, int(round(cc)) - h
    if r0 < 0 or c0 < 0 or r0 + t.shape[0] > lab.shape[0] or c0 + t.shape[1] > lab.shape[1]:
        return None
    inner = cv2.erode(t.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if inner.sum() < 20:
        return None
    return np.median(lab[r0 : r0 + t.shape[0], c0 : c0 + t.shape[1]][inner], axis=0)


def col_dist(a, b):
    return float(math.sqrt((0.5 * (a[0] - b[0])) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2))


def rep_face(r):
    cam_x = {"left": -0.24, "right": 0.24}
    for arm, g, grid, lab in sorted(EDGE_OV, key=lambda t: abs(cam_x[t[0]] - r["x"])):
        f = face_lab(lab, grid, r["best"], r["angles"].get(r["best"], r["yaw"]), r["x"], r["y"])
        if f is not None:
            return f
    return None


def edge_candidates(known, pads, refs=()):
    out = []
    for arm, g, grid, lab in EDGE_OV:
        dense = edge_dense(g, grid)
        for x, y in edge_peaks(dense, grid):
            if not in_range(x, y):
                continue
            b = edge_read(g, grid, x, y)
            if b is None:
                continue
            d = edge_det(b, g, grid, arm + "-edge")
            if d["e"] < 1.1:
                continue
            if any(math.hypot(d["x"] - kx, d["y"] - ky) < 0.03 for kx, ky in known):
                continue
            if min(math.hypot(d["x"] - px, d["y"] - py) for px, py in pads) < 0.05:
                continue
            d["face"] = face_lab(lab, grid, d["best"], d["yaw"], d["x"], d["y"])
            if d["face"] is None:
                continue
            out.append(d)
    out.sort(key=lambda d: -d["e"])
    refs = [f for f in refs if f is not None]
    if refs:
        ref = np.median(np.array(refs), axis=0)
    elif out:
        sup = [sum(1 for o in out if col_dist(o["face"], d["face"]) < 12.0) + 0.1 * d["e"] for d in out]
        ref = out[int(np.argmax(sup))]["face"]
    for d in out:
        d["cdist"] = col_dist(d["face"], ref)
    say(
        "  edge peaks: "
        + " ".join("%d:%.2f@(%.3f,%.3f)c%.0f" % (d["best"], d["e"], d["x"], d["y"], d["cdist"]) for d in out)
    )
    out = [d for d in out if d["cdist"] < 15.0]
    res = []
    for d in out:
        if all(math.hypot(d["x"] - o["x"], d["y"] - o["y"]) > 0.03 for o in res):
            res.append(d)
    return res


def gradient_map(rect, valid):
    L = cv2.GaussianBlur(cv2.cvtColor(rect, cv2.COLOR_RGB2LAB).astype(np.float32), (5, 5), 1.5)
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    g = np.sqrt((gx**2 + gy**2).sum(-1))
    ok = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    g[~ok] = np.nan
    return g


def _ring(R, res):
    h = int(math.ceil(R / res)) + 2
    yy, xx = np.mgrid[-h : h + 1, -h : h + 1]
    return (np.abs(np.hypot(xx, yy) * res - R) <= 0.75 * res).astype(np.float32)


def select_pad_rims(peaks):
    if not peaks:
        return []
    strongest = max(p[0] for p in peaks)
    credible = [p for p in peaks if p[0] >= strongest * 0.5]
    row = []
    for seed in credible:
        group = sorted(
            (p for p in credible if abs(p[2] - seed[2]) < 0.35 * seed[3] and abs(p[3] - seed[3]) < 0.15 * seed[3]),
            key=lambda p: p[1],
        )
        for i, first in enumerate(group):
            for second in group[i + 1 :]:
                spacing = second[1] - first[1]
                if not 1.8 * seed[3] <= spacing <= 0.16:
                    continue
                chain = [first, second]
                for sign, start in ((-1, first), (1, second)):
                    current = start
                    while True:
                        candidates = [
                            p
                            for p in group
                            if p not in chain and abs(p[1] - (current[1] + sign * spacing)) < 0.4 * seed[3]
                        ]
                        if not candidates:
                            break
                        current = max(candidates, key=lambda p: p[0])
                        chain.append(current)
                if sum(p[0] for p in chain) > sum(p[0] for p in row):
                    row = chain
    return row


def find_pads(gmaps, grid):
    acc = None
    for g in gmaps:
        acc = g if acc is None else np.where(np.isnan(acc), g, np.where(np.isnan(g), acc, np.fmax(acc, g)))
    ok = ~np.isnan(acc)
    a0 = np.where(ok, acc, 0.0).astype(np.float32)
    okf = ok.astype(np.float32)
    S = np.zeros(a0.shape, np.float32)
    RB = np.zeros(a0.shape, np.float32)
    for R in np.arange(0.030, 0.0521, 0.002):
        ker = _ring(R, grid.res)
        num = cv2.filter2D(a0, -1, ker, borderType=cv2.BORDER_CONSTANT)
        den = cv2.filter2D(okf, -1, ker, borderType=cv2.BORDER_CONSTANT)
        sc = np.where(den >= 0.7 * float(ker.sum()), num / np.maximum(den, 1.0), 0.0)
        up = sc > S
        S[up] = sc[up]
        RB[up] = R
    S = cv2.GaussianBlur(S, (5, 5), 1.0)
    peaks = []
    W = S.copy()
    sep = int(round(0.045 / grid.res))
    for _ in range(40):
        r, c = np.unravel_index(int(np.argmax(W)), W.shape)
        v = float(W[r, c])
        if v <= 0.0 or (peaks and v < 0.25 * peaks[0][0]):
            break
        x, y = grid.xy(r, c)
        peaks.append((v, float(x), float(y), float(RB[r, c])))
        cv2.circle(W, (int(c), int(r)), sep, 0.0, -1)
    say("pad rims: " + " ".join("%.0f@(%.3f,%.3f)R%.3f" % p for p in peaks))
    if RANDOM_VARIANT:
        PAD_GEOM["rim_candidates"] = peaks
    row = select_pad_rims(peaks)
    if len(row) < 2:
        return [], None
    row.sort(key=lambda p: p[1])
    xs = [p[1] for p in row]
    s0 = float(np.median([b - a for a, b in zip(xs, xs[1:])]))
    n = len(row)
    y0 = float(np.median([p[2] for p in row]))
    R0 = float(np.median([p[3] for p in row]))
    c0 = float(np.mean(xs))
    th = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    cth, sth = np.cos(th), np.sin(th)

    def score(cx, s, y, R):
        tot, cnt = 0.0, 0
        for k in range(n):
            x0 = cx + (k - (n - 1) / 2.0) * s
            r, c = grid.rc(x0 + R * cth, y + R * sth)
            ri = np.round(r).astype(int)
            ci = np.round(c).astype(int)
            okk = (ri >= 0) & (ri < acc.shape[0]) & (ci >= 0) & (ci < acc.shape[1])
            v = acc[ri[okk], ci[okk]]
            v = v[~np.isnan(v)]
            tot += float(v.sum())
            cnt += v.size
        return tot / max(cnt, 1)

    best = (score(c0, s0, y0, R0), c0, s0, y0, R0)
    for step_c, step_s, step_y, step_R in (
        (0.002, 0.002, 0.002, 0.001),
        (0.001, 0.001, 0.001, 0.001),
        (0.0005, 0.0005, 0.0005, 0.0005),
    ):
        for _ in range(4):
            _, cx, s, y, R = best
            moved = False
            for dc in (-step_c, 0.0, step_c):
                for ds in (-step_s, 0.0, step_s):
                    for dy in (-step_y, 0.0, step_y):
                        for dR in (-step_R, 0.0, step_R):
                            sc = score(cx + dc, s + ds, y + dy, R + dR)
                            if sc > best[0] + 1e-9:
                                best = (sc, cx + dc, s + ds, y + dy, R + dR)
                                moved = True
            if not moved:
                break
    sc, cx, s, y, R = best
    pads = [(float(cx + (k - (n - 1) / 2.0) * s), float(y)) for k in range(n)]
    dev = max(math.hypot(px - p[1], py - p[2]) for (px, py), p in zip(pads, row))
    say(
        "pads: n=%d centre x=%.4f spacing=%.4f y=%.4f R=%.4f score %.1f (rims off the even row by <= %.1f mm)"
        % (n, cx, s, y, R, sc, dev * 1000)
    )
    return pads, float(R)


def overview():
    for arm in ("right", "left"):
        down(arm, OVERVIEW[arm], 0.0, pitch=60.0)

    centers = LIVE_CENTERS + [OVERVIEW[arm][:2] for arm in ("left", "right")]
    xs, ys = zip(*centers)
    grid = Grid((min(xs) - 0.25, max(xs) + 0.25, min(ys) - 0.20, max(ys) + 0.25), 0.001)
    dets, gmaps, dists = [], [], []
    for arm in ("right", "left"):
        cam = "cam_%s_wrist" % arm
        K, E = camera(cam)
        img = robo.image(cam)
        rect, valid = rectify(img, K, E, DIGIT_PLANE, grid, True)
        dist = difference(rect, valid, grid.res)
        for d in find_digits(dist, valid, grid):
            d["src"] = arm
            dets.append(d)
        dists.append((dist, valid))
        EDGE_OV.append(
            (arm, gradmap(rect, valid, grid.res), grid, cv2.cvtColor(rect, cv2.COLOR_RGB2LAB).astype(np.float32))
        )
        prect, pvalid = rectify(img, K, E, PAD_TOP, grid, True)
        gmaps.append(gradient_map(prect, pvalid))
    return dets, gmaps, dists, grid


SAM_OK = [True]

LOOK_OPEN = 0.85


def look_grasp_point(x, y, plane, yaw=0.0):
    h = math.radians(yaw)
    return [x + CAM_AHEAD * math.sin(h), y - CAM_AHEAD * math.cos(h), plane + LOOK_H - CAM_UP]


def set_open(arm, o):
    st = robo.state().arm(arm)
    if abs(st.gripper - o) > 0.04:
        grip(arm, robo.OPEN, opening=o)


def wrist_dets(arm, x, y, plane, half=0.075, res=0.0005, kernel=0.075, radius=0.035, min_down=0.9):
    cam = "cam_%s_wrist" % arm
    K, E = camera(cam)
    if E[2][2] < min_down:
        return None, "camera not looking down (%.2f)" % E[2][2]
    img = robo.image(cam)
    grid = Grid((x - half, x + half, y - half, y + half), res)
    rect, valid = rectify(img, K, E, plane, grid, True)
    dist = difference(rect, valid, grid.res, kernel_m=kernel)
    dets = find_digits(dist, valid, grid, near=(x, y), max_dist=radius)
    return dets, (img, K, E, grid, rect, valid)


LOOK_UNREACH = [False]

GRASP_DZ = {}


def search_look(arm, x, y, half=0.13):
    set_open(arm, LOOK_OPEN)
    m = down(arm, look_grasp_point(x, y, DIGIT_PLANE), 0.0, pitch=60.0)
    cam = "cam_%s_wrist" % arm
    K, E = camera(cam)
    if E[2][2] < 0.9:
        say("  search look: camera not looking down (%.2f)" % E[2][2])
        return []
    img = robo.image(cam)
    grid = Grid((x - half, x + half, y - half, y + half), 0.001)
    rect, valid = rectify(img, K, E, DIGIT_PLANE, grid, True)
    dist = difference(rect, valid, grid.res)
    out = find_digits(dist, valid, grid)
    for d in out:
        d["src"] = arm + "-search"
    return out


def close_look(arm, x, y, plane=DIGIT_PLANE, radius=0.035, yaw=0.0, values=()):
    LOOK_UNREACH[0] = False
    set_open(arm, LOOK_OPEN)
    dets = None
    for lh in (LOOK_H, 0.16, 0.125):
        p = look_grasp_point(x, y, plane, yaw)
        p[2] = plane + lh - CAM_UP
        m = down(arm, p, yaw, pitch=60.0)
        if m.dist_to_target_m > 0.02 or m.orientation_error_deg > 6.0:
            say("  close look %s at h %.3f not reached (%.3f m off)" % (arm, lh, m.dist_to_target_m))
            continue
        dets, info = wrist_dets(arm, x, y, plane, radius=radius)
        if dets is not None:
            break
        say("  close look %s: %s" % (arm, info))
    if dets is None:
        LOOK_UNREACH[0] = True
        return None
    dets = [d for d in dets if d["score"] >= 0.45]
    dets.sort(key=lambda d: (d["partial"], math.hypot(d["bx"] - x, d["by"] - y)))
    cd = dets[0] if dets else None
    if cd is not None and values and (not cd["partial"]):
        blob = cd["blob"][0] > 0.5
        _, _, _, _, rect, valid = info
        if blob.any():
            lab = cv2.cvtColor(rect, cv2.COLOR_RGB2LAB)
            if RANDOM_VARIANT:
                measured = np.median(lab[blob], axis=0)
                if values[0] not in LIVE_FACE or np.linalg.norm(measured - FACE[values[0]]) < 35:
                    FACE[values[0]] = measured
            else:
                FACE[values[0]] = np.median(lab[blob], axis=0)
    if cd is not None and (certain(cd) or (values and values[0] in LIVE_GLYPHS and not cd["partial"])):
        return cd
    img, K, E, grid, rect, valid = info
    g = gradmap(rect, valid, grid.res)
    b = edge_read(g, grid, x, y)
    ed = edge_det(b, g, grid, arm + "-edge") if b else None
    if ed is not None and math.hypot(ed["x"] - x, ed["y"] - y) > radius + 0.005:
        ed = None
    if ed is not None:
        say(
            "  close edge %s: %d e %.2f/%.2f at (%.3f,%.3f)%s"
            % (
                arm,
                ed["best"],
                ed["e"],
                ed["e_margin"],
                ed["x"],
                ed["y"],
                "" if cd is None else " (colour %d %.2f)" % (cd["best"], cd["score"]),
            )
        )
        if ed["e"] >= 1.35 and (cd is None or cd["score"] < 0.85 or cd["best"] != ed["best"]):
            if cd is not None and cd["best"] == ed["best"] and cd["score"] >= 0.75 and not cd["partial"]:
                return cd
            if cd is None or cd["score"] < 0.85 or ed["e_margin"] >= 0.2:
                return ed
    if cd is not None and cd["score"] >= 0.75:
        return cd
    if ed is not None and ed["e"] >= 1.15:
        return ed
    if (not dets or dets[0]["score"] < 0.75) and SAM_OK[0]:
        d = sam_read(arm, x, y, plane, values)
        if d is not None and (not dets or d["score"] > dets[0]["score"]):
            return d
    return dets[0] if dets else None


TILT_XS0, TILT_DX = -0.20, 0.04

TILT_YS = [-0.27, -0.23, -0.19, -0.15, -0.11, -0.07, -0.03]

TILT = {
    (60, -60): [
        ".....############",
        ".....############",
        ".....############",
        ".....############",
        "......###########",
        "......###########",
        ".......##########",
    ],
    (60, -30): [
        "..###############",
        "...##############",
        "...##############",
        "...##############",
        "...##############",
        "....#############",
        ".....############",
    ],
    (60, 0): [
        ".################",
        ".################",
        ".################",
        ".################",
        "..###############",
        "..###############",
        "...##############",
    ],
    (60, 30): [
        "#################",
        "#################",
        "#################",
        "#################",
        "#################",
        ".################",
        "..###############",
    ],
    (60, 60): [
        "#################",
        "#################",
        "#################",
        "#################",
        "#################",
        ".################",
        "..###############",
    ],
    (60, 90): [
        "#################",
        "#################",
        "#################",
        "#################",
        ".################",
        "..###############",
        "...#############.",
    ],
    (60, 120): [
        "#################",
        "#################",
        ".################",
        "..##############.",
        "...############..",
        "....#########....",
        "........##.......",
    ],
    (60, 150): [
        ".##############.#",
        "..###############",
        "...#############.",
        ".....#########...",
        ".................",
        ".................",
        ".................",
    ],
    (45, -60): [
        "......###########",
        "......###########",
        "......###########",
        "......###########",
        ".......##########",
        ".......##########",
        ".......##########",
    ],
    (45, -30): [
        "...##############",
        "...##############",
        "...##############",
        "...##############",
        "...##############",
        "....#############",
        "....#############",
    ],
    (45, 0): [
        "#################",
        "#################",
        "#################",
        "#################",
        ".################",
        ".################",
        "..###############",
    ],
    (45, 30): [
        "#################",
        "#################",
        "#################",
        "#################",
        "#################",
        "#################",
        "#################",
    ],
    (45, 60): [
        "#################",
        "#################",
        "#################",
        "#################",
        "#################",
        "#################",
        "#################",
    ],
    (45, 90): [
        "#################",
        "#################",
        "#################",
        "################.",
        "################.",
        "###############..",
        ".#############...",
    ],
    (45, 120): [
        "###############..",
        "###############..",
        "##############...",
        ".############....",
        "..##########.....",
        "....######.......",
        ".................",
    ],
    (45, 150): [
        ".#############...",
        "..##########.....",
        ".....####........",
        ".................",
        ".................",
        ".................",
        ".................",
    ],
}


def tilt_ok(arm, x, y, pitch, yaw):
    if arm == "left":
        x, yaw = -x, -yaw
    yaw = wrap180(yaw)
    if yaw < -60.0 - 1e-6 or yaw > 150.0 + 1e-6:
        return False
    ys = TILT_YS
    if y < ys[0] - 0.02 or y > ys[-1] + 0.02:
        return False
    lo = int(math.floor((yaw + 60.0) / 30.0 + 1e-9)) * 30 - 60
    yaws = sorted({lo, min(150, lo + 30)} if abs(yaw - lo) > 1e-6 else {lo})
    ci = (x - TILT_XS0) / TILT_DX
    c0, c1 = int(math.floor(ci)), int(math.ceil(ci))
    rj = [j for j in range(len(ys))]
    r0 = max([j for j in rj if ys[j] <= y] or [0])
    r1 = min([j for j in rj if ys[j] >= y] or [len(ys) - 1])
    for yw in yaws:
        tab = TILT.get((int(pitch), int(yw)))
        if tab is None:
            return False
        for r in (r0, r1):
            for c in (c0, c1):
                if c < 0 or c >= len(tab[r]) or tab[r][c] != "#":
                    return False
    return True


def place_ok(arm, qx, qy, pitch, yaw):
    if arm == "left":
        qx, yaw = -qx, -yaw
    if qx >= -0.001:
        return True

    if pitch >= 59.0:
        return qx >= -0.115 or (abs(yaw - 90.0) < 1.0 and qx >= -0.16 and qy <= -0.07)
    return qx >= -0.16


def tilted_yaws(arm, theta, alpha):
    if alpha == 0.0:
        return wrap180(theta), 0.0
    if arm == "right":
        return wrap180(theta + 90.0), 90.0
    return wrap180(theta - 90.0), -90.0


def plan_job(x, y, theta, v, q):
    qx, qy = q
    if qx < -0.01:
        P = "left"
    elif qx > 0.01:
        P = "right"
    else:
        P = "left" if x < 0 else "right"
    O = other(P)
    alpha = TILT_AXIS[v]
    opts = []
    if reaches(P, x, y):
        opts.append((P, 90.0))
    if RANDOM_VARIANT:
        if reaches(O, x, y) and reaches(O, qx, qy, high=False, margin=0.0):
            opts.append((O, 90.0))
    else:
        if reaches(O, x, y) and reaches(O, qx, qy, high=False, margin=0.02):
            opts.append((O, 90.0))
    source_arm = "left" if x < 0 else "right"
    if not opts and source_arm != P and reaches(source_arm, x, y) and reaches(P, qx, qy):
        return []
    for pitch in (60.0,):
        for arm in (P, O):
            g, pl = tilted_yaws(arm, theta, alpha)
            if tilt_ok(arm, x, y, pitch, g) and place_ok(arm, qx, qy, pitch, pl):
                opts.append((arm, pitch))
    return opts


NAMES = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")


def cut_and_read(img, K, E, box, plane, near=None, max_dist=0.04):
    c0, r0, c1, r1 = [float(b) for b in box]
    w, h = c1 - c0, r1 - r0
    if w < 8 or h < 8 or w > 200 or h > 200:
        return None
    m = 0.6
    a0, b0 = int(max(0, r0 - m * h)), int(max(0, c0 - m * w))
    a1, b1 = int(min(479, r1 + m * h)), int(min(639, c1 + m * w))
    sub = np.ascontiguousarray(img[a0:a1, b0:b1])
    gm = np.zeros(sub.shape[:2], np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    rect = (int(c0 - b0), int(r0 - a0), max(1, int(w)), max(1, int(h)))
    try:
        cv2.grabCut(sub, gm, rect, bgd, fgd, 4, cv2.GC_INIT_WITH_RECT)
    except Exception:
        return None
    fg = np.zeros((480, 640), np.uint8)
    fg[a0:a1, b0:b1] = ((gm == cv2.GC_FGD) | (gm == cv2.GC_PR_FGD)).astype(np.uint8)
    rr, cc = np.nonzero(fg)
    if rr.size < 30:
        return None
    ray_r, ray_c = float(rr.mean()), float(cc.mean())
    dvec = E[:3, :3] @ np.array([(ray_c - K[0][2]) / K[0][0], -(ray_r - K[1][2]) / K[1][1], -1.0])
    if dvec[2] > -1e-6:
        return None
    t = (plane - E[2, 3]) / dvec[2]
    px, py = E[0, 3] + t * dvec[0], E[1, 3] + t * dvec[1]
    if near is not None and math.hypot(px - near[0], py - near[1]) > max_dist:
        return None
    grid = Grid((px - 0.06, px + 0.06, py - 0.06, py + 0.06), 0.0005)
    xs = grid.box[0] + np.arange(grid.W) * grid.res
    ys = grid.box[3] - np.arange(grid.H) * grid.res
    X, Y = np.meshgrid(xs, ys)
    Pp = np.stack([X.ravel(), Y.ravel(), np.full(X.size, plane)], -1)
    prow, pcol, pd = project(K, E, Pp)
    mr = prow.reshape(X.shape).astype(np.float32)
    mc = pcol.reshape(X.shape).astype(np.float32)
    rm = cv2.remap(fg * 255, mc, mr, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 127
    dist = rm.astype(np.float32) * 100.0
    dets = find_digits(dist, np.ones(rm.shape, bool), grid, near=(px, py), max_dist=0.04)
    dets = [d for d in dets if d["score"] >= 0.55]
    if not dets:
        return None
    return max(dets, key=lambda d: d["score"])


def sam_read(arm, x, y, plane, values):
    cam = "cam_%s_wrist" % arm
    K, E = camera(cam)
    img = robo.image(cam)
    best = None
    for k in list(values) + ["digit"]:
        prompt = "the number %d" % k if k != "digit" else "a number"
        try:
            s = robo.segment(prompt, camera=cam, min_score=0.25)
        except Exception as exc:
            say("  segment failed:", repr(exc)[:80])
            return best
        if not s.found or s.box is None:
            continue
        d = cut_and_read(img, K, E, s.box, plane, near=(x, y), max_dist=0.045)
        if d is not None:
            d["src"] = arm + "-sam"
            say(
                "  sam %r -> %d %.2f/%.2f at (%.3f,%.3f)" % (prompt, d["best"], d["score"], d["margin"], d["x"], d["y"])
            )
            if best is None or d["score"] > best["score"]:
                best = d
            if d["score"] >= 0.85:
                return best
    return best


def sam_dets(arm, known, max_new):
    cam = "cam_%s_wrist" % arm
    K, E = camera(cam)
    img = robo.image(cam)
    seen, out = [], []
    for k in range(10):
        try:
            s = robo.segment("the number %d" % k, camera=cam, min_score=0.3)
        except Exception as exc:
            say("  segment failed:", repr(exc)[:80])
            return out
        if not s.found or s.box is None or s.centroid is None:
            continue
        r, c = s.centroid
        if any(abs(r - r2) + abs(c - c2) < 12 for r2, c2 in seen):
            continue
        seen.append((r, c))
        d = cut_and_read(img, K, E, s.box, DIGIT_PLANE)
        if d is None or d["score"] < 0.6:
            continue
        if any(math.hypot(d["bx"] - kx, d["by"] - ky) < 0.03 for kx, ky in known):
            continue
        d["src"] = arm + "-sam"
        say("  sam 'the number %d' -> %d %.2f at (%.3f,%.3f)" % (k, d["best"], d["score"], d["x"], d["y"]))
        out.append(d)
        known = list(known) + [(d["bx"], d["by"])]
        if len(out) >= max_new:
            return out
    return out


def merge(dets, tol=0.03):
    def rank(d):
        return (d["partial"], -d["score"])

    clusters = []
    for d in sorted(dets, key=rank):
        for c in clusters:
            if math.hypot(c[0]["bx"] - d["bx"], c[0]["by"] - d["by"]) < tol:
                c.append(d)
                break
        else:
            clusters.append([d])
    return clusters


def certain(d):
    return d is not None and not d["partial"] and d["score"] >= 0.88 and d["margin"] >= 0.06


def assign(reps, n, fixed=None):
    fixed = {**{i: r["best"] for i, r in enumerate(reps) if r["src"] == "astra"}, **(fixed or {})}
    order = sorted(range(len(reps)), key=lambda i: (i not in fixed, -reps[i]["score"]))[:6]
    S = {i: [reps[i]["scores"].get(v, 0.0) for v in range(10)] for i in order}
    best = None
    k = min(n, len(order))
    for sub in itertools.combinations(order, k):
        if any(i not in sub for i in fixed):
            continue
        unknown = [i for i in sub if i not in fixed]
        available = [v for v in range(10) if v not in fixed.values()]
        for guesses in itertools.permutations(available, len(unknown)):
            labels = {**fixed, **dict(zip(unknown, guesses))}
            vals = [labels[i] for i in sub]
            total = sum(S[i][v] for i, v in zip(sub, vals))
            if best is None or total > best[0]:
                best = (total, sub, vals)
    if best is None:
        return []
    _, sub, vals = best
    return [(i, v, S[i][v]) for i, v in zip(sub, vals)]


def in_range(x, y):
    return any(reaches(arm, x, y, high=False) for arm in ("left", "right"))


def face_filter(reps, n):
    faces = [rep_face(r) for r in reps]
    idx = [i for i, f in enumerate(faces) if f is not None]
    if len(reps) <= n or len(idx) < 2:
        return reps
    sup = [sum(1 for j in idx if col_dist(faces[i], faces[j]) < 12.0) + 0.01 * reps[i]["score"] for i in idx]
    ref = faces[idx[int(np.argmax(sup))]]
    dist = {i: col_dist(faces[i], ref) for i in idx}
    say("  face colour: " + " ".join("%d:%.0f" % (reps[i]["best"], dist[i]) for i in idx))
    out = list(range(len(reps)))
    for i in sorted((i for i in idx if reps[i]["src"] != "astra"), key=lambda i: -dist[i]):
        if len(out) <= n or dist[i] < 15.0:
            break
        say(
            "  dropped %d at (%.3f,%.3f): face colour %.0f off" % (reps[i]["best"], reps[i]["x"], reps[i]["y"], dist[i])
        )
        out.remove(i)
    return [reps[i] for i in out]


def dedupe(reps, tol=0.025):
    keep = []

    for r in sorted(reps, key=lambda r: (r.get("req_d", 0.0) > 0.02, not certain(r), r["partial"], -r["score"])):
        if all(math.hypot(r["x"] - k["x"], r["y"] - k["y"]) >= tol for k in keep):
            keep.append(r)
        else:
            say("  same digit twice: dropped %d %.2f at (%.3f,%.3f)" % (r["best"], r["score"], r["x"], r["y"]))
    return keep


def read_scene():
    dets, gmaps, dists, grid = overview()
    PADS, R = find_pads(gmaps, grid)
    if RANDOM_VARIANT:
        if len(SCENE_PADS) >= 2 and (
            len(SCENE_PADS) != len(PADS)
            or any(math.hypot(x - u, y - v) > 0.018 for (x, y), (u, v) in zip(sorted(SCENE_PADS), sorted(PADS)))
        ):
            spacing = np.diff([x for x, _ in SCENE_PADS])
            yspread = np.ptp([y for _, y in SCENE_PADS])
            if min(spacing) > 0.040 and max(spacing) < 1.5 * min(spacing) and yspread < 0.021:
                PADS, radii = [], []
                for x, y in sorted(SCENE_PADS):
                    local = [
                        peak
                        for peak in PAD_GEOM.get("rim_candidates", ())
                        if math.hypot(peak[1] - x, peak[2] - y) < 0.012
                    ]
                    if local:
                        _, x, y, radius = max(local)
                        radii.append(radius)
                    PADS.append((x, y))
                R = float(np.median(radii)) if radii else 0.46 * float(np.median(spacing))
    else:
        if len(SCENE_PADS) >= 2 and len(SCENE_PADS) != len(PADS):
            spacing = np.diff([x for x, _ in SCENE_PADS])
            yspread = np.ptp([y for _, y in SCENE_PADS])
            if min(spacing) > 0.040 and max(spacing) < 1.5 * min(spacing) and yspread < 0.021:
                PADS = sorted(SCENE_PADS)
                R = 0.46 * float(np.median(spacing))
    if not PADS:
        raise RuntimeError("no row of pads seen")
    n = len(PADS)
    py = PADS[0][1]
    PAD_GEOM["R"] = float(R)
    PAD_GEOM["pads"] = list(PADS)
    if RANDOM_VARIANT:
        PAD_GEOM["reference"] = robo.image("cam_head").copy()
    cands = [
        d
        for d in dets
        if d["score"] >= 0.6
        and in_range(d["x"], d["y"])
        and min(math.hypot(d["bx"] - px, d["by"] - py) for px, _ in PADS) > 0.05
    ]
    clusters = merge(cands)
    reps = []
    for c in clusters:
        whole = [d for d in c if not d["partial"]] or c
        cam_x = {"left": -0.24, "right": 0.24}
        best = max(whole, key=lambda d: d["score"] - 0.15 * abs(d["bx"] - cam_x.get(d["src"], 0.0)))
        reps.append(best)
    for i, r in enumerate(reps):
        if certain(r):
            continue
        ed = edge_at(r["bx"], r["by"])
        if ed is not None:
            say(
                "  edge (%.3f,%.3f): %d e %.2f/%.2f (colour %d %.2f)"
                % (r["bx"], r["by"], ed["best"], ed["e"], ed["e_margin"], r["best"], r["score"])
            )
            if ed["e"] >= 1.3 and ed["e_margin"] >= 0.15:
                reps[i] = ed
    for digit, x, y, angle in LIVE_READINGS:
        reps = [r for r in reps if math.hypot(x - r["bx"], y - r["by"]) >= 0.035]
        reps.append(
            dict(
                x=x,
                y=y,
                bx=x,
                by=y,
                yaw=angle,
                best=digit,
                angles={digit: angle},
                score=1.0,
                margin=1.0,
                scores={digit: 1.0},
                partial=False,
                src="astra",
            )
        )
    say(
        "overview digits:",
        " ".join(
            "%s%d:%.2f/%.2f%s@(%.3f,%.3f)y%+.0f"
            % (r["src"][0], r["best"], r["score"], r["margin"], "p" if r["partial"] else "", r["x"], r["y"], r["yaw"])
            for r in reps
        ),
    )
    return PADS, reps, dists, grid


def occupancy(dists, grid, extra=()):
    occ = np.zeros((grid.H, grid.W), bool)
    seen = np.zeros((grid.H, grid.W), bool)
    for dist, valid in dists:
        occ |= (dist > 25.0) & valid
        seen |= valid
    occ |= ~seen
    for x, y, r in extra:
        rr, cc = grid.rc(x, y)
        cv2.circle(occ.view(np.uint8), (int(round(cc)), int(round(rr))), int(round(r / grid.res)), 1, -1)
    free = (~occ).astype(np.uint8)
    return cv2.distanceTransform(free, cv2.DIST_L2, 5) * grid.res


def transfer_spot(clear, grid, held):
    _, _, donor_axis, digit, _ = held
    receiver_axis = ALPHA[digit]
    options = []
    for x, y, clearance, directions in SHARED_SITES:
        if not all(any((angle - a) % 180 == 0 for a in directions) for angle in (donor_axis, receiver_axis)):
            continue
        row, col = grid.rc(x, y)
        row, col = int(round(row)), int(round(col))
        if 0 <= row < grid.H and 0 <= col < grid.W:
            options.append((min(float(clear[row, col]), clearance), x, y))
    return max(options, key=lambda choice: choice[0], default=None)


def opening_for(v, alpha):
    return float(min(0.88, max(0.45, (GRIP_W[(v, alpha)] + 0.03 - 0.002) / 0.109)))


def grasp_point(x, y, a, v, alpha):
    dx, dy = GRIP_OFF[v, alpha]
    t = math.radians(a)
    return x + dx * math.cos(t) - dy * math.sin(t), y + dx * math.sin(t) + dy * math.cos(t)


def grasp_yaw(arm, a, alpha, pitch):
    if pitch >= 89.0:
        return wrap180(a + alpha)
    return tilted_yaws(arm, a, alpha)[0]


BLOCKED = [False]

if RANDOM_VARIANT:

    def wrist_glyph(det, digit, angle, previous):

        blob, cr, cc, grid = det["blob"]
        rr, cc = np.nonzero(blob)
        cr, col = (rr.min() + rr.max()) / 2, (cc.min() + cc.max()) / 2
        M = cv2.getRotationMatrix2D((float(col), float(cr)), -angle, grid.res / 0.0005)
        M[:, 2] += [63.5 - col, 63.5 - cr]
        mask = cv2.warpAffine(blob, M, (128, 128), flags=cv2.INTER_NEAREST)
        if SCENE_PADS and digit in LIVE_GLYPHS:
            ref = FOOT_B[digit] > 0.5
            solid = mask > 0.5
            iou = np.count_nonzero(ref & solid) / max(1, np.count_nonzero(ref | solid))
            if iou < 0.62:
                return previous
        if mask.sum() >= 0.92 * len(rr) * (grid.res / 0.0005) ** 2:
            FOOT_B[digit] = mask
            TCACHE.clear()
            ETC.clear()
            measure_grip(digit, mask)
        return grid.xy(cr, col)

    def contact_height(requested, pitch):

        overhang = (0.158 - 0.145) * math.sin(math.radians(pitch))
        return max(requested, TABLE_Z + overhang + 0.0025)
else:

    def wrist_glyph(det, digit, angle):

        blob, cr, cc, grid = det["blob"]
        rr, cc = np.nonzero(blob)
        cr, col = (rr.min() + rr.max()) / 2, (cc.min() + cc.max()) / 2
        M = cv2.getRotationMatrix2D((float(col), float(cr)), -angle, grid.res / 0.0005)
        M[:, 2] += [63.5 - col, 63.5 - cr]
        mask = cv2.warpAffine(blob, M, (128, 128), flags=cv2.INTER_NEAREST)
        if mask.sum() >= 0.92 * len(rr) * (grid.res / 0.0005) ** 2:
            FOOT_B[digit] = mask
            TCACHE.clear()
            ETC.clear()
            measure_grip(digit, mask)
        return grid.xy(cr, col)


GRIP_TRACK = {}

if RANDOM_VARIANT:
    REVISED_GRIPS = set()


def grip_reference(arm, digit, x, y, angle, plane, pitch):
    GRIP_TRACK.pop(arm, None)
    if RANDOM_VARIANT:
        if pitch < 89 or digit not in LIVE_GLYPHS:
            return
    else:
        if pitch < 89 or digit not in LIVE_GLYPHS or not SLENDER[digit]:
            return
    cam = "cam_" + arm + "_wrist"
    K, E = camera(cam)
    image = cv2.cvtColor(robo.image(cam), cv2.COLOR_RGB2GRAY)
    theta = math.radians(angle)
    rot = np.array([[math.cos(theta), math.sin(theta)], [-math.sin(theta), math.cos(theta)]])
    pix = np.float32([[0, 0], [127, 0], [127, 127], [0, 127]])
    corners = (pix - 63.5) * [0.0005, -0.0005] @ rot + [x, y]
    rows, cols, _ = project(K, E, np.c_[corners, np.full(4, plane)])
    warp = cv2.getPerspectiveTransform(pix, np.float32(np.c_[cols, rows]))
    mask = cv2.warpPerspective(np.uint8(FOOT_B[digit] > 0.5), warp, image.shape[::-1], flags=cv2.INTER_NEAREST)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
    points = cv2.goodFeaturesToTrack(image, 100, 0.002, 5, mask=mask, blockSize=5)
    if points is None or len(points) < 8:
        return
    direction = [[x, y, plane], [x + 0.020 * math.cos(theta), y + 0.020 * math.sin(theta), plane]]
    rows, cols, _ = project(K, E, np.asarray(direction))
    dz = plane - robo.state().arm(arm).tcp_pos[2]
    GRIP_TRACK[arm] = digit, image, points, np.c_[cols, rows], dz


def track_grip(arm, digit):
    anchor = GRIP_TRACK.get(arm)
    if anchor is None or anchor[0] != digit:
        return None
    _, initial, points, direction, dz = anchor
    cam = "cam_" + arm + "_wrist"
    current = cv2.cvtColor(robo.image(cam), cv2.COLOR_RGB2GRAY)
    params = {"winSize": (17, 17), "maxLevel": 2}
    moved, status, _ = cv2.calcOpticalFlowPyrLK(initial, current, points, None, **params)
    if moved is None or status is None:
        return None
    back, rev, _ = cv2.calcOpticalFlowPyrLK(current, initial, moved, None, **params)
    if back is None or rev is None:
        return None
    valid = (status.ravel() > 0) & (rev.ravel() > 0) & (np.linalg.norm((back - points)[:, 0], axis=1) < 1.8)
    if valid.sum() < 8:
        return None
    affine, support = cv2.estimateAffinePartial2D(
        points[valid], moved[valid], method=cv2.RANSAC, ransacReprojThreshold=2.5
    )
    if affine is None or support.sum() < max(8, 0.40 * valid.sum()) or not 0.88 < np.linalg.norm(affine[:, 0]) < 1.12:
        return None
    K, E = camera(cam)
    uv = direction @ affine[:, :2].T + affine[:, 2]
    rays = (np.c_[uv, np.ones(2)] @ np.linalg.inv(K).T * [1, -1, -1]) @ E[:3, :3].T
    tcp = np.asarray(robo.state().arm(arm).tcp_pos)
    world = E[:3, 3] + rays * ((tcp[2] + dz - E[2, 3]) / rays[:, 2:])
    if np.linalg.norm(world[0, :2] - tcp[:2]) > 0.035:
        return None
    delta = world[1] - world[0]
    angle = math.degrees(math.atan2(delta[1], delta[0]))
    return angle, *world[0, :2]


if RANDOM_VARIANT:

    def transfer_patch(q, plane, half):
        reference = PAD_GEOM.get("reference")
        if reference is None:
            return None
        K, E = camera("cam_head")
        grid = Grid((q[0] - half, q[0] + half, q[1] - half, q[1] + half), 0.001)
        after, valid = rectify(robo.image("cam_head"), K, E, plane, grid, False)
        before, valid_ref = rectify(reference, K, E, plane, grid, False)
        a, b = (cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32) for im in (after, before))
        delta = np.linalg.norm((a - b) * [0.65, 1.0, 1.0], axis=2)
        return np.float32(np.clip(delta - 4.0, 0.0, 45.0) * (valid & valid_ref))

    def track_transfer(reference, current):
        if reference is None or current is None or np.count_nonzero(reference > 8.0) < 200:
            return None
        h, w = reference.shape
        center = ((w - 1) / 2.0, (h - 1) / 2.0)
        best = None
        for angle in range(-180, 180, 5):
            m = cv2.getRotationMatrix2D(center, angle, 1.0)
            tmpl = cv2.warpAffine(reference, m, (w, h))
            score = cv2.matchTemplate(current, tmpl, cv2.TM_CCOEFF_NORMED)
            _, value, _, (col, row) = cv2.minMaxLoc(score)
            if best is None or value > best[3]:
                best = (
                    (col + center[0] - (current.shape[1] - 1) / 2) * 0.001,
                    ((current.shape[0] - 1) / 2 - row - center[1]) * 0.001,
                    angle,
                    value,
                )
        return best

    LAST_PINCH = {}

    def pick(
        arm,
        x,
        y,
        v,
        pitch=90.0,
        plane=DIGIT_PLANE,
        grasp_z=GRASP_Z,
        tries=2,
        expect=None,
        theta=None,
        staged=False,
        shifted=False,
        release_reference=None,
    ):
        radius = 0.035
        BLOCKED[0] = False
        if SCENE_PADS and v in FACE and theta is not None:
            current = find_dropped(v, (x, y), half=0.080, plane=plane)
            if current is not None and current[3] >= 0.76 and math.hypot(*current[:2]) <= 0.035:
                dx, dy, a, _ = current
                x, y = x + dx, y + dy
                if math.hypot(dx, dy) > 0.012:
                    theta = a
        source_patch = transfer_patch((x, y), plane, 0.040) if staged else None
        source_pose = x, y, theta
        retry_axis = None
        for attempt in range(tries):
            if left_budget() < 50:
                say("  pick: budget low")
                return "failed", None
            det = close_look(arm, x, y, plane=plane, radius=radius, values=(v,))
            if (
                any(d == v for d, *_ in LIVE_READINGS)
                and theta is not None
                and det is not None
                and det.get("blob") is not None
                and not det["partial"]
            ):
                if attempt == 0 and any(d == v and math.hypot(x - px, y - py) < 0.03 for d, px, py, _ in LIVE_READINGS):
                    dxo, dyo = wrist_glyph(det, v, theta, (x, y))
                    a = theta
                else:
                    _, a, dxo, dyo = refine(det, v)
            elif det is None and LOOK_UNREACH[0] and theta is not None:
                say("  pick %s: no close look in reach, grasping by the overview reading" % arm)
                a, dxo, dyo = theta, x, y
            else:
                if det is None or det["scores"].get(v, 0.0) < 0.6:
                    if det is not None and det["score"] >= 0.8 and det["best"] != v:
                        return "misread", det
                    say(
                        "  pick %s: %d not seen near (%.3f,%.3f)%s"
                        % (arm, v, x, y, "" if det is None else " (best %d %.2f)" % (det["best"], det["score"]))
                    )
                    radius = 0.05
                    if attempt == tries - 1 and theta is not None and (det is None or det["score"] < 0.8):
                        say("  pick %s: grasping by the earlier reading" % arm)
                        a, dxo, dyo = theta, x, y
                    else:
                        continue
                else:
                    if (
                        expect is not None
                        and det["best"] != v
                        and det["score"] - det["scores"][v] > 0.04
                        and not det["partial"]
                    ):
                        return "misread", det
                    iou, a, dxo, dyo = refine(det, v)
                    say(
                        "  close look %s: best %d %.2f/%.2f%s; %d iou %.2f yaw %+.1f at (%.4f,%.4f)"
                        % (
                            arm,
                            det["best"],
                            det["score"],
                            det["margin"],
                            "p" if det["partial"] else "",
                            v,
                            iou,
                            a,
                            dxo,
                            dyo,
                        )
                    )
            x, y = dxo, dyo
            theta = a
            alpha = ALPHA[v] if pitch >= 89 else TILT_AXIS[v]
            if shifted and pitch >= 89:
                alternate = RECOVERY_AXIS[v]
                if GRIP_W[v, alternate] - GRIP_W[v, alpha] > 0.01254:
                    alpha = alternate
            if retry_axis is not None:
                alpha = retry_axis
            if BLOCKED[0]:
                alpha = ((alpha + 180) % 180) - 90
                if alpha == -90:
                    alpha = 90
            if BLOCKED[0]:
                say("  pick: the other grasp axis (alpha %.0f)" % alpha)
            BLOCKED[0] = False
            gx, gy = grasp_point(x, y, a, v, alpha)
            yaw = grasp_yaw(arm, a, alpha, pitch)
            grip(arm, robo.OPEN, opening=LOOK_OPEN if staged else opening_for(v, alpha))
            m = down(arm, [gx, gy, HOVER_Z], yaw, pitch=pitch)
            if m.dist_to_target_m > 0.012:
                say("  pick: cannot get over it at pitch %.0f" % pitch)
                return "failed", None
            gz = grasp_z - (0.002 if pitch < 89.0 or GRIP_W[v, alpha] < 0.030 else 0.0)
            gz = contact_height(gz, pitch)
            if v in CENTROID_GRIPS and pitch >= 89 and not staged:
                thickness = DIGIT_PLANE - TABLE_Z
                gz = max(gz, plane - thickness * 0.5 + (0.158 - 0.145))
                clearance = min(HOVER_Z, gz + 2 * thickness)
                down(arm, [gx, gy, clearance], yaw, pitch=pitch, path="line")
                dz = max(0.001, thickness / 3)
                for z in np.linspace(clearance, gz, max(2, int(math.ceil((clearance - gz) / dz)) + 1))[1:-1]:
                    down(arm, [gx, gy, float(z)], yaw, pitch=pitch, path="line")
            elif staged and pitch >= 89:
                down(arm, [gx, gy, gz + 0.012], yaw, pitch=pitch, path="line")
            m = down(arm, [gx, gy, gz], yaw, pitch=pitch, path="line")
            if m.ik_error and m.final_xyz[2] - gz > 0.015:
                say("  pick: approach blocked above the piece")
                return "failed", None
            blocked_now = float(m.final_xyz[2]) > gz + 0.003
            GRASP_DZ[arm] = min(
                0.022,
                max(
                    0.015,
                    float(m.final_xyz[2]) - (plane - (DIGIT_PLANE - TABLE_Z) if plane != DIGIT_PLANE else TABLE_Z),
                ),
            )
            grip_reference(arm, v, x, y, a, plane, pitch)
            g = grip(arm, robo.CLOSE)
            exp = GRIP_W[(v, alpha)]
            w = g.width_m if g.width_m is not None else 0.0
            say(
                "  grasp %s %d p%.0f at (%.3f,%.3f,%.3f) yaw %.1f: holding=%s width=%.4f (expect %.3f)"
                % (arm, v, pitch, gx, gy, m.final_xyz[2], yaw, g.holding, w, exp)
            )
            if g.holding and w > 0.002:
                if (
                    pitch >= 89
                    and retry_axis is None
                    and attempt + 1 < tries
                    and left_budget() > 95
                    and alpha == ALPHA[v]
                    and RECOVERY_AXIS[v] != alpha
                    and exp - w > max(0.006, 0.30 * exp)
                ):
                    down(arm, [gx, gy, gz + 0.022], yaw, pitch=pitch, path="line", gripper=robo.CLOSE)
                    attached = track_grip(arm, v)
                    if attached is None:
                        held_pose = held_reading(arm, v)
                        if held_pose is not None:
                            attached = held_pose[1:]
                    if robo.state().arm(arm).gripper <= 0.02 or attached is None:
                        retry_axis = RECOVERY_AXIS[v]
                        down(arm, [gx, gy, gz], yaw, pitch=pitch, path="line", gripper=robo.CLOSE)
                        grip(arm, robo.OPEN, opening=min(LOOK_OPEN, (w + 0.010) / 0.109))
                        grip(arm, robo.OPEN, opening=LOOK_OPEN)
                        retract_for_view(arm)
                        current = find_dropped(v, (x, y), half=0.10, plane=plane)
                        if current is not None and current[3] >= 0.76:
                            dx, dy, theta, _ = current
                            x, y = x + dx, y + dy
                        continue
                    say("  narrow hold retained after wrist check", v)
                if pitch >= 89 and v not in REVISED_GRIPS and alpha == ALPHA[v] and w - exp > max(0.006, 0.30 * exp):
                    ALPHA[v], RECOVERY_AXIS[v] = RECOVERY_AXIS[v], alpha
                    REVISED_GRIPS.add(v)
                if pitch >= 89:
                    yaw = finger_yaw(arm)

                if shifted and pitch >= 89:
                    lift = CARRY_Z - gz
                    for height in np.linspace(gz, CARRY_Z, max(2, int(math.ceil(lift / 0.01254)) + 1))[1:-1]:
                        down(arm, [gx, gy, float(height)], yaw, pitch=pitch, path="line", gripper=robo.CLOSE)
                        if robo.state().arm(arm).gripper <= 0.02:
                            break
                elif pitch >= 89 and w < 0.030:
                    down(arm, [gx, gy, gz + 0.022], yaw, pitch=pitch, path="line", gripper=robo.CLOSE)
                down(arm, [gx, gy, CARRY_Z], yaw, pitch=pitch, path="line", gripper=robo.CLOSE)
                st = robo.state().arm(arm)
                if st.gripper > 0.02:
                    LAST_PINCH[arm] = (v, w, exp)
                    return "held", (a, yaw, alpha, v, pitch)
                say("  lost it on the lift")
            BLOCKED[0] = blocked_now and pitch > 89.0
            grip(arm, robo.OPEN, opening=LOOK_OPEN)
            down(arm, [gx, gy, HOVER_Z], yaw, pitch=pitch, path="line")
            if staged and attempt + 1 < tries and left_budget() > 80:
                retract_for_view(arm)
                ox, oy, initial_angle = source_pose
                measured = None
                if shifted and release_reference is not None:
                    current = changed_shape(v, (ox, oy), release_reference, plane, require_agreement=True)
                    if current is not None:
                        dx, dy, a, score = current
                        measured = (dx, dy, wrap180(a - initial_angle), score)
                if measured is None:
                    measured = track_transfer(source_patch, transfer_patch((ox, oy), plane, 0.120))
                if measured is not None and measured[3] >= 0.65:
                    dx, dy, turn, _ = measured
                    x, y, theta = ox + dx, oy + dy, wrap180(initial_angle + turn)
                    radius = 0.05
                    if pitch >= 89:
                        retry_axis = max(
                            (ALPHA[v], RECOVERY_AXIS[v]), key=lambda axis: abs((axis - alpha + 90) % 180 - 90)
                        )
                        BLOCKED[0] = False
                    say("  empty transfer grasp: localized stroke at (%.3f,%.3f) yaw %.0f" % (x, y, theta))
        return "failed", None
else:

    def contact_height(requested, pitch):

        overhang = (0.158 - 0.145) * math.sin(math.radians(pitch))
        return max(requested, TABLE_Z + overhang + 0.0025)

    def pick(arm, x, y, v, pitch=90.0, plane=DIGIT_PLANE, grasp_z=GRASP_Z, tries=2, expect=None, theta=None):
        radius = 0.035
        BLOCKED[0] = False
        for attempt in range(tries):
            if left_budget() < 50:
                say("  pick: budget low")
                return "failed", None
            det = close_look(arm, x, y, plane=plane, radius=radius, values=(v,))
            if (
                any(d == v for d, *_ in LIVE_READINGS)
                and theta is not None
                and det is not None
                and det.get("blob") is not None
                and not det["partial"]
            ):
                if attempt == 0 and any(d == v and math.hypot(x - px, y - py) < 0.03 for d, px, py, _ in LIVE_READINGS):
                    dxo, dyo = wrist_glyph(det, v, theta)
                    a = theta
                else:
                    _, a, dxo, dyo = refine(det, v)
            elif det is None and LOOK_UNREACH[0] and theta is not None:
                say("  pick %s: no close look in reach, grasping by the overview reading" % arm)
                a, dxo, dyo = theta, x, y
            else:
                if det is None or det["scores"].get(v, 0.0) < 0.6:
                    if det is not None and det["score"] >= 0.8 and det["best"] != v:
                        return "misread", det
                    say(
                        "  pick %s: %d not seen near (%.3f,%.3f)%s"
                        % (arm, v, x, y, "" if det is None else " (best %d %.2f)" % (det["best"], det["score"]))
                    )
                    radius = 0.05
                    if attempt == tries - 1 and theta is not None and (det is None or det["score"] < 0.8):
                        say("  pick %s: grasping by the earlier reading" % arm)
                        a, dxo, dyo = theta, x, y
                    else:
                        continue
                else:
                    if (
                        expect is not None
                        and det["best"] != v
                        and det["score"] - det["scores"][v] > 0.04
                        and not det["partial"]
                    ):
                        return "misread", det
                    iou, a, dxo, dyo = refine(det, v)
                    say(
                        "  close look %s: best %d %.2f/%.2f%s; %d iou %.2f yaw %+.1f at (%.4f,%.4f)"
                        % (
                            arm,
                            det["best"],
                            det["score"],
                            det["margin"],
                            "p" if det["partial"] else "",
                            v,
                            iou,
                            a,
                            dxo,
                            dyo,
                        )
                    )
            x, y = dxo, dyo
            theta = a
            alpha = ALPHA[v] if pitch >= 89 else TILT_AXIS[v]
            if BLOCKED[0]:
                alpha = ((alpha + 180) % 180) - 90
                if alpha == -90:
                    alpha = 90
            if BLOCKED[0]:
                say("  pick: the other grasp axis (alpha %.0f)" % alpha)
            BLOCKED[0] = False
            gx, gy = grasp_point(x, y, a, v, alpha)
            yaw = grasp_yaw(arm, a, alpha, pitch)
            grip(arm, robo.OPEN, opening=opening_for(v, alpha))
            m = down(arm, [gx, gy, HOVER_Z], yaw, pitch=pitch)
            if m.dist_to_target_m > 0.012:
                say("  pick: cannot get over it at pitch %.0f" % pitch)
                return "failed", None
            gz = grasp_z - (0.002 if pitch < 89.0 or GRIP_W[v, alpha] < 0.030 else 0.0)
            gz = contact_height(gz, pitch)
            m = down(arm, [gx, gy, gz], yaw, pitch=pitch, path="line")
            if m.ik_error and m.final_xyz[2] - gz > 0.015:
                say("  pick: approach blocked above the piece")
                return "failed", None
            blocked_now = float(m.final_xyz[2]) > gz + 0.003
            GRASP_DZ[arm] = min(
                0.022,
                max(
                    0.015,
                    float(m.final_xyz[2]) - (plane - (DIGIT_PLANE - TABLE_Z) if plane != DIGIT_PLANE else TABLE_Z),
                ),
            )
            grip_reference(arm, v, x, y, a, plane, pitch)
            g = grip(arm, robo.CLOSE)
            exp = GRIP_W[(v, alpha)]
            w = g.width_m if g.width_m is not None else 0.0
            say(
                "  grasp %s %d p%.0f at (%.3f,%.3f,%.3f) yaw %.1f: holding=%s width=%.4f (expect %.3f)"
                % (arm, v, pitch, gx, gy, m.final_xyz[2], yaw, g.holding, w, exp)
            )
            if g.holding and w > 0.002:
                if pitch >= 89:
                    yaw = finger_yaw(arm)

                if pitch >= 89 and w < 0.030:
                    down(arm, [gx, gy, gz + 0.022], yaw, pitch=pitch, path="line", gripper=robo.CLOSE)
                down(arm, [gx, gy, CARRY_Z], yaw, pitch=pitch, path="line", gripper=robo.CLOSE)
                st = robo.state().arm(arm)
                if st.gripper > 0.02:
                    return "held", (a, yaw, alpha, v, pitch)
                say("  lost it on the lift")
            BLOCKED[0] = blocked_now and pitch > 89.0
            grip(arm, robo.OPEN, opening=LOOK_OPEN)
            down(arm, [gx, gy, HOVER_Z], yaw, pitch=pitch, path="line")
        return "failed", None


def held_reading(arm, v):
    if v not in FACE or v not in LIVE_GLYPHS:
        return None
    tcp = np.asarray(robo.state().arm(arm).tcp_pos)
    cam = "cam_" + arm + "_wrist"
    K, E = camera(cam)
    image = robo.image(cam)
    gr = Grid((tcp[0] - 0.065, tcp[0] + 0.065, tcp[1] - 0.065, tcp[1] + 0.065), 0.001)
    best = None
    for dz in (-0.010, -0.002, 0.006):
        rect, valid = rectify(image, K, E, tcp[2] + dz, gr, False)
        lab = cv2.cvtColor(rect, cv2.COLOR_RGB2LAB).astype(np.float32)
        distance = np.linalg.norm((lab - FACE[v]) * [0.5, 1.0, 1.0], axis=2)
        for tolerance in (28.0, 46.0):
            n, labels, stats, centers = cv2.connectedComponentsWithStats(np.uint8((distance < tolerance) & valid))
            for i in range(1, n):
                if not 180 <= stats[i, cv2.CC_STAT_AREA] <= 4400:
                    continue
                c, r = centers[i]
                x, y = gr.xy(r, c)
                if math.hypot(x - tcp[0], y - tcp[1]) > 0.034:
                    continue
                mask = np.float32(labels == i)
                sc, a, rr, cc = match_blob(mask, r, c, gr.res, [v], range(-180, 180, 4), 0.012)[v]
                if sc > 0.68 and (best is None or sc > best[0]):
                    best = sc, a, *gr.xy(rr, cc)
    return best


if not RANDOM_VARIANT:

    def align_wide(arm, v, target, z, gx, gy, yaw):

        for attempt in range(2):
            reading = held_reading(arm, v)
            if reading is None:
                break
            score, angle, x, y = reading
            if v in (0, 8):
                angle = (angle + 90) % 180 - 90
            err = math.hypot(x - target[0], y - target[1])
            say("  in-hand %d: yaw %+.0f offset %.1f mm iou %.2f" % (v, angle, err * 1000, score))
            if abs(angle) > 55 and score < 0.82:
                break
            if abs(angle) <= 9 and err < 0.005:
                break
            tcp = robo.state().arm(arm).tcp_pos
            turn = max(-85.0, min(85.0, -angle))
            t = math.radians(turn)
            dx, dy = x - tcp[0], y - tcp[1]
            ax = target[0] - (dx * math.cos(t) - dy * math.sin(t))
            ay = target[1] - (dx * math.sin(t) + dy * math.cos(t))
            heading = wrap180(finger_yaw(arm) + turn)
            m = down(arm, [ax, ay, z], heading, gripper=robo.CLOSE)
            if m.dist_to_target_m > 0.012 or m.orientation_error_deg > 8:
                break
            gx, gy, yaw = ax, ay, heading
        return gx, gy, yaw


def align_held(arm, v, target, z, gx, gy, yaw):

    if not RANDOM_VARIANT:
        if not SLENDER[v]:
            return align_wide(arm, v, target, z, gx, gy, yaw)
    previous = None
    for attempt in range(2):
        features = track_grip(arm, v)
        if features is not None:
            angle, x, y = features
            score = None
        else:
            reading = held_reading(arm, v)
            if reading is None:
                break
            score, angle, x, y = reading
        if v in (0, 8):
            angle = (angle + 90) % 180 - 90
        err = math.hypot(x - target[0], y - target[1])
        quality = "tracked" if score is None else "iou %.2f" % score
        say("  in-hand %d: yaw %+.0f offset %.1f mm %s" % (v, angle, err * 1000, quality))
        if previous is not None and (err > previous[3] + 0.003 or abs(angle) > previous[4] + 8):
            gx, gy, yaw = previous[:3]
            down(arm, [gx, gy, z], yaw, gripper=robo.CLOSE)
            break

        if (score is not None and score < 0.80) or err > 0.015 or abs(angle) > 35:
            break
        if abs(angle) <= 9 and err < 0.005:
            break
        tcp = robo.state().arm(arm).tcp_pos
        turn = max(-20.0, min(20.0, -angle))
        t = math.radians(turn)
        dx, dy = x - tcp[0], y - tcp[1]
        ax = target[0] - (dx * math.cos(t) - dy * math.sin(t))
        ay = target[1] - (dx * math.sin(t) + dy * math.cos(t))
        heading = wrap180(finger_yaw(arm) + turn)
        previous = (gx, gy, yaw, err, abs(angle))
        m = down(arm, [ax, ay, z], heading, gripper=robo.CLOSE)
        if m.dist_to_target_m > 0.012 or m.orientation_error_deg > 8:
            break
        gx, gy, yaw = ax, ay, heading
    return gx, gy, yaw


def put(arm, held, tx, ty, on_pad=True):
    a, gyaw, alpha, v, pitch = held
    yaw = wrap180(gyaw - a)
    gx, gy = grasp_point(tx, ty, 0.0, v, alpha)
    st = robo.state().arm(arm)
    cx, cy = st.tcp_pos[0], st.tcp_pos[1]
    down(arm, [cx, cy, CARRY_Z], yaw, pitch=pitch, gripper=robo.CLOSE)
    app = PAD_APPROACH_Z if on_pad else HOVER_Z
    rows, cols = np.nonzero(FOOT_B[v])
    extent = max(np.ptp(rows), np.ptp(cols)) * 0.0005
    if pitch >= 89 and GRIP_W[v, alpha] < 0.52 * extent and (left_budget() > 90):
        dx, dy = gx - cx, gy - cy
        dist = math.hypot(dx, dy)
        inset = min(0.055, dist)
        if RANDOM_VARIANT:
            last = LAST_PINCH.get(arm)
            if not on_pad and last and last[0] == v and last[1] - last[2] > max(0.006, 0.30 * last[2]):
                travel = dist - inset
                legs = max(1, math.ceil(travel / (2 * extent)))
                for i in range(1, legs):
                    frac = (i / legs) * travel / dist
                    down(
                        arm,
                        [cx + dx * frac, cy + dy * frac, CARRY_Z],
                        yaw,
                        pitch=pitch,
                        gripper=robo.CLOSE,
                        path="line",
                    )
        for remaining in (inset, inset * 0.60, inset * 0.30, 0.0):
            if dist < 0.015:
                break
            down(
                arm,
                [gx - dx * remaining / dist, gy - dy * remaining / dist, CARRY_Z],
                yaw,
                pitch=pitch,
                gripper=robo.CLOSE,
            )
    m = down(arm, [gx, gy, app], yaw, pitch=pitch, gripper=robo.CLOSE)
    if m.dist_to_target_m > 0.012:
        m = down(arm, [gx, gy, app - 0.012], yaw, pitch=pitch, gripper=robo.CLOSE)
        if m.dist_to_target_m > 0.015:
            say("  put: cannot reach (%.3f,%.3f) at pitch %.0f" % (tx, ty, pitch))
            return False
    if pitch >= 89 and left_budget() > 45:
        gx, gy, yaw = align_held(arm, v, (tx, ty), app, gx, gy, yaw)
    zrel = (PAD_TOP if on_pad else TABLE_Z) + GRASP_DZ.get(arm, GRASP_Z - TABLE_Z) - 0.002
    if RANDOM_VARIANT:
        zrel = contact_height(zrel, pitch)
        landed = down(arm, [gx, gy, zrel], yaw, pitch=pitch, gripper=robo.CLOSE, path="line")
        dz = float(landed.final_xyz[2]) - zrel
        if pitch >= 89 and 0.0015 < dz < 0.006 and not landed.ik_error:
            down(
                arm,
                [gx, gy, contact_height(zrel - min(dz, 0.003), pitch)],
                yaw,
                pitch=pitch,
                gripper=robo.CLOSE,
                path="line",
            )
        start_open = float(robo.state().arm(arm).gripper)
        final_open = max(start_open, opening_for(v, alpha))
        for opening in (start_open + 0.05, start_open + 0.12):
            if opening < final_open - 0.015:
                grip(arm, robo.OPEN, opening=opening)
        grip(arm, robo.OPEN, opening=final_open)
    else:
        if SLENDER[v]:
            zrel = contact_height(zrel, pitch)
            landed = down(arm, [gx, gy, zrel], yaw, pitch=pitch, gripper=robo.CLOSE, path="line")
            dz = float(landed.final_xyz[2]) - zrel
            if pitch >= 89 and 0.0015 < dz < 0.006 and not landed.ik_error:
                down(
                    arm,
                    [gx, gy, contact_height(zrel - min(dz, 0.003), pitch)],
                    yaw,
                    pitch=pitch,
                    gripper=robo.CLOSE,
                    path="line",
                )
            start_open = float(robo.state().arm(arm).gripper)
            final_open = max(start_open, opening_for(v, alpha))

            for opening in (start_open + 0.05, start_open + 0.12):
                if opening < final_open - 0.015:
                    grip(arm, robo.OPEN, opening=opening)
            grip(arm, robo.OPEN, opening=final_open)
        else:
            down(arm, [gx, gy, zrel], yaw, pitch=pitch, gripper=robo.CLOSE, path="line")
            grip(arm, robo.OPEN, opening=opening_for(v, alpha))
    down(arm, [gx, gy, zrel + 0.025], yaw, pitch=pitch, path="line")
    grip(arm, robo.OPEN)
    down(arm, [gx, gy, app + 0.045], yaw, pitch=pitch, path="line")
    return True


PAD_GEOM = {}


def pad_difference(rect, valid, grid, discs, kernel_m=0.075):
    lab = cv2.cvtColor(rect, cv2.COLOR_RGB2LAB).astype(np.float32)
    xs = grid.box[0] + np.arange(grid.W) * grid.res
    ys = grid.box[3] - np.arange(grid.H) * grid.res
    X, Y = np.meshgrid(xs, ys)
    inside = np.zeros(X.shape, bool)
    ring = np.zeros(X.shape, bool)
    for cx, cy, r in discs:
        rr = np.hypot(X - cx, Y - cy)
        inside |= rr < r - 0.002
        ring |= np.abs(rr - r) <= 0.002
    inside &= ~ring
    outside = ~(inside | ring)
    pin = valid & inside
    pout = valid & outside
    if pin.sum() < 200:
        return None
    pad_col = np.median(lab[pin], axis=0)
    tab_col = np.median(lab[pout], axis=0) if pout.sum() > 200 else pad_col
    lab2 = lab.copy()
    lab2[~valid | inside | ring] = tab_col
    k = int(round(kernel_m / grid.res)) | 1
    l8 = np.clip(lab2, 0, 255).astype(np.uint8)
    bg = np.stack([cv2.medianBlur(np.ascontiguousarray(l8[..., i]), k) for i in range(3)], -1).astype(np.float32)

    def dd(ref):
        d = lab - ref
        return np.sqrt((0.5 * d[..., 0]) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)

    d_tab = dd(bg)
    d_pad = dd(pad_col)
    dist = np.where(inside, d_pad, np.where(ring, np.minimum(d_pad, d_tab), d_tab))
    dist[~valid] = 0.0
    return dist


def check_pad(arm, k, v, q):
    plane = PAD_TOP + (DIGIT_PLANE - TABLE_Z)
    set_open(arm, LOOK_OPEN)
    ok = False
    for lh in (0.19, 0.15, 0.12):
        p = look_grasp_point(q[0], q[1], plane)
        p[2] = plane + lh - CAM_UP
        m = down(arm, p, 0.0, pitch=60.0)
        if m.dist_to_target_m <= 0.02 and m.orientation_error_deg <= 6.0:
            ok = True
            break
    if not ok:
        say("  check pad %d: no look in reach" % k)
        return None
    cam = "cam_%s_wrist" % arm
    K, E = camera(cam)
    if E[2][2] < 0.9:
        return None
    img = robo.image(cam)
    half = 0.065
    grid = Grid((q[0] - half, q[0] + half, q[1] - half, q[1] + half), 0.0005)
    rect, valid = rectify(img, K, E, plane, grid, True)
    cz = float(E[2, 3])
    f = (cz - plane) / max(cz - PAD_TOP, 1e-3)
    cxy = (float(E[0, 3]), float(E[1, 3]))
    discs = [(cxy[0] + (px - cxy[0]) * f, cxy[1] + (py - cxy[1]) * f, PAD_GEOM["R"] * f) for px, py in PAD_GEOM["pads"]]
    dist = pad_difference(rect, valid, grid, discs)
    if dist is None:
        return None
    dets = find_digits(dist, valid, grid, near=q, max_dist=0.06)
    best = None
    for d in dets:
        if math.hypot(d["bx"] - q[0], d["by"] - q[1]) > PAD_GEOM["R"] + 0.01:
            continue

        blob, cr, cc, gr = d["blob"]
        sc = match_blob(blob, cr, cc, gr.res, [v], range(-180, 180, 6))[v]
        cand = (sc[0], sc[1])
        key = cand[0] - 0.5 * math.hypot(d["bx"] - q[0], d["by"] - q[1])
        if cand[0] >= 0.55 and (best is None or key > best[0]):
            best = (key, d, cand)
    if best is None:
        g = gradmap(rect, valid, grid.res)
        angs = list(range(-90, 91, 4)) if v in (0, 8) else list(range(-180, 180, 4))
        b = edge_read(g, grid, q[0], q[1], digits=[v], angles=angs)
        if b is None:
            return None
        e, a, (x, y) = b[v]
        say(
            "  check pad %d edge: %d e %.2f yaw %+.0f at (%+.1f,%+.1f) mm"
            % (k, v, e, a, (x - q[0]) * 1000, (y - q[1]) * 1000)
        )
        if e < 1.6 or math.hypot(x - q[0], y - q[1]) > 0.035:
            return None
        return x - q[0], y - q[1], wrap180(a), e2s(e)
    _, d, (s0, a0) = best
    d["angles"] = dict(d["angles"])
    d["angles"][v] = a0
    iou, a, x, y = refine(d, v)
    return x - q[0], y - q[1], wrap180(a), iou


if RANDOM_VARIANT:

    def changed_shape(v, q, reference, plane, require_agreement=False):
        if reference is None or v not in LIVE_GLYPHS:
            return None
        K, E = camera("cam_head")
        gr = Grid((q[0] - 0.055, q[0] + 0.055, q[1] - 0.055, q[1] + 0.055), 0.001)
        current, valid = rectify(robo.image("cam_head"), K, E, plane, gr, False)
        before, valid_ref = rectify(reference, K, E, plane, gr, False)
        delta = cv2.cvtColor(current, cv2.COLOR_RGB2LAB).astype(np.float32) - cv2.cvtColor(before, cv2.COLOR_RGB2LAB)
        change = np.linalg.norm(delta * [0.65, 1, 1], axis=2)
        best = None
        threshold_hits = []
        thresholds = (8, 15, 23, 35)
        if require_agreement:
            differences = change[valid & valid_ref]
            if not differences.size:
                return None
            noise = np.median(differences)
            spread = max(1.0, float(np.median(np.abs(differences - noise))))
            thresholds = [noise + k * spread for k in (1, 2, 3, 5, 8, 13)]
        for threshold in thresholds:
            threshold_best = None
            mask = np.uint8((change > threshold) & valid & valid_ref)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
            for index in range(1, count):
                bx, by, w, h, area = stats[index]
                if not (180 <= area <= 3600 and 0 < bx and 0 < by and bx + w < gr.W and by + h < gr.H):
                    continue
                c, r = centers[index]
                blob = np.float32(labels == index)
                score, angle, row, col = match_blob(blob, r, c, gr.res, [v], range(-180, 180, 4))[v]
                if abs(angle) > 60:
                    upright = match_blob(blob, r, c, gr.res, [v], range(-28, 29, 4))[v]
                    if upright[0] >= score - 0.035:
                        score, angle, row, col = upright
                x, y = gr.xy(row, col)
                if (
                    score >= 0.64
                    and math.hypot(x - q[0], y - q[1]) < 0.043
                    and (threshold_best is None or score > threshold_best[-1])
                ):
                    threshold_best = x - q[0], y - q[1], angle, score
            if threshold_best is not None:
                threshold_hits.append(threshold_best)
                if best is None or threshold_best[-1] > best[-1]:
                    best = threshold_best
        if require_agreement and best is not None:
            consistent = [h for h in threshold_hits if math.hypot(h[0] - best[0], h[1] - best[1]) <= 0.01254 / 4]
            if len(consistent) < 2:
                return None
        return best

    def find_dropped(v, q, half=0.19, plane=None):
        """Search the visible area around the destination before another piece is placed."""
        if q in PAD_GEOM.get("pads", ()):
            change = changed_shape(v, q, PAD_GEOM.get("reference"), PAD_TOP + DIGIT_PLANE - TABLE_Z)
            if change is not None:
                return change
        if v not in FACE:
            return None
        K, E = camera("cam_head")
        gr = Grid((q[0] - half, q[0] + half, q[1] - half, q[1] + half), 0.001)
        if plane is None:
            plane = support_at(*q) + DIGIT_PLANE - TABLE_Z
        rect, valid = rectify(robo.image("cam_head"), K, E, plane, gr, False)
        lab = cv2.cvtColor(rect, cv2.COLOR_RGB2LAB).astype(np.float32)
        distance = np.linalg.norm((lab - FACE[v]) * [0.5, 1.0, 1.0], axis=2)
        best = None
        for tolerance in (23.0, 38.0, 55.0):
            fg = np.uint8((distance < tolerance) & valid)
            n, labels, stats, centers = cv2.connectedComponentsWithStats(fg)
            for i in range(1, n):
                area = stats[i, cv2.CC_STAT_AREA]
                if area < 150 or area > 4000:
                    continue
                cc, cr = centers[i]
                x, y = gr.xy(cr, cc)
                if any(math.hypot(x - px, y - py) < 0.028 for px, py in CONFIRMED if (px, py) != q):
                    continue
                if any(
                    d != v and d not in MOVED and math.hypot(x - px, y - py) < 0.032 for d, px, py, _ in LIVE_READINGS
                ):
                    continue
                blob = np.float32(labels == i)
                sc, a, rr, col = match_blob(blob, cr, cc, gr.res, [v], range(-180, 180, 6))[v]
                x, y = gr.xy(rr, col)
                rank = sc - 0.45 * math.hypot(x - q[0], y - q[1])
                if sc >= 0.56 and (best is None or rank > best[0]):
                    best = (rank, x - q[0], y - q[1], a, sc)
        if best:
            say("RGB recovery", v, best)
            return best[1:]
        return None
else:

    def find_dropped(v, q):
        """Search the visible area around the destination before another piece is placed."""
        if v not in FACE:
            return None
        K, E = camera("cam_head")
        half = 0.19
        gr = Grid((q[0] - half, q[0] + half, q[1] - half, q[1] + half), 0.001)
        rect, valid = rectify(robo.image("cam_head"), K, E, PAD_TOP + (DIGIT_PLANE - TABLE_Z), gr, False)
        lab = cv2.cvtColor(rect, cv2.COLOR_RGB2LAB).astype(np.float32)
        distance = np.linalg.norm((lab - FACE[v]) * [0.5, 1.0, 1.0], axis=2)
        best = None
        for tolerance in (23.0, 38.0, 55.0):
            fg = np.uint8((distance < tolerance) & valid)
            n, labels, stats, centers = cv2.connectedComponentsWithStats(fg)
            for i in range(1, n):
                area = stats[i, cv2.CC_STAT_AREA]
                if area < 150 or area > 4000:
                    continue
                cc, cr = centers[i]
                x, y = gr.xy(cr, cc)
                if any(math.hypot(x - px, y - py) < 0.028 for px, py in CONFIRMED if (px, py) != q):
                    continue
                if any(
                    d != v and d not in MOVED and math.hypot(x - px, y - py) < 0.032 for d, px, py, _ in LIVE_READINGS
                ):
                    continue
                blob = np.float32(labels == i)
                sc, a, rr, col = match_blob(blob, cr, cc, gr.res, [v], range(-180, 180, 6))[v]
                x, y = gr.xy(rr, col)
                rank = sc - 0.45 * math.hypot(x - q[0], y - q[1])
                if sc >= 0.56 and (best is None or rank > best[0]):
                    best = (rank, x - q[0], y - q[1], a, sc)
        if best:
            say("RGB recovery", v, best)
            return best[1:]
        return None


def support_at(x, y):
    return PAD_TOP if any(math.hypot(x - px, y - py) < PAD_GEOM["R"] for px, py in PAD_GEOM["pads"]) else TABLE_Z


if RANDOM_VARIANT:
    ROW_REVIEW = set()
    MISSING_ON_TABLE = set()
    RECOVERY_SCENE = {}

CONFIRMED = set()

MOVED = set()


def angle_ok(v, a):
    if v in (0, 8):
        return abs(a) < 25.0 or abs(abs(a) - 180.0) < 25.0
    if v == 7:
        return abs(a) < 30.0
    return abs(a) < 25.0


def visually_seated(v, dx, dy, a):
    if RANDOM_VARIANT:
        if not angle_ok(v, a):
            return False
    else:
        if not angle_ok(v, a) or math.hypot(dx, dy) > 0.23 * PAD_GEOM["R"]:
            return False
    if math.hypot(dx, dy) <= 0.008:
        return True
    rows, cols = np.nonzero(FOOT_B[v])
    x = (cols - 63.5) * 0.0005
    y = (63.5 - rows) * 0.0005
    t = math.radians(a)
    radius = np.hypot(dx + x * np.cos(t) - y * np.sin(t), dy + x * np.sin(t) + y * np.cos(t))
    return math.hypot(dx, dy) < 0.014 and np.percentile(radius, 99) < 0.94 * PAD_GEOM["R"]


def place_and_check(arm, held, k, q):
    v = held[3]
    if not put(arm, held, q[0], q[1]):
        return "failed"
    for attempt in range(3):
        if left_budget() < 60:
            return "placed"
        r = check_pad(arm, k, v, q)
        if r is None:
            say("  check pad %d: %d not seen" % (k, v))
            retract_for_view(arm)
            r = find_dropped(v, q)
            if r is None:
                return "unconfirmed"
        dx, dy, a, iou = r
        say("  check pad %d: %d off (%+.1f,%+.1f) mm yaw %+.0f iou %.2f" % (k, v, dx * 1000, dy * 1000, a, iou))
        if visually_seated(v, dx, dy, a):
            CONFIRMED.add(q)
            MOVED.add(v)
            return "placed"
        if RANDOM_VARIANT:
            near_other_pad = any(
                p != q and math.hypot(q[0] + dx - p[0], q[1] + dy - p[1]) < PAD_GEOM["R"] for p in PAD_GEOM["pads"]
            )
            if iou < 0.66 and (near_other_pad or math.hypot(dx, dy) > PAD_GEOM["R"]):
                ROW_REVIEW.add(k)
                say("  defer weak remote match to unobstructed row inspection")
                return "unconfirmed"
        if attempt == 2 or left_budget() < 100:
            return "placed"
        if held[4] < 89.0 and abs(a) > 60.0:
            say("  a tilted grasp cannot turn it that far")
            return "placed"
        surface = support_at(q[0] + dx, q[1] + dy)
        st, h2 = pick_at(arm, q[0] + dx, q[1] + dy, a, v, held[4], surface, retry=True)
        if st != "held":
            return "placed"
        if not put(arm, h2, q[0], q[1]):
            return "failed"
    return "placed"


if RANDOM_VARIANT:

    def pick_at(arm, x, y, a, v, pitch, surface, retry=False, measured_reach=False):
        alpha = (RECOVERY_AXIS[v] if retry else ALPHA[v]) if pitch >= 89 else TILT_AXIS[v]
        gx, gy = grasp_point(x, y, a, v, alpha)
        yaw = grasp_yaw(arm, a, alpha, pitch)
        grip(arm, robo.OPEN, opening=opening_for(v, alpha))
        m = down(arm, [gx, gy, PAD_APPROACH_Z + 0.02], yaw, pitch=pitch)
        if m.dist_to_target_m > 0.012:
            return "failed", None
        gz = surface + (GRASP_Z - TABLE_Z) - (0.002 if retry or pitch < 89.0 else 0.0)
        gz = contact_height(gz, pitch)
        m = down(arm, [gx, gy, gz], yaw, pitch=pitch, path="line")
        if measured_reach and (m.dist_to_target_m > 0.005 or m.orientation_error_deg > 6):
            return "failed", None
        GRASP_DZ[arm] = min(0.022, max(0.015, float(m.final_xyz[2]) - surface))
        grip_reference(arm, v, x, y, a, surface + DIGIT_PLANE - TABLE_Z, pitch)
        g = grip(arm, robo.CLOSE)
        w = g.width_m or 0.0
        exp = GRIP_W[(v, alpha)]
        say("  re-grasp %s %d at (%.3f,%.3f) yaw %.1f: width %.4f (expect %.3f)" % (arm, v, gx, gy, yaw, w, exp))
        if not g.holding or w <= 0.002:
            grip(arm, robo.OPEN)
            down(arm, [gx, gy, PAD_APPROACH_Z + 0.03], yaw, pitch=pitch, path="line")
            return "failed", None
        if pitch >= 89:
            yaw = finger_yaw(arm)
        down(arm, [gx, gy, PAD_APPROACH_Z + 0.01], yaw, pitch=pitch, path="line", gripper=robo.CLOSE)
        return "held", (a, yaw, alpha, v, pitch)
else:

    def pick_at(arm, x, y, a, v, pitch, surface, retry=False):
        alpha = (RECOVERY_AXIS[v] if retry else ALPHA[v]) if pitch >= 89 else TILT_AXIS[v]
        gx, gy = grasp_point(x, y, a, v, alpha)
        yaw = grasp_yaw(arm, a, alpha, pitch)
        grip(arm, robo.OPEN, opening=opening_for(v, alpha))
        m = down(arm, [gx, gy, PAD_APPROACH_Z + 0.02], yaw, pitch=pitch)
        if m.dist_to_target_m > 0.012:
            return "failed", None
        gz = surface + (GRASP_Z - TABLE_Z) - (0.002 if retry or pitch < 89.0 else 0.0)
        gz = contact_height(gz, pitch)
        m = down(arm, [gx, gy, gz], yaw, pitch=pitch, path="line")
        GRASP_DZ[arm] = min(0.022, max(0.015, float(m.final_xyz[2]) - surface))
        grip_reference(arm, v, x, y, a, surface + DIGIT_PLANE - TABLE_Z, pitch)
        g = grip(arm, robo.CLOSE)
        w = g.width_m or 0.0
        exp = GRIP_W[(v, alpha)]
        say("  re-grasp %s %d at (%.3f,%.3f) yaw %.1f: width %.4f (expect %.3f)" % (arm, v, gx, gy, yaw, w, exp))
        if not g.holding or w <= 0.002:
            grip(arm, robo.OPEN)
            down(arm, [gx, gy, PAD_APPROACH_Z + 0.03], yaw, pitch=pitch, path="line")
            return "failed", None
        if pitch >= 89:
            yaw = finger_yaw(arm)
        down(arm, [gx, gy, PAD_APPROACH_Z + 0.01], yaw, pitch=pitch, path="line", gripper=robo.CLOSE)
        return "held", (a, yaw, alpha, v, pitch)


ACTIVE = [None]

PLAN = []

PLAN_PADS = []


def use(arm):
    if ACTIVE[0] is not None and ACTIVE[0] != arm:
        st = robo.state().arm(ACTIVE[0])
        if st.gripper < 0.9:
            grip(ACTIVE[0], robo.OPEN)
        retract_for_view(ACTIVE[0])
    ACTIVE[0] = arm


if RANDOM_VARIANT:
    TRANSFER_REFERENCE = {}

    def receive_transfer(T, v, sx, sy, q, reference):
        heading = 0.0

        recent = find_dropped(v, (sx, sy))
        if recent is None or recent[3] < 0.76:
            changed = changed_shape(v, (sx, sy), reference, DIGIT_PLANE, require_agreement=True)
            recent = changed
        shifted = recent is not None and math.hypot(recent[0], recent[1]) > 0.01254
        if recent is not None:
            sx, sy = sx + recent[0], sy + recent[1]
            heading = recent[2]
        opts = plan_job(sx, sy, heading, v, q)
        pitch = 90.0
        for arm, p in opts:
            if arm == T:
                pitch = p
                break
        status, result = pick(
            T, sx, sy, v, pitch=pitch, theta=heading, staged=True, shifted=shifted, release_reference=reference
        )
        if status != "held":
            TRANSFER_REFERENCE[v] = reference
        return status, result


def handover(i, r, v, q, k, clear, grid, PADS):
    D = "left" if r["x"] < 0 else "right"
    if not reaches(D, r["x"], r["y"]):
        D = other(D)
    use(D)
    st, held = pick(D, r["x"], r["y"], v, theta=r["yaw"])
    if st != "held":
        return st, held
    if RANDOM_VARIANT:
        if D == pad_arm(q) or reaches(D, q[0], q[1], high=False, margin=0.0):
            return place_and_check(D, held, k, q), None
    sp = transfer_spot(clear, grid, held)
    if sp is None:
        say("  no hand-over spot")
        return "failed", None
    say("  hand-over spot (%.3f,%.3f) clearance %.3f" % (sp[1], sp[2], sp[0]))
    if RANDOM_VARIANT:
        reference = robo.image("cam_head")
    if not put(D, held, sp[1], sp[2], on_pad=False):
        return "failed", None
    T = other(D)
    use(T)
    if RANDOM_VARIANT:
        st, held = receive_transfer(T, v, sp[1], sp[2], q, reference)
    else:
        sx, sy, heading = sp[1], sp[2], 0.0
        recent = find_dropped(v, (sx, sy))
        if recent is not None and recent[3] >= 0.76:
            sx, sy = sx + recent[0], sy + recent[1]
            heading = recent[2]
        opts = plan_job(sx, sy, heading, v, q)
        pitch = 90.0
        for arm, p in opts:
            if arm == T:
                pitch = p
                break
        st, held = pick(T, sx, sy, v, pitch=pitch, theta=heading)
    if st != "held":
        return "failed", None
    return place_and_check(T, held, k, q), None


def run():
    say("task:", robo.task)
    PADS, reps, dists, grid = read_scene()
    n = len(PADS)
    if RANDOM_VARIANT:
        current = [r for r in reps if r.get("src") == "astra"]
        if len(current) == n and all(r["best"] in LIVE_GLYPHS for r in current):
            reps = current
    good_n = sum(1 for r in reps if r["score"] >= 0.7 and not r["partial"])
    if good_n < n:
        sx, sy = np.median(LIVE_CENTERS or PADS, axis=0)
        for d in search_look("right" if sx >= 0 else "left", sx, sy):
            if (
                d["score"] >= 0.7
                and not d["partial"]
                and all(math.hypot(d["bx"] - r["bx"], d["by"] - r["by"]) > 0.03 for r in reps)
                and min(math.hypot(d["bx"] - px, d["by"] - py) for px, py in PADS) > 0.05
            ):
                say("  search found %d %.2f at (%.3f,%.3f)" % (d["best"], d["score"], d["x"], d["y"]))
                reps.append(d)
                good_n += 1
    if good_n < n:
        known = [(r["bx"], r["by"]) for r in reps if r["score"] >= 0.7]
        need = n - good_n
        added = 0
        refs = [rep_face(r) for r in reps if certain(r)]
        for d in edge_candidates(known, PADS, refs):
            if added >= need + 1:
                break
            say(
                "  edge candidate %d e %.2f/%.2f at (%.3f,%.3f) %s"
                % (d["best"], d["e"], d["e_margin"], d["x"], d["y"], d["src"])
            )
            reps = [r for r in reps if r["score"] >= 0.7 or math.hypot(r["bx"] - d["x"], r["by"] - d["y"]) > 0.03]
            reps.append(d)
            known.append((d["x"], d["y"]))
            added += 1
            if d["e"] >= 1.2:
                good_n += 1
    if good_n < n:
        known = [(r["bx"], r["by"]) for r in reps if r["score"] >= 0.7]
        for arm in ("left", "right"):
            new = sam_dets(arm, known, n - good_n)
            for d in new:
                reps.append(d)
                known.append((d["bx"], d["by"]))
            good_n += len(new)
            if good_n >= n:
                break
    for i, r in enumerate(list(reps)):
        if r["score"] >= 0.6 and not certain(r) and left_budget() > 400:
            arm = "left" if r["bx"] < 0 else "right"
            c = close_look(arm, r["bx"], r["by"], radius=0.04)
            if c is not None:
                c["src"] = arm + "-close"
                c["req_d"] = math.hypot(c["x"] - r["bx"], c["y"] - r["by"])
                say(
                    "  re-read (%.3f,%.3f): %d %.2f/%.2f%s"
                    % (r["bx"], r["by"], c["best"], c["score"], c["margin"], "p" if c["partial"] else "")
                )
                reps[i] = c
            elif r.get("emap") is not None and r["e"] < 1.3:
                say("  re-read (%.3f,%.3f): nothing; dropped" % (r["bx"], r["by"]))
                r["score"] = 0.0
    reps = [r for r in reps if r["score"] >= 0.6 and in_range(r["x"], r["y"])]
    reps = dedupe(reps)
    reps = face_filter(reps, n)
    if len(reps) < n:
        say("only %d digits found for %d pads" % (len(reps), n))
    clear = occupancy(dists, grid, extra=[(p[0], p[1], 0.045) for p in PADS])
    retract_for_view("both")
    placed, failed = {}, set()
    force_ho = set()
    misreads = 0
    while left_budget() > 70:
        chosen = assign(reps, n, fixed=placed)
        if not chosen:
            break
        order = sorted(chosen, key=lambda t: -t[1])
        padof = {i: kk for kk, (i, v, s) in enumerate(order)}
        valof = {i: v for i, v, s in chosen}
        todo = [i for i, v, s in order if i not in placed and i not in failed]
        if not todo:
            break
        say("number: %s; next %s" % ("".join(str(v) for _, v, _ in order), " ".join("%d" % valof[i] for i in todo)))
        jobs = []
        for i in todo:
            r = reps[i]
            v = valof[i]
            q = PADS[padof[i]]
            opts = [] if i in force_ho else plan_job(r["x"], r["y"], r["angles"].get(v, r["yaw"]), v, q)
            jobs.append((i, v, q, padof[i], opts))
        jobs.sort(key=lambda j: (not (j[4] and j[4][0][0] == ACTIVE[0]), not j[4], j[3]))
        i, v, q, k, opts = jobs[0]
        r = reps[i]
        if not opts:
            say("  %d -> pad %d: hand-over" % (v, k))
            st, det = handover(i, r, v, q, k, clear, grid, PADS)
        else:
            arm, pitch = opts[0]
            say(
                "  %d (%.3f,%.3f) -> pad %d (%.3f,%.3f) by %s at pitch %.0f"
                % (v, r["x"], r["y"], k, q[0], q[1], arm, pitch)
            )
            use(arm)
            if RANDOM_VARIANT:
                st, held = pick(
                    arm,
                    r["x"],
                    r["y"],
                    v,
                    pitch=pitch,
                    expect=None if r["src"] == "astra" else v,
                    theta=r["angles"].get(v, r["yaw"]),
                )
            else:
                st, held = pick(arm, r["x"], r["y"], v, pitch=pitch, expect=v, theta=r["angles"].get(v, r["yaw"]))
            det = held
            if st == "held":
                st = place_and_check(arm, held, k, q)
        if st == "misread" and r["src"] != "astra" and misreads < 3:
            misreads += 1
            say(
                "  close look reads %d (%.2f) not %d (%.2f): plan again"
                % (det["best"], det["score"], v, det["scores"].get(v, 0.0))
            )
            det["src"] = "close"
            reps[i] = det
            continue
        if st == "placed":
            placed[i] = v
        elif st != "unconfirmed" and opts and i not in force_ho and left_budget() > 200:
            force_ho.add(i)
            say("  -> %d failed; again by a hand-over" % v)
            continue
        else:
            failed.add(i)
        say("  -> %d %s" % (v, st))
    say(
        "result: placed %s failed %s steps %d"
        % (sorted(placed.values(), reverse=True), [reps[i]["best"] for i in failed], STEPS[0])
    )
    chosen = assign(reps, n, fixed=placed) if reps else []
    PLAN[:] = [(v, k) for k, (i, v, s) in enumerate(sorted(chosen, key=lambda t: -t[1]))]
    if len(PLAN) < n:
        PLAN[:] = []
    PLAN_PADS[:] = list(PADS)
    if RANDOM_VARIANT:
        MISSING_ON_TABLE.update(v for v, k in PLAN if v not in placed.values())
        RECOVERY_SCENE.update(clear=clear, grid=grid)


def finish():
    safe = clearance_height()
    for arm in ("left", "right"):
        st = robo.state().arm(arm)
        if st.gripper < 0.85:
            grip(arm, robo.OPEN)
        if st.tcp_pos[2] < safe:
            mv([st.tcp_pos[0], st.tcp_pos[1], safe], arm, path="line")
    h = robo.home("both")
    spent(h.steps_used)
    say("home reached=%s steps %d" % (h.reached, STEPS[0]))


def pad_arm(q):
    return "left" if q[0] < 0 else "right"


def look_any(arm, x, y, v):
    set_open(arm, LOOK_OPEN)
    info = None
    for lh in (LOOK_H, 0.16, 0.125):
        p = look_grasp_point(x, y, DIGIT_PLANE)
        p[2] = DIGIT_PLANE + lh - CAM_UP
        m = down(arm, p, 0.0, pitch=60.0)
        if m.dist_to_target_m > 0.02 or m.orientation_error_deg > 6.0:
            continue
        dets, info = wrist_dets(arm, x, y, DIGIT_PLANE, radius=0.045)
        if dets is not None:
            break
        info = None
    if info is None:
        return None
    img, K, E, grid, rect, valid = info
    best = None
    for d in dets:
        sc = match_blob(
            d["blob"][0], d["blob"][1], d["blob"][2], grid.res, [v], [float(t) for t in range(-180, 180, 3)]
        )[v]
        if sc[0] >= 0.75 and (best is None or sc[0] > best[0]):
            best = (sc[0], d, sc[1])
    if best is not None:
        s0, d, a0 = best
        d["angles"] = dict(d["angles"])
        d["angles"][v] = a0
        iou, a, ox, oy = refine(d, v)
        return ox, oy, wrap180(a), iou
    g = gradmap(rect, valid, grid.res)
    b = edge_read(g, grid, x, y, half_m=0.06, digits=[v], angles=list(range(-180, 180, 4)))
    if b is None:
        return None
    e, a, (ox, oy) = b[v]
    if e < 1.3:
        return None
    return ox, oy, wrap180(a), e2s(e)


if RANDOM_VARIANT:

    def fetch_any(v, x, y, a, k, PADS, clear, grid, measured=None):
        q = PADS[k]
        D = "left" if x < 0 else "right"
        pitch = 90.0
        if not reaches(D, x, y):
            if reaches(other(D), x, y):
                D = other(D)
            elif measured is not None:
                pitch = 60.0
            else:
                return "out of reach"
        use(D)
        r = look_any(D, x, y, v)
        if r is None and measured is not None:
            r = measured
        if r is None:
            say("  fetch %s: %d not seen near (%.3f,%.3f)" % (D, v, x, y))
            return "failed"
        ox, oy, aa, sc = r
        say("  fetch %s: %d at (%.3f,%.3f) heading %+.0f (%.2f)" % (D, v, ox, oy, aa, sc))
        st, held = pick_at(D, ox, oy, aa, v, pitch, TABLE_Z, measured_reach=pitch < 89)
        if st != "held":
            return "failed"
        if reaches(D, q[0], q[1], high=False, margin=0.0) or pad_arm(q) == D:
            return place_and_check(D, held, k, q)
        sp = transfer_spot(clear, grid, held)
        if sp is None:
            return "failed"
        reference = robo.image("cam_head")
        if not put(D, held, sp[1], sp[2], on_pad=False):
            return "failed"
        T = other(D)
        use(T)
        st, held = receive_transfer(T, v, sp[1], sp[2], q, reference)
        if st != "held":
            return "failed"
        return place_and_check(T, held, k, q)

    def verify(reviewed=()):
        for rnd in range(2):
            if not PLAN or left_budget() < 150 or OVER[0]:
                return
            PADS = PLAN_PADS
            say("verification at step %d / %d" % (STEPS[0], BUDGET[0]))
            good, missing = [], []
            for v, k in PLAN:
                if left_budget() < 120:
                    break
                if k in reviewed:
                    good.append(k)
                    continue
                q = PADS[k]
                arm = pad_arm(q)
                use(arm)
                r = check_pad(arm, k, v, q)
                if r is None:
                    say("  pad %d: %d not seen" % (k, v))
                    retract_for_view(arm)
                    r = find_dropped(v, q)
                    if r is None:
                        missing.append((v, k))
                        continue
                dx, dy, a, iou = r
                say("  pad %d: %d off (%+.1f,%+.1f) mm yaw %+.0f iou %.2f" % (k, v, dx * 1000, dy * 1000, a, iou))
                if visually_seated(v, dx, dy, a):
                    good.append(k)
                    continue
                surface = support_at(q[0] + dx, q[1] + dy)
                st, h2 = pick_at(arm, q[0] + dx, q[1] + dy, a, v, 90.0, surface)
                if st == "held" and place_and_check(arm, h2, k, q) == "placed":
                    good.append(k)
                else:
                    missing.append((v, k))
            if missing and left_budget() > 180:
                del EDGE_OV[:]
                dets, gmaps, dists, grid = overview()
                gq = [PADS[k] for k in good]

                refs = []
                for v, k in PLAN:
                    if k in good:
                        for arm, g, gr, lab in EDGE_OV:
                            f = face_lab(lab, gr, v, 0.0, PADS[k][0], PADS[k][1])
                            if f is not None:
                                refs.append(f)
                                break
                pos = [(d["bx"], d["by"]) for d in dets if d["score"] >= 0.5 and in_range(d["bx"], d["by"])]
                try:
                    for d in edge_candidates([], gq or [(9.0, 9.0)], refs):
                        pos.append((d["x"], d["y"]))
                except Exception as exc:
                    say("  edge candidates: %r" % (exc,))
                pos = [p for p in pos if all(math.hypot(p[0] - px, p[1] - py) > 0.03 for px, py in gq)]
                uniq = []
                for p in pos:
                    if all(math.hypot(p[0] - u[0], p[1] - u[1]) > 0.02 for u in uniq):
                        uniq.append(p)
                clear = occupancy(dists, grid, extra=[(p[0], p[1], 0.045) for p in PADS])
                retract_for_view("both")
                ACTIVE[0] = None
                for v, k in missing:
                    if left_budget() < 150:
                        break

                    scored = []
                    for x, y in uniq[:12]:
                        b = None
                        for arm, g, gr, lab in sorted(
                            EDGE_OV, key=lambda t: abs((-0.24 if t[0] == "left" else 0.24) - x)
                        ):
                            b = edge_read(g, gr, x, y, half_m=0.05, digits=[v], angles=list(range(-180, 180, 6)))
                            if b is not None:
                                break
                        if b is None:
                            continue
                        e, a, (ox, oy) = b[v]
                        scored.append((e, ox, oy, a))
                    scored.sort(reverse=True)
                    say("  missing %d candidates: %s" % (v, " ".join("%.2f@(%.3f,%.3f)a%+.0f" % t for t in scored[:5])))
                    done = False
                    for e, ox, oy, a in scored[:2]:
                        if left_budget() < 150:
                            break
                        measured = None
                        if e < 1.2:
                            if v not in TRANSFER_REFERENCE:
                                break
                            shift = changed_shape(
                                v, (ox, oy), TRANSFER_REFERENCE[v], DIGIT_PLANE, require_agreement=True
                            )
                            if shift is None:
                                continue
                            dx, dy, a, score = shift
                            ox, oy = ox + dx, oy + dy
                            measured = (ox, oy, a, score)
                        st = fetch_any(v, ox, oy, a, k, PADS, clear, grid, measured)
                        say("  brought -> %d %s" % (v, st))
                        if st == "placed":
                            uniq = [u for u in uniq if math.hypot(u[0] - ox, u[1] - oy) > 0.03]
                            done = True
                            break
                    if not done:
                        say("  verification: %d not brought" % v)

    def review_visible_row(poses):
        observed = {k: (d, a, x, y) for k, d, a, x, y in poses}
        reviewed = set()
        for v, k in PLAN:
            if k not in observed:
                continue
            d, a, x, y = observed[k]
            q = PLAN_PADS[k]
            dx, dy = x - q[0], y - q[1]
            if d == v and abs(a) <= 20 and math.hypot(dx, dy) <= 0.014:
                reviewed.add(k)
                CONFIRMED.add(q)
                MOVED.add(v)
        for v, k in PLAN:
            if k not in ROW_REVIEW or k in reviewed or k not in observed or left_budget() < 65:
                continue
            d, a, x, y = observed[k]
            q = PLAN_PADS[k]
            if d != v or math.hypot(x - q[0], y - q[1]) > PAD_GEOM["R"]:
                continue
            arm = pad_arm(q)
            use(arm)
            st, held = pick_at(arm, x, y, a, v, 90.0, PAD_TOP)
            if st == "held":
                put(arm, held, *q)
        return reviewed

    def finish_number(poses=(), loose=()):
        reviewed = review_visible_row(poses) if poses else set()
        try:
            for v, k in PLAN:
                if v not in MISSING_ON_TABLE or k in reviewed or left_budget() < 150:
                    continue
                found = [r for r in loose if r[0] == v]
                if len(found) != 1:
                    continue
                _, x, y, a, score, confirmed = found[0]
                measured = (x, y, a, score) if confirmed or score > 0.5 else None
                st = fetch_any(v, x, y, a, k, PLAN_PADS, RECOVERY_SCENE["clear"], RECOVERY_SCENE["grid"], measured)
                say("  recovered from live table reading:", v, st)
                if st == "placed":
                    reviewed.add(k)
            verify(reviewed)
        finally:
            finish()
        say("end: steps %d / %d over=%s t=%.0fs" % (STEPS[0], BUDGET[0], OVER[0], time.time() - T0))
else:

    def fetch_any(v, x, y, a, k, PADS, clear, grid):
        q = PADS[k]
        D = "left" if x < 0 else "right"
        if not reaches(D, x, y):
            D = other(D)
            if not reaches(D, x, y):
                return "out of reach"
        use(D)
        r = look_any(D, x, y, v)
        if r is None:
            say("  fetch %s: %d not seen near (%.3f,%.3f)" % (D, v, x, y))
            return "failed"
        ox, oy, aa, sc = r
        say("  fetch %s: %d at (%.3f,%.3f) heading %+.0f (%.2f)" % (D, v, ox, oy, aa, sc))
        st, held = pick_at(D, ox, oy, aa, v, 90.0, TABLE_Z)
        if st != "held":
            return "failed"
        if reaches(D, q[0], q[1], high=False, margin=0.0) or pad_arm(q) == D:
            return place_and_check(D, held, k, q)
        sp = transfer_spot(clear, grid, held)
        if sp is None or not put(D, held, sp[1], sp[2], on_pad=False):
            return "failed"
        T = other(D)
        use(T)
        st, held = pick(T, sp[1], sp[2], v)
        if st != "held":
            return "failed"
        return place_and_check(T, held, k, q)

    def verify():
        for rnd in range(2):
            if not PLAN or left_budget() < 150 or OVER[0]:
                return
            PADS = PLAN_PADS
            say("verification at step %d / %d" % (STEPS[0], BUDGET[0]))
            good, missing = [], []
            for v, k in PLAN:
                if left_budget() < 120:
                    break
                q = PADS[k]
                arm = pad_arm(q)
                use(arm)
                r = check_pad(arm, k, v, q)
                if r is None:
                    say("  pad %d: %d not seen" % (k, v))
                    retract_for_view(arm)
                    r = find_dropped(v, q)
                    if r is None:
                        missing.append((v, k))
                        continue
                dx, dy, a, iou = r
                say("  pad %d: %d off (%+.1f,%+.1f) mm yaw %+.0f iou %.2f" % (k, v, dx * 1000, dy * 1000, a, iou))
                if visually_seated(v, dx, dy, a):
                    good.append(k)
                    continue
                surface = support_at(q[0] + dx, q[1] + dy)
                st, h2 = pick_at(arm, q[0] + dx, q[1] + dy, a, v, 90.0, surface)
                if st == "held" and place_and_check(arm, h2, k, q) == "placed":
                    good.append(k)
                else:
                    missing.append((v, k))
            if missing and left_budget() > 180:
                del EDGE_OV[:]
                dets, gmaps, dists, grid = overview()
                gq = [PADS[k] for k in good]

                refs = []
                for v, k in PLAN:
                    if k in good:
                        for arm, g, gr, lab in EDGE_OV:
                            f = face_lab(lab, gr, v, 0.0, PADS[k][0], PADS[k][1])
                            if f is not None:
                                refs.append(f)
                                break
                pos = [(d["bx"], d["by"]) for d in dets if d["score"] >= 0.5 and in_range(d["bx"], d["by"])]
                try:
                    for d in edge_candidates([], gq or [(9.0, 9.0)], refs):
                        pos.append((d["x"], d["y"]))
                except Exception as exc:
                    say("  edge candidates: %r" % (exc,))
                pos = [p for p in pos if all(math.hypot(p[0] - px, p[1] - py) > 0.03 for px, py in gq)]
                uniq = []
                for p in pos:
                    if all(math.hypot(p[0] - u[0], p[1] - u[1]) > 0.02 for u in uniq):
                        uniq.append(p)
                clear = occupancy(dists, grid, extra=[(p[0], p[1], 0.045) for p in PADS])
                retract_for_view("both")
                ACTIVE[0] = None
                for v, k in missing:
                    if left_budget() < 150:
                        break

                    scored = []
                    for x, y in uniq[:12]:
                        if any(
                            d != v and d not in MOVED and math.hypot(x - px, y - py) < 0.032
                            for d, px, py, _ in LIVE_READINGS
                        ):
                            continue
                        b = None
                        for arm, g, gr, lab in sorted(
                            EDGE_OV, key=lambda t: abs((-0.24 if t[0] == "left" else 0.24) - x)
                        ):
                            b = edge_read(g, gr, x, y, half_m=0.05, digits=[v], angles=list(range(-180, 180, 6)))
                            if b is not None:
                                break
                        if b is None:
                            continue
                        e, a, (ox, oy) = b[v]
                        scored.append((e, ox, oy, a))
                    scored.sort(reverse=True)
                    say("  missing %d candidates: %s" % (v, " ".join("%.2f@(%.3f,%.3f)a%+.0f" % t for t in scored[:5])))
                    done = False
                    for e, ox, oy, a in scored[:2]:
                        if e < 1.2 or left_budget() < 150:
                            break
                        st = fetch_any(v, ox, oy, a, k, PADS, clear, grid)
                        say("  brought -> %d %s" % (v, st))
                        if st == "placed":
                            uniq = [u for u in uniq if math.hypot(u[0] - ox, u[1] - oy) > 0.03]
                            done = True
                            break
                    if not done:
                        say("  verification: %d not brought" % v)


try:
    run()
except Exception as exc:
    import traceback

    say("ERROR", repr(exc)[:300])
    say(traceback.format_exc()[-900:])

if RANDOM_VARIANT:
    if (ROW_REVIEW or MISSING_ON_TABLE) and left_budget() >= 65:
        retract_for_view("both")
        say("NUMBER_ROW_REVIEW")
        if MISSING_ON_TABLE:
            say("NUMBER_MISSING_ON_TABLE")
    else:
        finish_number()
else:
    try:
        verify()
    except Exception as exc3:
        import traceback

        say("ERROR in verification", repr(exc3)[:300])
        say(traceback.format_exc()[-600:])
    try:
        finish()
    except Exception as exc2:
        say("ERROR in finish", repr(exc2)[:200])
    say("end: steps %d / %d over=%s t=%.0fs" % (STEPS[0], BUDGET[0], OVER[0], time.time() - T0))
