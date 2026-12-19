import math

import numpy as np
from PIL import Image

from robo import calib

TABLE_Z = 0.765
HEAD = calib.head_camera()
BLUE_MARGIN = 45
BIG_HOLE = 0.5
Z_RANGE = (0.01, 0.15)
Z_STEP = 0.001
MIN_POINTS = 200
MIN_SCORE = 0.7
MIN_LEAD = 0.15
CAP_LOOK = 0.6
CAP_WIN = 10
TUBE_TEXTS = ("white tube with orange cap", "white tube", "tube")


def _res(reply):
    r = reply.get("result") if isinstance(reply, dict) else None
    return r if isinstance(r, dict) else {}


def _image(path):
    return np.asarray(Image.open(path).convert("RGB"))


def _blue(img):
    a = img.astype(int)
    return (a[..., 2] - a[..., 0]) > BLUE_MARGIN


def _orange(img):
    a = img.astype(int)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return (r > 215) & (r - b > 60) & (g < r - 20)


def _components(mask):
    h, w = mask.shape
    seen = np.zeros((h, w), bool)
    out = []
    for v0, u0 in zip(*np.nonzero(mask)):
        if seen[v0, u0]:
            continue
        seen[v0, u0] = True
        stack, pts = [(int(v0), int(u0))], []
        while stack:
            v, u = stack.pop()
            pts.append((v, u))
            for a, b in ((v + 1, u), (v - 1, u), (v, u + 1), (v, u - 1)):
                if 0 <= a < h and 0 <= b < w and mask[a, b] and not seen[a, b]:
                    seen[a, b] = True
                    stack.append((a, b))
        out.append(np.array(pts))
    return out


def _on_plane(uv, z):
    o, d = HEAD.rays(np.atleast_2d(np.asarray(uv, float)))
    return o + d * ((float(z) - o[:, 2]) / d[:, 2])[:, None]


def _plate(head):
    blue = _blue(head)
    comps = _components(blue)
    if not comps:
        return None
    plate = max(comps, key=len)
    v0, u0 = plate.min(0)
    v1, u1 = plate.max(0)
    sub = blue[v0:v1 + 1, u0:u1 + 1]
    h, w = sub.shape
    holes = []
    for c in _components(~sub):
        if c[:, 0].min() == 0 or c[:, 1].min() == 0 or c[:, 0].max() == h - 1 or c[:, 1].max() == w - 1:
            continue
        holes.append(c[:, ::-1] + [u0, v0])
    return plate[:, ::-1].astype(float), holes


def _plate_height(blue_px, hole_px, wrists):
    blue_px = blue_px[::2]
    views = [(cam, _blue(img)) for cam, img in wrists]
    scores = []
    for z in np.arange(TABLE_Z + Z_RANGE[0], TABLE_Z + Z_RANGE[1], Z_STEP):
        hit, n = 0, 0
        for cam, wb in views:
            for pts, want in ((blue_px, True), (hole_px, False)):
                if len(pts) == 0:
                    continue
                uv, depth = cam.project(_on_plane(pts, z))
                ok = (depth > 0.02) & (uv[:, 0] >= 0) & (uv[:, 0] <= wb.shape[1] - 1) & \
                     (uv[:, 1] >= 0) & (uv[:, 1] <= wb.shape[0] - 1)
                if not ok.any():
                    continue
                ui = np.round(uv[ok]).astype(int)
                hit += int((wb[ui[:, 1], ui[:, 0]] == want).sum())
                n += int(ok.sum())
        scores.append((float(z), hit / n if n else 0.0, n))
    z, s, n = max(scores, key=lambda t: t[1])
    if n < MIN_POINTS:
        return None
    away = [t[1] for t in scores if abs(t[0] - z) > 0.006]
    return z, s, n, s - (max(away) if away else 0.0)


def _holes(robo):
    ob = robo.obs()
    r = _res(ob)
    images, arms = r.get("images") or {}, r.get("arms") or {}
    if not images.get("head"):
        return None, "obs() gave no head image"
    head = _image(images["head"])
    found = _plate(head)
    if found is None:
        return None, "no blue plate in the head image"
    blue_px, patches = found
    if len(patches) < 3:
        return None, "the head image shows fewer than three holes in the plate (an arm in the way?)"
    biggest = max(len(p) for p in patches)
    big = [p for p in patches if len(p) >= BIG_HOLE * biggest]
    small = [p for p in patches if len(p) < BIG_HOLE * biggest]
    hole_px = np.vstack(big + small).astype(float)

    wrists = []
    for a in ("left", "right"):
        if images.get(a) and (arms.get(a) or {}).get("ee_pose") is not None:
            wrists.append((calib.wrist_camera(a, arms[a]["ee_pose"]), _image(images[a])))
    h = _plate_height(blue_px, hole_px, wrists) if wrists else None
    if h is not None and h[1] >= MIN_SCORE and h[3] >= MIN_LEAD:
        top, source = h[0], "wrist views"
    else:
        loc = _res(robo.locate("blue plate"))
        q = loc.get("quality") or {}
        if not loc.get("ok") or loc.get("top_z") is None or q.get("height_source") != "measured":
            return None, "the plate's height was not measured (no wrist view of the plate): move a wrist camera so it sees the rack, then call again"
        top, source = float(loc["top_z"]), "locate"

    cents = np.array([_on_plane([p[:, 0].mean(), p[:, 1].mean()], top)[0, :2] for p in big])
    mid = cents.mean(0)
    if len(cents) >= 2:
        _, _, vt = np.linalg.svd(cents - mid)
        ax = vt[0]
    else:
        ax = np.array([1.0, 0.0])
    if ax[0] < 0:
        ax = -ax
    bx = np.array([-ax[1], ax[0]])
    rows = {"near": [], "far": []}
    for c in cents:
        rows["near" if (c - mid) @ bx < 0 else "far"].append(c)
    out = {}
    for k, pts in rows.items():
        pts.sort(key=lambda c: (c - mid) @ ax)
        out[k] = [[round(float(c[0]), 4), round(float(c[1]), 4), round(float(top), 4)] for c in pts]
    if len(out["near"]) < 3:
        return None, f"found {len(out['near'])} holes in the near row (need three)"
    out.update({"top_z": round(float(top), 4), "row_dir": [round(float(v), 4) for v in ax],
                "height_from": source})
    return out, None


def _targets(holes):
    near = holes["near"]
    a, b = np.asarray(near[0]), np.asarray(near[-1])
    mid = min(near[1:-1], key=lambda p: np.linalg.norm(np.asarray(p)[:2] - (a[:2] + b[:2]) / 2)) if len(near) > 2 else None
    return [list(near[0]), list(mid), list(near[-1])] if mid is not None else [list(near[0]), list(near[-1])]


def _cap_end(head, c, u, length):
    orange = _orange(head)
    counts = []
    for s in (1.0, -1.0):
        end = np.r_[np.asarray(c[:2]) + s * CAP_LOOK * length * u, c[2]]
        uv, _ = HEAD.project([end])
        u0, v0 = int(round(uv[0][0])), int(round(uv[0][1]))
        win = orange[max(v0 - CAP_WIN, 0):v0 + CAP_WIN + 1, max(u0 - CAP_WIN, 0):u0 + CAP_WIN + 1]
        counts.append(int(win.sum()))
    if counts[0] == counts[1]:
        return 0
    return 1 if counts[0] > counts[1] else -1


def _tubes(robo, holes=None):
    first, text = None, None
    for t in TUBE_TEXTS:
        r = robo.locate(t)
        res = _res(r)
        if res.get("candidates"):
            first, text = res, t
            break
    if first is None:
        return []
    ob = _res(robo.obs())
    head = _image(ob["images"]["head"]) if (ob.get("images") or {}).get("head") else None
    measured = [first] if first.get("ok") else []
    for cand in first.get("candidates") or []:
        if first.get("ok") and cand.get("index") == first.get("chosen"):
            continue
        if cand.get("uv"):
            res = _res(robo.locate(text, hint=cand["uv"]))
            if not res.get("ok") and measured and measured[0].get("height_m"):
                res = _res(robo.locate(text, hint=cand["uv"], height=float(measured[0]["height_m"])))
            if res.get("ok"):
                measured.append(res)
    rack = [np.asarray(p[:2]) for row in ("near", "far") for p in (holes or {}).get(row, [])]
    out = []
    for m in measured:
        if m.get("center_xyz") is None or m.get("yaw_deg") is None or not m.get("length_m"):
            continue
        c = np.asarray(m["center_xyz"], float)
        if any(np.linalg.norm(c[:2] - o["c"][:2]) < 0.03 for o in out):
            continue
        if c[2] > TABLE_Z + 0.04 or any(np.linalg.norm(c[:2] - h) < 0.04 for h in rack):
            continue
        yaw = math.radians(float(m["yaw_deg"]))
        u = np.array([math.cos(yaw), math.sin(yaw)])
        length = float(m["length_m"])
        side = _cap_end(head, c, u, length) if head is not None else 0
        seen = side != 0
        if not seen:
            side = 1 if u[1] >= 0 else -1
        out.append({"c": c, "u": side * u, "length": length, "cap_seen": seen})
    return out
