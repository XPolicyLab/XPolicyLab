import math

import cv2
import numpy as np

from robo import calib, geometry, kinematics as kin, segment, self_mask
from robo.locate import _clean, default_segmenter

MODES = ("grasp_point", "over_point")
BORDER_PX = 3
FINGER_PX = 4
MIN_OUTLINE = 25
ROBOT_SHARE = 0.5
ROUND_RMS = 0.08
ELONGATED = 1.15
MIN_GAIN_H = 0.05
H_SPREAD = 0.006
REF_THRESHOLD = 0.08
REF_M = 0.03
TOL = 0.002
TOL_DEG = 2.0
MAX_STEP = 0.015
MAX_ALONG = 0.04
MAX_DEG = 60.0
GAIN = 0.8
LATERAL_GATE = 0.005
PROBE_STEP = 0.0075
MIN_QUALITY = 0.3


def tcp_frame(state, arm):
    return calib.pose_matrix(state[f"{arm}_ee_pose"]) @ kin.transform([kin.TCP_X, 0.0, 0.0], np.eye(3))


def _outline(mask, usable):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return np.zeros((0, 2)), np.zeros(0, bool)
    c = max(cs, key=cv2.contourArea)[:, 0].astype(float)
    iu, iv = c[:, 0].astype(int), c[:, 1].astype(int)
    return c, usable[iv, iu]


def _circle(xy):
    def fit(p):
        A = np.c_[p, np.ones(len(p))]
        b = -(p ** 2).sum(1)
        D, E, F = np.linalg.lstsq(A, b, rcond=None)[0]
        c = -0.5 * np.array([D, E])
        r = math.sqrt(max(c @ c - F, 1e-12))
        return c, r, np.linalg.norm(p - c, axis=1) - r
    c, r, res = fit(xy)
    keep = np.abs(res) <= max(3 * np.median(np.abs(res)), 1e-4)
    if keep.sum() >= max(MIN_OUTLINE, len(xy) // 2):
        c, r, res = fit(xy[keep])
    return c, r, float(np.sqrt(np.mean(res ** 2)))


def _plane_points(cam, uv, h):
    p, ok = geometry.ray_plane(*cam.rays(uv), h)
    return p, ok


def _footprint(cam, mask, outline, usable, h):
    p, ok = _plane_points(cam, outline[usable], h)
    p = p[ok][:, :2]
    if len(p) < MIN_OUTLINE:
        return None
    c, r, rms = _circle(p)
    ys, xs = np.nonzero(mask)
    idx = np.linspace(0, len(xs) - 1, min(len(xs), 3000)).astype(int)
    q, okq = _plane_points(cam, np.c_[xs[idx], ys[idx]], h)
    q = q[okq][:, :2]
    cov = np.cov(q.T) if len(q) > 2 else np.eye(2) * 1e-6
    w, V = np.linalg.eigh(cov)
    ratio = math.sqrt(max(w[1], 1e-12) / max(w[0], 1e-12))
    round_ = rms < ROUND_RMS * r and usable.mean() > 0.3
    centre = c if round_ else q.mean(0)
    return {"centre": centre, "radius": r, "round": bool(round_), "rms": rms, "minor": V[:, 0], "ratio": ratio}


def _two_view_height(view, prev):
    rows, rhs = [], []
    a, b, c, z = [], [], [], []
    for v in (view, prev):
        cam = np.asarray(v["cam"], float)
        s = v["h0"] - cam[2]
        a.append((np.asarray(v["centre"], float) - cam[:2]) / s)
        b.append(v["radius"] / abs(s))
        c.append(cam[:2])
        z.append(cam[2])
    A = np.r_[a[0] - a[1], b[1] - b[0]]
    y = np.r_[c[1] - c[0] - z[1] * a[1] + z[0] * a[0], z[1] * b[1] - z[0] * b[0]]
    if np.linalg.norm(A) < MIN_GAIN_H:
        return None
    h = float(A @ y / (A @ A))
    spread = float(np.sqrt(np.mean((A * h - y) ** 2)) / np.linalg.norm(A) * math.sqrt(3))
    return h, spread


def _turn(f, m):
    ang = math.degrees(math.atan2(f[0] * m[1] - f[1] * m[0], f @ m))
    return (ang + 90) % 180 - 90


def _detect(seg, img, target, body, pick_uv, ref_px):
    cands = [f for f in seg.segment(img, target, threshold=REF_THRESHOLD if pick_uv is not None else None)
             if (f["mask"] & body).sum() < ROBOT_SHARE * f["mask"].sum()]
    if pick_uv is not None:
        at_ref = [f for f in cands if segment.distance(f["mask"], pick_uv) <= ref_px]
        if at_ref:
            return at_ref
    return [f for f in cands if f["score"] > segment.THRESHOLD]


def _pick_instance(found, ref_uv, tcp_uv):
    ref = tcp_uv if ref_uv is None else ref_uv
    return min(range(len(found)), key=lambda i: segment.distance(found[i]["mask"], ref))


def measure(images, state, arm, target, segmenter=None, mode="grasp_point", z=None, near=None, hint=None,
            prev=None, above=0.0):
    if mode not in MODES:
        return {"ok": False, "error": {"code": "bad_arguments", "message": f"mode must be one of {MODES}"}}
    img = images.get(arm)
    if img is None:
        return {"ok": False, "error": {"code": "bad_arguments", "message": f"no {arm} wrist image"}}
    cam = calib.wrist_camera(arm, state[f"{arm}_ee_pose"])
    T = tcp_frame(state, arm)
    tcp, R = T[:3, 3], T[:3, :3]
    tcp_uv, tcp_depth = (a[0] for a in cam.project(tcp[None]))
    h_img, w_img = img.shape[:2]
    seg = segmenter or default_segmenter()
    robot = self_mask.robot_masks(state, {arm: cam}, sweep=True)[arm]
    body = self_mask.robot_masks(state, {arm: cam}, sweep=False)[arm]
    point_target = not isinstance(target, str)
    if point_target:
        near = np.asarray(target, float).reshape(3)
    ref_uv, ref_depth = None, tcp_depth
    if near is not None:
        near = np.asarray(near, float).reshape(3)
        z = near[2] if z is None else z
        uv, dep = cam.project(near[None])
        if dep[0] <= 0.01:
            return {"ok": False, "error": {"code": "not_in_view", "message": "the point is behind the wrist camera"}}
        ref_uv, ref_depth = uv[0], dep[0]
    elif hint is not None:
        ref_uv = np.asarray(hint, float).reshape(2)
    pick_uv = ref_uv
    if pick_uv is None and prev and prev.get("ok") and prev.get("target_xyz") is not None:
        uv, dep = cam.project(np.asarray(prev["target_xyz"], float).reshape(1, 3))
        if dep[0] > 0.01:
            pick_uv, ref_depth = uv[0], dep[0]
    if point_target:
        if not (0 <= ref_uv[0] < w_img and 0 <= ref_uv[1] < h_img):
            return {"ok": False, "error": {"code": "not_in_view",
                                           "message": f"the point projects to {np.round(ref_uv).tolist()}, outside the {arm} wrist image"}}
        r = seg.segment_point(img, ref_uv)
        found = [] if r is None or (r["mask"] & body).sum() >= ROBOT_SHARE * r["mask"].sum() else [r]
    else:
        found = _detect(seg, img, target, body, pick_uv, cam.K[0, 0] * REF_M / max(ref_depth, 0.05))
    if not found:
        return {"ok": False, "error": {"code": "not_found", "message": f"no {target!r} in the {arm} wrist image"}}
    chosen = found[_pick_instance(found, pick_uv, tcp_uv)]
    mask = chosen["mask"] & ~body

    usable = np.zeros((h_img, w_img), bool)
    usable[BORDER_PX:h_img - BORDER_PX, BORDER_PX:w_img - BORDER_PX] = True
    k = 2 * FINGER_PX + 1
    usable &= ~cv2.dilate(robot.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    outline, ok_px = _outline(mask, usable)
    if ok_px.sum() < MIN_OUTLINE:
        return {"ok": False, "error": {"code": "fit_failed", "message": "too little of the target's outline is visible "
                                       "(cut by the image border or the fingers); back off or re-centre"}}

    h0 = float(z) if z is not None else geometry.TABLE_Z
    fp0 = _footprint(cam, mask, outline, ok_px, h0)
    if fp0 is None:
        return {"ok": False, "error": {"code": "fit_failed", "message": "the outline does not meet the plane"}}
    view = {"cam": cam.center.tolist(), "h0": h0, "centre": fp0["centre"].tolist(), "radius": fp0["radius"]}
    depth = {"source": "plane" if z is not None else "table", "z": h0, "spread_mm": None, "z_two_view": None}
    if prev and prev.get("ok") and prev.get("view") is not None:
        hv = _two_view_height(view, prev["view"])
        if hv is not None and hv[1] < H_SPREAD and geometry.TABLE_Z - 0.01 < hv[0] < cam.center[2] - 0.02:
            depth["z_two_view"], depth["spread_mm"] = hv[0], hv[1] * 1e3
            if z is None:
                depth.update(source="two_view", z=hv[0])
        elif z is None and str(prev.get("depth", {}).get("source", "")).startswith("two_view"):
            depth.update(source="two_view_kept", z=prev["depth"]["z"])
    h = depth["z"]
    fp = fp0 if h == h0 else _footprint(cam, mask, outline, ok_px, h)
    if fp is None:
        return {"ok": False, "error": {"code": "fit_failed", "message": "the outline does not meet the plane"}}

    point = np.r_[fp["centre"], h]
    uv_target = cam.project(point[None])[0][0]
    approach = R[:, 0]
    down = approach[2] < -0.9
    finger_xy = R[:2, 1] / max(np.linalg.norm(R[:2, 1]), 1e-9)
    dyaw = None
    if mode == "grasp_point" and ref_uv is not None:
        ref, ok_ref = _plane_points(cam, ref_uv[None], h)
        if fp["round"] and ok_ref[0]:
            u = ref[0, :2] - fp["centre"]
            u = u / max(np.linalg.norm(u), 1e-9)
            point = np.r_[fp["centre"] + fp["radius"] * u, h]
            uv_target = cam.project(point[None])[0][0]
            if down:
                dyaw = _turn(finger_xy, u)
        else:
            pts = outline[ok_px]
            j = int(np.argmin(np.linalg.norm(pts - ref_uv, axis=1)))
            p, okp = _plane_points(cam, pts[j:j + 1], h)
            if okp[0]:
                point, uv_target = p[0], pts[j]
    if dyaw is None and fp["ratio"] >= ELONGATED and down:
        dyaw = _turn(finger_xy, fp["minor"])
    goal = point + (np.array([0.0, 0.0, above]) if mode == "over_point" else 0.0)
    off = goal - tcp
    used = float(ok_px.mean())
    fit_q = 1.0 - min(1.0, fp["rms"] / max(fp["radius"], 1e-6) / (2 * ROUND_RMS)) if fp["round"] else 0.6
    q = min(1.0, used / 0.5) * fit_q
    if depth["source"] == "table":
        q = min(q, 0.3)
    at_ref = bool(not point_target and chosen["score"] <= segment.THRESHOLD)
    return _clean({
        "ok": True, "mode": mode, "arm": arm,
        "offset_tcp": R.T @ off, "offset_world": off, "error_m": float(np.linalg.norm(off)), "dyaw_deg": dyaw,
        "target_xyz": point, "goal_xyz": goal, "tcp_xyz": tcp, "approach": approach, "R_tcp": R,
        "depth": depth,
        "quality": {"score": chosen["score"], "at_reference": at_ref, "outline_used": used, "round": fp["round"],
                    "fit_rms_mm": fp["rms"] * 1e3, "ratio": round(float(fp["ratio"]), 3), "radius_m": fp["radius"], "q": q},
        "uv": {"target": uv_target, "tcp": tcp_uv}, "view": view,
    }, nd=5)


def next_step(m, tol=TOL, tol_deg=TOL_DEG, max_step=MAX_STEP, max_deg=MAX_DEG, gain=GAIN,
              lateral_gate=LATERAL_GATE, min_quality=MIN_QUALITY, max_along=MAX_ALONG):
    if not m or not m.get("ok"):
        return {"move": None, "done": False, "reason": "no measurement: " + str((m or {}).get("error")), "error_m": None}
    e = np.asarray(m["offset_world"], float)
    err = float(np.linalg.norm(e))
    dyaw = m.get("dyaw_deg")
    if m["quality"]["q"] < min_quality:
        return {"move": None, "done": False, "error_m": err,
                "reason": f"measurement quality {m['quality']['q']:.2f} < {min_quality} (depth {m['depth']['source']})"}
    if err < tol and (dyaw is None or abs(dyaw) < tol_deg):
        return {"move": None, "done": True, "error_m": err,
                "reason": f"within tolerance: {err * 1e3:.1f} mm" + ("" if dyaw is None else f", {dyaw:.1f} deg")}
    a = np.asarray(m["approach"], float)
    along = float(e @ a)
    lateral = e - along * a
    reason = "proportional step"
    if np.linalg.norm(lateral) > lateral_gate and along > 0:
        along, reason = 0.0, "sideways first (not advancing along the approach until aligned)"
    side = gain * lateral
    n = float(np.linalg.norm(side))
    if n > max_step:
        side *= max_step / n
    step = side + float(np.clip(gain * along, -max_along, max_along)) * a
    if m["depth"]["source"] == "table":
        reason = "probe step (height unknown; the next view gives it)"
        n = float(np.linalg.norm(step))
        if n > PROBE_STEP:
            step *= PROBE_STEP / n
    yaw = 0.0
    if dyaw is not None and abs(dyaw) >= tol_deg:
        yaw = float(np.clip(gain * dyaw, -max_deg, max_deg))
    move = {"xyz": np.round(step, 5).tolist(), "rpy": [0.0, 0.0, round(yaw, 2)], "relative": True}
    return {"move": move, "done": False, "reason": reason, "error_m": err}
