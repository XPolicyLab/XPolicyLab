import math

import numpy as np

from robo import calib
from robo import kinematics as kin
from robo import motion

ARMS = ("left", "right")
TABLE_Z = 0.765
TIP = 0.0076
EDGE = 0.004
ABOVE = 0.0015
GAP = 0.003
HOVER = 0.08
LIFT = 0.05
TILTS = (0, 15, 30, 45, 60)
FLAT = 0.02
AGREE_M = 0.02
AGREE_DEG = 10.0
SQUARE = 1.15
UNSURE = 40.0
ROOM = 0.012
CROSS = 0.10
MIDDLE = 0.03
BACK = (0.10, 0.13, 0.08, 0.16)
SIDEWAYS = (0.0, -0.05, 0.05)
EMPTY, HELD, DOWN = 2.0, 1.5, 1.0
OFF_PAD = 0.012
OFF_TURN = 15.0
FAR = 0.06
GRIPPER = 10
SETTLE = 2
NOTHING = 0.004
ASIDE = ((0.10, 0.05, 0.03), (0.18, 0.08, 0.05))
PARK = {"left": ([-0.30, -0.21, 1.10], [30.0, 0.0, 0.0]), "right": ([0.30, -0.21, 1.10], [30.0, 0.0, 0.0])}


def _res(v):
    return v.get("result") if isinstance(v, dict) and isinstance(v.get("result"), dict) else (v or {})


def _code(reply):
    return (reply.get("error") or {}).get("code") if isinstance(reply, dict) else None


def _ended(reply):
    return bool(_res(reply).get("episode_ended")) or _code(reply) == "episode_ended"


def _other(arm):
    return "right" if arm == "left" else "left"


def _fold(deg):
    return -((-float(deg) + 45.0) % 90.0 - 45.0)


def _uv(res):
    c = next((c for c in res.get("candidates") or [] if c.get("index") == res.get("chosen")), None)
    return c.get("uv") if c else None


def _measured(res):
    return len((res.get("quality") or {}).get("views") or []) >= 2


def _again(robo, res):
    text, uv = res.get("text"), _uv(res)
    if not text:
        return None
    r = _res(robo.locate(text, hint=uv))
    if not r.get("ok") and (r.get("error") or {}).get("code") == "needs_second_view":
        r = _res(robo.locate(text, hint=uv, height=FLAT))
    return r if r.get("ok") else None


def _head_pixel(x, y, z):
    uv, depth = calib.head_camera().project([[x, y, z]])
    u, v = float(uv[0][0]), float(uv[0][1])
    if depth[0] <= 0 or not (0 <= u < calib.WIDTH and 0 <= v < calib.HEIGHT):
        return None
    return [int(round(u)), int(round(v))]


def _find(robo, text, uv):
    if not text or uv is None:
        return None
    r = _res(robo.locate(text, hint=uv))
    if not r.get("ok") and (r.get("error") or {}).get("code") == "needs_second_view":
        r = _res(robo.locate(text, hint=uv, height=FLAT))
    return r if r.get("ok") and r.get("center_xyz") is not None else None


def _thing(res):
    try:
        xy = np.asarray(res["center_xyz"][:2], float)
        top = float(res["top_z"])
    except (KeyError, TypeError, ValueError):
        return None
    width, length = float(res.get("width_m") or 0.0), float(res.get("length_m") or 0.0)
    square = width <= 0 or length < SQUARE * width
    return {"xy": xy, "top": top, "width": width, "length": length,
            "turn": None if square else _fold(res.get("yaw_deg") or 0.0)}


def _point(p):
    if isinstance(p, dict):
        p = _res(p).get("center_xyz")
    try:
        v = np.array([float(p[0]), float(p[1])])
    except (TypeError, ValueError, IndexError):
        return None
    return v if np.all(np.isfinite(v)) else None


def _opening(width):
    if width <= 0:
        return 1.0
    return float(np.clip((width / 2 + ROOM + 0.01) / 0.054, 0.5, 1.0))


def _joints(st):
    arms = _res(st).get("arms") or {}
    return {a: np.asarray(arms[a]["joints"], float) for a in ARMS}


def _home_steps(q):
    return math.ceil(max(float(np.abs(q[a]).max()) for a in ARMS) / motion.MAX_JOINT_STEP) + SETTLE


def _grip_z(base, tilt):
    a = math.radians(tilt)
    return base + ABOVE + TIP * math.cos(a) + EDGE * math.sin(a)


def _over(xy, z, tilt, yaw, mid):
    a, y = math.radians(tilt), math.radians(yaw)
    lean = (z - mid) * math.tan(a)
    return np.asarray(xy, float) - lean * np.array([-math.sin(y), math.cos(y)])


def _legs(src, dst, tilt):
    (sxy, base, top, turn), (dxy, dtop) = src, dst
    gz = _grip_z(base, tilt)
    mid = (base + top) / 2
    pz = dtop + (gz - base) + GAP
    pick = [*_over(sxy, gz, tilt, turn, mid), gz]
    place = [*_over(dxy, pz, tilt, 0.0, dtop + (mid - base)), pz]
    up = lambda p, h: [p[0], p[1], p[2] + h]
    r_pick, r_place = [tilt, 0, turn], [tilt, 0, 0]
    return [("over_digit", up(pick, HOVER), r_pick, False, EMPTY), ("down", pick, r_pick, True, EMPTY),
            ("lift", up(pick, LIFT), r_pick, True, HELD), ("over_pad", up(place, LIFT), r_place, False, HELD),
            ("place", place, r_place, True, DOWN), ("up", up(place, LIFT), r_place, True, EMPTY)]


def _chain(arm, q, q_other, legs):
    total = 0
    for name, xyz, rpy, line, speed in legs:
        p = motion.plan_move(arm, q, xyz=[float(v) for v in xyz], rpy=[float(v) for v in rpy], q_other=q_other,
                             speed=speed, line_only=line)
        if not p.get("ok"):
            return None, (name, (p.get("error") or {}).get("message", ""))
        q = np.asarray(p["path"][-1], float)
        total += int(p.get("steps") or 0) + SETTLE
    return q, total


def _route(q, arm, src, dst):
    o = _other(arm)
    why, blocked = None, False
    for tilt in TILTS:
        legs = _legs(src, dst, tilt)
        end, got = _chain(arm, q[arm], q[o], legs)
        if end is not None:
            return {"arm": arm, "tilt": tilt, "legs": legs, "steps": got, "end": end}, None
        why = why or got
        blocked = blocked or "arms would collide" in got[1]
    return None, {"leg": why[0], "message": why[1], "blocked": blocked}


def _asides(arm, q, q_other):
    T = kin.tcp_pose(arm, q)
    p, rpy = T[:3, 3], [float(v) for v in motion.matrix_rpy(T[:3, :3])]
    s = -1.0 if arm == "left" else 1.0
    out = []
    for xyz, r in [([p[0] + s * dx, p[1] - dy, p[2] + dz], rpy) for dx, dy, dz in ASIDE] + [PARK[arm]]:
        plan = motion.plan_move(arm, q, xyz=[float(v) for v in xyz], rpy=list(r), q_other=q_other, speed=EMPTY)
        if plan.get("ok"):
            out.append(([round(float(v), 4) for v in xyz], list(r), int(plan["steps"]) + SETTLE,
                        np.asarray(plan["path"][-1], float)))
    return out


def _try(q, arm, src, dst):
    plan, why = _route(q, arm, src, dst)
    if plan is None and why["blocked"]:
        o = _other(arm)
        for aside in _asides(o, q[o], q[arm]):
            plan, _ = _route({arm: q[arm], o: aside[3]}, arm, src, dst)
            if plan is not None:
                plan["aside"] = aside
                return plan, None
    if plan is not None:
        plan["aside"] = None
    return plan, why


def _reaches(arm, xy):
    return (xy[0] if arm == "right" else -xy[0]) >= -CROSS


def _spots(pad_xy, others, length):
    reach = kin.FINGER_MAX + EDGE
    free, taken = [], []
    for back in BACK:
        for side in SIDEWAYS:
            s = np.array([side, float(pad_xy[1]) - back])
            ok = all(np.linalg.norm(s - xy) > reach + (n or length) / 2 for xy, n in others)
            (free if ok else taken).append(s)
    return free[:4] or taken[:1]


def _plan(q, src, pad, pad_arm, spots):
    o = _other(pad_arm)
    why = None
    if _reaches(pad_arm, src[0]):
        a, why = _try(q, pad_arm, src, pad)
        if a is not None:
            return {"how": "direct", "parts": [a], "spot": None}, None
    if _reaches(o, src[0]):
        for s in spots:
            a, w = _try(q, o, src, (s, TABLE_Z))
            if a is not None:
                b, w = _try(_after(q, [a]), pad_arm, (s, TABLE_Z, src[2], 0.0), pad)
                if b is not None:
                    return {"how": "relay", "parts": [a, b], "spot": s}, None
            why = why or w
    a, w = _try(q, o, src, pad)
    if a is not None:
        return {"how": "across", "parts": [a], "spot": None}, None
    return None, why or w


def _after(q, parts):
    q = dict(q)
    for part in parts:
        if part["aside"] is not None:
            q[_other(part["arm"])] = part["aside"][3]
        q[part["arm"]] = part["end"]
    return q


def _need(q, parts):
    moves = sum(p["steps"] + (p["aside"][2] if p["aside"] is not None else 0) + 3 * GRIPPER for p in parts)
    return moves + _home_steps(_after(q, parts))


def _look_xy(arm, xy, z, yaw, top):
    T = np.eye(4)
    T[:3, :3] = motion.rpy_matrix([0.0, 0.0, yaw]) @ motion.R_NEUTRAL
    T[:3, 3] = [float(xy[0]), float(xy[1]), z]
    L6 = kin.link6_from_tcp(T)
    cam = calib.wrist_camera(arm, [*L6[:3, 3], *kin.mat_to_quat(L6[:3, :3])])
    o, d = cam.rays([[(calib.WIDTH - 1) / 2, (calib.HEIGHT - 1) / 2]])
    hit = o[0] + (top - o[0][2]) / d[0][2] * d[0]
    return np.asarray(xy, float) + (np.asarray(xy, float) - hit[:2])
