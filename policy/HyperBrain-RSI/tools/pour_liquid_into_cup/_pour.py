import math

import numpy as np

from robo import calib, motion

ARMS = ("left", "right")
START = {"left": ([-0.3, -0.2, 0.92], [90, 0, 0]), "right": ([0.3, -0.2, 0.92], [90, 0, 0])}
LOOK = {"left": ([-0.3, -0.2, 0.98], [90, 0, 0]), "right": ([0.3, -0.2, 0.98], [90, 0, 0])}
TABLE_Z = 0.765
GRIP_UP = 0.77
BACKS = (0.07, 0.05)
FIRST = 0.02
CLEAR = 0.03
GAP = 0.02
IN = 0.2
LOW = 0.015
SLIDE = (45.0, 100.0)
ANGLES = (0, 30, 60, 90, 110, 125, 150)
TURNS = (0.0, 90.0, -90.0)
HOLD = (60, 120)
SPARE = 15
FULL = 1.5
POUR = 1.0
TIP = 0.6
EMPTY = 2.0
HELD = 0.004


def _other(arm):
    return "right" if arm == "left" else "left"


def _res(v):
    return v.get("result") if isinstance(v, dict) and isinstance(v.get("result"), dict) else v


def _views(v):
    q = (_res(v) or {}).get("quality") or {}
    return len(q.get("views") or [])


def _chosen(v):
    r = _res(v) or {}
    cands, chosen = r.get("candidates") or [], r.get("chosen")
    return next((c for c in cands if c.get("index") == chosen), cands[0] if len(cands) == 1 else None)


def _head_top(box, x, y):
    if not box:
        return None
    cam = calib.head_camera()
    zs = np.linspace(TABLE_Z, TABLE_Z + 0.5, 1001)
    v = cam.project(np.c_[np.full_like(zs, x), np.full_like(zs, y), zs])[0][:, 1]
    i = int(np.argmin(np.abs(v - box[1])))
    return float(zs[i]) if 0 < i < len(zs) - 1 else None


def _bottle(v, top_from=None):
    r = _res(v)
    try:
        x, y, _ = (float(t) for t in r["center_xyz"])
        top = float(r["top_z"])
        bottom = float(r.get("bottom_z") if r.get("bottom_z") is not None else top - float(r["height_m"]))
        radius = float(r["width_m"]) / 2
    except (KeyError, TypeError, ValueError):
        return None
    c = _chosen(top_from if top_from is not None else v)
    head = _head_top(c.get("box") if c else None, x, y)
    if head is not None and head > top:
        top = head
    return x, y, bottom, top, radius


def _cup(v):
    r = _res(v)
    try:
        x, y, _ = (float(t) for t in r["center_xyz"])
        w = float(r["width_m"])
        ln = float(r.get("length_m") or w)
        return x, y, float(r["top_z"]), min(w, ln) / 2, max(w, ln) / 2
    except (KeyError, TypeError, ValueError):
        return None


def _rz(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])


def _rpy(turn, s, deg):
    return [90.0, -s * deg, turn]


def _axis(turn, s, deg):
    a = math.radians(deg)
    return _rz(turn) @ np.array([-s * math.sin(a), 0.0, math.cos(a)])


def _mouth(bottle, cup, turn, s, deg):
    _, _, bottom, top, rb = bottle
    cx, cy, rim, rc, out = cup
    h, a = top - bottom, math.radians(deg)
    side = _rz(turn) @ np.array([s, 0.0, 0.0])
    t = min(max((deg - SLIDE[0]) / (SLIDE[1] - SLIDE[0]), 0.0), 1.0)
    d = (1 - t) * (out + rb + GAP) + t * IN * rc
    if deg <= 90:
        z = rim + CLEAR + h * max(0.0, math.cos(a)) + rb * abs(math.sin(a))
    else:
        u = min((deg - 90.0) / 35.0, 1.0)
        z = (1 - u) * (rim + CLEAR + rb) + u * (rim + LOW)
    return np.array([cx, cy, 0.0]) + d * side + np.array([0.0, 0.0, z])


def _legs(bottle, cup, turn, s, back, over):
    bx, by, bottom, top, _ = bottle
    gz = bottom + GRIP_UP * (top - bottom)
    m = top - gz
    g = _rz(turn) @ np.array([0.0, 1.0, 0.0])
    tips = [(d, _mouth(bottle, cup, turn, s, d) - _axis(turn, s, d) * m) for d in ANGLES]
    up = max(tips[0][1][2], over - bottom + gz + CLEAR if over is not None else 0.0)
    there = [("behind", [bx - back * g[0], by - back * g[1], gz], _rpy(turn, s, 0), False, EMPTY),
             ("in", [bx, by, gz], _rpy(turn, s, 0), True, EMPTY),
             ("rise", [bx, by, gz + FIRST], _rpy(turn, s, 0), True, POUR),
             ("lift", [bx, by, up], _rpy(turn, s, 0), True, FULL)]
    if up > tips[0][1][2] + 1e-3:
        there.append(("carry", [tips[0][1][0], tips[0][1][1], up], _rpy(turn, s, 0), False, FULL))
    there += [("carry" if d == 0 else "tip", list(tcp), _rpy(turn, s, d), True,
               (FULL if d <= 90 else POUR) * (TIP if d else 1.0)) for d, tcp in tips]
    back_legs = [("upright", list(tcp), _rpy(turn, s, d), True, POUR * (TIP if d else 1.0)) for d, tcp in reversed(tips[:-1])]
    return gz, there, back_legs


def _joints(robo):
    st = robo.status()
    if not st.get("ok"):
        return None, st
    arms = st["result"]["arms"]
    return {a: np.asarray(arms[a]["joints"], float) for a in ARMS}, st


def _chain(arm, q, q_other, legs):
    total = 0
    for _, xyz, rpy, line, speed in legs:
        p = motion.plan_move(arm, q, xyz=[float(v) for v in xyz], rpy=[float(v) for v in rpy], q_other=q_other,
                             line_only=line, speed=speed)
        if not p.get("ok"):
            return None
        q, total = np.asarray(p["path"][-1], float), total + int(p.get("steps") or 0) + 2
    return q, total


def _ways(arm, handle):
    own = (-1, 1)
    first = [(0.0, 1 if handle == "left" else -1)] if handle in ("left", "right") else [(0.0, s) for s in own]
    return first + [(t, s) for t in TURNS[1:] for s in own]


def _plan_route(q, bottle, cup, arms, handle=None, over=None):
    for arm in arms:
        for turn, s in _ways(arm, handle):
            for back in BACKS:
                gz, there, back_legs = _legs(bottle, cup, turn, s, back, over)
                go = _chain(arm, q[arm], q[_other(arm)], there)
                if go is None:
                    continue
                ret = _chain(arm, go[0], q[_other(arm)], back_legs)
                if ret is None:
                    continue
                return {"arm": arm, "turn": turn, "side": s, "grip_z": gz, "there": there, "back": back_legs,
                        "steps_there": go[1], "steps_back": ret[1]}
    return None


def _fail(code, message, reply=None, **result):
    reply = reply or {}
    return {"ok": False, "fn": "pour", "result": result, "error": {"code": code, "message": message},
            "steps_used": reply.get("steps_used"), "steps_left": reply.get("steps_left")}


def _code(reply):
    return (reply.get("error") or {}).get("code") if isinstance(reply, dict) else None


def _ended(reply):
    r = reply.get("result") if isinstance(reply, dict) else None
    r = r if isinstance(r, dict) else {}
    return bool(r.get("episode_ended")) or _code(reply) == "episode_ended"
