import math

import numpy as np

from robo import kinematics as kin
from robo import motion as mo

CARRY_Z = 0.87
HOVERS = (0.87, 0.84, 0.81)
PARK = {"left": (-0.30, -0.20), "right": (0.30, -0.20)}
GRIP_DEPTH = 0.004
TABLE_MIN_Z = 0.773
CLEAR = 0.003
EMPTY_GAP = 0.005
RETRY_LIFT = 0.015
OPEN_ALONG = 0.75
EMPTY = 2.0
HELD = 1.5
LOWER = 1.0
RESERVE = 40
LAG = 3
CLOSE_STEPS, OPEN_STEPS = 6, 8
STAR_MODES = ((0.70, (0.0, 0.18)), (0.92, (0.095, 0.0)), (9.0, (0.0, 0.12)))
NUDGE = 0.05


def _code(reply):
    return ((reply or {}).get("error") or {}).get("code")


def _wrap(a, half=180.0):
    a = (float(a) + half) % (2 * half) - half
    return half if a == -half else a


def _steps_left(reply, default=None):
    left = (reply or {}).get("steps_left")
    return default if left is None else left


def _fail(code, message, start_left=None, reply=None, **result):
    reply = reply or {}
    left = _steps_left(reply)
    if start_left is not None and left is not None:
        result["steps"] = start_left - left
    return {"ok": False, "result": result, "error": {"code": code, "message": message},
            "steps_used": reply.get("steps_used"), "steps_left": left}


def _arms(robo):
    return (robo.status().get("result") or {}).get("arms") or {}


def _res(x):
    return x["result"] if isinstance(x, dict) and isinstance(x.get("result"), dict) else x


def _piece(p):
    t = _res(p)
    top = float(t["top_z"])
    bottom = float(t["bottom_z"]) if t.get("bottom_z") is not None else top - float(t["height_m"])
    return {"x": float(t["center_xyz"][0]), "y": float(t["center_xyz"][1]), "top": top, "bottom": bottom,
            "thick": top - bottom, "length": float(t.get("length_m") or 0.0),
            "yaw": None if t.get("yaw_deg") is None else float(t["yaw_deg"]),
            "grasp_yaw": None if t.get("grasp_yaw") is None else float(t["grasp_yaw"])}


def _grasp_yaws(p, shape, release_yaw):
    if shape == "disc":
        g = release_yaw
    elif shape == "square" and p["yaw"] is not None:
        g = min((p["yaw"], p["yaw"] + 90.0), key=lambda a: abs(_wrap(release_yaw - a, 90.0)))
    else:
        g = p["grasp_yaw"] if p["grasp_yaw"] is not None else release_yaw
    out = sorted((_wrap(g), _wrap(g + 180.0)), key=lambda a: abs(_wrap(release_yaw - a)))
    if shape == "disc":
        out += [_wrap(release_yaw + 90.0), _wrap(release_yaw - 90.0)]
    return out


def _star_tries(gap, length):
    if not gap or not length:
        return [(0.0, 0.0)]
    r = gap / length
    first = next(m for lim, m in STAR_MODES if r < lim)
    order = [first] + [m for _, m in STAR_MODES if m != first]
    out = []
    for cx, cy in order:
        out += [(cx * length, cy * length), (-cx * length, -cy * length)]
    return out[:4]


def _nudges(offset, length):
    d = NUDGE * length
    ox, oy = offset
    return [(ox, oy), (ox + d, oy), (ox - d, oy), (ox, oy + d), (ox, oy - d)]


def _to_world(off, yaw):
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return off[0] * c - off[1] * s, off[0] * s + off[1] * c


def _to_grip(dxy, yaw):
    return _to_world(dxy, -yaw)


def _finger(gap):
    return float(np.clip((gap or 0.0) / 2.0, 0.0, kin.FINGER_MAX))


def _plan(arm, q, q_other, xyz, rpy, speed, line=False, finger=kin.FINGER_MAX, finger_other=kin.FINGER_MAX):
    p = mo.plan_move(arm, np.asarray(q, float), xyz=[float(v) for v in xyz],
                     rpy=None if rpy is None else [float(v) for v in rpy], finger=finger,
                     q_other=np.asarray(q_other, float), finger_other=finger_other, speed=speed, line_only=line)
    if not p.get("ok"):
        return None
    return np.asarray(p["path"][-1], float), len(p["path"]) + 2


def _chain(arm, q, q_other, legs, finger_other=kin.FINGER_MAX):
    steps = 0
    for xyz, rpy, speed, line, finger in legs:
        r = _plan(arm, q, q_other, xyz, rpy, speed, line, finger, finger_other)
        if r is None:
            return None
        q, n = r
        steps += n
    return q, steps, len(legs)


def _cost(steps, moves, grips):
    return steps + LAG * moves + grips * max(CLOSE_STEPS, OPEN_STEPS)
