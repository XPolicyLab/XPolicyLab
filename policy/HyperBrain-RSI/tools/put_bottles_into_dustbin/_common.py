import math

import numpy as np

from robo import calib
from robo import kinematics as kin
from robo import motion as mo

TABLE_Z = 0.765
LOW_Z = 0.775
BASE = {"left": (-0.30, -0.45), "right": (0.30, -0.45)}
PARK = {"left": ([-0.30, -0.12, 1.10], [30.0, 0.0, 0.0]), "right": ([0.30, -0.12, 1.10], [30.0, 0.0, 0.0])}
PARK_LEFT_TO_BIN = (([-0.36, -0.21, 1.10], [40.0, 0.0, 20.0]), ([-0.42, -0.21, 1.10], [40.0, 0.0, 0.0]))
SPOTS = ([0.04, -0.12], [-0.04, -0.12], [0.04, -0.22], [-0.04, -0.22], [0.04, -0.02], [-0.04, -0.02],
         [-0.12, -0.12], [-0.12, -0.22], [0.12, -0.12], [0.12, -0.22], [0.20, -0.16])
SPOT_ROOM = 0.12
EMPTY = 2.0
HELD = 1.5
DOWN = 1.5
CLEAR = 0.03
ROOM = 0.05
HOVER = 0.035
ABOVE = 0.07
EMPTY_GAP = 0.004
RESERVE = 35
LAG = 3
CLOSE_STEPS, OPEN_STEPS = 6, 8


def _res(x):
    return x["result"] if isinstance(x, dict) and isinstance(x.get("result"), dict) else x


def _code(reply):
    return (reply.get("error") or {}).get("code")


def _status(robo):
    st = robo.status()
    if not st.get("ok"):
        return None, st
    return (st.get("result") or {}).get("arms"), st


def _reply(ok, start_left, reply, code=None, message="", **result):
    left = reply.get("steps_left") if isinstance(reply, dict) else None
    if start_left is not None and left is not None:
        result["steps"] = start_left - left
    error = None if ok else {"code": code, "message": message}
    return {"ok": ok, "result": result, "error": error, "steps_used": (reply or {}).get("steps_used"),
            "steps_left": left}


def _wrap(a):
    a = (float(a) + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def _bottle(b):
    t = _res(b)
    x, y = float(t["center_xyz"][0]), float(t["center_xyz"][1])
    top = float(t["top_z"])
    if t.get("bottom_z") is not None:
        bottom = float(t["bottom_z"])
    elif t.get("height_m") is not None:
        bottom = top - float(t["height_m"])
    else:
        bottom = TABLE_Z
    bottom = max(TABLE_Z, min(bottom, top - 0.01))
    h = top - bottom
    length, width = float(t.get("length_m") or 0.0), float(t.get("width_m") or 0.0)
    standing = bool(t["standing"]) if t.get("standing") is not None else h > max(length, width)
    axis = float(t.get("yaw_deg") or 0.0)
    across = (min(length, width) if standing else h) or 2 * kin.FINGER_MAX
    return {"x": x, "y": y, "top": top, "bottom": bottom, "h": h, "standing": standing, "axis": axis,
            "width": across}


def _bin(b):
    t = _res(b)
    if t.get("center_xyz") is not None and t.get("top_z") is not None:
        return float(t["center_xyz"][0]), float(t["center_xyz"][1]), max(float(t["top_z"]), TABLE_Z)
    if t.get("xy") is not None:
        return float(t["xy"][0]), float(t["xy"][1]), max(float(t.get("top_z") or TABLE_Z), TABLE_Z)
    rng = t.get("approx_xy_range")
    xy = rng[0] if rng else t.get("approx_xy")
    if xy is None:
        raise ValueError("no centre, approx_xy_range or approx_xy in the dustbin's locate result")
    return float(xy[0]), float(xy[1]), TABLE_Z


def _heading(arm, x, y):
    bx, by = BASE[arm]
    return math.degrees(math.atan2(-(x - bx), y - by))


def _head_pixel(x, y, z):
    uv, depth = calib.head_camera().project([[x, y, z]])
    u, v = float(uv[0][0]), float(uv[0][1])
    if depth[0] <= 0 or not (0 <= u < calib.WIDTH and 0 <= v < calib.HEIGHT):
        return None
    return [int(round(u)), int(round(v))]


def _sees(arm, q, point):
    cam = calib.wrist_camera(arm, kin.ee_pose(arm, np.asarray(q, float)))
    uv, depth = cam.project([list(point)])
    u, v = float(uv[0][0]), float(uv[0][1])
    return bool(depth[0] > 0 and 0 <= u < calib.WIDTH and 0 <= v < calib.HEIGHT)


def _grips(arm, b):
    out = []
    x, y = b["x"], b["y"]
    if b["standing"]:
        zg = b["bottom"] + 0.5 * b["h"]
        start = [x, y, b["top"] + HOVER]
        head = _heading(arm, x, y)
        for roll in (90.0, 70.0, 50.0):
            for d in (0.0, -20.0, 20.0):
                out.append(([roll, 0.0, _wrap(head + d)], [x, y, zg], start))
    else:
        depth = min(0.02, 0.4 * b["h"])
        z0 = max(b["top"] - depth, LOW_Z)
        for tilt in (0.0, 20.0, 35.0, 45.0):
            zg = z0 if tilt == 0.0 else max(z0, LOW_Z + 0.004)
            for yaw in (_wrap(b["axis"] + 90.0), _wrap(b["axis"] - 90.0)):
                out.append(([tilt, 0.0, yaw], [x, y, zg], [x, y, zg + ABOVE]))
    return out


def _finger_on(b):
    return float(np.clip(b["width"] / 2.0, 0.0, kin.FINGER_MAX))


def _over_path(others, a, b, room=0.10):
    ax, ay, bx, by = float(a[0]), float(a[1]), float(b[0]), float(b[1])
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    best = None
    for o in others:
        t = 0.0 if L2 < 1e-9 else max(0.0, min(1.0, ((o["x"] - ax) * dx + (o["y"] - ay) * dy) / L2))
        d = math.hypot(o["x"] - ax - t * dx, o["y"] - ay - t * dy)
        if d < room and (best is None or o["top"] > best):
            best = o["top"]
    return best


def _plan(arm, q, q_other, xyz, rpy, speed, line=False, finger=kin.FINGER_MAX, zmin=None):
    p = mo.plan_move(arm, np.asarray(q, float), xyz=[float(v) for v in xyz], rpy=[float(v) for v in rpy],
                     finger=finger, q_other=np.asarray(q_other, float), finger_other=kin.FINGER_MAX, speed=speed,
                     line_only=line)
    if not p.get("ok"):
        return None
    if zmin is not None and p.get("mode") != "line":
        if min(kin.tcp_pose(arm, qq)[2, 3] for qq in p["path"]) < zmin:
            return None
    return np.asarray(p["path"][-1], float), len(p["path"]) + 2


def _chain(arm, q, q_other, legs):
    steps = 0
    for xyz, rpy, speed, line, finger, zmin in legs:
        r = _plan(arm, q, q_other, xyz, rpy, speed, line, finger, zmin)
        if r is None:
            return None
        q, n = r
        steps += n
    return q, steps, len(legs)


def _approach(cur, cur_rpy, start, rpy, others):
    over = _over_path(others, cur, start)
    need = None if over is None else over + ROOM
    if need is None or need <= min(cur[2], start[2]):
        return [(start, rpy, EMPTY, False, kin.FINGER_MAX, need)]
    z = max(need, start[2])
    legs = []
    if cur[2] < z - 0.005:
        legs.append(([cur[0], cur[1], z], cur_rpy, EMPTY, True, kin.FINGER_MAX, None))
    legs.append(([start[0], start[1], z], rpy, EMPTY, False, kin.FINGER_MAX, need))
    if z > start[2] + 0.005:
        legs.append((start, rpy, EMPTY, True, kin.FINGER_MAX, None))
    return legs


def _keep_rpy(arm, q):
    return mo.tcp_state(arm, np.asarray(q, float))["rpy"]


def _tcp(arm, q):
    return [float(v) for v in kin.tcp_pose(arm, np.asarray(q, float))[:3, 3]]
