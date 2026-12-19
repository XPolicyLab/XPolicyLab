import math

import numpy as np

from robo import calib
from robo import kinematics as kin
from robo import motion as mo

TABLE_Z = 0.765
LOW_Z = 0.775
BASE = {"left": (-0.30, -0.45), "right": (0.30, -0.45)}
LOOK = {"left": (([-0.30, -0.14, 1.10], [35.0, 0.0, -15.0]), ([-0.26, -0.16, 1.10], [40.0, 0.0, -25.0]),
                 ([-0.30, -0.12, 1.10], [30.0, 0.0, 0.0])),
        "right": (([0.30, -0.14, 1.10], [35.0, 0.0, 15.0]), ([0.26, -0.16, 1.10], [40.0, 0.0, 25.0]),
                  ([0.30, -0.12, 1.10], [30.0, 0.0, 0.0]))}
EMPTY = 2.0
HELD = 1.5
DOWN = 1.0
SLOW = 0.5
STAND = 70.0
CLEAR = 0.03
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


def _wrap(a, half=180.0):
    a = (float(a) + half) % (2 * half) - half
    return half if a == -half else a


def _box(r):
    t = _res(r) or {}
    if not t.get("ok", True) or t.get("center_xyz") is None or t.get("top_z") is None:
        return None
    top = float(t["top_z"])
    bottom = float(t["bottom_z"]) if t.get("bottom_z") is not None else TABLE_Z
    length, width = float(t.get("length_m") or 0.0), float(t.get("width_m") or 0.0)
    yaw = float(t.get("yaw_deg") or 0.0)
    gy = t.get("grasp_yaw")
    return {"x": float(t["center_xyz"][0]), "y": float(t["center_xyz"][1]), "bottom": bottom, "top": top,
            "h": top - bottom, "length": length, "width": width, "yaw": yaw,
            "grasp_yaw": _wrap(float(gy) if gy is not None else yaw + 90.0, 90.0),
            "round": width <= 0.0 or length < 1.15 * width}


def _uv(r):
    return [c["uv"] for c in ((_res(r) or {}).get("candidates") or []) if c.get("uv")]


def _approx(r):
    t = _res(r) or {}
    xy = t.get("center_xyz") or t.get("approx_xy")
    return None if xy is None else (float(xy[0]), float(xy[1]))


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


def _heading(arm, x, y):
    bx, by = BASE[arm]
    return math.degrees(math.atan2(-(x - bx), y - by))


def _pointing(rpy):
    return mo.rpy_matrix(rpy) @ np.array([0.0, 0.0, -1.0])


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


def _cost(arm, q, q_other, plan):
    steps, moves = 0, 0
    for s in plan:
        if s[0] == "grip":
            steps += CLOSE_STEPS if s[1] == 0 else OPEN_STEPS
            continue
        if s[0] != "move":
            continue
        r = _plan(arm, q, q_other, *s[1:])
        if r is None:
            return None
        q, n = r
        steps += n
        moves += 1
    return q, steps, moves


def _keep_rpy(arm, q):
    return mo.tcp_state(arm, np.asarray(q, float))["rpy"]


def _tcp(arm, q):
    return [float(v) for v in kin.tcp_pose(arm, np.asarray(q, float))[:3, 3]]


def _joints(robo):
    arms, st = _status(robo)
    if arms is None:
        return None, None, st
    return arms, {a: np.asarray(arms[a]["joints"], float) for a in ("left", "right")}, st


def _gap(robo, arm):
    arms, _ = _status(robo)
    return None if arms is None else arms[arm].get("gap")


def _go(robo, arm, xyz, rpy, speed, line):
    kw = {"rpy": [round(float(v), 2) for v in rpy]} if rpy is not None else {}
    return robo.move(arm, xyz=[round(float(v), 4) for v in xyz], speed=speed, path="line" if line else "auto", **kw)


def _run(robo, arm, plan):
    r = {}
    for s in plan:
        if s[0] == "grip":
            r = robo.gripper(arm, 0.0 if s[1] == 0 else float(s[1]))
        elif s[0] == "move":
            r = _go(robo, arm, s[1], s[2], s[3], s[4])
            if not r.get("ok"):
                return False, r, _code(r) or "move_failed"
    return True, r, None
