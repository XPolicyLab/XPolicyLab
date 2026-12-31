import numpy as np

from robo import calib
from robo import kinematics as kin
from robo import motion as mo

TABLE_Z = 0.765
LOW_Z = 0.775
BASE_X = 0.30
PARK = {"left": ([-0.30, -0.21, 1.10], [30.0, 0.0, 0.0]), "right": ([0.30, -0.21, 1.10], [30.0, 0.0, 0.0])}
EMPTY = 2.0
HELD = 1.5
DOWN = 1.0
CLEAR = 0.03
ABOVE = 0.06
EMPTY_GAP = 0.004


def _res(x):
    return x["result"] if isinstance(x, dict) and isinstance(x.get("result"), dict) else x


def _code(reply):
    return (reply.get("error") or {}).get("code")


def _status(robo):
    st = robo.status()
    if not st.get("ok"):
        return None, st
    return (st.get("result") or {}).get("arms"), st


def _left(reply):
    return reply.get("steps_left") if isinstance(reply, dict) else None


def _reply(ok, start_left, reply, code=None, message="", **result):
    left = _left(reply)
    if start_left is not None and left is not None:
        result["steps"] = start_left - left
    error = None if ok else {"code": code, "message": message}
    return {"ok": ok, "result": result, "error": error, "steps_used": (reply or {}).get("steps_used"),
            "steps_left": left}


def _wrap(a):
    a = (float(a) + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def _obj(o):
    t = _res(o)
    x, y = float(t["center_xyz"][0]), float(t["center_xyz"][1])
    top = float(t["top_z"])
    if t.get("bottom_z") is not None:
        bottom = float(t["bottom_z"])
    elif t.get("height_m") is not None:
        bottom = top - float(t["height_m"])
    else:
        bottom = TABLE_Z
    length = float(t.get("length_m") or 0.0)
    width = float(t.get("width_m") or 0.0)
    if t.get("grasp_yaw") is not None:
        g = float(t["grasp_yaw"])
    else:
        g = float(t.get("yaw_deg") or 0.0) + 90.0
    return x, y, top, max(min(bottom, top - 0.005), TABLE_Z), length, width, _wrap(g)


def _basket(b):
    t = _res(b)
    x, y = float(t["center_xyz"][0]), float(t["center_xyz"][1])
    L, W = float(t.get("length_m") or 0.0), float(t.get("width_m") or 0.0)
    yaw = abs(_wrap(float(t.get("yaw_deg") or 0.0)))
    if 45.0 < yaw < 135.0:
        L, W = W, L
    return x, y, float(t["top_z"]), L, W


def _rpy(tilt, yaw):
    M = kin.rot_axis(0, np.radians(tilt)) @ kin.rot_axis(2, np.radians(yaw)) @ mo.R_NEUTRAL
    return [round(float(v), 2) for v in mo.matrix_rpy(M)]


def _point(rpy):
    R = mo.rpy_matrix(rpy) @ mo.R_NEUTRAL
    return R[:, 0]


def _finger(width):
    return float(np.clip(width / 2.0, 0.0, kin.FINGER_MAX))


def _plan(arm, q, q_other, xyz, rpy, speed, line=False, finger=kin.FINGER_MAX, finger_other=kin.FINGER_MAX):
    p = mo.plan_move(arm, np.asarray(q, float), xyz=[float(v) for v in xyz], rpy=[float(v) for v in rpy],
                     finger=finger, q_other=np.asarray(q_other, float), finger_other=finger_other, speed=speed,
                     line_only=line)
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
    return q, steps


def _head_pixel(x, y, z):
    uv, depth = calib.head_camera().project([[x, y, z]])
    u, v = float(uv[0][0]), float(uv[0][1])
    if depth[0] <= 0 or not (0 <= u < calib.WIDTH and 0 <= v < calib.HEIGHT):
        return None
    return [int(round(u)), int(round(v))]


def _grips(x, y, top, bottom, length, width, g):
    depth = min(0.02, 0.5 * (top - bottom))
    zg = max(LOW_Z, top - depth)
    yaws = [g, _wrap(g + 180.0)]
    if width > 0 and length < 1.25 * width:
        yaws += [_wrap(g + 90.0), _wrap(g - 90.0)]
    out = []
    for tilt in (0.0, 20.0, 35.0):
        for yaw in yaws:
            rpy = _rpy(tilt, yaw)
            grasp = [x, y, zg if tilt == 0.0 else max(zg, LOW_Z + 0.008)]
            if tilt == 0.0:
                start = [x, y, max(top + ABOVE, 0.86)]
            else:
                p = _point(rpy)
                start = [grasp[i] - 0.07 * p[i] for i in range(3)]
            out.append((tilt, yaw, rpy, grasp, start))
    return out
