import math

import numpy as np

_CARRY_Z = [1.0, 0.98, 0.97, 0.96, 0.95, 0.94, 0.93, 0.92, 0.91, 0.9]
_TABLE_Z = 0.765
_GRIP = 0.015
_TILT = 45
_LOW_TILT = 35


def _fail(code, message, **result):
    return {"ok": False, "result": result or None, "error": {"code": code, "message": message}}


def _arm(robo, arm):
    s = robo.status()
    if not s.get("ok"):
        return None, None
    return s["result"]["arms"][arm], s.get("steps_left")


def _res(r):
    if isinstance(r, dict) and "center_xyz" not in r and isinstance(r.get("result"), dict):
        return r["result"]
    return r if isinstance(r, dict) else {}


def _rot(rpy):
    r, p, y = (math.radians(v) for v in rpy)
    rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return rz @ ry @ rx


def _rpy(m):
    pitch = math.asin(max(-1.0, min(1.0, -m[2, 0])))
    return [round(math.degrees(math.atan2(m[2, 1], m[2, 2])), 2), round(math.degrees(pitch), 2),
            round(math.degrees(math.atan2(m[1, 0], m[0, 0])), 2)]


def _tipped(rpy, toward_xy, deg):
    u = np.array([toward_xy[0], toward_xy[1], 0.0])
    u /= np.linalg.norm(u)
    k = np.cross(u, [0.0, 0.0, 1.0])
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    t = math.radians(deg)
    return _rpy((np.eye(3) + math.sin(t) * kx + (1 - math.cos(t)) * kx @ kx) @ _rot(rpy))


def _hang_model(t, width, height, grip):
    pts = [(0.0, grip), (width, grip), (0.25 * width, grip - height), (0.75 * width, grip - height)]
    return max(x * math.sin(t) - z * math.cos(t) for x, z in pts)


def _tilt(hang, width, height, grip):
    lo, hi = 0.0, math.radians(85)
    if hang <= _hang_model(lo, width, height, grip):
        return 0.0
    if hang >= _hang_model(hi, width, height, grip):
        return 85.0
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _hang_model(mid, width, height, grip) < hang else (lo, mid)
    return round(math.degrees(lo), 1)


def _held_fit(res, tcp, width):
    if not res.get("ok") or "bottom_z" not in res:
        return None
    q = res.get("quality") or {}
    if q.get("height_source") != "measured" or q.get("on_table"):
        return None
    c = res["center_xyz"]
    if math.hypot(c[0] - tcp[0], c[1] - tcp[1]) > 0.75 * width:
        return None
    if not (_TABLE_Z + 0.005 < res["bottom_z"] < tcp[2] - 0.01 and res["top_z"] > tcp[2] - 0.06):
        return None
    return res
