import math

import numpy as np

TABLE_Z = 0.765
_R_NEUTRAL = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])
_REACH = ("unreachable", "no_line", "collision")


def _rot(axis, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _rpy_of(R):
    M = R @ _R_NEUTRAL.T
    pitch = math.asin(float(np.clip(-M[2, 0], -1.0, 1.0)))
    if abs(M[2, 0]) < 1 - 1e-9:
        roll, yaw = math.atan2(M[2, 1], M[2, 2]), math.atan2(M[1, 0], M[0, 0])
    else:
        roll, yaw = 0.0, math.atan2(-M[0, 1], M[1, 1])
    return [round(math.degrees(a), 2) for a in (roll, pitch, yaw)]


def _rpy_matrix(rpy):
    r, p, y = rpy
    return _rot(2, y) @ _rot(1, p) @ _rot(0, r) @ _R_NEUTRAL


def _grip_rpy(close_yaw, tilt=0.0, toward=90.0):
    R = _rot(2, close_yaw) @ _R_NEUTRAL
    if tilt:
        a = math.radians(toward)
        k = np.cross([0.0, 0.0, -1.0], [math.cos(a), math.sin(a), 0.0])
        k = k / np.linalg.norm(k)
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        t = math.radians(tilt)
        R = (np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K) @ R
    return _rpy_of(R)


def _spun(rpy, deg):
    return _rpy_of(_rot(2, deg) @ _rpy_matrix(rpy))


def _code(reply):
    return (reply.get("error") or {}).get("code") if isinstance(reply, dict) else None


def _ended(reply):
    if not isinstance(reply, dict):
        return False
    res = reply.get("result")
    return _code(reply) == "episode_ended" or (isinstance(res, dict) and bool(res.get("episode_ended")))


def _arms(robo):
    st = robo.status()
    return ((st.get("result") or {}).get("arms") or {}), st


def _step(reply):
    return int(reply.get("steps_used") or 0)


def _fail(name, code, message, reply=None, **result):
    reply = reply or {}
    return {"ok": False, "fn": name, "result": result, "error": {"code": code, "message": message},
            "steps_used": reply.get("steps_used"), "steps_left": reply.get("steps_left")}


def _done(name, reply, **result):
    return {"ok": True, "fn": name, "result": result, "error": None,
            "steps_used": reply.get("steps_used"), "steps_left": reply.get("steps_left")}


def _wait(robo, n):
    n = int(round(n))
    return robo.wait(n) if n >= 1 else None


def _move_first(robo, arm, xyzs, rpys, **kw):
    last = None
    for xyz in xyzs:
        for rpy in rpys:
            last = robo.move(arm, xyz=[float(v) for v in xyz], rpy=[float(v) for v in rpy], **kw)
            if last.get("ok"):
                return last, xyz, rpy
            if _code(last) not in _REACH:
                return last, None, None
    return last, None, None


def _relocate(robo, text, xy, height=None, max_dist=0.06):
    r = robo.locate(text, height=height)
    res = r.get("result") or {}
    best = None
    for c in res.get("candidates") or []:
        t = c.get("table_xy")
        if t is None:
            continue
        d = math.hypot(t[0] - xy[0], t[1] - xy[1])
        if best is None or d < best[0]:
            best = (d, c)
    if res.get("ok") and res.get("center_xyz"):
        c = res["center_xyz"]
        if math.hypot(c[0] - xy[0], c[1] - xy[1]) <= max_dist:
            return res
    if best is None or best[0] > max_dist + 0.03:
        return None
    res = (robo.locate(text, hint=best[1].get("uv"), height=height).get("result") or {})
    if res.get("ok") and res.get("center_xyz"):
        c = res["center_xyz"]
        if math.hypot(c[0] - xy[0], c[1] - xy[1]) <= max_dist:
            return res
    return None
