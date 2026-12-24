import math

import numpy as np

from robo import motion

ARMS = ("left", "right")
TABLE = 0.765
START = {"left": [-0.3, -0.2, 0.92], "right": [0.3, -0.2, 0.92]}
START_RPY = [90.0, 0.0, 0.0]
GRASP_Z = TABLE + 0.008
PRE_UP = 0.06
LIFT = 0.05
UP_AFTER = 0.03
LOOK_Z = 0.92
SPOT_X = (0.07, 0.10, 0.04, 0.13, 0.01)
SPOT_Y = (-0.16, -0.12, -0.20, -0.08)
SPOT_Z = (0.92, 0.89, 0.95)
GIVE_AT = 0.44
TAKE_AT = 0.08
BACK = 0.05
RETAKE = (0.004, -0.004)
HALF_OPEN = 0.5
HELD_GAP = 0.002
SPEED_EMPTY = 2.0
SPEED_GRASP = 0.6
SPEED_LIFT = 0.5
SPEED_TAKE = 0.4
SPEED_TURN_DOWN = 0.5
SPEED_NEAR = 0.8
SPEED_TOUCH = 0.3
SPEED_PROBE = 0.4
SPEED_PUSH = 0.5
SLIP_DROP = 0.015
BLOCK_DZ = 0.0015
OFFSETS = ((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (-2.0, 0.0, 0.0), (0.0, 0.0015, 0.0), (0.0, -0.0015, 0.0),
           (0.0, 0.0, 0.0005), (0.0, 0.0, -0.0005))


def _other(arm):
    return "right" if arm == "left" else "left"


def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _rpy(a, f):
    a = _unit(a)
    f = np.asarray(f, float)
    f = _unit(f - a * (a @ f))
    return [float(v) for v in motion.matrix_rpy(np.column_stack([a, f, np.cross(a, f)]))]


def _frame(rpy):
    R = motion.rpy_matrix(rpy) @ motion.R_NEUTRAL
    return R[:, 0], R[:, 1], R[:, 2]


def _turned(rpy, yaw_deg):
    c, s_ = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    Rz = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
    R = Rz @ motion.rpy_matrix(rpy) @ motion.R_NEUTRAL
    return [float(v) for v in motion.matrix_rpy(R)]


def _grasp_yaw(u):
    y = math.degrees(math.atan2(u[1], u[0])) + 90.0
    return (y + 90.0) % 180.0 - 90.0


def _plan(arm, q, q_other, xyz, rpy, line=True, strict=False, speed=1.0):
    p = motion.plan_move(arm, q, xyz=[float(v) for v in xyz], rpy=[float(v) for v in rpy], q_other=q_other,
                         line_only=line, speed=speed, steady=speed <= 1.0)
    if not p.get("ok"):
        if line and not strict:
            return _plan(arm, q, q_other, xyz, rpy, False, speed=speed)
        return None
    return np.asarray(p["path"][-1], float), int(p.get("steps") or 0) + 2


def _plan_both(q, targets):
    p = motion.plan_move_both(q, targets, steady=True)
    if not p.get("ok"):
        return None
    return {a: np.asarray(p["paths"][a][-1], float) for a in ARMS}, int(p.get("steps") or 0) + 2


def _plan_pair(q, targets, speeds):
    best = None
    b = _plan_both(q, targets)
    if b:
        best = (b[0], b[1], "both")
    qq, n = {a: np.asarray(v, float) for a, v in q.items()}, 0
    for arm, tg in targets.items():
        p = _plan(arm, qq[arm], qq[_other(arm)], tg["xyz"], tg["rpy"], speed=speeds.get(arm, 1.0))
        if p is None:
            return best
        qq[arm], n = p[0], n + p[1]
    return (qq, n, "each") if best is None or n < best[1] else best


def _tcp(arm, q):
    return np.asarray(motion.tcp_state(arm, q)["xyz"], float)


def _res(reply):
    r = reply.get("result") if isinstance(reply, dict) else None
    return r if isinstance(r, dict) else {}


def _code(reply):
    return ((reply or {}).get("error") or {}).get("code")


def _ended(reply):
    r = _res(reply)
    return bool(r.get("episode_ended") or r.get("interrupted")) or _code(reply) == "episode_ended"


def _xy(v, flat=False):
    if isinstance(v, dict):
        r = v.get("result") if isinstance(v.get("result"), dict) else v
        text = r.get("text")
        if r.get("center_xyz") is not None:
            c = r["center_xyz"]
            return [float(c[0]), float(c[1])], text, r
        cands = r.get("candidates") or []
        chosen = r.get("chosen")
        pick = [c for c in cands if c.get("index") == chosen] or cands[:1]
        if flat and pick and pick[0].get("table_xy"):
            return [float(t) for t in pick[0]["table_xy"]], text, r
        if r.get("approx_xy"):
            return [float(t) for t in r["approx_xy"]], text, r
        if pick and pick[0].get("table_xy"):
            return [float(t) for t in pick[0]["table_xy"]], text, r
        return None, text, r
    try:
        return [float(t) for t in v][:2], None, {}
    except (TypeError, ValueError):
        return None, None, {}
