import math

import numpy as np

from robo import motion
from tools.plug_in_charger._see import TABLE_Z, _cam_offset

ARMS = ("left", "right")
LOOK_ROLL = 30
GRASP_ROLLS = (-20, -10, -30)
LOOK_HEIGHT = 0.14
LOOK_BASE = 0.05
APPROACH = 0.05
LIFT = 0.05
CLEAR = 0.04
SPOTS = [(x, y) for y in (-0.15, -0.20, -0.12) for x in (-0.05, 0.0, 0.05, 0.10)]


def _other(arm):
    return "right" if arm == "left" else "left"


def _side(arm):
    return -1.0 if arm == "left" else 1.0


def _wrap90(deg):
    d = (float(deg) + 90.0) % 180.0 - 90.0
    return 90.0 if d == -90.0 else d


def _forward_yaw(axis):
    return math.degrees(math.atan2(-axis[0], axis[1]))


def _plan(arm, q, q_other, xyz, rpy, line=False, speed=1.0):
    p = motion.plan_move(arm, q, xyz=[float(v) for v in xyz], rpy=[float(v) for v in rpy], q_other=q_other,
                         line_only=bool(line), speed=speed)
    if not p.get("ok") and line is True:
        p = motion.plan_move(arm, q, xyz=[float(v) for v in xyz], rpy=[float(v) for v in rpy], q_other=q_other,
                             speed=speed)
    if not p.get("ok"):
        return None
    return np.asarray(p["path"][-1], float), int(p.get("steps") or 0) + 2


def _chain(arm, q, q_other, legs):
    total = 0
    for xyz, rpy, line, speed in legs:
        r = _plan(arm, q, q_other, xyz, rpy, line, speed)
        if r is None:
            return None
        q, n = r
        total += n
    return q, total


def _look_tcp(point, z_surface, yaw):
    rpy = [LOOK_ROLL, 0.0, yaw]
    off = _cam_offset(rpy)
    cam = np.array([point[0], point[1], z_surface + LOOK_HEIGHT])
    return (cam - off).tolist(), rpy


def _strip_looks(strip_c, strip_yaw, z_top):
    yaw = _wrap90(strip_yaw)
    u = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
    return [_look_tcp(np.asarray(strip_c[:2]) + s * 0.5 * LOOK_BASE * u, z_top, yaw) for s in (-1.0, 1.0)]


def _grasp_rpy(axis, roll):
    return [float(roll), 0.0, _forward_yaw(axis)]


def _plug_rpy(strip_yaw, roll):
    return [float(roll) + 90.0, 0.0, _wrap90(strip_yaw)]


def _tcp_matrix(rpy):
    return motion.rpy_matrix(rpy) @ motion.R_NEUTRAL


def _grasp_legs(point, rpy):
    pre = [point[0], point[1], point[2] + APPROACH]
    return [(pre, rpy, False, 1.0), (point, rpy, True, 0.6)]


def _nominal_grasp(c_center, axis, c_top, c_len):
    p = np.asarray(c_center[:2]) + axis * 0.25 * c_len
    return [p[0], p[1], max(0.5 * (c_top + TABLE_Z), TABLE_Z + 0.009)]


def _hover_tcp(target, z_top, tip_local, rpy, clear):
    tip = _tcp_matrix(rpy) @ np.asarray(tip_local, float)
    return [target[0] - tip[0], target[1] - tip[1], z_top + clear - tip[2]]


def _nominal_tip(grasp, axis, c_len, rpy_grasp):
    tip = np.array([grasp[0], grasp[1], grasp[2]]) - np.r_[axis * 1.05 * c_len, 0.0]
    return _tcp_matrix(rpy_grasp).T @ (tip - np.asarray(grasp, float))


def _carry(arm, q, q_other, grasp, rpy_g, hover, rpy_p):
    up = [grasp[0], grasp[1], grasp[2] + LIFT]
    high = [hover[0], hover[1], max(up[2], hover[2] + 0.03)]
    for middle in ([(high, rpy_p, "only", 1.0)],
                   [([up[0], up[1], high[2]], rpy_p, False, 1.0), (high, rpy_p, True, 1.0)]):
        legs = [(up, rpy_g, True, 0.8)] + middle + [(hover, rpy_p, True, 0.6)]
        r = _chain(arm, q, q_other, legs)
        if r is not None:
            return legs, r[0], r[1]
    return None


def _look_legs(strip):
    looks = _strip_looks(*strip)
    return [(looks[0][0], looks[0][1], False, 1.0), (looks[1][0], looks[1][1], True, 1.0)]


def _take(arm, q, q_other, c_center, axis, c_top, c_len, strip, roll):
    s_center, s_yaw, s_top = strip
    look_c = _look_tcp(c_center, c_top, _forward_yaw(axis))
    grasp = _nominal_grasp(c_center, axis, c_top, c_len)
    rpy_g, rpy_p = _grasp_rpy(axis, roll), _plug_rpy(s_yaw, roll)
    tip = _nominal_tip(grasp, axis, c_len, rpy_g)
    hover = _hover_tcp(s_center, s_top, tip, rpy_p, CLEAR)
    r = _chain(arm, q, q_other, [(look_c[0], look_c[1], False, 1.0)] + _grasp_legs(grasp, rpy_g))
    if r is None:
        return None
    c = _carry(arm, r[0], q_other, grasp, rpy_g, hover, rpy_p)
    return None if c is None else r[1] + c[2] + 10


def _direct(arm, q, charger, strip):
    o = _other(arm)
    looks = _chain(arm, q[arm], q[o], _look_legs(strip))
    if looks is None:
        return None
    for roll in GRASP_ROLLS:
        n = _take(arm, looks[0], q[o], *charger, strip, roll)
        if n is not None:
            return looks[1] + n, roll
    return None


def _give_legs(c_center, axis, c_top, spot):
    z_g = max(0.5 * (c_top + TABLE_Z), TABLE_Z + 0.009)
    rpy_g = [0.0, 0.0, _wrap90(math.degrees(math.atan2(axis[1], axis[0])) + 90)]
    look = _look_tcp(c_center, c_top, rpy_g[2])
    return z_g, rpy_g, [(look[0], look[1], False, 1.0),
                        ([c_center[0], c_center[1], z_g + APPROACH], rpy_g, False, 1.0),
                        ([c_center[0], c_center[1], z_g], rpy_g, True, 0.6),
                        ([c_center[0], c_center[1], z_g + LIFT], rpy_g, True, 0.8),
                        ([spot[0], spot[1], z_g + LIFT], rpy_g, True, 1.0),
                        ([spot[0], spot[1], z_g + 0.002], rpy_g, True, 0.6)]


def _start(arm, q_arm):
    t = motion.tcp_state(arm, q_arm)
    return t["xyz"], t["rpy"]


def _waits(giver, q_start, spot, z_g, rpy_g):
    xyz, rpy = _start(giver, q_start)
    return [([spot[0] + _side(giver) * 0.2, spot[1] - 0.05, z_g + 0.12], rpy_g), (xyz, rpy_g), (xyz, rpy)]


def _handover(giver, q, charger, strip, spot):
    taker = _other(giver)
    c_center, axis, c_top, c_len = charger
    if np.hypot(spot[0] - strip[0][0], spot[1] - strip[0][1]) < 0.12:
        return None
    looks = _chain(taker, q[taker], q[giver], _look_legs(strip))
    if looks is None:
        return None
    z_g, rpy_g, legs = _give_legs(c_center, axis, c_top, spot)
    g = _chain(giver, q[giver], looks[0], legs)
    if g is None:
        return None
    for wait in _waits(giver, q[giver], spot, z_g, rpy_g):
        back = _plan(giver, g[0], looks[0], wait[0], wait[1])
        if back is None:
            continue
        for roll in GRASP_ROLLS:
            n = _take(taker, looks[0], back[0], np.array(spot, float), axis, c_top, c_len, strip, roll)
            if n is not None:
                return max(looks[1], g[1]) + back[1] + n + 20, roll, wait
    return None


def _route(q, charger, strip):
    order = sorted(ARMS, key=lambda a: -_side(a) * strip[0][0])
    for arm in order:
        r = _direct(arm, q, charger, strip)
        if r is not None:
            return {"hand": arm, "giver": None, "spot": None, "roll": r[1], "steps": r[0], "wait": None}
    for taker in order:
        giver = _other(taker)
        best = None
        for x, y in SPOTS:
            spot = (_side(taker) * x, y)
            r = _handover(giver, q, charger, strip, spot)
            if r is not None and (best is None or r[0] < best["steps"]):
                best = {"hand": taker, "giver": giver, "spot": [spot[0], spot[1]], "roll": r[1], "steps": r[0],
                        "wait": r[2]}
        if best is not None:
            return best
    return None
