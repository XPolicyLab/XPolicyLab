import time

import numpy as np

from tools.insert_key._key import (BACK, GIVE_AT, GRASP_Z, LIFT, LOOK_Z, PRE_UP, SPEED_EMPTY, SPEED_GRASP, SPEED_LIFT,
                                   SPEED_TAKE, SPEED_TURN_DOWN, SPOT_X, SPOT_Y, SPOT_Z, START, START_RPY, TAKE_AT,
                                   UP_AFTER, _grasp_yaw, _other, _plan, _plan_pair, _rpy, _turned, _unit)


def _take(spot, u, length, mid_dz):
    u3 = np.array([u[0], u[1], 0.0])
    take = np.asarray(spot, float) + [0.0, 0.0, mid_dz] - (GIVE_AT + TAKE_AT) * length * u3
    return take, take - BACK * u3


def _take_rpy(u, s):
    return _rpy([u[0], u[1], 0.0], [0.0, 0.0, s])


READY_OUT = ((0.0, 0.0), (0.04, 0.0), (0.04, 0.04), (0.08, 0.02))


def _ready(taker, start, u, s, out):
    back, up = out
    return [float(start[0] - back * u[0]), float(start[1] - back * u[1]), float(start[2] + up)], _take_rpy(u, s)


TAKE_HEADING = {"left": 60.0, "right": 120.0}


def _turns(giver, u):
    taker = "left" if giver == "right" else "right"
    pref = TAKE_HEADING[taker] - float(np.degrees(np.arctan2(u[1], u[0])))
    pref = float(np.clip((pref + 180.0) % 360.0 - 180.0, -60.0, 60.0))
    out = [0.0, -90.0 if giver == "right" else 90.0]
    if abs(pref) >= 15.0:
        out.append(round(pref))
    return tuple(out)


def _turn(u, phi):
    c, sn = np.cos(np.radians(phi)), np.sin(np.radians(phi))
    return np.array([c * u[0] - sn * u[1], sn * u[0] + c * u[1]])


def _plan_give(q, giver, key_xy, u, length, block_xy, mid_dz=0.0, signs=(1.0, -1.0), seconds=40.0, sigma=1.0):
    taker = _other(giver)
    u = _unit(u)
    yaw_g = _grasp_yaw(u)
    grasp = np.array([key_xy[0], key_xy[1], GRASP_Z]) + np.r_[u, 0.0] * GIVE_AT * length
    pre = grasp + [0.0, 0.0, PRE_UP]
    side = 1.0 if giver == "right" else -1.0
    spots = [[side * x, y, z] for z in SPOT_Z for y in SPOT_Y for x in SPOT_X]
    t_end = time.monotonic() + seconds
    phis = _turns(giver, u)
    found = {}
    for spot, s, out in [(p, s, o) for p in spots for s in signs for o in READY_OUT]:
        for phi in phis:
            if phi in found or time.monotonic() > t_end:
                continue
            plan = _try_give(q, giver, taker, u, length, mid_dz, block_xy, sigma, yaw_g, grasp, pre, phi, spot, s, out)
            if plan:
                found[phi] = plan
        if len(found) == len(phis) or time.monotonic() > t_end:
            break
    return min(found.values(), key=lambda p: p["steps"]) if found else None


def _try_give(q, giver, taker, u, length, mid_dz, block_xy, sigma, yaw_g, grasp, pre, phi, spot, s, out):
    us = _turn(u, phi)
    take, start = _take(spot, us, length, mid_dz)
    ready, rpy_t = _ready(taker, start, us, s, out)
    f = _plan_pair(q, {giver: {"xyz": list(pre), "rpy": [0.0, 0.0, yaw_g]}, taker: {"xyz": ready, "rpy": rpy_t}},
                   {giver: SPEED_EMPTY, taker: SPEED_EMPTY})
    down = f and _plan(giver, f[0][giver], f[0][taker], grasp, [0.0, 0.0, yaw_g], speed=SPEED_GRASP)
    lift = down and _plan(giver, down[0], f[0][taker], grasp + [0.0, 0.0, LIFT], [0.0, 0.0, yaw_g], speed=SPEED_LIFT)
    if not lift:
        return None
    q1, n1, _ = f
    carry = _plan_pair({giver: lift[0], taker: q1[taker]},
                       {giver: {"xyz": list(spot), "rpy": [0.0, 0.0, yaw_g + phi]},
                        taker: {"xyz": list(start), "rpy": rpy_t}}, {taker: SPEED_EMPTY})
    if carry is None:
        return None
    q3, n3, _ = carry
    into = _plan(taker, q3[taker], q3[giver], take, rpy_t, speed=SPEED_TAKE)
    if into is None:
        return None
    up = _plan(giver, q3[giver], into[0], np.asarray(spot) + [0.0, 0.0, UP_AFTER], [0.0, 0.0, yaw_g + phi])
    if up is None:
        return None
    over = _over_block(giver, taker, up[0], into[0], block_xy, s, sigma)
    if over is None:
        return None
    return {"giver": giver, "taker": taker, "yaw_g": yaw_g, "pre": pre.tolist(), "grasp": grasp.tolist(),
            "spot": list(spot), "phi": phi, "s": s, "ready": ready, "take": take.tolist(), "start": start.tolist(),
            "rpy_t": rpy_t, "steps": n1 + down[1] + lift[1] + n3 + into[1] + up[1] + over + 30}


def _over_block(giver, taker, q_giver, q_taker, block_xy, s, sigma=1.0):
    total = None
    for slit in (0.0, -30.0, 30.0):
        e = [np.cos(np.radians(slit)), np.sin(np.radians(slit))]
        rpy_i = _insert_rpy(s, sigma, e)
        hover = [block_xy[0], block_xy[1], LOOK_Z - 0.03]
        q_g, n = q_giver, 0
        there = _plan(taker, q_taker, q_g, hover, rpy_i, line=False, speed=SPEED_TURN_DOWN)
        if not there:
            home = _plan(giver, q_giver, q_taker, START[giver], START_RPY, line=False, speed=SPEED_EMPTY)
            there = home and _plan(taker, q_taker, home[0], hover, rpy_i, line=False, speed=SPEED_TURN_DOWN)
            if not there:
                return None
            q_g, n = home[0], home[1]
        q_t, n = there[0], n + there[1]
        if not _plan(taker, q_t, q_g, hover, _turned(rpy_i, -60.0), line=True, strict=True):
            return None
        total = n if total is None else max(total, n)
    return total


def _insert_rpy(s, sigma, e):
    e = _unit([e[0], e[1], 0.0])
    cam = s * sigma * e
    a = np.array([0.0, 0.0, -1.0])
    return _rpy(a, np.cross(cam, a))

