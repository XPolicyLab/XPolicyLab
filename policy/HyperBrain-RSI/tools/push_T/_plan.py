import math

import numpy as np

from robo import motion

TABLE_Z = 0.765
PAD = 0.0076
LOW_Z = 0.773
HOVER = 0.02
FAST = 2.0
PIECE = 90.0
MOVES = (1.0, 0.75, 0.5, 0.25, 0.0)
TURNS = (1.0, 0.5, 0.0)
MM_PER_DEG = 1.0


def _wrap(a):
    a = (a + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def _other(arm):
    return "right" if arm == "left" else "left"


def _go(arm, q, q_other, xyz, rpy, speed, line):
    p = motion.plan_move(arm, q, xyz=[float(v) for v in xyz], rpy=[float(v) for v in rpy], q_other=q_other,
                         speed=speed, line_only=line)
    if not p.get("ok"):
        return None
    return np.asarray(p["path"][-1], float), int(p["steps"]) + 2


def _pieces(c, p, y0, turn):
    n = max(1, math.ceil(abs(turn) / PIECE - 1e-9))
    return [(c + (p - c) * (i + 1) / n, y0 + turn * (i + 1) / n) for i in range(n)]


def _grip_plan(arm, q, q_other, c, goal, axis, turn, zg, hop, speed):
    dist_mm = float(np.linalg.norm(goal - c)) * 1000.0
    best = None
    for yg in (_wrap(axis + 90.0), _wrap(axis - 90.0)):
        a = _go(arm, q, q_other, [c[0], c[1], hop], [0, 0, yg], FAST, False)
        if a is None:
            continue
        d = _go(arm, a[0], q_other, [c[0], c[1], zg], [0, 0, yg], 1.0, True)
        if d is None:
            continue
        tries = sorted(((fm, ft) for fm in MOVES for ft in TURNS if fm or ft),
                       key=lambda f: (1 - f[0]) * dist_mm + (1 - f[1]) * abs(turn) * MM_PER_DEG)
        for fm, ft in tries:
            left = (1 - fm) * dist_mm + (1 - ft) * abs(turn) * MM_PER_DEG
            if best is not None and left > best["left"]:
                break
            p = c + fm * (goal - c)
            qs, steps = d[0], 0
            for xy, yaw in _pieces(c, p, yg, ft * turn):
                s = _go(arm, qs, q_other, [xy[0], xy[1], zg], [0, 0, yaw], speed, True)
                if s is None:
                    break
                qs, steps = s[0], steps + s[1]
            else:
                u = _go(arm, qs, q_other, [p[0], p[1], hop + 0.03], [0, 0, yg + ft * turn], FAST, True)
                if u is None:
                    continue
                total = a[1] + d[1] + steps + u[1]
                if best is None or (left, total) < (best["left"], best["steps"]):
                    best = {"arm": arm, "yaw": yg, "move": fm, "turn": ft, "to": p, "left": left, "steps": total,
                            "left_mm": round((1 - fm) * dist_mm, 1), "left_deg": round((1 - ft) * abs(turn), 1)}
                break
    return best


def _retreat(arm, q):
    tcp = motion.tcp_state(arm, q)["xyz"]
    side = -1.0 if arm == "left" else 1.0
    for dx, y in ((0.15, tcp[1]), (0.25, -0.25)):
        r = _go(arm, q, None, [tcp[0] + side * dx, y, 0.88], [0, 0, 0], FAST, False)
        if r is not None:
            return r
    return None


def _choose(joints, arms, c, goal, axis, turn, zg, hop, speed):
    best = None
    for arm in arms:
        p = _grip_plan(arm, joints[arm], joints[_other(arm)], c, goal, axis, turn, zg, hop, speed)
        if p is not None and (best is None or (p["left"], p["steps"]) < (best["left"], best["steps"])):
            best = p
    if best is not None and best["left"] < 0.5:
        return best
    for arm in arms:
        r = _retreat(_other(arm), joints[_other(arm)])
        if r is None:
            continue
        p = _grip_plan(arm, joints[arm], r[0], c, goal, axis, turn, zg, hop, speed)
        if p is not None and (best is None or (p["left"], p["steps"] + r[1]) < (best["left"], best["steps"])):
            best = dict(p, retreat=r, steps=p["steps"] + r[1])
    return best
