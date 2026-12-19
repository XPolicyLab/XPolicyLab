import math

import numpy as np

from robo import kinematics as kin
from robo import motion

ARMS = ("left", "right")
TABLE_Z = 0.765
START = {"left": [-0.3, -0.2, 0.92], "right": [0.3, -0.2, 0.92]}
GRASP_ALONG = 0.15
TIP_SHARE = 0.7
TIP_AHEAD = 0.03
GRASP_ABOVE = 0.003
FINGERTIP_Z = TABLE_Z + 0.008
PRE_UP = 0.05
LIFT_Z = TABLE_Z + 0.105
LIFT_BACK = (0.0, 0.04, 0.08)
HOVER_TIP = 0.025
PUSH = 0.01
FINGER_CLEAR = 0.015
STAGE_BACK = (0.06, 0.09, 0.12)
RETREAT = (0.05, 0.02)
TIP_FLOOR = 0.008
TUBE_CLEAR = 0.04
HAND_CLEAR = 0.022
YAWS = (30, 45, 15, 60, 0)
DOWN_SPEED = 0.5
RELAY_Z = TABLE_Z + 0.065
RELAY_SPOTS = [(sx, sy) for sy in (-0.14, -0.18, -0.1) for sx in (0.03, 0.0, 0.06)]
RELAY_BODY = 0.6
RELAY_GAP = 0.05
RELAY_RACK = 0.06


def _other(arm):
    return "right" if arm == "left" else "left"


def _side(arm):
    return -1.0 if arm == "left" else 1.0


def _heading(yaw):
    y = math.radians(yaw)
    return np.array([-math.sin(y), math.cos(y)])


def _wrap(deg):
    return (float(deg) + 180.0) % 360.0 - 180.0


def _grasp(tube):
    c, u, n = np.asarray(tube["c"], float), np.asarray(tube["u"], float), float(tube["length"])
    g = c[:2] + GRASP_ALONG * n * u
    z = max(c[2] + GRASP_ABOVE, FINGERTIP_Z)
    yaw = _wrap(math.degrees(math.atan2(u[1], u[0])) - 90.0)
    return {"xyz": [float(g[0]), float(g[1]), float(z)], "yaw": yaw, "d_tip": TIP_SHARE * n, "u": u}


def _plan(arm, q, q_other, xyz, rpy, line=True, speed=1.0):
    kw = dict(xyz=[float(v) for v in xyz], rpy=[float(v) for v in rpy], q_other=q_other, speed=speed,
              steady=speed <= 1.0)
    p = motion.plan_move(arm, q, line_only=line, **kw)
    if not p.get("ok") and line:
        p = motion.plan_move(arm, q, line_only=False, **kw)
    if not p.get("ok"):
        return None
    return p["path"], int(p["steps"]) + 2, p["mode"]


def _chain(arm, q, q_other, legs):
    total, paths = 0, []
    for leg in legs:
        r = _plan(arm, q, q_other, leg["xyz"], leg["rpy"], leg.get("line", True), leg.get("speed", 1.0))
        if r is None:
            return None
        paths.append([np.asarray(q, float)] + list(r[0]))
        q = np.asarray(r[0][-1], float)
        total += r[1]
    return q, total, paths


def _pick(arm, q, q_other, tube, lift_z=LIFT_Z):
    g = _grasp(tube)
    x, y, z = g["xyz"]
    rpy = [0.0, 0.0, g["yaw"]]
    legs = [{"xyz": [x, y, z + PRE_UP], "rpy": rpy, "line": False, "name": "over the tube"},
            {"xyz": [x, y, z], "rpy": rpy, "line": True, "name": "down to the tube"}]
    r = _chain(arm, q, q_other, legs)
    if r is None:
        return None
    base = np.asarray(kin.BASE_POS[arm][:2])
    back = base - np.array([x, y])
    back /= max(np.linalg.norm(back), 1e-9)
    for b in LIFT_BACK:
        lift = {"xyz": [x + b * back[0], y + b * back[1], lift_z], "rpy": rpy, "line": True, "name": "lift"}
        rl = _chain(arm, r[0], q_other, [lift])
        if rl is not None:
            return legs + [lift], rl[0], r[1] + rl[1]
    return None


def _links_clear(arm, q, finger, tall):
    if not tall:
        return True
    seg = motion.capsules(arm, np.asarray(q, float), finger)
    for sx, sy, sz, base in tall:
        a = np.repeat(np.array([[sx, sy, base]]), len(seg), axis=0)
        b = np.repeat(np.array([[sx, sy, sz]]), len(seg), axis=0)
        if (motion.segment_distance(seg[:, 0], seg[:, 1], a, b) - motion.RADII).min() < HAND_CLEAR:
            return False
    return True


def _clear(arm, paths, g, d_tip, top, tall, finger, floor=True):
    R0 = motion.rpy_matrix([0.0, 0.0, g["yaw"]]) @ motion.R_NEUTRAL
    u_loc = R0.T @ np.r_[g["u"], 0.0]
    for path in paths:
        for q in path:
            T = kin.tcp_pose(arm, np.asarray(q, float))
            p, axis = T[:3, 3], T[:3, :3] @ u_loc
            tip = p - d_tip * axis
            if floor and tip[2] < top + TIP_FLOOR:
                return False
            for sx, sy, sz, _ in tall:
                s = np.array([sx, sy])
                for w in np.linspace(0.0, 1.0, 6):
                    pt = tip + w * (p - tip)
                    if pt[2] < sz and np.linalg.norm(pt[:2] - s) < TUBE_CLEAR:
                        return False
            if not _links_clear(arm, q, finger, tall):
                return False
    return True


def _insert(arm, q, q_other, tube, hole, top, standing=(), tube_top=None, finger=None):
    g = _grasp(tube)
    d = g["d_tip"]
    finger = 0.5 * kin.FINGER_MAX if finger is None else float(finger)
    z_hover = top + d + HOVER_TIP
    z_in = max(TABLE_Z + d - PUSH, top + FINGER_CLEAR)
    t_top = float(tube_top if tube_top is not None else top + 2 * d)
    tall = [[float(s[0]), float(s[1]), t_top, top] for s in standing]
    here = motion.tcp_state(arm, q)["xyz"]
    best = None
    for y0 in YAWS:
        yaw = _side(arm) * y0
        h = _heading(yaw)
        hx, hy = float(hole[0]) - TIP_AHEAD * d * h[0], float(hole[1]) - TIP_AHEAD * d * h[1]
        rpy = [90.0, 0.0, yaw]
        hover = {"xyz": [hx, hy, z_hover], "rpy": rpy, "line": True, "name": "over the hole"}
        options = [[dict(hover, line=False, name="turn upright and carry over the hole")]]
        for back in STAGE_BACK:
            options.append([{"xyz": [hx - back * h[0], hy - back * h[1], z_hover], "rpy": rpy, "line": False,
                             "name": "turn upright and carry to just before the hole"}, hover])
        if tall:
            z_high = t_top + d + HOVER_TIP
            options.append([{"xyz": [here[0], here[1], z_high], "rpy": rpy, "line": False,
                             "name": "turn upright and rise"},
                            {"xyz": [hx, hy, z_high], "rpy": rpy, "line": True, "name": "carry high over the hole"},
                            hover])
        down = {"xyz": [hx, hy, z_in], "rpy": rpy, "line": True, "speed": DOWN_SPEED, "name": "down into the hole"}
        out = {"xyz": [hx - RETREAT[0] * h[0], hy - RETREAT[0] * h[1], z_in + RETREAT[1]], "rpy": rpy,
               "line": True, "name": "back out"}
        for carry in options:
            r = _chain(arm, q, q_other, carry)
            if r is None or (best is not None and r[1] >= best["steps"]):
                continue
            if not _clear(arm, r[2], g, d, top, tall, finger):
                continue
            rd = _chain(arm, r[0], q_other, [down])
            if rd is None or not _clear(arm, rd[2], g, d, top, tall, finger, floor=False):
                continue
            ro = _chain(arm, rd[0], q_other, [out])
            if ro is None:
                continue
            steps = r[1] + rd[1] + ro[1]
            if best is None or steps < best["steps"]:
                best = {"yaw": yaw, "legs": carry + [down, out], "steps": steps, "q": ro[0], "z_in": z_in,
                        "hole_xy": [hx, hy]}
    return best


def _body(tube):
    c, u, n = np.asarray(tube["c"][:2], float), np.asarray(tube["u"], float), float(tube["length"])
    return c - RELAY_BODY * n * u, c + RELAY_BODY * n * u


def _seg_dist(a, b):
    def point(p, s):
        d = s[1] - s[0]
        t = np.clip((p - s[0]) @ d / max(d @ d, 1e-12), 0.0, 1.0)
        return float(np.linalg.norm(p - (s[0] + t * d)))
    return min(point(a[0], b), point(a[1], b), point(b[0], a), point(b[1], a))


def _relay(giver, taker, q, tubes, i, others, hole, top, row_y, standing=(), tube_top=None, q_aside=None):
    q_aside = q[giver] if q_aside is None else q_aside
    t = tubes[i]
    g = _grasp(t)
    pk = _pick(giver, q[giver], q[taker], t, RELAY_Z)
    if pk is None:
        return None
    best = None
    for sx, sy in RELAY_SPOTS:
        spot = np.array([_side(taker) * sx, sy])
        moved = dict(t, c=np.r_[np.asarray(t["c"][:2]) + spot - np.asarray(g["xyz"][:2]), t["c"][2]])
        body = _body(moved)
        if max(body[0][1], body[1][1]) > row_y - RELAY_RACK:
            continue
        if any(_seg_dist(body, _body(tubes[j])) < RELAY_GAP for j in others):
            continue
        rpy = [0.0, 0.0, g["yaw"]]
        place = [{"xyz": [spot[0], spot[1], RELAY_Z], "rpy": rpy, "line": True, "name": "carry the tube across"},
                 {"xyz": [spot[0], spot[1], g["xyz"][2]], "rpy": rpy, "line": True, "name": "put it down"},
                 {"xyz": [spot[0], spot[1], RELAY_Z], "rpy": rpy, "line": True, "name": "up from it"}]
        r = _chain(giver, pk[1], q[taker], place)
        if r is None or (best is not None and pk[2] + r[1] >= best["cost"]):
            continue
        tk = _pick(taker, q[taker], q_aside, moved)
        if tk is None or _insert(taker, tk[1], q_aside, moved, hole, top, standing, tube_top) is None:
            continue
        best = {"pick": pk[0], "place": place, "moved": moved, "cost": pk[2] + r[1]}
    return best


def _home(arm):
    return [{"xyz": START[arm], "rpy": [90.0, 0.0, 0.0], "line": False, "name": "back to the start"}]
