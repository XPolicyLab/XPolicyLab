import math
import time

import numpy as np

from robo import kinematics as kin

from tools.organize_table._common import (BASE, CLEAR, OPEN_STEPS, DOWN, EMPTY, EMPTY_GAP, HELD, LAG, LOW_Z, OPEN_GAP, PARK, RESERVE,
                                          ROOM, SET, TABLE_Z, _box, _code, _cost, _gap, _go,
                                          _head_pixel, _hits, _in_box_frame, _inside, _joints, _over_path, _plan,
                                          _pointing, _res, _reply, _tcp, _to_park, _wrap, _keep_rpy)

ITEMS = ("clock", "figurine", "mouse")
_TARGET = {"clock": "drawer", "figurine": "stand", "mouse": "pad"}
_ARMS = {"clock": ("left", "right"), "figurine": ("left", "right"), "mouse": ("right", "left")}
_UP = 0.07
_BACK = 0.11
_FIX = 0.25
_WIDE_GRIP = 0.045
_LOWER = 0.02
_IN = 0.12
_MISS = 0.01
_FIG_GRIP = 0.055
_SETTLE = 8
_GENTLE = 0.5
_PANEL = 0.03
_SOFT, _HARD = 120.0, 600.0


def _heading(arm, x, y):
    bx, by = BASE[arm]
    return math.degrees(math.atan2(-(x - bx), y - by))


def _items(scene):
    s = _res(scene) or {}
    s = s.get("items", s)
    out = {}
    for k, v in (s or {}).items():
        try:
            out[k] = _box(v)
            out[k]["text"] = v.get("text") if isinstance(v, dict) else None
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _remember(scene, name, b):
    s = _res(scene)
    if isinstance(s, dict):
        s = s.get("items", s)
        if isinstance(s, dict) and b is not None:
            s[name] = dict(b)


def _relocate(robo, b, near=0.06):
    text = b.get("text")
    if not text:
        return b, False
    h = _head_pixel(b["x"], b["y"], 0.5 * (b["top"] + b["bottom"]))
    kw = {"hint": h} if h else {}
    r = _res(robo.locate(text, **kw)) or {}
    if not r.get("ok") or r.get("center_xyz") is None:
        return b, False
    try:
        nb = _box(r)
    except (KeyError, TypeError, ValueError):
        return b, False
    if math.hypot(nb["x"] - b["x"], nb["y"] - b["y"]) > near:
        return b, False
    nb["text"] = text
    return nb, True


def _across(b, yaw):
    off = abs(_wrap(yaw - b["grasp_yaw"]))
    return min(b["length"], b["width"]) if min(off, 180.0 - off) < 45.0 else max(b["length"], b["width"])


def _grasps(item, b, arm):
    out = []
    x, y = b["x"], b["y"]
    if item == "figurine":
        zg = max(LOW_Z, min(b["bottom"] + _FIG_GRIP, b["top"] - 0.02))
        head = _heading(arm, x, y)
        for roll in (70.0, 60.0, 80.0):
            for d in (0.0, 20.0, -20.0, 40.0, -40.0):
                yaw = _wrap(head + d)
                off = abs(_wrap(yaw - b["yaw"]))
                off = min(off, 180.0 - off)
                if off < 25.0 and max(b["length"], b["width"]) > 1.2 * min(b["length"], b["width"]):
                    continue
                rpy = [roll, 0.0, yaw]
                p = _pointing(rpy)
                g = [x, y, zg]
                for back in (_BACK, 0.65 * _BACK):
                    out.append((rpy, g, [x - back * p[0], y - back * p[1], zg - back * p[2]]))
        return out
    sides = [(b["grasp_yaw"], min(b["length"], b["width"])), (_wrap(b["grasp_yaw"] + 90.0), max(b["length"], b["width"]))]
    if item == "clock":
        rolls, share = (25.0, 0.0, 45.0), 0.6
    else:
        rolls, share = (15.0, 0.0, 30.0), 0.5
    for roll in rolls:
        for yaw, across in sides:
            if across > OPEN_GAP - 0.006:
                continue
            zg = max(b["bottom"] + (share + roll / 900.0) * b["h"], LOW_Z + 0.004 * (roll > 0))
            for yy in (yaw, _wrap(yaw + 180.0)):
                out.append(([roll, 0.0, yy], [x, y, zg], [x, y, zg + 0.06]))
    return out


def _spots(item, t, b):
    if item == "clock":
        hx, hy = t["length"] / 2.0, t["width"] / 2.0
        m = 0.5 * max(b["length"], b["width"]) + 0.015
        out = []
        for fu in (-1.0, -0.5, 0.0, 0.5, 1.0):
            for fv in (-1.0, -0.5, 0.0, 0.5, 1.0):
                sx, sy = _in_box_frame(t, fu * max(hx - m, 0.0), fv * max(hy - m, 0.0))
                out.append((sx, sy, t["top"]))
        return out
    return [(t["x"], t["y"], max(t["top"], TABLE_Z))]


def _seg_dist(p, a, b):
    ax, ay, bx, by = a[0], a[1], b[0], b[1]
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    f = 0.0 if L2 < 1e-9 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L2))
    return math.hypot(p[0] - ax - f * dx, p[1] - ay - f * dy)


def _tail(arm, q_g, q_other, item, b, t, others, boxes, rpy, g, below, finger, keep_clear=None, stop=None):
    spots = _spots(item, t, b)
    carry = _GENTLE if item in ("figurine", "clock") else HELD
    if item == "clock":
        bx, by = BASE[arm]
        room = 0.10 + 0.5 * max(b["length"], b["width"])
        spots = sorted(spots, key=lambda p: (keep_clear is not None and _seg_dist(p, *keep_clear) < room,
                                             math.hypot(p[0] - bx, p[1] - by)))[:9]
    for sx, sy, support in spots:
        if stop is not None and stop():
            return None
        rx, ry = sx + (g[0] - b["x"]), sy + (g[1] - b["y"])
        over = _over_path(others, g, [rx, ry])
        flat = max(TABLE_Z, over or TABLE_Z)
        floor = max(flat, support)
        zmin = (flat + below, t, support + below) if item == "clock" else floor + below
        zr = support + SET + below
        h = _heading(arm, rx, ry)
        rpys = [rpy] + [[rpy[0], 0.0, _wrap(h + d)] for d in (0.0, 20.0, -20.0, 40.0, -40.0, 60.0, -60.0)
                        if abs(_wrap(h + d - rpy[2])) > 5.0]
        edge = None
        if support > flat + 0.02:
            for i in range(51):
                ex, ey = g[0] + i / 50.0 * (rx - g[0]), g[1] + i / 50.0 * (ry - g[1])
                if _inside(t, ex, ey, -0.06) > 0:
                    edge = [ex, ey]
                    break
        for extra in (0.0, 0.05, 0.10):
            zc = max(floor + CLEAR + extra + below, g[2] + 0.02)
            z1 = max(flat + CLEAR + extra + below, g[2] + 0.02)
            lift = ("move", [g[0], g[1], z1], rpy, carry, False, finger, g[2] - 0.005)
            r1 = _cost(arm, q_g, q_other, [lift], boxes)
            if r1 is None:
                continue
            for rpy2, line in [(r, ln) for r in rpys for ln in (False, True)]:
                if stop is not None and stop():
                    return None
                pre = [("move", [edge[0], edge[1], zc], rpy2, carry,
                        False, finger, flat + below)] if edge else []
                wide = boxes
                if item == "figurine":
                    if not line:
                        continue
                    p = _pointing(rpy2)
                    n = math.hypot(p[0], p[1]) or 1.0
                    pre = [("move", [rx - _IN * p[0] / n, ry - _IN * p[1] / n, zc], rpy2, carry, False, finger,
                            flat + below)]
                    wide = [(k, dict(o, length=o["length"] + 2 * _PANEL, width=o["width"] + 2 * _PANEL))
                            for k, o in boxes]
                across = ("move", [rx, ry, zc], rpy2, carry, line, finger, zmin)
                down = ("move", [rx, ry, zr], rpy2, DOWN, True, finger, None)
                ra = _cost(arm, r1[0], q_other, pre, wide)
                if ra is None:
                    continue
                r2 = _cost(arm, ra[0], q_other, [across, down], boxes)
                if r2 is None:
                    continue
                p = _pointing(rpy2)
                for up in (_UP, 0.5 * _UP):
                    leave = ("move", [rx - up * p[0], ry - up * p[1], zr - up * p[2]], rpy2, EMPTY, True,
                             kin.FINGER_MAX, None)
                    r3 = _cost(arm, r2[0], q_other, [leave], boxes)
                    if r3 is None:
                        continue
                    legs = [lift] + pre + [across, down, ("grip", 1), leave, ("check",)]
                    steps = r1[1] + ra[1] + r2[1] + r3[1] + OPEN_STEPS
                    return steps, 4 + len(pre), legs, rpy2, [rx, ry, zr], [sx, sy], zc
    return None


def _plan_place(item, arm, q, q_other, b, t, items, boxes, n_grips=5):
    t0 = time.monotonic()
    cur = _tcp(arm, q)
    keep_clear = None
    fig, stand = items.get("figurine"), items.get("stand")
    if item == "clock" and fig and stand and math.hypot(fig["x"] - stand["x"], fig["y"] - stand["y"]) > 0.02:
        keep_clear = ((fig["x"], fig["y"]), (stand["x"], stand["y"]))
    others = [o for k, o in items.items() if k in ("clock", "figurine", "mouse", "keyboard") and o is not b
              and math.hypot(o["x"] - b["x"], o["y"] - b["y"]) > 0.02]
    heads = []
    for rpy, g, start in _grasps(item, b, arm):
        level = rpy[0] >= 50.0
        over = _over_path(others, cur, start)
        zt = max((over or TABLE_Z) + ROOM, start[2])
        head = []
        if cur[2] < zt - 0.005:
            head.append(("move", [cur[0], cur[1], zt], None, EMPTY, True, kin.FINGER_MAX, None))
        head.append(("move", [start[0], start[1], zt], rpy, EMPTY, False, kin.FINGER_MAX, (over or TABLE_Z) + 0.02))
        if zt > start[2] + 0.005:
            head.append(("move", start, rpy, EMPTY, True, kin.FINGER_MAX, None))
        head += [("look",), ("move", g, rpy, DOWN, True, kin.FINGER_MAX, None), ("grip", 0)]
        r = _cost(arm, q, q_other, head, boxes)
        if r is not None:
            heads.append((r[1], r, head, rpy, g, start, level))
    wide = lambda rpy: item == "clock" and _across(b, rpy[2]) > min(b["length"], b["width"]) + 0.005
    heads.sort(key=lambda h: (wide(h[3]), item == "clock" and h[3][0] != 45.0, h[0]))
    finger = float(np.clip(min(b["length"], b["width"]) / 2.0, 0.0, kin.FINGER_MAX))
    best = None
    stop = lambda: time.monotonic() - t0 > (_SOFT if best is not None else _HARD)
    for _, (q_g, n_g, m_g), head, rpy, g, start, level in heads[:n_grips]:
        if stop():
            break
        below = g[2] - b["bottom"]
        if best is not None and wide(rpy) and not best["wide"]:
            break
        found = _tail(arm, q_g, q_other, item, b, t, others, boxes, rpy, g, below, finger, keep_clear, stop)
        if found and (best is None or n_g + found[0] < best["steps"]):
            n_t, m_t, tail, rpy2, rel, spot, zc = found
            best = {"plan": head + tail, "steps": n_g + n_t, "moves": m_g + m_t, "rpy": rpy2, "grasp": g, "wide": wide(rpy),
                    "release": rel, "level": level, "spot": spot, "below": below, "zc": zc, "leave": tail[-2][1]}
    return best


def _put_back(robo, arm, g, rpy, via):
    for xyz, speed, line in ((via, DOWN, True), ([g[0], g[1], via[2]], HELD, False), (g, DOWN, True)):
        if not _go(robo, arm, xyz, rpy, speed, line).get("ok"):
            return False
    robo.gripper(arm, 1)
    robo.move(arm, xyz=[0.0, 0.0, 0.06], relative=True, speed=EMPTY, path="line")
    return True


def _run(robo, arm, plan, b, t, item, log):
    r = None
    holding, last = False, None
    g0 = plan["grasp"]
    gx = list(g0)
    s_rpy = None
    dz = 0.0
    for s in plan["plan"]:
        if s[0] == "look":
            nb, new = _relocate(robo, b, near=0.03)
            if new and abs(nb["x"] - b["x"]) + abs(nb["y"] - b["y"]) > 0.003:
                log.append("look:new")
                b = nb
            continue
        if s[0] == "check":
            continue
        if s[0] == "grip":
            if s[1] == 0:
                robo.gripper(arm, 0)
                while item == "figurine" and _gap(robo, arm) > _WIDE_GRIP and dz < 2 * _LOWER - 1e-6 \
                        and gx[2] - _LOWER >= b["bottom"] + 0.5 * b["h"]:
                    robo.gripper(arm, 1)
                    gx = [gx[0], gx[1], gx[2] - _LOWER]
                    r = _go(robo, arm, gx, s_rpy, DOWN, True)
                    if not r.get("ok"):
                        gx = [gx[0], gx[1], gx[2] + _LOWER]
                        _go(robo, arm, gx, s_rpy, DOWN, True)
                        robo.gripper(arm, 0)
                        break
                    dz += _LOWER
                    log.append(f"lower:{dz * 100:.0f}cm")
                    robo.gripper(arm, 0)
                if dz:
                    rx, ry, zr = plan["release"]
                    plan["release"] = [rx, ry, zr - dz]
                if _gap(robo, arm) < EMPTY_GAP:
                    robo.gripper(arm, 1)
                    r = robo.move(arm, xyz=[0.0, 0.0, 0.06], relative=True, speed=EMPTY, path="line")
                    return "missed", "the fingers closed on nothing; the hand is open above it", r, b
                robo.wait(_SETTLE)
                holding = True
            else:
                holding = False
                held = _gap(robo, arm) >= EMPTY_GAP
                r = robo.gripper(arm, 1)
                if not held:
                    return "dropped", f"the {item} fell before it was let go: locate it and call again", r, b
            continue
        _, xyz, rpy, speed, line, _, _ = s
        if xyz is g0:
            xyz = [b["x"] + (g0[0] - plan["b0"]["x"]), b["y"] + (g0[1] - plan["b0"]["y"]), g0[2]]
            gx, s_rpy = list(xyz), rpy
        elif dz and xyz is not None:
            xyz = [xyz[0], xyz[1], xyz[2] - dz]
        r = _go(robo, arm, xyz, rpy, speed, line)
        if not r.get("ok") and xyz is not s[1]:
            r = _go(robo, arm, s[1], rpy, speed, line)
        if not r.get("ok"):
            return "move_failed", f"a planned move was refused ({_code(r)})", r, b
        if speed == HELD and line and _gap(robo, arm) < EMPTY_GAP:
            robo.gripper(arm, 1)
            return "dropped", f"the {item} slipped out on the lift: locate it and call again", r, b
        at = ((_res(r) or {}).get("tcp") or {}).get("xyz") or xyz
        miss = math.hypot(at[0] - xyz[0], at[1] - xyz[1])
        if item == "figurine" and holding and last is not None and miss > _MISS:
            if _gap(robo, arm) < EMPTY_GAP:
                robo.gripper(arm, 1)
                _go(robo, arm, last, s_rpy if rpy is None else rpy, EMPTY, True)
                return "dropped", (f"the hand was stopped {miss * 100:.0f} cm short of the stand and the figurine "
                                   "left the fingers there: look in the head image where it stands before doing "
                                   "anything else - upright with the grey square under it, it is done"), r, b
            back = _put_back(robo, arm, gx, s_rpy, last)
            return "blocked", (f"the hand was stopped {miss * 100:.0f} cm short on the way to the stand, so the "
                               "figurine was not let go; " + ("it stands where it was taken" if back else
                                                              "the hand still holds it")), r, b
        last = xyz
    return None, "", r, b


def place_item(robo, item, scene, arm=None):
    """Put one item where it goes: "clock" on the drawer top, "figurine" on the stand, "mouse" on the mouse pad.
    ~60-110 steps each.

    scene: the result of survey (or its items); the item and its target are read from it and the item is located
    again (free) before planning and once more from just above it before the grasp. Before anything moves robo's
    planner checks whole chains for each grasp: from the hand where it is, high over the items on the way, to the
    grasp, the lift, high over the items on the way to above the target, straight down until the item's bottom is 3
    mm above the surface, open, the hand leaves, back up. The cheapest chain is run. Clock: from above, the hand
    tipped 25 (or 0 / 45) deg forward, fingers across its narrow side, set on the drawer top inside its edges.
    Mouse: from above, fingers across its narrow side, carried without turning it (it already points the right way)
    to the middle of the pad. Figurine: a hand tipped 20-30 deg from level around its lower body, 5.5 cm above the
    table (its pot, legs or base column: heavy and thick there, so it stays upright in the fingers and does not
    slide; a grip near the top on a thin neck slides out on the way); carried to 12 cm in front of the stand along
    the hand's own pointing line and slid in along that line (clear of the drawer cabinet's side panel); a hand
    stopped more than 1 cm short sideways does not let go, it puts the figurine back where it was (error blocked);
    set down on the stand's middle; the hand backs out along its fingers. The figurine then stands where the hand
    let it go: it is not measured again (a reading of a tall figure by the stand is up to 7 cm off).
    Planning takes the best chain found after 2 minutes. The hand never passes the drawer lower than its measured
    top. Empty-handed moves at speed 2, holding at 1.5 (the figurine and the clock at 0.5: no fast middle of the move), the last
    cm down at 1. After an empty grasp it measures the item again and tries once more. It starts nothing it cannot
    finish while 45 steps stay for robo.home(). arm: None (left for the clock and the figurine, right for the mouse,
    the other hand when that one cannot), "left" or "right".

    Returns result: steps, arm, grasp {rpy, xyz}, planned_steps, log, next. ok False with error: bad_args (nothing
    moved), no_target (the
    scene has no reading of the item or its target: call survey(park=False)), no_plan (no hand can do it: nothing
    moved; locate the item, it may have fallen), no_budget (call robo.home() now), missed (closed on nothing
    twice), dropped (it fell on the way: survey(park=False) and call again), blocked (figurine: see above), move_failed.
    """
    if item not in ITEMS or arm not in (None, "left", "right"):
        return {"ok": False, "result": {}, "error": {"code": "bad_args",
                                                     "message": f"item one of {ITEMS}; arm None, 'left' or 'right'"}}
    qL, qR, st = _joints(robo)
    if qL is None:
        return {"ok": False, "result": {}, "error": {"code": "status_failed", "message": "robo.status() failed"}}
    start_left = st.get("steps_left")
    items = _items(scene)
    if item not in items or _TARGET[item] not in items:
        return _reply(False, start_left, st, "no_target", f"no reading of the {item} or the {_TARGET[item]} in "
                      "scene: call survey(robo, park=False) and pass its result")
    t = items[_TARGET[item]]
    b, _ = _relocate(robo, items[item])
    boxes = [("drawer", items["drawer"])] if "drawer" in items and item != "clock" else []
    log = []

    arms = [arm] if arm else list(_ARMS[item])
    plan, use = None, None
    for a in arms:
        q, qo = (qL, qR) if a == "left" else (qR, qL)
        plan = _plan_place(item, a, q, qo, b, t, items, boxes)
        if plan is not None:
            use = a
            break
    if plan is None:
        return _reply(False, start_left, st, "no_plan", f"no grasp and carry of the {item} the planner accepts for "
                      f"{' or '.join(arms)}; nothing moved", xy=[round(b["x"], 4), round(b["y"], 4)])
    need = plan["steps"] + LAG * plan["moves"]
    if start_left is not None and start_left - RESERVE < need:
        return _reply(False, start_left, st, "no_budget", f"the {item} needs ~{need} steps and {start_left} are left "
                      f"({RESERVE} kept for robo.home()): call robo.home() now", planned_steps=plan["steps"])
    other = "right" if use == "left" else "left"
    plan["b0"] = b
    if _gap(robo, use) < OPEN_GAP - 0.01:
        robo.gripper(use, 1)
    code, msg, r, b2 = _run(robo, use, plan, b, t, item, log)
    if code == "missed":
        b3, _ = _relocate(robo, b2, near=0.06)
        qL, qR, _ = _joints(robo)
        q, qo = (qL, qR) if use == "left" else (qR, qL)
        plan = _plan_place(item, use, q, qo, b3, t, items, boxes)
        log.append("retry")
        if plan is not None:
            plan["b0"] = b3
            code, msg, r, b2 = _run(robo, use, plan, b3, t, item, log)
    if code is None:
        r = _to_park(robo, use)
        if item != "figurine":
            sx, sy = plan["spot"]
            sup = plan["release"][2] - SET - plan["below"]
            b2 = dict(b2, x=sx, y=sy, bottom=sup, top=sup + b2["h"])
            b2, _ = _relocate(robo, b2, near=0.05)
        _remember(scene, item, b2)
    out = {"arm": use, "planned_steps": plan["steps"] if plan else None, "log": log}
    if plan is not None:
        out["grasp"] = {"rpy": plan["rpy"], "xyz": [round(v, 4) for v in plan["grasp"]]}
    if code is not None:
        return _reply(False, start_left, r, code, msg, **out)
    out["next"] = "next item"
    return _reply(True, start_left, r, **out)
