import math

import numpy as np

from robo import kinematics as kin
from robo import motion as mo

from tools.fill_egg_holder._common import (CLEAR, DOWN, EMPTY, EMPTY_GAP, HELD, LAG, LOW_Z, RESERVE, SLOW,
                                           TABLE_Z, _box, _cost, _gap, _go, _head_pixel, _joints, _keep_rpy,
                                           _reply, _res, _run, _status, _tcp, _uv, _wrap)
from tools.fill_egg_holder.survey import _eggs

_ABOVE = 0.10
_SETTLE = 8
_UNDER_MID = 0.004
_GRIP_BELOW_TOP = 0.022
_UP = 0.06
_LEVEL = tuple((roll, yaw) for yaw in (0.0, -30.0, 30.0, -60.0, 60.0) for roll in (70.0, 90.0))
_SHORT = 0.006
_RETRY_UP = 0.025
_SHIFT = 0.004
_FRONT = 0.08
_FINGER_R = 0.008
_SKIN = 0.004
_OVER_CUP = 0.03
_PAD_DOWN = 0.02
_PAD_OPEN = 0.015
_WAIST = 0.042
_LONG = (0.050, 0.058)
_HELD_GAP = (0.025, 0.062)
_TURN = 1.0
_CARRY = 1.0


def _opening(gap):
    return float(np.clip((gap + 0.02) / 0.108, 0.0, 1.0))


def _narrow(e):
    return min(v for v in (e["length"], e["width"]) if v) if (e["length"] or e["width"]) else 0.04


def _span(e, yaw):
    if e.get("round") or not e["length"]:
        return max(e["length"], e["width"]) or 0.05
    return e["length"] if abs(_wrap(yaw - e["yaw"], 90.0)) < 45.0 else _narrow(e)


def _finger_room(e, yaw, eggs, basket):
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    out = 0.5 * _span(e, yaw) + 0.015
    room = 1.0
    for k in (1.0, -1.0):
        fx, fy = e["x"] + k * out * c, e["y"] + k * out * s
        for o in eggs:
            if o is not e:
                room = min(room, math.hypot(fx - o["x"], fy - o["y"]) - 0.5 * _narrow(o))
        if basket and basket.get("radius"):
            room = min(room, basket["radius"] - math.hypot(fx - basket["x"], fy - basket["y"]))
    return room


def _yaws(e, q_yaw, eggs=(), basket=None):
    g = e["yaw"]
    ends = [_wrap(g), _wrap(g + 180.0)]
    across = [_wrap(g + 90.0), _wrap(g - 90.0)]
    key = lambda y: (-round(_finger_room(e, y, eggs, basket), 3), abs(_wrap(y - q_yaw)))
    if e.get("round"):
        return sorted(ends + across, key=key)
    return sorted(across, key=key)


def _free(eggs, basket):
    return sorted(eggs, key=lambda e: max(_finger_room(e, y, eggs, basket) for y in _yaws(e, 0.0)), reverse=True)


def _plan_egg(arm, q, q_other, e, cup, base, basket, lid, eggs=()):
    out = []
    cur, cur_rpy = _tcp(arm, q), _keep_rpy(arm, q)
    w = _narrow(e)
    zg = max(LOW_Z, e["top"] - _GRIP_BELOW_TOP)
    mid = zg + _UNDER_MID
    rim = max(basket.get("top") or TABLE_Z, e["top"]) if basket else e["top"]
    name, cx, cy = cup
    half = 0.5 * float(np.clip(max(e["length"] or 0.0, e["width"] or 0.0), *_LONG))
    for yaw in _yaws(e, cur_rpy[2], eggs, basket):
        L = _span(e, yaw)
        held = float(np.clip(0.5 * L, 0.0, kin.FINGER_MAX))
        rpy = [0.0, 0.0, yaw]
        start = [e["x"], e["y"], zg + _ABOVE]
        head = [("move", [cur[0], cur[1], start[2]], cur_rpy, EMPTY, True, kin.FINGER_MAX, None)] \
            if cur[2] < start[2] - 0.005 else []
        head += [("move", start, rpy, EMPTY, False, kin.FINGER_MAX, rim + 0.02), ("grip", _opening(L + _PAD_DOWN)),
                 ("move", [e["x"], e["y"], zg], rpy, DOWN, True, kin.FINGER_MAX, None), ("grip", 0)]
        below = zg - (mid - 0.5 * w)
        lift_z = max(rim + CLEAR + max(below, half), base["top"] + CLEAR + max(below, half), zg + 0.04)
        lift = ("move", [e["x"], e["y"], lift_z], rpy, HELD, True, held, None)
        r = _cost(arm, q, q_other, head + [lift])
        if r is None:
            continue
        q_up, n_up, m_up = r
        found = None
        for roll, ryaw in _LEVEL:
            lev = [roll, 0.0, ryaw]
            R = mo.rpy_matrix(lev)
            a = R @ np.array([0.0, half, 0.0])
            low = a if a[2] < 0 else -a
            p = R @ np.array([0.0, 0.0, -1.0])
            n = math.hypot(p[0], p[1]) or 1.0
            rel = [cx - low[0], cy - low[1], base["top"] + _FINGER_R + _SKIN]
            z_car = base["top"] + _OVER_CUP - low[2]
            z_top = max(lift_z, z_car)
            front = [rel[0] - _FRONT * p[0] / n, rel[1] - _FRONT * p[1] / n, z_top]
            leave = [("grip", _opening(max(w, _WAIST) + _PAD_OPEN)),
                     ("move", [rel[0], rel[1], rel[2] + _UP], lev, EMPTY, True, kin.FINGER_MAX, None),
                     ("move", [front[0], front[1], rel[2] + _UP], lev, EMPTY, True, kin.FINGER_MAX, None)]
            r2 = None
            first = None
            for first, place in ((True, [("move", [e["x"], e["y"], lift_z], lev, _TURN, True, held, None),
                                         ("move", [front[0], front[1], z_top], lev, _CARRY, True, held, None),
                                         ("move", [rel[0], rel[1], z_top], lev, SLOW, True, held, None),
                                         ("move", rel, lev, SLOW, True, held, None)]),
                                 (True, [("move", [e["x"], e["y"], lift_z], lev, _TURN, True, held, None),
                                         ("move", [front[0], front[1], z_top], lev, _CARRY, False, held,
                                          min(lift_z, z_top) - 0.02),
                                         ("move", [rel[0], rel[1], z_top], lev, SLOW, True, held, None),
                                         ("move", rel, lev, SLOW, True, held, None)]),
                                 (False, [("move", [front[0], front[1], z_top], rpy, _CARRY, False, held,
                                           min(lift_z, z_top) - 0.02),
                                          ("move", [front[0], front[1], z_top], lev, _TURN, True, held, None),
                                          ("move", [rel[0], rel[1], z_top], lev, SLOW, True, held, None),
                                          ("move", rel, lev, SLOW, True, held, None)])):
                tail = place + leave
                r2 = _cost(arm, q_up, q_other, tail)
                if r2 is not None:
                    break
            if r2 is not None:
                found = (n_up + r2[1], head, [lift] + tail, {"yaw": yaw, "release_yaw": ryaw, "tip": roll,
                                                              "n_place": len(place), "lev": lev, "turn_first": bool(first), "rel": [float(v) for v in rel],
                                                              "ahead": [p[0] / n, p[1] / n],
                                                              "held": held, "lift_z": lift_z, "zg": zg,
                                                              "release": [round(float(v), 4) for v in rel],
                                                              "moves": m_up + r2[2]})
                break
        if found:
            out.append(found)
    out.sort(key=lambda o: o[0])
    return out


def _fresh(robo, base, taken, basket=None):
    inside = lambda b: not (basket and basket.get("radius")) or \
        math.hypot(b["x"] - basket["x"], b["y"] - basket["y"]) < basket["radius"] + 0.01
    return [dict(b, uv=uv) for b, uv in _eggs(robo, _uv(robo.locate("egg")), base)
            if inside(b) and all(math.hypot(b["x"] - t[0], b["y"] - t[1]) > 0.015 for t in taken)]


def _in_hand(robo, arm, e, gap, span):
    held = gap is not None and _HELD_GAP[0] <= gap <= _HELD_GAP[1]
    uv = e.get("uv")
    if held and uv:
        b = _box(robo.locate("egg", hint=[int(uv[0]), int(uv[1])]))
        if b is not None and math.hypot(b["x"] - e["x"], b["y"] - e["y"]) < 0.02 and b["top"] < e["top"] + 0.01:
            return False
    return held


def _over(robo, e):
    uv = e.get("uv") or _head_pixel(e["x"], e["y"], e["top"])
    if not uv:
        return None
    b = _box(robo.locate("egg", hint=[int(uv[0]), int(uv[1])]))
    if b is None or math.hypot(b["x"] - e["x"], b["y"] - e["y"]) > 0.02:
        return None
    return b


def _centre(robo, arm, x, y, z):
    out = None
    for _ in range(3):
        a = _res(robo.align(arm, "egg", mode="over_point", z=z, near=[x, y, z], above=_ABOVE)) or {}
        arms, _st = _status(robo)
        if not a.get("ok") or arms is None:
            return out
        tcp = arms[arm]["tcp"]
        x, y = float(tcp["xyz"][0]), float(tcp["xyz"][1])
        out = (x, y, float(tcp["rpy"][2]))
        dyaw = (a.get("measurement") or {}).get("dyaw_deg")
        if dyaw is None or abs(dyaw) <= 3.0:
            return out
        r = robo.move(arm, rpy=[0.0, 0.0, float(dyaw)], relative=True)
        if not r.get("ok"):
            return out
    return out


def _seated(robo, cup, base, e):
    hint = _head_pixel(cup[1], cup[2], base["top"])
    if hint is None:
        return None
    b = _box(robo.locate("egg", hint=hint))
    quarter = 0.25 * min(base["length"], base["width"])
    if b is None or math.hypot(b["x"] - cup[1], b["y"] - cup[2]) > quarter:
        return None
    return bool(b["top"] - base["top"] < 0.9 * _WAIST)


def place_egg(robo, scene, cup, eggs=None):
    """Put one egg into cup, one call: ~90-120 steps.

    scene: survey's result (its "result" or the whole reply); cup: a name from scene["cups"] ("far_other",
    "far_same", "near_other", "near_same") or (name, x, y); eggs: the eggs still in the basket (default: scene's
    eggs not yet taken; place_egg keeps track in scene["taken"]). It measures the eggs in the basket afresh (from
    the look pose when the hand hides the basket), picks the one with the most room for the fingertips, plans the
    whole move with the robot's planner before anything moves, and runs it: above the egg, measures it once more
    from there, opens the fingers to the egg's width plus 2 cm and grips it 2.2 cm below its top (the fingertips
    about 1 cm below its widest part) across its waist (the fingers closing across its narrow side); lifts it above
    the basket rim and checks it is in the hand (not: open, next try; twice: missed); turns the hand level there,
    which stands the egg on end in the fingertips; carries it to 10 cm in front of the cup along the hand's pointing
    line and straight in to over the cup (the open lid stands behind the far cups: nothing passes along the cup
    row); goes straight down until the fingers are 4 mm above the cup block, the egg's lower end about 1.5 cm inside
    the cup (an egg let go lying, or above the rim, bridges the hole and does not count); opens only to the egg's
    width plus 1.5 cm (wider would push the egg in the next cup), rises 6 cm, backs out the way it came and opens
    fully. Before the descent and again before letting go it reads the finger gap: fingers shut means the egg
    slipped out on the way (dropped). Empty at speed 2, holding at 1.5, the turn at 1, the last 4 cm at 0.5. After
    letting go it measures the cup (seated). Before it moves it checks the steps: fewer than this egg's and
    robo.home()'s left: error no_budget, nothing moved.

    Returns result: cup, egg (where it was gripped), yaw, tip (the level hand's roll), release, seated (the egg
    measured sitting in the cup:
    True, high over it: False, not measured: None), rim, steps.
    ok False with error code: bad_args, no_egg, no_plan (no grasp and carry works for any egg; nothing moved),
    no_budget, missed (the fingers closed on nothing twice; open, back above the basket), dropped (the egg left the
    fingers between the basket and the cup; open, up over the cup; the cup is still empty), or a move's code.
    """
    s = scene.get("result") if isinstance(scene, dict) and isinstance(scene.get("result"), dict) else scene
    try:
        arm = s["arm"]
        other = "right" if arm == "left" else "left"
        base, basket, lid = s["base"], s.get("basket") or {}, s.get("lid")
        if isinstance(cup, str):
            cup = next(c for c in s["cups"] if c[0] == cup)
        cup = (cup[0], float(cup[1]), float(cup[2]))
    except (KeyError, TypeError, ValueError, StopIteration) as exc:
        return {"ok": False, "result": {}, "error": {"code": "bad_args", "message": f"scene must be survey's result "
                                                     f"and cup one of its cups ({exc})"}}
    arms, q, st = _joints(robo)
    start = st.get("steps_left")
    taken = s.setdefault("taken", [])
    pool = list(eggs) if eggs is not None else _fresh(robo, base, taken, basket)
    if not pool and eggs is None and s.get("look"):
        r = robo.move(arm, xyz=s["look"][0], rpy=s["look"][1], speed=EMPTY)
        arms, q, st = _joints(robo)
        pool = _fresh(robo, base, taken, basket)
    if not pool:
        return _reply(False, start, st, "no_egg", "no egg measured in the basket: survey(robo) again")
    misses = 0
    for e in _free(pool, basket)[:3]:
        plans = _plan_egg(arm, q[arm], q[other], e, cup, base, basket, lid, pool)
        if not plans:
            continue
        steps, head, tail, info = plans[0]
        need = steps + LAG * info["moves"] + RESERVE
        if start is not None and start < need:
            return _reply(False, start, st, "no_budget", f"{start} steps left, this egg needs ~{steps} and "
                          f"robo.home() ~{RESERVE}: open the gripper and call robo.home()", planned=steps)
        ok, r, code = _run(robo, arm, head[:-2])
        if not ok:
            return _reply(False, start, r, code, "the way to the egg was refused", egg=[e["x"], e["y"]])
        ex, ey, yaw, zg = e["x"], e["y"], info["yaw"], info["zg"]
        w_egg = _narrow(e)
        centred = _centre(robo, arm, ex, ey, zg)
        if centred is not None:
            ex, ey, yaw = centred
        ok, r, code = _run(robo, arm, [("move", [ex, ey, zg], [0.0, 0.0, yaw], DOWN, True, kin.FINGER_MAX, None),
                                       ("grip", 0)])
        robo.wait(_SETTLE)
        g0 = _gap(robo, arm)
        ok, r, code = _run(robo, arm, [("move", [ex, ey, info["lift_z"]], [0.0, 0.0, yaw], SLOW, True, info["held"],
                                        None)])
        g = g1 = _gap(robo, arm)
        if (g is not None and g < EMPTY_GAP) or not _in_hand(robo, arm, e, g, _span(e, yaw)):
            misses += 1
            robo.gripper(arm, 1.0)
            arms, q, st = _joints(robo)
            if misses >= 2:
                return _reply(False, start, st, "missed", "the egg stayed in the basket twice; survey(robo) again")
            continue
        k = 1 + info["n_place"]
        mm = lambda v: None if v is None else round(1000 * v, 1)
        if info.get("turn_first"):
            turn = ("move", [ex, ey, info["lift_z"]]) + tuple(tail[1][2:])
            ok, r, code = _run(robo, arm, [turn])
            g = g2 = _gap(robo, arm)
            if not ok or (g is not None and g < EMPTY_GAP):
                robo.gripper(arm, 1.0)
                _go(robo, arm, [ex, ey, info["lift_z"]], [0.0, 0.0, yaw], EMPTY, True)
                return _reply(False, start, r, "loose", "the egg left the fingers while the hand turned level over "
                              "the basket (it fell back in): survey(robo) again and take it again",
                              cup=cup[0], egg=[round(ex, 4), round(ey, 4)], gaps_mm=[mm(g0), mm(g1), mm(g2)])
            ok, r, code = _run(robo, arm, tail[2:k - 1])
            if not ok:
                return _reply(False, start, r, code, "the carry to the cup was refused", egg=[e["x"], e["y"]])
            g = g3 = _gap(robo, arm)
            if g is not None and g < EMPTY_GAP:
                robo.gripper(arm, 1.0)
                return _reply(False, start, r, "dropped", "the egg left the fingers on the way to the cup: look "
                              "where it lies", cup=cup[0], egg=[round(ex, 4), round(ey, 4)],
                              gaps_mm=[mm(g0), mm(g1), mm(g2), mm(g3)])
        else:
            carry = ("move", tail[1][1], [0.0, 0.0, yaw]) + tuple(tail[1][3:])
            ok, r, code = _run(robo, arm, [carry])
            if not ok:
                return _reply(False, start, r, code, "the carry to over the cup was refused", egg=[e["x"], e["y"]])
            g = g2 = _gap(robo, arm)
            if g is not None and g < EMPTY_GAP:
                robo.gripper(arm, 1.0)
                return _reply(False, start, r, "dropped", "the egg left the fingers on the way to the cup: look "
                              "where it lies", cup=cup[0], egg=[round(ex, 4), round(ey, 4)],
                              gaps_mm=[mm(g0), mm(g1), mm(g2)])
            ok, r, code = _run(robo, arm, tail[2:k - 1])
            if not ok:
                return _reply(False, start, r, code, "the turn in front of the cup was refused", egg=[e["x"], e["y"]])
            g = g3 = _gap(robo, arm)
            if g is not None and g < EMPTY_GAP:
                robo.gripper(arm, 1.0)
                return _reply(False, start, r, "dropped", "the egg left the fingers while the hand turned level: "
                              "look where it lies", cup=cup[0], egg=[round(ex, 4), round(ey, 4)],
                              gaps_mm=[mm(g0), mm(g1), mm(g2), mm(g3)])
        lev, rel, ahead = info["lev"], info["rel"], info["ahead"]
        part = _opening(max(w_egg, _WAIST) + _PAD_OPEN)

        def lower(dx, dy):
            _go(robo, arm, [rel[0] + dx, rel[1] + dy, rel[2]], lev, SLOW, True)
            arms, _st = _status(robo)
            return float(arms[arm]["tcp"]["xyz"][2]) if arms else rel[2]

        def hop(x0, y0, x1, y1):
            _go(robo, arm, [x0, y0, rel[2] + _RETRY_UP], lev, SLOW, True)
            _go(robo, arm, [x1, y1, rel[2] + _RETRY_UP], lev, SLOW, True)

        best, zb = (0.0, 0.0), lower(0.0, 0.0)
        for dx, dy in ((_SHIFT * ahead[0], _SHIFT * ahead[1]), (-1.25 * _SHIFT * ahead[1], 1.25 * _SHIFT * ahead[0])):
            if zb <= rel[2] + _SHORT:
                break
            hop(rel[0] + best[0], rel[1] + best[1], rel[0] + dx, rel[1] + dy)
            z = lower(dx, dy)
            if z < zb - 0.002:
                best, zb = (dx, dy), z
            elif z > zb + 0.002:
                hop(rel[0] + dx, rel[1] + dy, rel[0] + best[0], rel[1] + best[1])
                zb = lower(*best)
            else:
                best, zb = (dx, dy), z
        g = _gap(robo, arm)
        slid = bool(g is not None and g < EMPTY_GAP)
        stuck = 0
        if not slid:
            robo.gripper(arm, part)
            for again in range(0 if zb <= rel[2] + 0.002 else 2):
                robo.gripper(arm, 0.0)
                g = _gap(robo, arm)
                if g is None or g < EMPTY_GAP:
                    break
                stuck += 1
                x0, y0 = rel[0] + best[0], rel[1] + best[1]
                best = (best[0] + _SHIFT * ahead[0], best[1] + _SHIFT * ahead[1])
                _go(robo, arm, [x0, y0, rel[2] + 0.02], lev, SLOW, True)
                zb = lower(*best)
                robo.gripper(arm, part)
            robo.gripper(arm, part)
        r = _go(robo, arm, [rel[0] + best[0], rel[1] + best[1], rel[2] + _UP], lev, EMPTY, True)
        ok, r, code = _run(robo, arm, tail[k + 2:])
        if not ok:
            return _reply(False, start, r, code, "the move back from the cup was refused", egg=[e["x"], e["y"]])
        seated = _seated(robo, cup, base, e)
        taken.append([round(e["x"], 4), round(e["y"], 4)])
        return _reply(True, start, r, cup=cup[0], egg=[round(ex, 4), round(ey, 4)], yaw=round(yaw, 1),
                      tip=info["tip"], release=info["release"], seated=seated, rim=bool(seated is False), slid=slid,
                      short_mm=round(1000 * (zb - rel[2]), 1), stuck=stuck, turn_first=bool(info.get("turn_first")),
                      gaps_mm=[mm(g0), mm(g1), mm(g2), mm(g3)], w_mm=mm(w_egg))
    return _reply(False, start, st, "no_plan", "no grasp and carry to this cup works for the eggs measured; "
                  "survey(robo) again or try another cup")
