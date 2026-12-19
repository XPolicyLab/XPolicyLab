import math

import numpy as np

from robo import kinematics as kin

from tools.put_bottles_into_dustbin._common import (CLEAR, CLOSE_STEPS, DOWN, EMPTY, EMPTY_GAP, HELD, HOVER, LAG,
                                                    OPEN_STEPS, PARK, RESERVE, SPOT_ROOM, SPOTS, TABLE_Z, _approach,
                                                    _bin, _bottle, _chain, _code, _finger_on, _grips, _head_pixel,
                                                    _heading, _keep_rpy, _over_path, _reply, _res, _status, _tcp,
                                                    _wrap)

_RISE = 0.07


def _dest_legs(arm, b, rpy, below, lift, dest, others):
    held_f, open_f = _finger_on(b), kin.FINGER_MAX
    roll, _, yaw = rpy
    out = []
    if dest[0] == "bin":
        _, bx, by, btop = dest
        z = max(btop, TABLE_Z) + CLEAR + below
        h = _heading(arm, bx, by)
        if b["standing"]:
            rpys = [rpy, [roll, 0.0, _wrap(h)], [90.0, 0.0, _wrap(h)], [70.0, 0.0, _wrap(h)]]
        else:
            rpys = [rpy, [roll, 0.0, _wrap(yaw + 90.0)], [roll, 0.0, _wrap(yaw - 90.0)], [0.0, 0.0, yaw],
                    [45.0, 0.0, yaw]]
        zmin = min(lift[2], z) - 0.02
        for r in rpys:
            out.append(([("move", [bx, by, z], r, HELD, False, held_f, zmin), ("grip", 1),
                         ("move", [bx, by, z + _RISE], r, EMPTY, True, open_f, None)], None))
        return out
    _, sx, sy = dest
    over = _over_path(others, lift, [sx, sy])
    zc = max(lift[2], (over if over is not None else TABLE_Z) + CLEAR + below)
    zs = TABLE_Z + 0.005 + below
    zup = (TABLE_Z + b["h"] + HOVER) if b["standing"] else zs + _RISE
    if b["standing"]:
        rpys = [(rpy, 0.0), ([roll, 0.0, _wrap(_heading(arm, sx, sy))], 0.0)]
    else:
        rpys = [(rpy, 0.0), ([roll, 0.0, _wrap(yaw + 90.0)], 90.0), ([roll, 0.0, _wrap(yaw - 90.0)], -90.0)]
    for r, turn in rpys:
        legs = [("move", [sx, sy, zc], r, HELD, False, held_f, min(lift[2], zc) - 0.02),
                ("move", [sx, sy, zs], r, DOWN, True, held_f, None), ("grip", 1),
                ("move", [sx, sy, zup], r, EMPTY, True, open_f, None),
                ("move", PARK[arm][0], PARK[arm][1], EMPTY, False, open_f, None)]
        placed = dict(b, x=sx, y=sy, bottom=TABLE_Z, top=TABLE_Z + b["h"], axis=_wrap(b["axis"] + turn))
        out.append((legs, placed))
    return out


def _cost(arm, q, q_other, plan):
    steps, moves = 0, 0
    for s in plan:
        if s[0] == "grip":
            steps += CLOSE_STEPS if s[1] == 0 else OPEN_STEPS
            continue
        r = _chain(arm, q, q_other, [s[1:]])
        if r is None:
            return None
        q, n, _ = r
        steps += n
        moves += 1
    return q, steps, moves


def _plan_take(arm, q, q_other, b, others, dest, n_grips=4):
    cur = _tcp(arm, q)
    cur_rpy = _keep_rpy(arm, q)
    if dest[0] == "bin":
        over = _over_path(others, [b["x"], b["y"]], dest[1:3])
        floor = max(TABLE_Z, dest[3], over if over is not None else TABLE_Z)
    else:
        over = _over_path(others, [b["x"], b["y"]], dest[1:3])
        floor = max(TABLE_Z, over if over is not None else TABLE_Z)
    grasps = []
    for rpy, grasp, start in _grips(arm, b):
        below = grasp[2] - b["bottom"]
        lift = [grasp[0], grasp[1], max(floor + CLEAR + below, grasp[2] + 0.03)]
        head = [("move",) + leg for leg in _approach(cur, cur_rpy, start, rpy, others)]
        head += [("look",), ("move", grasp, rpy, DOWN, True, kin.FINGER_MAX, None), ("grip", 0),
                 ("move", lift, rpy, HELD, True, _finger_on(b), None)]
        r = _cost(arm, q, q_other, [s for s in head if s[0] != "look"])
        if r is not None:
            grasps.append((r[1], r, head, rpy, grasp, start, lift, below))
    grasps.sort(key=lambda g: g[0])
    best = None
    for _, (q_up, n_up, m_up), head, rpy, grasp, start, lift, below in grasps[:n_grips]:
        for tail, placed in _dest_legs(arm, b, rpy, below, lift, dest, others):
            r = _cost(arm, q_up, q_other, tail)
            if r is None:
                continue
            steps, moves = n_up + r[1], m_up + r[2]
            if best is None or steps < best["steps"]:
                best = {"plan": head + tail, "steps": steps, "moves": moves, "q_end": r[0], "placed": placed,
                        "grip": {"rpy": rpy, "xyz": [round(v, 4) for v in grasp], "start": start, "grasp": grasp,
                                 "lift": lift, "below": below}}
    return best


def _relocate(robo, text, b, hint=None, near=0.04):
    if not text:
        return b, False
    h = hint or _head_pixel(b["x"], b["y"], 0.5 * (b["top"] + b["bottom"]))
    kw = {"hint": [int(v) for v in h]} if h else {}
    r = _res(robo.locate(text, **kw)) or {}
    if not r.get("ok") or r.get("center_xyz") is None:
        return b, False
    try:
        nb = _bottle(r)
    except (KeyError, TypeError, ValueError, IndexError):
        return b, False
    if math.hypot(nb["x"] - b["x"], nb["y"] - b["y"]) > near or nb["standing"] != b["standing"]:
        return b, False
    return nb, True


def _run(robo, arm, take, b, text, log):
    r = None
    grasp0, lift0 = take["grip"]["grasp"], take["grip"]["lift"]
    grasp_xyz, lift = list(grasp0), list(lift0)
    rpy = take["grip"]["rpy"]
    for s in take["plan"]:
        if s[0] == "look":
            nb, used = _relocate(robo, text, b)
            arms, _ = _status(robo)
            tcp_z = ((arms or {}).get(arm, {}).get("tcp") or {}).get("xyz", [0, 0, 9])[2]
            if used and nb["top"] < tcp_z - 0.01:
                dz = grasp_xyz[2] - b["bottom"]
                b = nb
                grasp_xyz = [nb["x"], nb["y"], nb["bottom"] + dz] if nb["standing"] else [nb["x"], nb["y"], grasp_xyz[2]]
                lift = [nb["x"], nb["y"], lift[2]]
                log.append("look:new")
            else:
                log.append("look:kept")
            continue
        if s[0] == "grip":
            if s[1] == 0:
                robo.gripper(arm, 0)
                arms, r = _status(robo)
                if arms is None or (arms[arm].get("gap") or 0.0) < EMPTY_GAP:
                    robo.gripper(arm, 1)
                    st = take["grip"]["start"]
                    r = robo.move(arm, xyz=[round(grasp_xyz[0], 4), round(grasp_xyz[1], 4), round(st[2], 4)], rpy=rpy,
                                  speed=EMPTY, path="line")
                    return "missed", "the fingers closed on nothing; open again above the bottle", r, b
            else:
                arms, _ = _status(robo)
                held = arms is not None and (arms[arm].get("gap") or 0.0) >= EMPTY_GAP
                r = robo.gripper(arm, 1)
                if not held:
                    return "dropped", "the bottle fell before it was let go: look where it lies", r, b
            continue
        _, xyz, srpy, speed, line, _, _ = s
        down, up = xyz is grasp0, xyz is lift0
        xyz = grasp_xyz if down else (lift if up else xyz)
        r = robo.move(arm, xyz=[round(float(v), 4) for v in xyz], rpy=srpy, speed=speed,
                      path="line" if line else "auto")
        if not r.get("ok") and down and grasp_xyz != list(grasp0):
            grasp_xyz, lift = list(grasp0), list(lift0)
            r = robo.move(arm, xyz=[round(float(v), 4) for v in grasp_xyz], rpy=srpy, speed=speed, path="line")
        if not r.get("ok"):
            return "move_failed", f"a planned move was refused ({_code(r)})", r, b
        if up:
            arms, _ = _status(robo)
            if arms is not None and (arms[arm].get("gap") or 0.0) < EMPTY_GAP:
                robo.gripper(arm, 1)
                return "dropped", "the bottle slipped out on the lift: look where it lies", r, b
    return None, "", r, b


def _take(robo, arm, b, others, dest, text, log, retry=True):
    arms, st = _status(robo)
    o = "right" if arm == "left" else "left"
    q, qo = np.asarray(arms[arm]["joints"], float), np.asarray(arms[o]["joints"], float)
    if (arms[arm].get("gripper") or 0.0) < 0.9:
        robo.gripper(arm, 1)
    plan = _plan_take(arm, q, qo, b, others, dest)
    if plan is None:
        return "no_plan", f"no grasp and carry of this bottle the planner accepts for the {arm} hand", st, None, b
    log.append(f"{arm}:{plan['steps']}")
    code, msg, r, b = _run(robo, arm, plan, b, text, log)
    if code == "missed" and retry:
        b, _ = _relocate(robo, text, b, near=0.06)
        log.append("retry")
        return _take(robo, arm, b, others, dest, text, log, retry=False)
    return code, msg, r, plan, b


def bin_bottle(robo, bottle, bin, text=None, hint=None, others=(), arm=None):
    """Put one bottle into the dustbin. ~60-110 steps by the left hand, ~150-200 with a relay by the right hand.

    bottle: its locate result (center_xyz, top_z, bottom_z or height_m, length_m, width_m, yaw_deg are used;
    standing when it is taller than long). bin: the dustbin's locate result: measured in two views, or the
    needs_second_view result of the head camera alone (its approx_xy_range is used then; the opening is wide).
    text: the words that found the bottle (with hint, a head-image pixel on it; without, the pixel of its last
    known place): it is located again (free) before planning and once more from just above it, by the hand's
    own wrist camera, and a reading within 4 cm is used. others: locate results of the other bottles still on
    the table (the hands pass above them; a relay spot keeps 12 cm from them). arm: None (the left hand when it
    can take it all the way, else the right hand relays it), "left" or "right" (relay).

    Before anything moves robo's planner checks whole chains: from the hand where it is, above the bottle, straight
    down, close, a little up, over the dustbin's opening, open, straight up. A standing bottle is gripped halfway
    up by a level hand (or tipped 20/40 deg down) pointing from the arm's base toward it (or 20 deg either side),
    the open fingers coming straight down around it from just above its top; a lying one across its body, from
    straight above or tipped 20-45 deg along it. The cheapest chain the left hand can do is run. When the left
    hand cannot do one, the right hand takes it to a free relay spot in the front middle of the table, sets it
    down as it was (a standing bottle stays standing), goes back to its look pose, and the left hand takes it
    from there: the spot is the one with the fewest steps for both hands together. Empty-handed moves at speed 2,
    holding at 1.5, the last cm down at 1. After an empty grasp it opens, goes up, measures again and tries once
    more. It starts nothing it cannot finish while 35 steps stay for robo.home().

    Returns result: steps, arm ("left" or "right+left"), spot (relay), grasp {rpy, xyz}, planned_steps, log,
    next ("next bottle" or "robo.home()"). ok False with error: bad_args (nothing moved), no_plan (no hand can
    take it all the way: nothing moved; locate it again, it may have fallen or rolled), no_budget (not enough
    steps left for this bottle: call robo.home() now), missed (closed on nothing twice: the hand is open above
    it; locate it again and call again), dropped (it fell on the way: look where it lies, locate it, call
    again), move_failed (a planned move was refused: see the message; locate the bottle again and call again).
    """
    if arm not in (None, "left", "right"):
        return {"ok": False, "result": {}, "error": {"code": "bad_args", "message": "arm: None, 'left' or 'right'"}}
    arms, st = _status(robo)
    if arms is None:
        return {"ok": False, "result": {}, "error": {"code": "status_failed", "message": "robo.status() failed"}}
    start_left = st.get("steps_left")
    try:
        b = _bottle(bottle)
        bx, by, btop = _bin(bin)
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        return _reply(False, start_left, st, "bad_args", f"cannot read bottle or bin: {exc}; nothing moved")
    rest = []
    for o in others or ():
        try:
            if _res(o) is not _res(bottle):
                rest.append(_bottle(o))
        except (KeyError, TypeError, ValueError, IndexError):
            continue
    rest = [o for o in rest if math.hypot(o["x"] - b["x"], o["y"] - b["y"]) > 0.02]
    log = []
    b, used = _relocate(robo, text, b, hint)
    if used:
        log.append("located")
    dest_bin = ("bin", bx, by, btop)
    qL, qR = np.asarray(arms["left"]["joints"], float), np.asarray(arms["right"]["joints"], float)

    direct = None if arm == "right" else _plan_take("left", qL, qR, b, rest, dest_bin)
    relay = None
    if direct is None and arm != "left":
        cands = []
        for sx, sy in SPOTS:
            if any(math.hypot(o["x"] - sx, o["y"] - sy) < SPOT_ROOM for o in rest):
                continue
            pr = _plan_take("right", qR, qL, b, rest, ("spot", sx, sy), n_grips=3)
            if pr is None:
                continue
            cands.append((pr["steps"], [sx, sy], pr))
        cands.sort(key=lambda c: c[0])
        for n_right, spot, pr in cands:
            if relay is not None and n_right + 50 >= relay[0]:
                break
            pl = _plan_take("left", qL, pr["q_end"], pr["placed"], rest, dest_bin)
            if pl is None:
                continue
            tot = pr["steps"] + pl["steps"]
            if relay is None or tot < relay[0]:
                relay = (tot, spot, pr, pl)
    if direct is None and relay is None:
        return _reply(False, start_left, st, "no_plan", "no hand can take this bottle all the way (the left hand "
                      "to the dustbin, or the right hand to a relay spot and the left hand on); nothing moved",
                      xy=[round(b["x"], 4), round(b["y"], 4)], standing=b["standing"])
    if direct is not None:
        planned, need = direct["steps"], direct["steps"] + LAG * direct["moves"]
    else:
        planned = relay[0]
        need = relay[0] + LAG * (relay[2]["moves"] + relay[3]["moves"])
    if start_left is not None and start_left - RESERVE < need:
        return _reply(False, start_left, st, "no_budget", f"this bottle needs ~{need} steps and {start_left} are "
                      f"left ({RESERVE} kept for robo.home()): call robo.home() now", planned_steps=planned)

    out = {"planned_steps": planned, "log": log}
    if direct is not None:
        out["arm"] = "left"
        code, msg, r, plan, b = _take(robo, "left", b, rest, dest_bin, text, log)
    else:
        _, spot, pr, _ = relay
        out["arm"], out["spot"] = "right+left", spot
        code, msg, r, plan, b = _take(robo, "right", b, rest, ("spot", spot[0], spot[1]), text, log)
        if code is None:
            placed = plan["placed"]
            code, msg, r, plan, b = _take(robo, "left", placed, rest, dest_bin, text, log)
            if code is not None:
                msg += "; the bottle was relayed to the spot " + str(spot)
    if plan is not None:
        out["grasp"] = {"rpy": plan["grip"]["rpy"], "xyz": plan["grip"]["xyz"]}
    if code is not None:
        return _reply(False, start_left, r, code, msg, **out)
    left = r.get("steps_left") if isinstance(r, dict) else None
    out["next"] = "next bottle" if left is None or left - RESERVE >= 60 else "robo.home()"
    return _reply(True, start_left, r, **out)
