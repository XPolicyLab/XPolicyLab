import math

import numpy as np

from robo import kinematics as kin

from tools.classify_objects._common import (BASE_X, CLEAR, DOWN, EMPTY, EMPTY_GAP, HELD, TABLE_Z, _basket, _chain,
                                            _code, _finger, _grips, _head_pixel, _obj, _res, _reply, _rpy, _status)

_SLOTS = {"outer": (0.0, 0.33, -0.33), "outer_long": (0.0, 0.12, -0.12),
          "middle": (-0.33, -0.12, -0.45), "middle_long": (-0.12, -0.04, -0.2)}
_DROP_TILTS = (30.0, 20.0, 45.0)
_FRONT = 0.04
_RIM = 0.01
_FLOOR = 0.03


def _drop_spot(arm, basket, k, long):
    bx, by, rim, L, W = _basket(basket)
    middle = abs(bx) < 0.5 * BASE_X
    key = ("middle" if middle else "outer") + ("_long" if long else "")
    side = -1.0 if arm == "left" else 1.0
    f = _SLOTS[key][int(k) % 3]
    dx = -f * L * side
    return [bx + dx, by], rim, L, W


def _crowded(x, y, width, yaw, others):
    u = (math.cos(math.radians(yaw)), math.sin(math.radians(yaw)))
    for o in others:
        ox, oy, _, _, ol, ow, _ = _obj(o)
        r = 0.5 * min(ol or 0.03, ow or 0.03)
        for s in (-1.0, 1.0):
            px, py = x + s * (0.5 * width + 0.02) * u[0], y + s * (0.5 * width + 0.02) * u[1]
            if math.hypot(px - ox, py - oy) < r + 0.01:
                return True
    return False


def sort_object(robo, arm, obj, to, k=0, long=None, text=None, hint=None, others=()):
    """Move one object with `arm` into a basket, or set it down on the table for the other arm. ~55-80 steps.

    arm: "left" or "right". obj: the object's locate result (center_xyz, top_z, bottom_z or height_m,
    length_m, width_m, grasp_yaw are used), or a previous call's result["set_down"]. to: the target basket's
    locate result (drop it into the basket), or [x, y] (set it down on the table there: a hand-over spot).
    k: how many objects you already put into that basket (the drop spot moves along the basket with k, so
    objects do not land on each other). long: True for pens and toy cars: turned to lie along the basket's
    length, near its middle; None: True when length_m >= 0.12. text: the words that found the object
    (with hint, a head-image pixel on it; without hint the pixel of its last known place is used): it is
    located again first (free) and that reading is used when it lies within 4 cm. others: locate results of
    the objects still on the table (a set-down carry clears their tops; finger pads avoid them).

    Before anything moves, robo's planner checks the whole chain for every candidate grasp (fingers across
    the narrow side, from straight above or tipped 20/35 deg toward the baskets; yaw or yaw + 180, a quarter
    turn too for round or square objects) and every drop orientation (fingertips tipped 20-45 deg toward the
    basket; long objects with the fingers closing along y, so they lie along x), and runs the one with the
    fewest steps: empty-handed moves at speed 2, the last few cm down at 1, holding the object at 1.5.
    Into a basket: above the object, straight down, close, check the gap, straight up to the carry height
    (its bottom 3 cm over the rim), first in front of the basket when a straight carry would come in over
    another basket, over the drop spot, straight down until the fingertips are level with the rim (so the
    object falls only the basket's depth), open, straight back up.
    The open hand stays there (fingertips above the rim). Onto the table: carried over the spot, lowered
    until it nearly rests, opened, the hand 7 cm up.

    Returns result: steps, arm, grasp {tilt, yaw, xyz}, drop {xy, z, tilt, yaw} or set_down (the object's
    dict at its new place, for a later call with the other arm), relocated (True when the new reading was
    used), carry_z. ok False with error: bad_args (nothing moved), no_plan (no grasp and carry robo would
    accept: nothing moved; the object may be out of this arm's reach), missed (the fingers closed on
    nothing: open again, up above the object; locate it again before retrying), dropped (the object fell
    during the lift or carry: look where it lies), move_failed (a planned move was refused: see leg; the
    object may still be held).
    """
    if arm not in ("left", "right"):
        return {"ok": False, "result": {}, "error": {"code": "bad_args", "message": "arm must be 'left' or 'right'"}}
    other = "right" if arm == "left" else "left"
    arms, st = _status(robo)
    if arms is None:
        return {"ok": False, "result": {}, "error": {"code": "status_failed", "message": "robo.status() failed"}}
    start_left = st.get("steps_left")
    try:
        x, y, top, bottom, length, width, g = _obj(obj)
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        return _reply(False, start_left, st, "bad_args", f"cannot read obj: {exc}; nothing moved")
    others = [o for o in (others or ()) if _res(o) is not _res(obj)]

    relocated = False
    if text:
        h = hint or _head_pixel(x, y, 0.5 * (top + bottom))
        kw = {"hint": [int(v) for v in h]} if h else {}
        r = _res(robo.locate(text, **kw)) or {}
        if r.get("ok") and r.get("center_xyz") is not None:
            try:
                nx, ny, ntop, nbottom, nl, nw, ng = _obj(r)
                if math.hypot(nx - x, ny - y) <= 0.04:
                    x, y, top, bottom, length, width, g = nx, ny, ntop, nbottom, nl, nw, ng
                    relocated = True
            except (KeyError, TypeError, ValueError, IndexError):
                pass
    if long is None:
        long = length >= 0.12

    set_down = not isinstance(to, dict)
    try:
        if set_down:
            spot = [float(to[0]), float(to[1])]
        else:
            spot, rim, L, W = _drop_spot(arm, to, k, long)
            bx, by = _basket(to)[:2]
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        return _reply(False, start_left, st, "bad_args", f"cannot read to: {exc}; nothing moved")

    qa, qo = np.asarray(arms[arm]["joints"], float), np.asarray(arms[other]["joints"], float)
    open_f = kin.FINGER_MAX
    held_f = _finger(width or 0.03)
    other_f = kin.FINGER_MAX
    grips = _grips(x, y, top, bottom, length, width, g)
    hang = max(0.0, grips[0][3][2] - bottom)
    tops = [_obj(o)[2] for o in others]

    if set_down:
        zc = max([TABLE_Z] + tops) + CLEAR + hang
    else:
        zc = rim + CLEAR + hang + 0.01
    found = []
    for tilt, yaw, rpy, grasp, start in grips:
        zc_g = max(zc, grasp[2] + 0.06)
        legs = [(start, rpy, EMPTY, False, open_f), (grasp, rpy, DOWN, True, open_f),
                ([grasp[0], grasp[1], zc_g], rpy, HELD, True, held_f)]
        r = _chain(arm, qa, qo, legs, other_f)
        if r is None:
            continue
        penalty = 20 if _crowded(x, y, width, yaw, others) else 0
        found.append((r[1] + penalty + int(tilt) // 5, tilt, yaw, rpy, grasp, start, zc_g, r[0], r[1]))
    if not found:
        return _reply(False, start_left, st, "no_plan", "no grasp of this object the planner accepts for the "
                      f"{arm} arm (out of its reach?); nothing moved", arm=arm, xy=[round(x, 4), round(y, 4)])
    found.sort(key=lambda f: f[0])

    best = None
    for cost, tilt, yaw, rpy, grasp, start, zc_g, q_up, n_up in found[:4]:
        if set_down:
            above = [spot[0], spot[1], zc_g]
            down = [spot[0], spot[1], grasp[2] + 0.004]
            r = _chain(arm, q_up, qo, [(above, rpy, HELD, False, held_f), (down, rpy, DOWN, True, held_f)], other_f)
            if r is not None:
                tot = n_up + r[1]
                if best is None or tot < best[0]:
                    best = (tot, (tilt, yaw, rpy, grasp, start, zc_g), {"above": above, "down": down, "rpy": rpy})
            continue
        yaws = (90.0, -90.0) if long else (90.0, -90.0, 0.0, 180.0)
        low = [spot[0], spot[1], max(rim + _RIM, TABLE_Z + _FLOOR + grasp[2] - bottom)]
        if low[2] > zc_g - 0.01:
            low = None
        for dt in _DROP_TILTS:
            for dy in yaws:
                drpy = _rpy(dt, dy)
                drop = [spot[0], spot[1], zc_g]
                legs = []
                via = None
                front = by - 0.5 * W
                t = 1.0 if spot[1] <= y else max(0.0, min(1.0, (front - y) / (spot[1] - y)))
                if abs(x + t * (spot[0] - x) - bx) > 0.5 * L:
                    via = [spot[0], front - _FRONT, zc_g]
                    legs.append((via, drpy, HELD, False, held_f))
                legs.append((drop, drpy, HELD, via is not None, held_f))
                r = _chain(arm, q_up, qo, legs, other_f)
                if r is None and via is not None:
                    via = None
                    r = _chain(arm, q_up, qo, [(drop, drpy, HELD, False, held_f)], other_f)
                if r is None:
                    continue
                r2 = None if low is None else _chain(arm, r[0], qo, [(low, drpy, HELD, True, held_f),
                                                                     (drop, drpy, EMPTY, True, open_f)], other_f)
                tot = n_up + r[1] + (r2[1] if r2 else 0)
                if best is None or tot < best[0]:
                    best = (tot, (tilt, yaw, rpy, grasp, start, zc_g),
                            {"via": via, "drop": drop, "low": low if r2 else None, "rpy": drpy, "tilt": dt, "yaw": dy})
            if best is not None and best[2].get("tilt") == dt:
                break
    if best is None:
        return _reply(False, start_left, st, "no_plan", "the object can be grasped but not carried to "
                      + ("the spot" if set_down else "the basket") + f" by the {arm} arm; nothing moved", arm=arm)
    planned, (tilt, yaw, rpy, grasp, start, zc_g), carry = best
    out = {"arm": arm, "grasp": {"tilt": tilt, "yaw": round(yaw, 1), "xyz": [round(v, 4) for v in grasp]},
           "carry_z": round(zc_g, 4), "relocated": relocated, "planned_steps": planned}

    def move(xyz, rpy_, speed, line):
        return robo.move(arm, xyz=[round(float(v), 4) for v in xyz], rpy=rpy_, speed=speed,
                         path="line" if line else "auto")

    if (arms[arm].get("gripper") or 0) < 0.9:
        robo.gripper(arm, 1)
    r = move(start, rpy, EMPTY, False)
    if not r.get("ok"):
        return _reply(False, start_left, r, "move_failed", f"start above the object refused: {_code(r)}", leg="start",
                      **out)
    r = move(grasp, rpy, DOWN, True)
    if not r.get("ok"):
        return _reply(False, start_left, r, "move_failed", f"down to the object refused: {_code(r)}", leg="down", **out)
    robo.gripper(arm, 0)
    a, r = _status(robo)
    if a is None or (a[arm].get("gap") or 0.0) < EMPTY_GAP:
        robo.gripper(arm, 1)
        r = move(start, rpy, EMPTY, True)
        return _reply(False, start_left, r, "missed", "the fingers closed on nothing; open again above the object",
                      **out)
    r = move([grasp[0], grasp[1], zc_g], rpy, HELD, True)
    if not r.get("ok"):
        return _reply(False, start_left, r, "move_failed", f"lift refused: {_code(r)}; the object is held", leg="lift",
                      **out)
    a, _ = _status(robo)
    if a is not None and (a[arm].get("gap") or 0.0) < EMPTY_GAP:
        robo.gripper(arm, 1)
        return _reply(False, start_left, r, "dropped", "the object fell during the lift", **out)

    if set_down:
        r = move(carry["above"], rpy, HELD, False)
        if r.get("ok"):
            r = move(carry["down"], rpy, DOWN, True)
        if not r.get("ok"):
            return _reply(False, start_left, r, "move_failed", f"set-down refused: {_code(r)}; the object is held",
                          leg="set_down", **out)
        robo.gripper(arm, 1)
        r = move([carry["down"][0], carry["down"][1], carry["down"][2] + 0.07], rpy, EMPTY, True)
        placed = dict(_res(obj) if isinstance(_res(obj), dict) else {})
        placed.update(center_xyz=[round(carry["down"][0], 4), round(carry["down"][1], 4), round(0.5 * (top + bottom), 4)],
                      top_z=round(top, 4), bottom_z=round(bottom, 4), length_m=length, width_m=width,
                      grasp_yaw=round(yaw, 1))
        placed.pop("candidates", None)
        out["set_down"] = placed
        return _reply(True, start_left, r, **out)

    if carry["via"] is not None:
        r = move(carry["via"], carry["rpy"], HELD, False)
        if r.get("ok"):
            r = move(carry["drop"], carry["rpy"], HELD, True)
    else:
        r = move(carry["drop"], carry["rpy"], HELD, False)
    if not r.get("ok"):
        return _reply(False, start_left, r, "move_failed", f"carry refused: {_code(r)}; the object is held",
                      leg="carry", **out)
    lowered = carry["low"] is not None and bool(move(carry["low"], carry["rpy"], HELD, True).get("ok"))
    a, _ = _status(robo)
    held = a is None or (a[arm].get("gap") or 0.0) >= EMPTY_GAP
    r = robo.gripper(arm, 1)
    if lowered:
        r = move(carry["drop"], carry["rpy"], EMPTY, True)
    out["drop"] = {"xy": [round(v, 4) for v in carry["drop"][:2]],
                   "z": round((carry["low"] if lowered else carry["drop"])[2], 4),
                   "tilt": carry["tilt"], "yaw": carry["yaw"]}
    if not held:
        return _reply(False, start_left, r, "dropped", "the object fell during the carry: look where it lies", **out)
    return _reply(True, start_left, r, **out)
