import numpy as np

from tools.arrange_largest_number_random._digit import (AGREE_DEG, AGREE_M, EMPTY, FAR, MIDDLE, NOTHING, OFF_PAD,
                                                        OFF_TURN, TABLE_Z, UNSURE, _again, _chain, _code, _ended, _find,
                                                        _head_pixel, _joints, _legs, _measured, _need, _opening, _other,
                                                        _plan, _point, _res, _route, _spots, _thing, _try)


def place_digit(robo, digit, pad, turn=None, spot=None, others=None):
    """Lay one digit flat on the centre of its pad, upright (top of the glyph toward the far side of the table), and
    leave that hand open a few cm above it. One call does the whole move, a hand-over between the hands included. The
    arms do not go home: call robo.home() once, after the last digit.

    digit, pad: their robo.locate results (or replies) with the head pixel of the instance (hint=), e.g.
    locate("purple number", hint=[u, v]) and locate("wooden pad", hint=[u, v]); needs_second_view results are fine:
    the tool measures again, also with the wrist camera when the hand is over the digit and over the pad (a second
    measurement replaces the first only within 2 cm). turn: the digit's turn in degrees as it lies, positive when the
    top of its glyph leans left (counter-clockwise seen from above), e.g. from look_digit; by default it is read from
    the digit's outline, and again from over it. spot: [x, y] on free table between the arms where a hand-over sets
    the digit down; by default between the arms about 10 cm nearer the robot than the pad, clear of the digits in
    others. others: the locate results (or [x, y]) of the digits not placed yet.

    What it does: robo's planner (no steps) first checks the whole move. The hand on the pad's side of the table (the
    middle pad of five: the hand on the digit's side) takes the digit when it lies on that half or a little past the
    middle; else the other hand sets it down upright at spot and the pad's hand takes it on from there; only when
    neither works the other hand carries it across alone. A hand in the way first moves up and aside. The hand comes
    over the digit (speed 2), measures it again with its wrist camera, goes down, grips it across its narrow side with
    the wrist turned like the digit, lifts it 5 cm, carries it low over the pad turning it upright (speed 1.5),
    measures the pad again, lowers it (speed 1), opens fully and rises 5 cm. Then the digit is located again on the
    pad (free): not found there, ok False unseen; more than 1.2 cm off the pad's centre or more than 15 degrees
    from upright, it is gripped and laid down once more when the steps allow. About 50-80 steps, 105-155 with a
    hand-over. Nothing moves when the steps
    left would not cover the move and robo.home() after it.

    Returns a robo-style dict. result: arm (the hand that laid it on the pad), how ("direct", "relay" or "across"),
    relay (the hand-over spot, or None), tilt, turn (the digit's turn it was gripped with, deg), offset_m (its
    distance from the pad's centre, located again at the end; None when not measured), turn_after (its turn on the
    pad, deg; None when not measured), again (laid down a second time), aside (moves of a hand out of the way),
    steps, ended. ok False: error {code, message}; codes: bad_args (nothing moved), unsure_turn (neither its outline
    nor the view from over it tells its turn for sure: the hand waits open over the digit; look_digit, then call again
    with turn), no_route (no hand and no hand-over works from here; nothing moved, or after a hand-over the digit lies
    at relay), missed (the fingers closed on nothing: the hand opened and rose; locate the digit again and call
    again), short_steps (too few steps left; nothing moved: robo.home() now), unseen (after letting go the digit
    was not found on its pad: look; off it, locate it where it lies and call again), refused (a move was refused;
    result phase says where; the digit is in the hand from "lift" to "place"), episode_ended.
    """
    d_res, p_res = _res(digit), _res(pad)
    if not d_res.get("ok"):
        d_res = _again(robo, d_res) or d_res
    if not p_res.get("ok"):
        p_res = _again(robo, p_res) or p_res
    d, p = _thing(d_res), _thing(p_res)
    at = _point(spot) if spot is not None else None
    try:
        given = None if turn is None else float(turn)
    except (TypeError, ValueError):
        given = None
    if d is None or p is None or (spot is not None and at is None) or (turn is not None and given is None):
        return {"ok": False, "fn": "place_digit", "result": {}, "error": {"code": "bad_args", "message":
                "pass the digit's and the pad's locate results (with their hint pixels); turn: degrees; spot: [x, y]"}}
    rest = []
    for o in others or []:
        xy = _point(o)
        if xy is not None and np.linalg.norm(xy - d["xy"]) > AGREE_M:
            rest.append((xy, (_thing(_res(o)) or {}).get("length") if isinstance(o, dict) else None))
    st = robo.status()
    start = st.get("steps_used") or 0
    reply = st
    angle = given if given is not None else d["turn"]
    pad_at = {"xy": p["xy"], "top": p["top"]}
    out = {"arm": None, "how": None, "relay": None, "tilt": None, "turn": None if angle is None else round(angle, 1),
           "offset_m": None, "turn_after": None, "again": False, "aside": 0, "steps": 0, "ended": False,
           "phase": "plan"}

    def done(ok=True, code=None, message=""):
        out["steps"] = (reply.get("steps_used") or start) - start
        error = None if ok else {"code": code, "message": message}
        return {"ok": ok, "fn": "place_digit", "result": out, "error": error,
                "steps_used": reply.get("steps_used"), "steps_left": reply.get("steps_left")}

    def joints():
        return _joints(robo.status())

    def go(phase, call, *args, **kw):
        nonlocal reply
        out["phase"] = phase
        reply = call(*args, **kw)
        if _ended(reply):
            out["ended"] = True
            return "ended"
        return None if reply.get("ok") else "refused"

    def stop(what):
        if what == "ended":
            return done()
        why = (reply.get("error") or {}).get("message", "")
        return done(False, _code(reply) or "refused", f"{out['phase']}: {why}")

    def move(arm, leg):
        name, xyz, rpy, line, speed = leg
        return go(name, robo.move, arm, xyz=[float(v) for v in xyz], rpy=[float(v) for v in rpy], speed=speed,
                  **({"path": "line"} if line else {}))

    def carry(plan, src, dst, look=None, at_pad=None, first=False):
        nonlocal angle
        arm, tilt, legs = plan["arm"], plan["tilt"], plan["legs"]
        other = _other(arm)
        if plan["aside"] is not None:
            out["aside"] += 1
            a = plan["aside"]
            r = go("aside", robo.move, other, xyz=a[0], rpy=a[1], speed=EMPTY)
            if r:
                return stop(r)
        want = _opening(d["width"])
        r = None
        if float(_res(robo.status())["arms"][arm].get("gripper") or 0.0) < want - 0.02:
            r = go("open", robo.gripper, arm, want)
        r = r or move(arm, legs[0])
        if r:
            return stop(r)
        if look is not None:
            new = _again(robo, look)
            n = _thing(new) if new else None
            free = not first or given is None
            twist = None if first and angle is None else src[3]
            if n is not None and _measured(new) and np.linalg.norm(n["xy"] - src[0]) <= AGREE_M:
                if free and n["turn"] is not None and (twist is None or abs(n["turn"] - twist) < AGREE_DEG):
                    twist = n["turn"]
                src = (n["xy"], src[1], n["top"], src[3])
            if first:
                angle = twist
                if given is None and (angle is None or abs(angle) > UNSURE):
                    return done(False, "unsure_turn", "its turn is not sure (an outline about square, or a digit "
                                "turned near an eighth of a turn): the hand waits open over it; look_digit, then call "
                                "again with turn")
                out["turn"] = round(angle, 1)
            src = (src[0], src[1], src[2], src[3] if twist is None else twist)
            new_legs = _legs(src, dst, tilt)
            q = joints()
            if _chain(arm, q[arm], q[other], new_legs[1:])[0] is not None:
                legs = new_legs
            else:
                again, why = _route(q, arm, src, dst)
                if again is None:
                    return done(False, "no_route", f"over the digit, no grip as measured now: {why['leg']}: "
                                f"{why['message']}")
                legs = again["legs"]
                out["tilt"] = again["tilt"]
                r = move(arm, legs[0])
                if r:
                    return stop(r)
        r = move(arm, legs[1]) or go("grip", robo.gripper, arm, 0.0)
        if r:
            return stop(r)
        if float(_res(robo.status())["arms"][arm]["gap"]) < NOTHING:
            r = go("missed", robo.gripper, arm, 1.0) or move(arm, legs[2])
            if r == "ended":
                return done()
            return done(False, "missed", "the fingers closed on nothing; the hand opened and rose: locate the digit "
                        "again where it lies and call again")
        r = move(arm, legs[2]) or move(arm, legs[3])
        if r:
            return stop(r)
        if at_pad is not None:
            new = _again(robo, at_pad)
            n = _thing(new) if new else None
            if n is not None and _measured(new) and np.linalg.norm(n["xy"] - dst[0]) <= AGREE_M:
                pad_at.update(xy=n["xy"], top=n["top"])
                new_legs = _legs(src, (n["xy"], n["top"]), tilt)
                q = joints()
                if _chain(arm, q[arm], q[other], new_legs[4:])[0] is not None:
                    legs = legs[:4] + new_legs[4:]
        r = move(arm, legs[4]) or go("release", robo.gripper, arm, 1.0) or move(arm, legs[5])
        return stop(r) if r else None

    def on_pad():
        top = pad_at["top"] + (d["top"] - TABLE_Z)
        now = _find(robo, d_res.get("text"), _head_pixel(float(pad_at["xy"][0]), float(pad_at["xy"][1]), top))
        n = _thing(now) if now else None
        if n is None or not _measured(now):
            return None
        out["offset_m"] = round(float(np.linalg.norm(n["xy"] - pad_at["xy"])), 4)
        out["turn_after"] = None if n["turn"] is None else round(n["turn"], 1)
        return n

    side = "left" if d["xy"][0] < 0 else "right"
    pad_arm = side if abs(p["xy"][0]) < MIDDLE else ("left" if p["xy"][0] < 0 else "right")
    spots = [at] if at is not None else _spots(p["xy"], rest, d["length"])
    on = p["length"] > 0 and np.linalg.norm(d["xy"] - p["xy"]) < p["length"] / 2
    src = (d["xy"], p["top"] if on else TABLE_Z, d["top"], angle if angle is not None else 0.0)
    q = joints()
    plan, why = _plan(q, src, (p["xy"], p["top"]), pad_arm, spots)
    if plan is None:
        return done(False, "no_route", f"no hand and no hand-over: {why['leg']}: {why['message']}" if why else
                    "no hand and no hand-over")
    need = _need(q, plan["parts"])
    left = st.get("steps_left")
    if left is not None and left < need:
        return done(False, "short_steps", f"{left} steps left, this digit needs about {need} with robo.home() "
                    "after it; nothing moved: robo.home() now")
    first = plan["parts"][0]
    out.update(how=plan["how"], arm=first["arm"], tilt=first["tilt"])
    if plan["how"] != "relay":
        err = carry(first, src, (p["xy"], p["top"]), look=d_res, at_pad=p_res, first=True)
        if err:
            return err
    else:
        s = plan["spot"]
        out["relay"] = [round(float(v), 3) for v in s]
        err = carry(first, src, (s, TABLE_Z), look=d_res, first=True)
        if err:
            return err
        uv = _head_pixel(float(s[0]), float(s[1]), d["top"])
        here = _find(robo, d_res.get("text"), uv)
        h = _thing(here) if here else None
        mid = (s, TABLE_Z, d["top"], 0.0)
        if h is not None and _measured(here) and np.linalg.norm(h["xy"] - s) <= AGREE_M:
            twist = h["turn"] if h["turn"] is not None and abs(h["turn"]) < AGREE_DEG else 0.0
            mid = (h["xy"], TABLE_Z, h["top"], twist)
        take, why = _try(joints(), plan["parts"][1]["arm"], mid, (pad_at["xy"], pad_at["top"]))
        if take is None:
            return done(False, "no_route", f"the digit lies at relay; the pad's hand cannot take it on from here: "
                        f"{why['leg']}: {why['message']}")
        out.update(arm=take["arm"], tilt=take["tilt"])
        look = {"text": d_res.get("text"), "candidates": [{"index": 0, "uv": uv}], "chosen": 0} if uv else None
        err = carry(take, mid, (p["xy"], p["top"]), look=look, at_pad=p_res)
        if err:
            return err

    n = on_pad()
    if n is None or out["offset_m"] >= FAR:
        return done(False, "unseen", "after letting go the digit was not found on its pad (it may have slipped from "
                    "the fingers on the way): look at the head image; if it is not on its pad, locate it where it "
                    "lies and call again with the same pad")
    if out["offset_m"] > OFF_PAD or (n["turn"] is not None and abs(n["turn"]) > OFF_TURN):
        again_src = (n["xy"], pad_at["top"], n["top"], n["turn"] if n["turn"] is not None else 0.0)
        q = joints()
        again, _ = _try(q, out["arm"], again_src, (pad_at["xy"], pad_at["top"]))
        left = reply.get("steps_left")
        if again is not None and (left is None or left >= _need(q, [again])):
            out["again"] = True
            err = carry(again, again_src, (pad_at["xy"], pad_at["top"]))
            if err:
                return err
            on_pad()
    return done()
