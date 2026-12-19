import numpy as np

from robo import motion
from tools.pour_liquid_into_cup_random._pour import (ARMS, EMPTY, HELD, HOLD, LOOK, SPARE, START, TABLE_Z, _bottle, _chosen,
                                              _code, _cup, _ended, _fail, _joints, _other, _plan_route, _res, _views)


def pour(robo, bottle, cup, handle=None, arm=None, over=None):
    """Pour the liquid of the bottle into the cup and turn the bottle upright again beside the cup, where the pour
    is judged. One pour per call.

    bottle, cup: their robo.locate replies or results from the start of the episode, before any arm moved, as they
    are, also when locate answered needs_second_view: the tool measures again what only the head camera saw (the
    bottle with the pouring hand raised so its wrist camera sees it, the cup with robo.look_at, ~30-40 steps each)
    and never grips or pours on a one-camera guess. handle: "left" (-x) or "right" (+x), the side of the cup its
    handle sticks out to in the head image, or None (no handle): the pour is made from the other side. arm: "left"
    or "right" to force one; by default the arm on the bottle's side first. over: the top_z of the highest object
    standing between the bottle and the cup (other bottles, cans, a kettle), or None: the bottle is carried with its
    bottom above it.

    What it does: plans the whole pour first with robo's own planner (no steps): the arm and the way (along the
    table from the side away from the handle, or across it). Grips the bottle's neck from behind, gripper
    horizontal (the wider shoulder below the fingers keeps it from sliding down), rises 2 cm slowly and checks the
    grip, lifts it until its bottom clears the rim, stands it beside the cup (its body 2 cm from the cup's outline);
    tips it, the mouth staying beside the cup until about 45 degrees and moving in over the cup by about 100, the
    body above the rim; past 90 degrees the mouth goes down to just above the rim and the bottle tips to 150 degrees;
    holds it there 60-120 steps, as many as the steps left allow; turns it upright by the same way back (the pour is
    judged when it passes upright). The episode ends by itself when the pour counts; then the tool returns at once
    with ended True. About 330-390 steps in all.

    Returns a robo-style dict. result: arm, turn (the gripper's yaw), side, ended, held (steps held at the steepest
    tip), remeasured / cup_remeasured, steps. ok True: poured and upright again (ended False: it did not count; the
    bottle is held upright beside the cup). ok False: error {code, message}. Codes: bad_args (locate the bottle and
    the cup first), needs_view (a second look did not measure the bottle or the cup in two views: nothing gripped;
    locate it again with its head pixel and call again), no_route (no arm can do the whole pour from here), missed
    (the fingers closed on nothing or the bottle slipped out: locate it again), refused (a move was refused; result
    phase says where; the bottle is in the hand from "rise" to "upright"), episode_ended.
    """
    if handle not in (None, "left", "right"):
        return _fail("bad_args", "handle: 'left', 'right' or None")
    rb, rc = _res(bottle) or {}, _res(cup) or {}
    bxy = rb.get("center_xyz") or rb.get("approx_xy")
    cxy = rc.get("center_xyz") or rc.get("approx_xy")
    if not bxy or not cxy or not rb.get("text") or not rc.get("text"):
        return _fail("bad_args", "pass the bottle's and the cup's locate replies as they are (with their text)")
    q, st = _joints(robo)
    if q is None:
        return _fail("status_failed", "robo.status() failed", st)
    start = st.get("steps_used") or 0
    arms = (arm,) if arm in ARMS else (("right", "left") if float(bxy[0]) > 0 else ("left", "right"))
    out = {"arm": None, "turn": None, "side": None, "ended": False, "held": 0, "phase": "measure", "steps": 0,
           "remeasured": False, "cup_remeasured": False}
    reply = st

    def done(ok=True, code=None, message=""):
        out["steps"] = (reply.get("steps_used") or start) - start
        if ok:
            return {"ok": True, "fn": "pour", "result": out, "error": None,
                    "steps_used": reply.get("steps_used"), "steps_left": reply.get("steps_left")}
        return _fail(code, message, reply, **out)

    def go(a, leg):
        nonlocal reply
        name, xyz, rpy, line, speed = leg
        out["phase"] = name
        reply = robo.move(a, xyz=[round(float(v), 4) for v in xyz], rpy=[round(float(v), 4) for v in rpy],
                          speed=speed, **({"path": "line"} if line else {}))
        if _ended(reply):
            out["ended"] = True
            return "ended"
        return None if reply.get("ok") else "refused"

    def stop(what):
        if what == "ended":
            return done(True)
        return done(False, _code(reply) or "refused", f"{out['phase']}: {(reply.get('error') or {}).get('message', '')}")

    def again(res):
        c = _chosen(res)
        return robo.locate(res["text"], hint=c.get("uv") if c else None)

    a0 = arms[0]
    b = _bottle(bottle) if _views(bottle) >= 2 else None
    if b is None:
        r = go(a0, ("look", LOOK[a0][0], LOOK[a0][1], False, EMPTY))
        if r:
            return stop(r)
        new = again(rb)
        b = _bottle(new, top_from=bottle) if _views(new) >= 2 else None
        if b is None:
            return done(False, "needs_view", "the bottle was not measured in two views from its wrist camera either; "
                        "nothing gripped: locate it again with its head pixel and call again")
        out["remeasured"] = True
    c = _cup(cup) if _views(cup) >= 2 else None
    if c is None:
        out["phase"] = "look"
        point = [float(cxy[0]), float(cxy[1]), float(rc.get("top_z") or TABLE_Z + 0.05)]
        reply = robo.look_at(point, arm=_other(a0))
        if _ended(reply):
            out["ended"] = True
            return done(True)
        new = again(rc)
        c = _cup(new) if _views(new) >= 2 else None
        if c is None:
            return done(False, "needs_view", "the cup was not measured in two views after a look either; nothing "
                        "gripped: locate it again with its head pixel and call again")
        out["cup_remeasured"] = True

    q, _ = _joints(robo)
    plan, clear = _plan_route(q, b, c, arms, handle, over), None
    if plan is None:
        for a in arms:
            o = _other(a)
            home = motion.plan_move(o, q[o], xyz=START[o][0], rpy=START[o][1], q_other=q[a])
            if home.get("ok"):
                plan = _plan_route(dict(q, **{o: np.asarray(home["path"][-1], float)}), b, c, (a,), handle, over)
                if plan:
                    clear = o
                    break
    if plan is None:
        return done(False, "no_route", "no arm can grip this bottle and pour into this cup from here")
    if clear:
        r = go(clear, ("clear", START[clear][0], START[clear][1], False, EMPTY))
        if r:
            return stop(r)
    a = plan["arm"]
    out.update(arm=a, turn=plan["turn"], side=plan["side"])
    there, back = plan["there"], plan["back"]
    if robo.status()["result"]["arms"][a]["gripper"] < 0.9:
        reply = robo.gripper(a, 1)
    for leg in there[:2]:
        r = go(a, leg)
        if r:
            return stop(r)
    reply = robo.gripper(a, 0)
    if _ended(reply):
        out["ended"] = True
        return done(True)
    for i, leg in enumerate(there[2:]):
        r = go(a, leg)
        if r:
            return stop(r)
        if i == 0 and float(robo.status()["result"]["arms"][a]["gap"]) < HELD:
            robo.gripper(a, 1)
            go(a, ("back", there[0][1], there[0][2], True, EMPTY))
            return done(False, "missed", "the fingers hold nothing (closed beside the neck, or it slipped out): "
                        "locate the bottle again")
    left = reply.get("steps_left")
    hold = HOLD[1] if left is None else int(min(HOLD[1], max(HOLD[0], left - plan["steps_back"] - SPARE)))
    out["phase"] = "drain"
    reply = robo.wait(hold)
    out["held"] = hold
    if _ended(reply):
        out["ended"] = True
        return done(True)
    for leg in back:
        r = go(a, leg)
        if r:
            return stop(r)
    out["note"] = "the episode is still running: the pour did not count; the bottle is held upright beside the cup"
    return done(True)
