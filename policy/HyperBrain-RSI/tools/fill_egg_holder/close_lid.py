import numpy as np

from robo import kinematics as kin

from tools.fill_egg_holder._common import (EMPTY, HELD, LAG, _box, _code, _cost, _joints, _reply, _run)

_TIP = 50.0
_BEHIND = 0.05
_HOOK = 0.75
_OVER = 0.06


def _legs(lid, arm, yaw):
    side = 1.0 if arm == "right" else -1.0
    x = lid["x"] + side * 0.5 * lid["half"]
    top = lid["base_top"] + lid["depth"]
    yb = max(lid["hinge_y"], lid["far_y"] - 0.5 * lid["depth"]) + _BEHIND
    rpy = [_TIP, 0.0, yaw]
    f = 0.0
    return [("move", [x, yb, top + _OVER], rpy, EMPTY, False, f, top + 0.02),
            ("move", [x, yb, lid["base_top"] + _HOOK * lid["depth"]], rpy, EMPTY, True, f, None),
            ("move", [x, lid["hinge_y"] - 0.03, top + 0.03], rpy, HELD, True, f, None),
            ("move", [x, lid["hinge_y"] - 0.06, top + 0.08], rpy, EMPTY, True, f, None)]


def close_lid(robo, scene, tries=2):
    """Close the holder's lid after the fourth egg: ~50-70 steps. Use the basket-side hand (scene["arm"]).

    The hand closes its fingers, goes up over the lid on its own side, comes down behind the lid (5 cm behind the
    hinge, at three quarters of the lid's length above the cup block), draws it toward you while rising so the lid
    passes upright and falls onto the cups, then rises. It then measures the holder again: still as tall as the
    open lid → one more draw (tries in all). The fingers stay closed: open them (robo.gripper(arm, 1)) before
    robo.home(). scene: survey's result. Returns result: closed (True when the holder measured low afterwards; None
    when it could not be measured), draws, top_after, steps. ok False: bad_args, no_plan, or a move's code.
    """
    s = scene.get("result") if isinstance(scene, dict) and isinstance(scene.get("result"), dict) else scene
    try:
        arm, lid = s["arm"], dict(s["lid"])
        other = "right" if arm == "left" else "left"
    except (KeyError, TypeError) as exc:
        return {"ok": False, "result": {}, "error": {"code": "bad_args", "message": f"scene must be survey's result "
                                                     f"({exc})"}}
    arms, q, st = _joints(robo)
    start = st.get("steps_left")
    side = 1.0 if arm == "right" else -1.0
    plan = None
    for yaw in (0.0, -side * 20.0, -side * 35.0, side * 20.0):
        legs = _legs(lid, arm, yaw)
        r = _cost(arm, q[arm], q[other], legs)
        if r is not None:
            plan = legs
            break
    if plan is None:
        return _reply(False, start, st, "no_plan", "no way over and behind the lid works for this hand")
    robo.gripper(arm, 0.0)
    closed, top_after, draws, r = None, None, 0, st
    for _ in range(max(1, tries)):
        ok, r, code = _run(robo, arm, plan)
        draws += 1
        if not ok:
            return _reply(False, start, r, code, "a move of the draw was refused", draws=draws)
        h = _box(robo.locate("egg holder"))
        if h is None:
            break
        top_after = round(h["top"], 4)
        closed = h["top"] < lid["base_top"] + 0.5 * lid["depth"]
        if closed:
            break
    return _reply(True, start, r, closed=closed, draws=draws, top_after=top_after)
