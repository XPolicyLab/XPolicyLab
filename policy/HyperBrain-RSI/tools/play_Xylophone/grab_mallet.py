import math

import numpy as np

from tools.play_Xylophone._mallet import (CARRY, HOVER, TEST_LIFT, Z_GRASP, _gap, _grasp, _measure, _plan, _turns,
                                          _update, _wrap)
from tools.play_Xylophone._xylo import CLEAR, GAP_HELD, _code, _ended, _fail, _res


def grab_mallet(robo, keys, arm=None, head_uv=None):
    """Pick up the mallet, lift it above the keys and turn it so that strike() can play all eight keys.

    Measures the mallet in the head image (no steps): its head (locate "red mallet head") and the far end of
    its handle (locate "mallet"). Then robo's planner chooses the hand, the grasp and the strike orientation:
    fingers across the handle at 0.8 of the way from the head to the handle's end, low (fingertips just above
    the table), and a strike orientation (head ahead of the hand, pointing away from the robot and towards the
    other hand's side) reached by a wrist turn of at most 60 degrees, with every key reachable by strike().
    Executes: over the grasp point (the handle measured again from there), down, close, lift 3 cm and check the
    gripper gap; if the handle is not held it opens, measures again and grasps once more. Then lifts the mallet
    above the keys and turns the wrist slowly, checking the gap again. About 70-110 steps (a second grasp
    about 40 more).

    keys: key_row()'s result (or eight [x, y, top_z]). arm: "left" or "right" to force the hand (default:
    the planner's choice). head_uv: head-image pixel [u, v] of the mallet head, only after an error
    head_not_found. Call it with the gripper empty and the mallet lying on its stand or the table.

    Returns {"ok", "result": {"arm", "rpy" and "offset" (pass both to strike: the strike orientation and the
    head's [dx, dy] from the TCP as estimated from the grasp), "turn_deg", "grasp" {xyz, rpy}, "head_xyz",
    "end_xyz" (the measured head and handle end), "planned_steps" [grasp and lift, turn, strike],
    "regrasped", "steps"}, "error"}. Then call strike(robo, arm, keys, rpy=rpy, offset=offset).
    ok False: error code bad_arguments, not_found / head_not_found (the mallet or its head not seen; the
    message says what to do), no_plan (no hand can grasp it and reach all keys), grasp_failed (the handle was
    not held after two tries: look at the images), mallet_dropped (it fell while lifted or turned: call
    grab_mallet again), unreachable / no_line / collision (a move was refused), episode_ended.
    """
    row = keys.get("result", keys) if isinstance(keys, dict) else {"keys": keys}
    try:
        P = np.asarray(row["keys"], float).reshape(8, 3)
    except (KeyError, TypeError, ValueError):
        return _fail("bad_arguments", "keys: key_row()'s result or eight [x, y, top_z]")
    if arm not in (None, "left", "right"):
        return _fail("bad_arguments", "arm: 'left', 'right' or None")
    st = robo.status()
    if not st.get("ok"):
        return _fail("status_failed", "robo.status() failed", st)
    start = st.get("steps_used") or 0
    last = st
    for a in ("left", "right"):
        tcp = _res(st)["arms"][a]["tcp"]["xyz"]
        if tcp[2] < Z_GRASP + HOVER - 0.005:
            last = robo.move(a, xyz=[tcp[0], tcp[1], Z_GRASP + HOVER], path="line")
            if _ended(last):
                return _fail("episode_ended", "the episode ended", last)
            st = robo.status()
    joints = {a: np.asarray(_res(st)["arms"][a]["joints"], float) for a in ("left", "right")}
    m = _measure(robo, head_uv)
    if "error" in m:
        return _fail(*m["error"], st)
    plan = _plan(joints, [arm] if arm else ["left", "right"], m, P, m["head_r"])
    if plan is None:
        return _fail("no_plan", "no hand can grasp the handle, turn the mallet and reach all eight keys with it",
                     st, head_xyz=[round(float(v), 4) for v in m["head"]], end_xyz=[round(float(v), 4) for v in m["end"]])
    arm, side, phi_s = plan["arm"], plan["side"], plan["phi_strike"]
    z_carry = float(P[:, 2].max()) + CLEAR
    out = {"arm": arm, "rpy": None, "offset": None, "turn_deg": None, "grasp": None, "head_xyz": None,
           "end_xyz": None, "planned_steps": None, "regrasped": False, "steps": 0}

    def done(code=None, message=""):
        used = last.get("steps_used") or start
        out["steps"] = used - start
        return {"ok": code is None, "result": out, "error": None if code is None else {"code": code, "message": message},
                "steps_used": used, "steps_left": last.get("steps_left")}

    def move(xyz, yaw, speed, line=True):
        nonlocal last
        kw = {"xyz": [float(v) for v in xyz], "rpy": [0.0, 0.0, float(yaw)], "speed": speed}
        r = robo.move(arm, path="line", **kw) if line else robo.move(arm, **kw)
        if line and not r.get("ok") and _code(r) in ("no_line", "unreachable"):
            r = robo.move(arm, **kw)
        last = r
        return r

    def refused(r, what):
        if _ended(r):
            return done("episode_ended", "the episode ended")
        return done(_code(r) or "failed", f"{what} was refused: " + str((r.get("error") or {}).get("message", "")))

    if float(_res(st)["arms"][arm].get("gripper") or 0.0) < 0.9:
        last = robo.gripper(arm, 1)
        if _ended(last):
            return done("episode_ended", "the episode ended")
    for attempt in (0, 1):
        G, phi_h, _ = _grasp(m)
        r = move([G[0], G[1], Z_GRASP + HOVER], _wrap(phi_h + side), 2.0, line=attempt > 0)
        if not r.get("ok"):
            return refused(r, "the move over the grasp point")
        m = _update(robo, m)
        G2, phi2, _ = _grasp(m)
        if np.linalg.norm(G2 - G) > 0.01:
            st = robo.status()
            p2 = _plan({a: np.asarray(_res(st)["arms"][a]["joints"], float) for a in ("left", "right")},
                       [arm], m, P, m["head_r"])
            if p2 is not None:
                plan, side, phi_s = p2, p2["side"], p2["phi_strike"]
        if np.linalg.norm(G2 - G) > 0.003 or abs(_wrap(phi2 - phi_h)) > 2:
            G, phi_h = G2, phi2
            r = move([G[0], G[1], Z_GRASP + HOVER], _wrap(phi_h + side), 2.0)
            if not r.get("ok"):
                return refused(r, "the move over the grasp point")
        yaw = _wrap(phi_h + side)
        out["grasp"] = {"xyz": [round(float(G[0]), 4), round(float(G[1]), 4), Z_GRASP], "rpy": [0.0, 0.0, round(yaw, 1)]}
        r = move([G[0], G[1], Z_GRASP], yaw, CARRY)
        if not r.get("ok"):
            return refused(r, "the move down to the handle")
        last = robo.gripper(arm, 0)
        if _ended(last):
            return done("episode_ended", "the episode ended")
        if _gap(robo, arm) >= GAP_HELD:
            r = move([G[0], G[1], Z_GRASP + TEST_LIFT], yaw, CARRY)
            if not r.get("ok"):
                return refused(r, "the test lift")
            if _gap(robo, arm) >= GAP_HELD:
                break
        if attempt:
            return done("grasp_failed", "the handle was not held after two grasps: look at the images and pick the "
                        "mallet up by hand (fingers across the handle near its free end, fingertips just above the table)")
        out["regrasped"] = True
        last = robo.gripper(arm, 1)
        tcp = _res(robo.status())["arms"][arm]["tcp"]["xyz"]
        r = move([tcp[0], tcp[1], Z_GRASP + HOVER], yaw, 2.0)
        if not r.get("ok"):
            return refused(r, "lifting the open gripper")
        m = _update(robo, m)

    turn = _wrap(phi_s - phi_h)
    _, _, dist = _grasp(m)
    out.update(rpy=[0.0, 0.0, round(_wrap(phi_s + side), 1)], planned_steps=plan["steps"], turn_deg=round(turn, 1),
               head_xyz=[round(float(v), 4) for v in m["head"]],
               end_xyz=[round(float(v), 4) for v in m["end"]],
               offset=[round(dist * math.cos(math.radians(phi_s)), 4), round(dist * math.sin(math.radians(phi_s)), 4)])
    r = move([G[0], G[1], z_carry], yaw, CARRY)
    if not r.get("ok"):
        return refused(r, "lifting the mallet above the keys")
    for y in _turns(yaw, turn):
        r = move([G[0], G[1], z_carry], y, CARRY)
        if not r.get("ok"):
            return refused(r, "turning the mallet")
        if _gap(robo, arm) < GAP_HELD:
            return done("mallet_dropped", "the mallet fell out of the fingers while it was lifted or turned: "
                        "call grab_mallet again")
    return done()
