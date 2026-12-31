import numpy as np

from robo import motion
from tools.pour_balls_into_vase._cup import (ARMS, CARRY_Z, HANDOVER, KEEP_CLEAR, START, TILT, _chain, _ended, _fail,
                                             _grasp_legs, _joints, _other, _plan_grasp, _plan_pour, _pour_point, _side,
                                             _xyz)


def _route(q, cup, vase):
    order = sorted(ARMS, key=lambda a: -_side(a) * cup[0])
    grasps = {a: _plan_grasp(a, q[a], q[_other(a)], cup) for a in order}
    for a in order:
        g = grasps[a]
        if g and _plan_pour(a, g[3], q[_other(a)], vase, g[0]):
            return {"grasp_arm": a, "grasp": g[:3], "handover": None, "pour_arm": a, "pour_grasp": None}
    for a in order:
        g = grasps[a]
        if not g:
            continue
        b, roll = _other(a), g[0]
        gx, gy, _ = motion.tcp_state(a, g[3])["xyz"]
        spots = sorted(HANDOVER, key=lambda h: (abs(h[0] - 0.03 * _side(b)), abs(h[1] + 0.08)))
        for hx, hy in spots:
            if np.hypot(hx - vase[0], hy - vase[1]) < KEEP_CLEAR:
                continue
            placed = _chain(a, g[3], q[b], [([gx, gy, CARRY_Z], [roll, 0, 0], True),
                                            ([hx, hy, CARRY_Z], [roll, 0, 0], False),
                                            ([hx, hy, cup[2]], [roll, 0, 0], True)])
            if not placed:
                continue
            pg = _plan_grasp(b, q[b], q[a], [hx, hy, cup[2]])
            if pg and _plan_pour(b, pg[3], q[a], vase, pg[0]):
                return {"grasp_arm": a, "grasp": g[:3], "handover": [hx, hy], "pour_arm": b, "pour_grasp": pg[:3]}
    return None


def pour_balls(robo, cup, vase):
    """Pick up the cup, pour all its balls into the vase, and end with both arms at the start and the cup held upright.

    cup, vase: their robo.locate results (center_xyz is used; measured in two views, not approx_xy) or
    [x, y, z] centres. Plans the whole route first with robo's own planner (no steps): which arm grips
    the cup (the one on its side when it can), whether the other arm must pour (then the cup is set
    down upright on the table at a spot both arms reach, away from the vase, and the other arm grips
    it there), then does it:
      grip: at carry height over the cup, down in front of it, then in from the front with the gripper
        horizontal or tipped down (rpy [roll, 0, 0], roll 90..60), fingers across the cup's wall at its
        centre; closes and lifts straight up to carry height;
      pour: across at carry height (the cup's bottom passes above the vase's rim) to beside the vase,
        the cup's centre a little to the pouring arm's side of the vase's centre, tips the cup over
        towards the vase at full speed, waits, sets it upright again in the air;
      finish: the pouring arm goes back to its start position still holding the upright cup (the
        grippers are not scored), the other arm to its start pose.
    The episode ends by itself the moment all is done; nothing else is needed after a successful call.
    About 200 steps, about 330 with the handover.

    Returns {"ok", "result": {"route": arms, grip rolls and handover spot, "phase": the last phase
    begun, "steps"}, "error"}. ok False: error code bad_arguments (measure the cup and the vase first),
    no_route (no arm can grip and pour from here: move both arms to the start pose and call again),
    missed_cup (the fingers closed on nothing: locate the cup again and call again), refused (a move
    was refused; result "phase" says where: look at the images, fix it and finish by hand),
    episode_ended.
    """
    cup_xyz, vase_xyz = _xyz(cup), _xyz(vase)
    if cup_xyz is None or vase_xyz is None:
        return _fail("bad_arguments", "give the cup's and the vase's locate results (with center_xyz) or [x, y, z]")
    q, st = _joints(robo)
    if q is None:
        return _fail("status_failed", "robo.status() failed", st)
    start = st.get("steps_used") or 0
    route = _route(q, cup_xyz, vase_xyz)
    if route is None:
        return _fail("no_route", "no arm can grip the cup and pour into the vase from the current poses", st)
    out = {"route": route, "phase": "plan", "steps": 0}
    last = st

    def reply(ok=True, code=None, message=""):
        used = last.get("steps_used") or start
        out["steps"] = used - start
        return {"ok": ok, "result": out, "error": None if ok else {"code": code, "message": message},
                "steps_used": used, "steps_left": last.get("steps_left")}

    def move(arm, xyz, rpy, line=True, speed=1.0):
        nonlocal last
        r = robo.move(arm, xyz=[float(v) for v in xyz], rpy=[float(v) for v in rpy], speed=speed,
                      path="line" if line else "auto")
        if not r.get("ok") and line and (r.get("error") or {}).get("code") in ("no_line", "unreachable"):
            r = robo.move(arm, xyz=[float(v) for v in xyz], rpy=[float(v) for v in rpy], speed=speed, path="auto")
        last = r
        return r

    def run(arm, legs, phase):
        out["phase"] = phase
        for xyz, rpy, line, speed in legs:
            r = move(arm, xyz, rpy, line, speed)
            if _ended(r) or not r.get("ok"):
                return r
        return None

    def tcp(arm):
        nonlocal last
        s = robo.status()
        last = s
        a = s["result"]["arms"][arm]
        return [float(v) for v in a["tcp"]["xyz"]], [float(v) for v in a["tcp"]["rpy"]], float(a.get("gap") or 0)

    def grip(arm, target, roll, back, up, phase):
        nonlocal last
        here, rpy, _ = tcp(arm)
        plan = _grasp_legs(arm, motion_q(arm), target, roll, back, up)
        legs = [(xyz, r if r is not None else rpy, line, 0.8 if i == len(plan) - 1 else 1.0)
                for i, (xyz, r, line) in enumerate(plan)]
        bad = run(arm, legs, phase)
        if bad is not None:
            return bad
        last = robo.gripper(arm, 0)
        if _ended(last) or not last.get("ok"):
            return last
        if tcp(arm)[2] < 0.02:
            return {"ok": False, "error": {"code": "missed_cup", "message": f"{phase}: the {arm} fingers closed on nothing"}}
        x, y, _ = target
        return run(arm, [([x, y, CARRY_Z], [roll, 0, 0], True, 1.0)], phase + ": lift")

    def motion_q(arm):
        s = robo.status()
        return np.asarray(s["result"]["arms"][arm]["joints"], float)

    def failed(r):
        if _ended(r):
            return reply()
        err = r.get("error") or {}
        code = err.get("code") if err.get("code") == "missed_cup" else "refused"
        return reply(False, code, f"{out['phase']}: {err.get('message', '')}")

    a, (roll, back, up) = route["grasp_arm"], route["grasp"]
    r = grip(a, cup_xyz, roll, back, up, "grip")
    if r is not None:
        return failed(r)

    if route["handover"]:
        hx, hy = route["handover"]
        b = route["pour_arm"]
        r = run(a, [([hx, hy, CARRY_Z], [roll, 0, 0], False, 0.8), ([hx, hy, cup_xyz[2] + 0.003], [roll, 0, 0], True, 0.8)],
                "handover: set the cup down")
        if r is not None:
            return failed(r)
        last = robo.gripper(a, 1)
        if _ended(last) or not last.get("ok"):
            return failed(last)
        r = run(a, [([hx, hy - 0.08, cup_xyz[2] + 0.003], [roll, 0, 0], True, 1.0),
                    ([hx, hy - 0.08, START[a][2]], [roll, 0, 0], True, 1.0)], "handover: back off")
        if r is not None:
            return failed(r)
        roll, back, up = route["pour_grasp"]
        out["phase"] = "handover: both arms move"
        last = robo.move_both(**{a: {"xyz": START[a], "rpy": [90, 0, 0]},
                                 b: {"xyz": [hx, hy - back, CARRY_Z], "rpy": [roll, 0, 0]}})
        if _ended(last):
            return reply()
        if not last.get("ok"):
            r = run(a, [(START[a], [90, 0, 0], False, 1.0)], "handover: first arm home")
            if r is not None:
                return failed(r)
        r = grip(b, [hx, hy, cup_xyz[2]], roll, back, up, "handover: grip")
        if r is not None:
            return failed(r)
        a = b

    p = _pour_point(a, vase_xyz)
    tip = [roll, -_side(a) * TILT, 0]
    r = run(a, [(p, [roll, 0, 0], False, 0.8), (p, tip, False, 1.0)], "pour")
    if r is not None:
        return failed(r)
    last = robo.wait(6)
    if _ended(last):
        return reply()
    keep = [max(roll, 80), 0, 0]
    r = run(a, [(START[a], keep, False, 1.0)], "finish: back to the start holding the cup")
    if r is not None:
        r = run(a, [(p, [roll, 0, 0], False, 1.0), (START[a], keep, False, 1.0)], "finish: upright, then back")
    if r is not None:
        return failed(r)
    o = _other(a)
    here, rpy, _ = tcp(o)
    if np.linalg.norm(np.asarray(here) - np.asarray(START[o])) > 0.03 or abs(rpy[0] - 90) > 5:
        r = run(o, [(START[o], [90, 0, 0], False, 1.0)], "finish: other arm to the start")
        if r is not None:
            return failed(r)
    return reply()
