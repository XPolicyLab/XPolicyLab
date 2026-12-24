from tools.fold_clothes_random._cloth import (CARRY, CORNER_IN, FAST, FLIP, FLIP_TIP, FLIP_Z, GRIPPER, GRIP_Z, HEM_BACK, HEM_Z,
                                       HOME, HOVER_Z, LEANS, RISE, _aside, _both, _frame, _go, _grip_yaw,
                                       _hem_done, _hem_points, _joints, _lean, _other, _Run, _xy)

YAWS = (0.0, 45.0, -45.0)
SHORT = (1.0, 0.95, 0.9)


def _legs(grip, goal, up, yg, tip, lean=None):
    back = grip - HEM_BACK * up
    let = grip + FLIP * (goal - grip)
    r = lean or [0, 0, yg]
    return [("approach", [grip[0], grip[1], HOVER_Z], r, FAST, False),
            ("down", [grip[0], grip[1], GRIP_Z], r, FAST, True),
            ("lift", [back[0], back[1], HEM_Z], r, CARRY, True),
            ("flip", [let[0], let[1], FLIP_Z], [tip, 0, yg], CARRY, True),
            ("up", [let[0], let[1], FLIP_Z + RISE], [tip, 0, yg], FAST, True)]


def _plan(q, sides, legs):
    q, steps = dict(q), 0
    for s in sides:
        r = _go(s, q[s], q[_other(s)], *legs[s][0][1:])
        if r is None:
            return None, "approach"
        q[s], steps = r[0], steps + r[1]
    for i in range(1, len(legs[sides[0]])):
        if len(sides) == 1:
            s = sides[0]
            r = _go(s, q[s], q[_other(s)], *legs[s][i][1:])
            if r is None:
                return None, legs[s][i][0]
            q[s], steps = r[0], steps + r[1]
        else:
            r = _both(q, {s: (legs[s][i][1], legs[s][i][2], legs[s][i][4]) for s in sides})
            if r is None:
                return None, legs["left"][i][0]
            steps, q = steps + r[0], r[1]
    return steps, None


def _search(q, f, pts, sides, lean=0.0):
    why = None
    for part in SHORT:
        goal = {s: pts[s][0] + part * (pts[s][1] - pts[s][0]) for s in sides}
        for order in ((sides, sides[::-1]) if len(sides) == 2 else (sides,)):
            for turn in YAWS:
                yg = {s: _grip_yaw(f, s) + (turn if s == "left" else -turn) for s in sides}
                tilt = {s: _lean(yg[s], pts[_other(s)][0] - pts[s][0], lean) if lean else None for s in sides}
                if lean and None in tilt.values():
                    continue
                for tip in (FLIP_TIP, FLIP_TIP / 2.0, 0.0):
                    legs = {s: _legs(pts[s][0], goal[s], f["up"], yg[s], tip, tilt[s]) for s in sides}
                    steps, w = _plan(q, order, legs)
                    why = why or w
                    if steps is not None:
                        return (legs, steps, order), goal
        if len(sides) == 2:
            break
    return None, why


def _fold(robo, run, f, corners, sides, out, times=1):
    pts = {s: _hem_points(f, s, corners.get(s)) for s in sides}
    out["grips"].update({s: [round(float(v), 4) for v in pts[s][0]] for s in sides})
    out["goals"].update({s: [round(float(v), 4) for v in pts[s][1]] for s in sides})
    q = _joints(run.call(robo.status()))
    plan, goal = _search(q, f, pts, sides)
    if plan is None and len(sides) == 2:
        for lean in (0.0,) + LEANS:
            at = {s: _hem_points(f, s, corners.get(s), CORNER_IN) for s in sides}
            plan, goal = _search(q, f, at, sides, lean)
            if plan is not None:
                pts = at
                out["grips"].update({s: [round(float(v), 4) for v in pts[s][0]] for s in sides})
                out["lean"] = lean
                break
    aside = None
    if plan is None and len(sides) == 1:
        o = _other(sides[0])
        aside = _aside(o, q[o], q[sides[0]])
        if aside is not None:
            plan, goal = _search(dict(q, **{o: aside[3]}), f, pts, sides)
    if plan is None and len(sides) == 2:
        out["one_by_one"] = True
        for i, s in enumerate(sides):
            fail = _fold(robo, run, f, corners, (s,), out, times=2 - i)
            if fail:
                return fail
        return None
    if plan is None:
        return run.reply(False, "unreachable", f"robo's planner found no way to fold the hem (first refused leg: {goal}); "
                         f"folded by this call: {', '.join(out['folded']) or 'nothing'}", goal)
    out["goals"].update({s: [round(float(v), 4) for v in goal[s]] for s in sides})
    legs, steps, order = plan
    out["planned_steps"] = (out["planned_steps"] or 0) + steps + GRIPPER
    left = run.last[-1].get("steps_left")
    need = times * (steps + GRIPPER) + (aside[2] if aside is not None else 0)
    if left is not None and left < need + HOME:
        return run.reply(False, "steps", f"{left} steps left, the hem fold needs about {need} and "
                         f"home() about {HOME} after it; folded by this call: {', '.join(out['folded']) or 'nothing'}")
    if aside is not None:
        o = _other(sides[0])
        fail = run.move("aside", o, xyz=aside[0], rpy=aside[1], speed=FAST)
        if fail:
            return fail
    hand = "both" if len(sides) == 2 else sides[0]
    n = len(legs[sides[0]])
    for s in order:
        name, xyz, rpy, speed, line = legs[s][0]
        fail = run.move(name, s, xyz=xyz, rpy=rpy, speed=speed)
        if fail:
            return fail
    for i in range(1, n):
        name = legs[sides[0]][i][0]
        if name == "lift":
            run.call(robo.gripper(hand, 0))
        if name == "up":
            run.call(robo.gripper(hand, 1))
        if len(sides) == 1:
            _, xyz, rpy, speed, line = legs[sides[0]][i]
            fail = run.move(name, sides[0], xyz=xyz, rpy=rpy, speed=speed, path="line")
            if fail and name == "up":
                fail = run.move(name, sides[0], xyz=xyz, rpy=rpy, speed=speed)
        else:
            fail = run.both(name, {s: (legs[s][i][1], legs[s][i][2], legs[s][i][4]) for s in sides})
            if fail and name == "up":
                fail = run.both(name, {s: (legs[s][i][1], legs[s][i][2], False) for s in sides})
        if fail and name == "up":
            out["rise_refused"] = True
            fail = None
        if fail:
            if name not in ("approach", "down", "up"):
                run.call(robo.gripper(hand, 1))
            return fail
    out["folded"] += list(sides)
    return None


def fold_hem(robo, garment, now=None):
    """Fold the hem up onto the shoulders with both hands at once, flipping it over in the air. Also the check and
    every later try: with now (the hem corners where they lie after the fold), only a corner that did not fold over at
    all (still nearer the hem line than the shoulder line) is folded again, from where it lies; a corner folded over
    but not at its shoulder is left as it is (part_up: gripping it from above would drag the layers beneath along);
    when both are up nothing moves (in_place True). Call home() after it.

    garment: {"left_shoulder", "right_shoulder", "left_hem", "right_hem"}: each [x, y] (point_at in the head image),
    robot's left and right, as measured once at the start (the same as for fold_sleeve). now: None, or
    {"left": [x, y], "right": [x, y]}: each hem corner where it lies now (point_at), robot's left and right.

    What it does: each hand grips its hem corner a little in from the corner and a little up from the hem edge, with
    grip yaw t - 45 (left) / t + 45 (right) (another yaw when the planner refuses it); robo's planner (no steps)
    checks every move first. Each hand moves above its grip at full speed (FAST), one after the other; then the
    hands go straight down to the table, the grippers close, the hem is lifted a few cm and pulled back 3 cm toward the
    robot, then swung forward and up, fingertips tipped forward, to about 10 cm above the table a little past the
    middle of the body, and let go there in the air (grippers fully open): it falls over onto the shoulders
    (never dragged over the body or pressed); the hands rise a few cm, as they are. With both hands these moves are
    made together (move_both) and the grippers close and open in the same steps (robo.gripper("both", value), which
    the robo reference does not list). When the two arms would meet (corners close together: a narrow or turned
    garment), the hands grip at the corners themselves, then also tipped outward at the grip (lean: 20 or 35 deg, the
    wrists apart); only when that too is refused does it fold one corner after the other, each hand alone
    (one_by_one True); when a hand alone is refused with the other hand
    where it is, the other hand first moves aside to its own side. A corner counts as up when it lies near its own
    shoulder (within a fifth of the body length). It does not start a fold when the steps left would not cover it
    (both corners, one after the other) and home() after it.

    Returns a robo-style dict. result: in_place (with now: both corners up), up ({side: [up?, distance from its
    shoulder in body lengths]}, with now), part_up (sides folded over but not up, left as they are), folded (sides
    folded by this call), grips, goals, t, lean (the outward tip at the grip in deg, or None),
    planned_steps, one_by_one, rise_refused (the hands could not rise after letting go: the hem is folded all the
    same, the hands stay low; home() still works), steps (used by this call), steps_left. ok False: error {code, message, leg}: bad_args
    (nothing moved), unreachable (no planned way; leg names the first refused), steps (too few steps left),
    the move's own codes with the leg. It also folds after home(): when home() did not end the episode, the hem is not
    in place, and another check and fold may follow.
    """
    out = {"in_place": None, "up": None, "part_up": [], "folded": [], "grips": {}, "goals": {}, "t": None, "lean": None,
           "planned_steps": None, "one_by_one": False, "rise_refused": False, "steps": 0, "steps_left": None}
    run = _Run(robo, "fold_hem", out)
    f = _frame(garment if isinstance(garment, dict) else {})
    corners = {}
    if isinstance(now, dict):
        corners = {s: _xy(now.get(s)) for s in ("left", "right")}
    if f is None or (now is not None and (not isinstance(now, dict) or any(v is None for v in corners.values()))):
        return run.reply(False, "bad_args", "need garment {left_shoulder, right_shoulder, left_hem, right_hem: [x, y]} "
                         "(hem corners apart, collar beyond the hem) and now None or {left: [x, y], right: [x, y]}; "
                         "nothing moved")
    out["t"] = round(f["t"], 1)
    sides = ("left", "right")
    if corners:
        up = {s: _hem_done(f, s, corners[s]) for s in sides}
        out["up"] = {s: list(up[s][:2]) for s in sides}
        out["in_place"] = all(up[s][0] for s in sides)
        out["part_up"] = [s for s in sides if not up[s][0] and not up[s][2]]
        sides = tuple(s for s in sides if not up[s][0] and up[s][2])
        if not sides:
            return run.reply(True)
    fail = _fold(robo, run, f, corners, sides, out)
    if fail:
        return fail
    run.call(robo.status())
    return run.reply(True)
