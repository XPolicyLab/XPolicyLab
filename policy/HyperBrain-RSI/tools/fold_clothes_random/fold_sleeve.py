import numpy as np

from tools.fold_clothes_random._cloth import (ARC_Z, CARRY, FAST, GRIPPER, GRIP_Z, HOME, HOVER_Z, LET_Z, LIFT_Z, OVER_Z, RISE, SLOW,
                                       TIP, _after_home, _aside, _both, _chain, _frame, _joints, _other, _Run, _sleeve_done,
                                       _sleeve_grip, _sleeve_target, _xy)

YAWS = ((0, 0), (180, 0), (30, 0), (-30, 0), (210, 0), (150, 0), (45, 0), (-45, 0),
        (0, 45), (0, -45), (180, 45), (180, -45))


def _legs(g, to, yg, yr):
    m = (g + to) / 2.0
    before = [("approach", [g[0], g[1], HOVER_Z], [0, 0, yg], FAST, False),
              ("down", [g[0], g[1], GRIP_Z], [0, 0, yg], FAST, True)]
    carry = [("lift", [g[0], g[1], LIFT_Z], [0, 0, yg], SLOW, True),
             ("arc", [m[0], m[1], ARC_Z], [TIP / 2.0, 0, yg], SLOW, True),
             ("over", [to[0], to[1], OVER_Z], [TIP, 0, yr], CARRY, True),
             ("lower", [to[0], to[1], LET_Z], [TIP, 0, yr], CARRY, True)]
    after = [("up", [to[0], to[1], LET_Z + RISE], [TIP, 0, yr], FAST, True)]
    return before, carry, after


def _plan(arm, q, g, to, yaw, then):
    o = _other(arm)
    why = None
    for off, turn in YAWS:
        yg = yaw + off
        legs = _legs(g, to, yg, yg + turn)
        for hover in ((then, None) if then else (None,)):
            if hover is None:
                steps, _, run = _chain(arm, q[arm], q[o], legs[0] + legs[1] + legs[2])
                if steps is None:
                    why = why or run
                    continue
                n = len(legs[0])
                return run[:n], run[n:n + len(legs[1])], run[n + len(legs[1]):], steps, None
            s1, qa, run1 = _chain(arm, q[arm], q[o], legs[0] + legs[1][:2])
            if s1 is None:
                why = why or run1
                continue
            over = legs[1][2]
            b = _both({arm: qa, o: q[o]}, {arm: (over[1], over[2], True), o: (hover[0], hover[1], False)})
            if b is None:
                continue
            s2, _, run2 = _chain(arm, b[1][arm], b[1][o], legs[1][3:] + legs[2])
            if s2 is None:
                continue
            n = len(legs[0])
            return run1[:n], run1[n:] + [over] + run2[:-1], run2[-1:], s1 + b[0] + s2, hover
    return None, why


def fold_sleeve(robo, arm, cuff, garment, then=None):
    """Fold `arm`'s own sleeve across the body: the left hand the sleeve on the robot's left, the right hand the
    one on its right. Also the check: when the cuff already lies folded, nothing moves (in_place True).

    cuff: [x, y], the very end of this sleeve where it lies now (point_at in the head image). garment: the four
    points measured once at the start, robot's left and right: {"left_shoulder", "right_shoulder", "left_hem",
    "right_hem"}: each [x, y] (point_at): a shoulder is where the top edge of the body meets the sleeve, on the
    collar side; a hem corner is where the hem edge meets the side of the body. then: [x, y], the other sleeve's
    cuff, given with the first sleeve only: the other hand moves above it during the swing, ready for its own fold.

    What it does: works out the release point on the far upper chest (two fifths of the way from the far shoulder
    toward the far hem corner, a little in from the far side, well past the middle line). When the cuff already lies
    past the middle line near that point (within a third of the shoulder width), it returns at once: in_place True,
    nothing moved. Else it grips the sleeve a little in from the cuff with the fingers closing across the sleeve,
    lifts it slowly, swings it over the body slowly first without turning the wrist, the fingertips tipping toward
    the far side, lowers it to about 5 cm above the chest, opens, rises a few cm and moves the hand aside to its own
    side. robo's planner (no steps) checks the whole chain first, trying the wrist the other way round or a little
    turned when refused, and, when still refused, with the other hand first moved aside to its own side. It does not
    start when the steps left would not cover the fold and home() after it.

    Returns a robo-style dict. result: arm, cuff, in_place, off (cuff's distance from the release point, in shoulder
    widths), grip, to (release point), yaw, t, planned_steps, then_ready (other hand moved above its cuff), steps
    (used by this call), steps_left. ok False: error {code, message, leg}: bad_args (nothing moved), unreachable (no
    planned chain; leg names the first refused), steps (too few steps left; nothing moved), after_home (both arms
    back at the start pose: the fold is over; nothing moved), the move's own codes (no_line / collision / unreachable
    / episode_ended) with the leg.
    """
    out = {"arm": arm, "cuff": None, "in_place": None, "off": None, "grip": None, "to": None, "yaw": None, "t": None,
           "planned_steps": None, "then_ready": False, "steps": 0, "steps_left": None}
    run = _Run(robo, "fold_sleeve", out)
    if _after_home(run.last[0]):
        return run.reply(False, "after_home", "both arms are back at the start pose: home() was called and the fold is "
                         "over; nothing moved. Do not fold or move anything more")
    c, f = _xy(cuff), _frame(garment if isinstance(garment, dict) else {})
    nxt = _xy(then) if then is not None else None
    if arm not in ("left", "right") or c is None or f is None or (then is not None and nxt is None):
        return run.reply(False, "bad_args", "need arm 'left' or 'right', cuff [x, y], garment {left_shoulder, "
                         "right_shoulder, left_hem, right_hem: [x, y]} (hem corners apart, collar beyond the hem) and "
                         "then None or [x, y]; nothing moved")
    done, off = _sleeve_done(f, arm, c)
    out.update(cuff=[round(float(v), 4) for v in c], in_place=done, off=off, t=round(f["t"], 1))
    if done:
        return run.reply(True)
    to = _sleeve_target(f, arm)
    g, yaw = _sleeve_grip(f, arm, c)
    hover = None
    if nxt is not None:
        go, yo = _sleeve_grip(f, _other(arm), nxt)
        hover = ([go[0], go[1], HOVER_Z], [0, 0, yo])
    q = _joints(run.last[0])
    plan = _plan(arm, q, g, to, yaw, hover)
    aside = None
    if plan[0] is None:
        o = _other(arm)
        aside = _aside(o, q[o], q[arm])
        if aside is not None:
            plan = _plan(arm, dict(q, **{o: aside[3]}), g, to, yaw, None)
    if plan[0] is None:
        return run.reply(False, "unreachable", f"robo's planner found no way to fold this sleeve (first refused leg: "
                         f"{plan[1]}); nothing moved", plan[1])
    before, carry, after, steps, ready = plan
    out.update(grip=[round(float(v), 4) for v in g], to=[round(float(v), 4) for v in to],
               yaw=round(float(before[0][2][2]), 1), planned_steps=steps + GRIPPER)
    need = steps + GRIPPER + (aside[2] if aside is not None else 0)
    left = run.last[0].get("steps_left")
    if left is not None and left < need + HOME:
        return run.reply(False, "steps", f"{left} steps left, the fold needs about {need} and home() about {HOME} "
                         f"after it; nothing moved")
    if aside is not None:
        fail = run.move("aside", _other(arm), xyz=aside[0], rpy=aside[1], speed=FAST)
        if fail:
            return fail

    def go(legs):
        for name, xyz, rpy, speed, line in legs:
            if name == "over" and ready:
                fail = run.both(name, {arm: (xyz, rpy, line), _other(arm): (ready[0], ready[1], False)})
                out["then_ready"] = fail is None
            else:
                fail = run.move(name, arm, xyz=xyz, rpy=rpy, speed=speed, **({"path": "line"} if line else {}))
                if fail and name == "up":
                    run.move(name, arm, xyz=xyz, rpy=rpy, speed=speed)
                    fail = None
            if fail:
                return fail
        return None

    fail = go(before)
    if fail:
        return fail
    run.call(robo.gripper(arm, 0))
    fail = go(carry)
    if fail:
        run.call(robo.gripper(arm, 1))
        return fail
    run.call(robo.gripper(arm, 1))
    fail = go(after)
    if fail:
        return fail
    q = _joints(run.call(robo.status()))
    aside = _aside(arm, q[arm], q[_other(arm)])
    if aside is not None:
        fail = run.move("aside", arm, xyz=aside[0], rpy=aside[1], speed=FAST)
        if fail:
            return fail
    run.call(robo.status())
    return run.reply(True)
