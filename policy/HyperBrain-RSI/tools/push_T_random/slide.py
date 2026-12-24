import numpy as np

from tools.push_T_random._plan import FAST, HOVER, LOW_Z, PAD, TABLE_Z, _choose, _other, _pieces

OPEN = 0.6
GAP_HELD = 0.002
ASIDE = 0.07


def _res(r):
    return r.get("result") if isinstance(r, dict) and isinstance(r.get("result"), dict) else (r or {})


def _top(t):
    if isinstance(t, dict):
        t = _res(t).get("top_z")
    try:
        return float(t)
    except (TypeError, ValueError):
        return None


def slide(robo, m, t, arm=None, speed=0.5):
    """Grip the T across its middle, slide it flat over the table towards the pad while turning it, let go, and
    step the hand aside so the T can be measured. One grip per call: measure with t_offset after every call.

    m: t_offset's reply (or its result): where the T and the pad are and the turn still needed (dyaw: whole turn,
    stem directions known or flipped given). t: the T's locate result from the start (its top_z is used) or its
    top_z. arm: "left" / "right", or None to let robo's planner choose. speed: of the slide itself (0.05 .. 1).

    What it does: robo's planner (no steps) picks the arm and the grip, fingers closing across the T's long axis at
    the T's centre (on the stem), and how much of the move and of the turn this grip can make: all of it when it
    can, else as much as the arm reaches (e.g. up to the middle of the table, for the other arm to take over next
    call, or half the turn, for the rest in a new grip). If the other arm is in the way it is first moved aside.
    Then: opens the gripper part way, moves above the T at full speed (FAST), goes straight down until the
    fingertips are at half the T's height, closes, slides along a straight line (turns over 90 deg in pieces),
    opens, rises 3 cm and moves 7 cm towards the arm's own side. The T stays on the table throughout.

    Returns a robo-style dict. result: arm, grip_xy, grip_yaw, moved (part of the move made, 0..1), turned (part
    of the turn), left_mm / left_deg (expected still to go after this call, from the plan), planned_steps, gap
    (finger gap when closed, m), steps (used by this call), steps_left. ok False: error {code, message, leg}:
    bad_args (nothing moved), unreachable (no arm can grip the T where it is), missed (the fingers closed on
    nothing: opened and lifted again), the move's own codes (no_line / collision / unreachable / episode_ended).
    """
    out = {"arm": None, "grip_xy": None, "grip_yaw": None, "moved": 0.0, "turned": 0.0, "left_mm": None,
           "left_deg": None, "planned_steps": None, "gap": None, "steps": 0, "steps_left": None}
    first = robo.status()
    used0 = first.get("steps_used") or 0
    last = [first]

    def reply(ok, code=None, message="", leg=None):
        r = last[-1]
        out["steps"] = (r.get("steps_used") or used0) - used0
        out["steps_left"] = r.get("steps_left")
        err = None if ok else {"code": code, "message": message, "leg": leg}
        return {"ok": ok, "fn": "slide", "result": out, "error": err,
                "steps_used": r.get("steps_used"), "steps_left": r.get("steps_left")}

    def move(leg, a, **kw):
        kw = {k: [round(float(x), 4) for x in v] if k in ("xyz", "rpy") else v for k, v in kw.items()}
        r = robo.move(a, **kw)
        last.append(r)
        if not r.get("ok"):
            e = r.get("error") or {}
            return reply(False, e.get("code") or "move_failed", e.get("message") or "", leg)
        return None

    mm, top = _res(m), _top(t)
    try:
        c = np.array(mm["t_xy"], float)
        goal = np.array(mm["pad_xy"], float)
        turn = float(mm["dyaw"])
        axis = mm.get("t_stem") if mm.get("t_stem") is not None else mm["t_yaw"]
        axis = float(axis)
    except (KeyError, TypeError, ValueError):
        c = None
    arms = ("left", "right") if arm is None else (arm,)
    if c is None or top is None or any(a not in ("left", "right") for a in arms):
        return reply(False, "bad_args", "need m = t_offset's reply (t_xy, pad_xy, dyaw, t_stem or t_yaw), t = the T's "
                     "locate result (or its top_z) and arm 'left', 'right' or None; nothing moved")
    zg = max(LOW_Z, 0.5 * (TABLE_Z + top) + PAD)
    hop = top + PAD + HOVER
    st = _res(first).get("arms") or {}
    joints = {a: np.asarray(st[a]["joints"], float) for a in ("left", "right")}
    plan = _choose(joints, arms, c, goal, axis, turn, zg, hop, speed)
    if plan is None or plan["move"] == 0 and plan["turn"] == 0:
        return reply(False, "unreachable", "no arm can grip the T where it is and move it (robo's planner); nothing "
                     "moved", "plan")
    a, yg = plan["arm"], plan["yaw"]
    p, part = plan["to"], plan["turn"] * turn
    out.update(arm=a, grip_xy=[round(float(v), 4) for v in c], grip_yaw=round(yg, 1), moved=plan["move"],
               turned=plan["turn"], left_mm=plan["left_mm"], left_deg=plan["left_deg"], planned_steps=plan["steps"])

    if "retreat" in plan:
        other = _other(a)
        tcp = _res(robo.status()).get("arms", {}).get(other, {}).get("tcp", {}).get("xyz")
        side = -1.0 if other == "left" else 1.0
        fail = move("retreat", other, xyz=[tcp[0] + side * 0.15, tcp[1], 0.88], rpy=[0, 0, 0], speed=FAST)
        if fail:
            fail = move("retreat", other, xyz=[tcp[0] + side * 0.25, -0.25, 0.88], rpy=[0, 0, 0], speed=FAST)
            if fail:
                return fail
    if (_res(robo.status()).get("arms", {}).get(a, {}).get("gripper") or 0) < OPEN - 0.05:
        last.append(robo.gripper(a, OPEN))
    fail = move("approach", a, xyz=[c[0], c[1], hop], rpy=[0, 0, yg], speed=FAST)
    if fail:
        return fail
    fail = move("down", a, xyz=[c[0], c[1], zg], rpy=[0, 0, yg], path="line")
    if fail:
        return fail
    last.append(robo.gripper(a, 0))
    gap = float(_res(robo.status()).get("arms", {}).get(a, {}).get("gap") or 0.0)
    out["gap"] = round(gap, 4)
    if gap < GAP_HELD:
        last.append(robo.gripper(a, OPEN))
        move("up", a, xyz=[c[0], c[1], hop + 0.03], path="line", speed=FAST)
        return reply(False, "missed", "the fingers closed on nothing; measure again with t_offset", "grip")
    for xy, yaw in _pieces(c, p, yg, part):
        fail = move("slide", a, xyz=[xy[0], xy[1], zg], rpy=[0, 0, yaw], path="line", speed=speed)
        if fail:
            last.append(robo.gripper(a, OPEN))
            return fail
    last.append(robo.gripper(a, OPEN))
    fail = move("up", a, xyz=[p[0], p[1], hop + 0.03], path="line", speed=FAST)
    if fail:
        return fail
    side = -1.0 if a == "left" else 1.0
    fail = move("aside", a, xyz=[p[0] + side * ASIDE, p[1], hop + 0.03], path="line", speed=FAST)
    if fail:
        return fail
    last.append(robo.status())
    return reply(True)
