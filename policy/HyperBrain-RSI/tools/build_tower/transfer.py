from tools.build_tower._common import _EPS, _REACH_ERRORS, _cheaper_rpy, _code, _fail, _leg, _status, _turn


def transfer(robo, arm, xyz, rpy=None, clear_z=None, speed=1.0, either_yaw=True):
    """Move one arm straight up to clear_z, level across to above xyz, then straight down to xyz.

    Use it for every move that crosses or approaches the tower, empty or holding a piece: moves
    that sank while crossing the tower, or crossed it with the held piece or the open fingertips
    below the tower's top, knocked placed pieces over.

    arm: "left" or "right". xyz: the final TCP point [x, y, z]. rpy: the final gripper
    orientation (degrees); None keeps the current one. The wrist turns to rpy during the level leg.
    either_yaw: every piece of this task is the same grasp at yaw and yaw + 180, so when rpy turns the
    wrist the tool takes whichever of the two robo's planner reaches in fewer steps (result "rpy" says
    which); wrist turns the long way round cost 50-190 steps. False keeps rpy exactly.
    clear_z (required): TCP height of the level leg (the current height when the TCP is already
    higher). Choose it so the lowest point of what the arm carries passes 1-1.5 cm above the
    highest piece under the path:
      lowest point = clear_z - hang; hang = 0.008 m for empty or open fingers; for a held piece
      hang = (TCP z when you closed on it) - (its bottom z then: the table top 0.765 when it lay
      on the table).
      Tower top = the top_z locate measured, or for a piece you placed: (TCP z at its release)
      + (its top_z - TCP z when you grasped it), both from your own records.
    To slide out sideways after a release when straight up is out of reach, pass clear_z = the
    current TCP z: the level leg then runs at the release height.
    speed: as in robo.move, for all legs; keep the default full speed, also when carrying (a carry at
    half speed takes about twice the steps).

    Legs, each a straight line, a leg with nothing to do skipped:
      "vertical": straight up from the current TCP to the level height, current orientation;
      "level":    at that height to above xyz, turning to rpy;
      "final":    straight down (or up) to xyz at rpy.
    A leg that fails as unreachable or no_line is retried with the fingertips tilted (roll or
    pitch by 10, then 20 deg; the tilt that worked for the previous leg first). A failed try costs
    no steps. Each leg tries the requested orientation first, so a piece ends level when it can.
    When the level leg cannot turn while crossing, the wrist turns in place at the level height
    first (leg "turn"), then crosses.

    Returns {"ok", "result": {"tcp": {"xyz", "rpy"}, "rpy": the orientation turned to, "legs": [{"leg", "to", "rpy", "steps"}],
    "tilted": True when a leg needed a tilt, "steps": steps spent}, "error", "steps_used",
    "steps_left"}. On failure ok is False and error {"code", "message", "leg"} names the leg;
    nothing moved in that leg, and result {"tcp", "legs"} says where the arm is and what was done.
    On "collision" (with the other arm) move the other arm away and call again; on
    "unreachable"/"no_line" choose another target or a clear_z that still clears, or slide out
    sideways first.
    Start from a pointing-down pose (the start pose points sideways: move to pointing down first).
    """
    if arm not in ("left", "right"):
        return _fail("bad_arguments", "arm must be 'left' or 'right'")
    if xyz is None or len(xyz) != 3 or clear_z is None:
        return _fail("bad_arguments", "give xyz [x, y, z] and clear_z (TCP height of the level leg)")
    arms, st = _status(robo)
    if arms is None:
        return _fail("status_failed", "robo.status() failed", st)
    start_steps = st.get("steps_used")
    x0, y0, z0 = arms[arm]["tcp"]["xyz"]
    rpy0 = list(arms[arm]["tcp"]["rpy"])
    want = list(rpy) if rpy is not None else rpy0
    level_z = max(float(clear_z), z0)
    if rpy is not None and either_yaw and _turn(want, rpy0) > 1.0:
        want, _ = _cheaper_rpy(arms, arm, [xyz[0], xyz[1], level_z], want)

    plan = []
    if level_z - z0 > _EPS:
        plan.append(("vertical", [x0, y0, level_z], rpy0))
    if ((xyz[0] - x0) ** 2 + (xyz[1] - y0) ** 2) ** 0.5 > _EPS or _turn(want, rpy0) > 1.0:
        plan.append(("level", [xyz[0], xyz[1], level_z], want))
    if abs(xyz[2] - level_z) > _EPS:
        plan.append(("final", list(xyz), want))

    legs, offset, last, tilted = [], (0, 0), st, False
    for name, point, leg_rpy in plan:
        reply, got = _leg(robo, arm, point, leg_rpy, speed, prefer=offset)
        if got is None and name == "level" and _code(reply) in _REACH_ERRORS and _turn(want, rpy0) > 1.0:
            here = [x0, y0, level_z]
            turn_reply, turn_got = _leg(robo, arm, here, leg_rpy, speed, prefer=offset)
            if turn_got is not None:
                offset, tilted = turn_got, tilted or turn_got != (0, 0)
                legs.append({"leg": "turn", "to": [round(v, 4) for v in here],
                             "rpy": [round(leg_rpy[0] + turn_got[0], 1), round(leg_rpy[1] + turn_got[1], 1),
                                     round(leg_rpy[2], 1)],
                             "steps": (turn_reply.get("result") or {}).get("steps")})
                reply, got = _leg(robo, arm, point, leg_rpy, speed, prefer=offset)
        if got is None:
            now, _ = _status(robo)
            err = reply.get("error") or {}
            return _fail(err.get("code", "failed"),
                         f"{name} leg to {[round(v, 4) for v in point]}: {err.get('message', '')}",
                         reply, leg=name, tcp=now[arm]["tcp"] if now else None, legs=legs)
        offset, last = got, reply
        tilted = tilted or got != (0, 0)
        legs.append({"leg": name, "to": [round(v, 4) for v in point],
                     "rpy": [round(leg_rpy[0] + got[0], 1), round(leg_rpy[1] + got[1], 1), round(leg_rpy[2], 1)],
                     "steps": (reply.get("result") or {}).get("steps")})
    now, st_end = _status(robo)
    end = st_end if now else last
    end_steps = end.get("steps_used")
    return {"ok": True,
            "result": {"tcp": now[arm]["tcp"] if now else None, "rpy": [round(v, 1) for v in want], "legs": legs,
                       "tilted": tilted,
                       "steps": (end_steps - start_steps) if None not in (end_steps, start_steps) else None},
            "error": None, "steps_used": end_steps, "steps_left": end.get("steps_left")}
