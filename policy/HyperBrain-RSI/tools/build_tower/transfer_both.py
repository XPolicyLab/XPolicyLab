from tools.build_tower._common import _EPS, _REACH_ERRORS, _cheaper_rpy, _code, _fail, _status, _turn


def transfer_both(robo, left_xyz, right_xyz, clear_z, left_rpy=None, right_rpy=None, either_yaw=True):
    """Move both arms together straight up to clear_z, level across, then straight down (one move_both per leg).

    For a board held by both grippers, and for both empty arms approaching or leaving the tower.
    The arms always move together (a held board would tear if one moved alone), on straight
    lines, with no tilt retry. left_xyz / right_xyz: final TCP points [x, y, z]; left_rpy /
    right_rpy: final orientations (None keeps the current one), reached during the level leg.
    clear_z (required): TCP height of the level leg (the higher arm's height when an arm is
    already above it), chosen as in transfer(); a board's hang = (TCP z when you closed on it) -
    (the table top 0.765).
    With both arms on one board keep the TCPs at least 0.21 m apart in x: closer pairs collided at
    the forearms.

    Legs (a leg skipped when neither arm moves in it): "vertical" (each arm straight up to the
    level height), "level" (at that height to above its target, turning), "final" (straight down
    to the targets). When the level leg cannot turn while crossing (unreachable/no_line), both
    wrists turn in place at the level height first (leg "turn"), then cross.
    either_yaw: yaw and yaw + 180 are the same grasp, so for each arm whose rpy turns its wrist the
    tool takes whichever of the two robo's planner reaches in fewer steps (result "rpy" says which).
    False keeps the rpy exactly. A board held by both grippers is carried without turning (rpy None).
    Returns {"ok", "result": {"left": tcp, "right": tcp, "rpy": {"left", "right"} turned to (None: kept),
    "legs": [{"leg", "steps"}], "steps"},
    "error", "steps_used", "steps_left"}. On failure ok is False, error {"code", "message", "leg"}
    names the leg and nothing moved in it; result has both tcps and the legs done. On "collision"
    spread the TCPs further apart; on "unreachable"/"no_line" choose other targets or clear_z.
    """
    if left_xyz is None or right_xyz is None or len(left_xyz) != 3 or len(right_xyz) != 3 or clear_z is None:
        return _fail("bad_arguments", "give left_xyz, right_xyz ([x, y, z]) and clear_z")
    arms, st = _status(robo)
    if arms is None:
        return _fail("status_failed", "robo.status() failed", st)
    start_steps = st.get("steps_used")
    cur = {a: arms[a]["tcp"] for a in ("left", "right")}
    level_z = max(float(clear_z), cur["left"]["xyz"][2], cur["right"]["xyz"][2])
    target = {"left": (list(left_xyz), left_rpy), "right": (list(right_xyz), right_rpy)}
    if either_yaw:
        for a in ("left", "right"):
            (x, y, _), r = target[a]
            if r is not None and _turn(r, cur[a]["rpy"]) > 1.0:
                target[a] = (target[a][0], _cheaper_rpy(arms, a, [x, y, level_z], r)[0])

    def leg_move(a, leg):
        x0, y0, z0 = cur[a]["xyz"]
        (x, y, z), r = target[a]
        if leg == "vertical":
            return {"xyz": [x0, y0, level_z], "path": "line"}, level_z - z0 > _EPS
        if leg == "level":
            d = {"xyz": [x, y, level_z], "path": "line"}
            turn = False
            if r is not None:
                d["rpy"] = [float(v) for v in r]
                turn = _turn(r, cur[a]["rpy"]) > 1.0
            return d, ((x - x0) ** 2 + (y - y0) ** 2) ** 0.5 > _EPS or turn
        return {"xyz": [x, y, z], "path": "line"}, abs(z - level_z) > _EPS

    legs, last = [], st
    for leg in ("vertical", "level", "final"):
        (dl, ml), (dr, mr) = leg_move("left", leg), leg_move("right", leg)
        if not (ml or mr):
            continue
        reply = robo.move_both(left=dl, right=dr)
        if (not reply.get("ok") and leg == "level" and _code(reply) in _REACH_ERRORS
                and ("rpy" in dl or "rpy" in dr)):
            turn = {}
            for a, d in (("left", dl), ("right", dr)):
                turn[a] = {"xyz": [cur[a]["xyz"][0], cur[a]["xyz"][1], level_z], "path": "line"}
                if "rpy" in d:
                    turn[a]["rpy"] = d["rpy"]
            turn_reply = robo.move_both(left=turn["left"], right=turn["right"])
            if turn_reply.get("ok"):
                legs.append({"leg": "turn", "steps": (turn_reply.get("result") or {}).get("steps")})
                reply = robo.move_both(left={"xyz": dl["xyz"], "path": "line"},
                                       right={"xyz": dr["xyz"], "path": "line"})
        if not reply.get("ok"):
            now, _ = _status(robo)
            err = reply.get("error") or {}
            return _fail(err.get("code", "failed"), f"{leg} leg: {err.get('message', '')}", reply, leg=leg,
                         left=now["left"]["tcp"] if now else None,
                         right=now["right"]["tcp"] if now else None, legs=legs)
        last = reply
        legs.append({"leg": leg, "steps": (reply.get("result") or {}).get("steps")})
    now, st_end = _status(robo)
    end = st_end if now else last
    end_steps = end.get("steps_used")
    return {"ok": True,
            "result": {"left": now["left"]["tcp"] if now else None, "right": now["right"]["tcp"] if now else None,
                       "rpy": {a: None if target[a][1] is None else [round(float(v), 1) for v in target[a][1]]
                               for a in ("left", "right")},
                       "legs": legs,
                       "steps": (end_steps - start_steps) if None not in (end_steps, start_steps) else None},
            "error": None, "steps_used": end_steps, "steps_left": end.get("steps_left")}
