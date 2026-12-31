from tools.arrange_largest_number_random._digit import ARMS, EMPTY, PARK, _code, _res


def park(robo, arms=ARMS):
    """Move the given arms (empty-handed) to the look pose. ~40 steps for both, ~20 for one.

    The look pose (the robot's own): high over the start pose, fingertips tipped 30 deg away from you. A parked
    arm hides nothing of the table in the head image (at the start pose the fingers hide digits near the robot's
    sides) and its wrist camera sees its half of the table. Call it with both arms first thing in the episode,
    then robo.obs() and read the digits and the pads. place_digit and look_digit start from here.
    An arm lower than 0.85 m first rises straight up 5 cm. Both arms: one move_both (one arm at a time when that
    is refused).

    Returns a robo-style dict with steps_used and steps_left; result: steps, tcp (of the arms moved). ok False
    with error bad_args (nothing moved) or move_failed (see result arm and the message).
    """
    st = robo.status()
    start = st.get("steps_used") or 0
    reply = st

    def done(ok=True, code=None, message="", **res):
        res["steps"] = (reply.get("steps_used") or start) - start
        return {"ok": ok, "fn": "park", "result": res, "error": None if ok else {"code": code, "message": message},
                "steps_used": reply.get("steps_used"), "steps_left": reply.get("steps_left")}

    arms = [arms] if isinstance(arms, str) else list(arms)
    if not arms or any(a not in ARMS for a in arms):
        return done(False, "bad_args", "arms: 'left', 'right' or both")
    now = _res(st).get("arms") or {}
    for a in arms:
        xyz = ((now.get(a) or {}).get("tcp") or {}).get("xyz") or [0.0, 0.0, 1.0]
        if xyz[2] < 0.85:
            reply = robo.move(a, xyz=[0.0, 0.0, 0.05], relative=True, speed=EMPTY, path="line")
    todo = list(arms)
    if len(arms) == 2:
        reply = robo.move_both(left={"xyz": PARK["left"][0], "rpy": PARK["left"][1]},
                               right={"xyz": PARK["right"][0], "rpy": PARK["right"][1]}, speed=EMPTY)
        if reply.get("ok"):
            todo = []
    for a in todo:
        reply = robo.move(a, xyz=PARK[a][0], rpy=PARK[a][1], speed=EMPTY)
        if not reply.get("ok"):
            return done(False, "move_failed", f"{a} arm: {_code(reply)}", arm=a)
    now = _res(robo.status()).get("arms") or {}
    return done(tcp={a: (now.get(a) or {}).get("tcp") for a in arms})
