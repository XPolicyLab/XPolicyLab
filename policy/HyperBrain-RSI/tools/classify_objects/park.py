from tools.classify_objects._common import EMPTY, PARK, _code, _reply, _status


def park(robo, arms=("left", "right")):
    """Move the given arms (empty-handed) to the look pose. ~40 steps for both, ~20 for one.

    The look pose (the robot's own): high over the start pose, fingertips tipped 30 deg away from you. A
    parked arm hides nothing of the table in the head image, and its wrist camera sees its half of the
    table, so robo.locate measures the objects there in two views (no look_at needed). Call it with both
    arms first thing in the episode, then robo.obs() and locate; with one arm when that arm is done and the
    other arm takes over (the parked one is out of its way).
    An arm lower than 0.85 m first rises straight up 5 cm. Both arms: one move_both (one arm at a time
    when that is refused).

    Returns result: steps, tcp (of the arms moved). ok False with error move_failed (see arm and code).
    """
    arms = [arms] if isinstance(arms, str) else list(arms)
    if not arms or any(a not in ("left", "right") for a in arms):
        return {"ok": False, "result": {}, "error": {"code": "bad_args", "message": "arms: 'left', 'right' or both"}}
    now, st = _status(robo)
    if now is None:
        return {"ok": False, "result": {}, "error": {"code": "status_failed", "message": "robo.status() failed"}}
    start_left = st.get("steps_left")
    r = st
    for a in arms:
        xyz = (now[a].get("tcp") or {}).get("xyz") or [0, 0, 1]
        if xyz[2] < 0.85:
            r = robo.move(a, xyz=[0.0, 0.0, 0.05], relative=True, speed=EMPTY, path="line")
    todo = list(arms)
    if len(arms) == 2:
        r = robo.move_both(left={"xyz": PARK["left"][0], "rpy": PARK["left"][1]},
                           right={"xyz": PARK["right"][0], "rpy": PARK["right"][1]})
        if r.get("ok"):
            todo = []
    for a in todo:
        r = robo.move(a, xyz=PARK[a][0], rpy=PARK[a][1], speed=EMPTY)
        if not r.get("ok"):
            return _reply(False, start_left, r, "move_failed", f"{a} arm: {_code(r)}", arm=a)
    now, _ = _status(robo)
    tcp = {a: (now[a].get("tcp") if now else None) for a in arms}
    return _reply(True, start_left, r, tcp=tcp)
