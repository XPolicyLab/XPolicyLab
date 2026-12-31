import numpy as np

from tools.put_bottles_into_dustbin._common import (EMPTY, PARK, PARK_LEFT_TO_BIN, TABLE_Z, _bin, _code, _plan,
                                                    _reply, _sees, _status)


def park(robo, bin=None, arms=("right", "left")):
    """Move the given arms (empty-handed) to the look pose, one after the other at speed 2. ~25 steps per arm.

    The look pose (the robot's own): high over the start pose, fingertips tipped 30 deg away from you. A parked
    arm hides nothing of the table in the head image, and its wrist camera sees its half of the table, so
    robo.locate measures the bottles there in two views (no look_at needed). bin: the dustbin's locate result
    from the head camera (needs_second_view is fine): the left hand then takes the look pose whose wrist camera
    also sees the dustbin's place (the default one, else one turned further toward it), so locate the dustbin
    again after park. Call it first thing in the episode, after locating the dustbin from the start pose.
    An arm lower than 0.85 m first rises straight up 5 cm.

    Returns result: steps, tcp (of the arms moved), sees_bin (the left wrist camera has the dustbin's place in
    view; None without bin). ok False with error move_failed (see arm and code) or bad_args.
    """
    arms = [arms] if isinstance(arms, str) else list(arms)
    if not arms or any(a not in ("left", "right") for a in arms):
        return {"ok": False, "result": {}, "error": {"code": "bad_args", "message": "arms: 'left', 'right' or both"}}
    now, st = _status(robo)
    if now is None:
        return {"ok": False, "result": {}, "error": {"code": "status_failed", "message": "robo.status() failed"}}
    start_left = st.get("steps_left")
    point = None
    if bin is not None:
        try:
            bx, by, top = _bin(bin)
            point = [bx, by, min(top, TABLE_Z)]
        except (KeyError, TypeError, ValueError, IndexError):
            point = None
    r = st
    sees = None
    for a in arms:
        now, _ = _status(robo)
        xyz = (now[a].get("tcp") or {}).get("xyz") or [0, 0, 1]
        if xyz[2] < 0.85:
            r = robo.move(a, xyz=[0.0, 0.0, 0.05], relative=True, speed=EMPTY, path="line")
            now, _ = _status(robo)
        pose = PARK[a]
        if a == "left" and point is not None:
            q = np.asarray(now["left"]["joints"], float)
            qo = np.asarray(now["right"]["joints"], float)
            sees = False
            for cand in (PARK["left"],) + PARK_LEFT_TO_BIN:
                p = _plan("left", q, qo, cand[0], cand[1], EMPTY)
                if p is not None and _sees("left", p[0], point):
                    pose, sees = cand, True
                    break
        r = robo.move(a, xyz=pose[0], rpy=pose[1], speed=EMPTY)
        if not r.get("ok"):
            return _reply(False, start_left, r, "move_failed", f"{a} arm: {_code(r)}", arm=a)
    now, _ = _status(robo)
    tcp = {a: (now[a].get("tcp") if now else None) for a in arms}
    return _reply(True, start_left, r, tcp=tcp, sees_bin=sees)
