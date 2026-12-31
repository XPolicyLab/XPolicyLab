import numpy as np

from robo import motion

ARMS = ("left", "right")
START = {"left": [-0.3, -0.2, 0.92], "right": [0.3, -0.2, 0.92]}
CARRY_Z = 0.98
ROLLS = (90, 80, 70, 60)
APPROACH = ((0.09, 0.05), (0.07, 0.06), (0.06, 0.10), (0.11, 0.0))
POUR_OFFSET = 0.055
TILT = 120
HANDOVER = [(x, y) for y in (-0.08, -0.04, -0.12) for x in (0.0, 0.05, -0.05, 0.10, -0.10)]
KEEP_CLEAR = 0.13


def _other(arm):
    return "right" if arm == "left" else "left"


def _side(arm):
    return -1.0 if arm == "left" else 1.0


def _joints(robo):
    st = robo.status()
    if not st.get("ok"):
        return None, st
    arms = st["result"]["arms"]
    return {a: np.asarray(arms[a]["joints"], float) for a in ARMS}, st


def _plan(arm, q, q_other, xyz, rpy, line=True):
    p = motion.plan_move(arm, q, xyz=[float(v) for v in xyz], rpy=[float(v) for v in rpy], q_other=q_other,
                         line_only=line)
    if not p.get("ok"):
        return None
    return np.asarray(p["path"][-1], float), int(p.get("steps") or 0)


def _chain(arm, q, q_other, legs):
    total = 0
    for xyz, rpy, line in legs:
        r = _plan(arm, q, q_other, xyz, rpy, line)
        if r is None:
            return None
        q, n = r
        total += n
    return q, total


def _grasp_legs(arm, q, cup, roll, back, up):
    here = motion.tcp_state(arm, q)["xyz"]
    x, y, z = cup
    legs = []
    if here[2] < CARRY_Z - 0.005:
        legs.append(([here[0], here[1], CARRY_Z], None, True))
    legs += [([x, y - back, CARRY_Z], [roll, 0, 0], False),
             ([x, y - back, z + up], [roll, 0, 0], True),
             ([x, y, z], [roll, 0, 0], True)]
    return legs


def _plan_grasp(arm, q, q_other, cup):
    for roll in ROLLS:
        for back, up in APPROACH:
            legs = [(xyz, rpy if rpy is not None else list(motion.tcp_state(arm, q)["rpy"]), line)
                    for xyz, rpy, line in _grasp_legs(arm, q, cup, roll, back, up)]
            r = _chain(arm, q, q_other, legs)
            if r:
                return roll, back, up, r[0], r[1]
    return None


def _pour_point(arm, vase):
    return [float(vase[0]) + _side(arm) * POUR_OFFSET, float(vase[1]), CARRY_Z]


def _plan_pour(arm, q, q_other, vase, roll):
    here = motion.tcp_state(arm, q)["xyz"]
    p = _pour_point(arm, vase)
    legs = [([here[0], here[1], CARRY_Z], [roll, 0, 0], True), (p, [roll, 0, 0], False),
            (p, [roll, -_side(arm) * TILT, 0], False), (p, [roll, 0, 0], False)]
    return _chain(arm, q, q_other, legs)


def _fail(code, message, reply=None, **result):
    reply = reply or {}
    return {"ok": False, "result": result, "error": {"code": code, "message": message},
            "steps_used": reply.get("steps_used"), "steps_left": reply.get("steps_left")}


def _ended(reply):
    r = reply.get("result") if isinstance(reply, dict) else None
    r = r if isinstance(r, dict) else {}
    return bool(r.get("episode_ended") or r.get("interrupted")) or \
        ((reply or {}).get("error") or {}).get("code") == "episode_ended"


def _xyz(v):
    if isinstance(v, dict):
        r = v.get("result") if isinstance(v.get("result"), dict) else v
        c = r.get("center_xyz")
        return None if c is None else [float(t) for t in c]
    try:
        return [float(t) for t in v][:3]
    except (TypeError, ValueError):
        return None
