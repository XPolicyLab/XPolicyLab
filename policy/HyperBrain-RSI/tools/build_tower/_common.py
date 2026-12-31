from robo import motion

_TILTS = ((10, 0), (-10, 0), (0, 10), (0, -10), (20, 0), (-20, 0), (0, 20), (0, -20))

_REACH_ERRORS = ("unreachable", "no_line")

_EPS = 0.002

def _status(robo):
    st = robo.status()
    if not st.get("ok"):
        return None, st
    return st["result"]["arms"], st

def _code(reply):
    return (reply.get("error") or {}).get("code")

def _fail(code, message, reply=None, leg=None, **result):
    reply = reply or {}
    error = {"code": code, "message": message}
    if leg:
        error["leg"] = leg
    return {"ok": False, "result": result, "error": error,
            "steps_used": reply.get("steps_used"), "steps_left": reply.get("steps_left")}

def _turn(a, b):
    return max(abs(((x - y) + 180.0) % 360.0 - 180.0) for x, y in zip(a, b))

def _leg(robo, arm, xyz, rpy, speed, prefer=(0, 0)):
    offsets = [(0, 0)]
    if tuple(prefer) != (0, 0):
        offsets.append(tuple(prefer))
    offsets += [t for t in _TILTS if t not in offsets]
    reply = None
    for dr, dp in offsets:
        cand = [float(rpy[0]) + dr, float(rpy[1]) + dp, float(rpy[2])]
        reply = robo.move(arm, xyz=[float(v) for v in xyz], rpy=cand, speed=speed, path="line")
        if reply.get("ok"):
            return reply, (dr, dp)
        if _code(reply) not in _REACH_ERRORS:
            break
    return reply, None


def _flip(rpy):
    return [float(rpy[0]), float(rpy[1]), (float(rpy[2]) + 360.0) % 360.0 - 180.0]


def _planned_steps(arms, arm, xyz, rpy, line=True):
    other = "right" if arm == "left" else "left"
    plan = motion.plan_move(arm, arms[arm]["joints"], xyz=[float(v) for v in xyz], rpy=[float(v) for v in rpy],
                            q_other=arms[other]["joints"], line_only=line)
    return plan.get("steps") if plan.get("ok") else None


def _cheaper_rpy(arms, arm, xyz, rpy, line=True):
    best = ([float(v) for v in rpy], None)
    for cand in ([float(v) for v in rpy], _flip(rpy)):
        n = _planned_steps(arms, arm, xyz, cand, line)
        if n is not None and (best[1] is None or n < best[1]):
            best = (cand, n)
    return best
