import math

import numpy as np

from robo import motion

TABLE_Z = 0.765
TIP = 0.0076
ARMS = ("left", "right")
PARK = {"left": ([-0.30, -0.12, 1.10], [30.0, 0.0, 0.0]), "right": ([0.30, -0.12, 1.10], [30.0, 0.0, 0.0])}
GRASP_Z = TABLE_Z + 0.009
CARRY_Z = TABLE_Z + 0.10
HOVERS = (CARRY_Z, TABLE_Z + 0.075, TABLE_Z + 0.05)
SEAT = 0.0005
FAST = 2.0
HOLD = 1.0
DOWN = 0.3
TURN = 150.0
TWIST = 3.0
UNWIND = 5.0
Q6_START = -2.95
STROKE_STEPS = 80
BOLT_FROM = 0.035
BOLT_PAST = 0.02
TABLE_FROM = 0.006
TABLE_PAST = (0.0035, 0.0025, 0.0015)
TOUCH_SPEED = 0.05
SPOTS = tuple(sorted(((x, y) for x in (0.04, 0.08, 0.12, 0.16) for y in (-0.04, -0.08, -0.12, -0.16, -0.20, -0.24)),
                    key=lambda p: abs(p[0] - 0.06) + abs(p[1] + 0.12)))
ROOM = 0.07


def _other(arm):
    return "right" if arm == "left" else "left"


def _side(x):
    return "left" if x < 0 else "right"


class _Run:

    def __init__(self, robo):
        self.robo, self.log, self.last, self.phase = robo, [], {}, "start"

    def call(self, fn, *args, **kw):
        r = getattr(self.robo, fn)(*args, **kw)
        if isinstance(r, dict):
            self.last = r
        ok = isinstance(r, dict) and r.get("ok")
        if not ok:
            self.log.append({"phase": self.phase, "fn": fn, "error": (r or {}).get("error") if isinstance(r, dict) else r})
        return r if isinstance(r, dict) else {"ok": False, "error": {"code": "bad_reply", "message": str(r)}}

    def ended(self):
        res = self.last.get("result") if isinstance(self.last.get("result"), dict) else {}
        return bool(res.get("episode_ended")) or (self.last.get("steps_left") == 0)

    def left(self):
        v = self.last.get("steps_left")
        return 10 ** 6 if v is None else int(v)

    def arms(self):
        r = self.call("status")
        return (r.get("result") or {}).get("arms") if r.get("ok") else None

    def q(self):
        a = self.arms()
        return {k: np.asarray(a[k]["joints"], float) for k in ARMS} if a else None

    def move(self, arm, xyz=None, rpy=None, speed=1.0, line=False, relative=False):
        kw = {"speed": speed, "path": "line" if line else "auto", "relative": relative}
        if xyz is not None:
            kw["xyz"] = [float(v) for v in xyz]
        if rpy is not None:
            kw["rpy"] = [float(v) for v in rpy]
        return self.call("move", arm, **kw).get("ok", False)

    def turn(self, arms, deg, speed):
        t = {"xyz": [0.0, 0.0, 0.0], "rpy": [0.0, 0.0, float(deg)], "relative": True, "path": "line"}
        if len(arms) == 1:
            return self.move(arms[0], t["xyz"], t["rpy"], speed, True, True)
        return self.call("move_both", left=dict(t), right=dict(t), speed=speed).get("ok", False)

    def grip(self, arms, value):
        return self.call("gripper", arms[0] if len(arms) == 1 else "both", float(value)).get("ok", False)


def _grip_yaws(nut_yaw):
    base = (float(nut_yaw) + 90.0) % 60.0 - 90.0
    return [base + 60.0 * k for k in range(4) if -90.0 <= base + 60.0 * k <= 90.0]


def _pick_plan(arm, q, xy, nut_yaw, low=GRASP_Z):
    for hz in HOVERS:
        best = None
        for yaw in _grip_yaws(nut_yaw):
            a = motion.plan_move(arm, q[arm], [xy[0], xy[1], hz], [0.0, 0.0, yaw], q_other=q[_other(arm)], speed=FAST)
            if not a.get("ok"):
                continue
            b = motion.plan_move(arm, np.asarray(a["path"][-1], float), [xy[0], xy[1], low], [0.0, 0.0, yaw],
                                 q_other=q[_other(arm)], line_only=True)
            if b.get("ok") and (best is None or a["steps"] < best[1]):
                best = (yaw, a["steps"], hz)
        if best is not None:
            return best
    return None


def _free(xy, things, room=ROOM):
    return all(math.hypot(xy[0] - t[0], xy[1] - t[1]) >= room for t in things)


def _relay_spot(arm, q, things, yaw):
    s = -1.0 if arm == "left" else 1.0
    for x, y in SPOTS:
        xy = [s * x, y]
        if _free(xy, things) and _pick_plan(_other(arm), q, xy, yaw, GRASP_Z + 0.001) and _pick_plan(arm, q, xy, yaw):
            return xy
    return None


def _hover(run, arm, xy, hz, rpy, speed):
    for z in [h for h in HOVERS if h <= hz + 1e-6]:
        if run.move(arm, [xy[0], xy[1], z], rpy, speed):
            return z
    return None


def _pick(run, arm, xy, yaw, hz):
    run.phase = f"{arm}: pick"
    z = _hover(run, arm, xy, hz, [0.0, 0.0, yaw], FAST)
    return (z is not None
            and run.move(arm, [xy[0], xy[1], GRASP_Z], [0.0, 0.0, yaw], HOLD, line=True)
            and run.grip([arm], 0.0)
            and run.move(arm, [xy[0], xy[1], z], None, 0.5, line=True))


def _set_down(run, arm, xy, hz):
    run.phase = f"{arm}: set down"
    hz = _hover(run, arm, xy, hz, None, HOLD)
    return (hz is not None
            and run.move(arm, [xy[0], xy[1], GRASP_Z + 0.001], None, DOWN, line=True)
            and run.grip([arm], 1.0)
            and run.move(arm, [xy[0], xy[1], hz], None, FAST, line=True))


def _set_on(run, arm, bxy, top):
    run.phase = f"{arm}: set on"
    if not run.move(arm, [bxy[0], bxy[1], CARRY_Z], None, HOLD):
        return False
    for _ in range(3):
        a = run.arms()
        if a is None:
            return False
        need = float(a[arm]["joints"][5]) - Q6_START
        if abs(need) < 0.1:
            break
        if not run.turn([arm], max(-170.0, min(170.0, math.degrees(need))), UNWIND):
            return False
    return run.move(arm, [bxy[0], bxy[1], top - SEAT + (GRASP_Z - TABLE_Z)], None, DOWN, line=True)


def _strokes(run, arms, n):
    for s in range(n):
        run.phase = f"{'+'.join(arms)}: stroke {s + 1} of {n}"
        if s and not run.grip(arms, 0.0):
            return s
        if not (run.turn(arms, -TURN, TWIST) and run.turn(arms, -TURN, TWIST)):
            return s
        if not run.grip(arms, 1.0):
            return s
        if s + 1 < n and not (run.turn(arms, TURN, UNWIND) and run.turn(arms, TURN, UNWIND)):
            return s + 1
    return n


def _touch(run, arm, xy, z_expect, yaw, start, past):
    z0 = z_expect + TIP + start
    if not run.move(arm, [xy[0], xy[1], z0], [0.0, 0.0, yaw], FAST):
        return None
    q = run.q()
    aim = next((z_expect + TIP - p for p in past if q is not None
                and motion.plan_move(arm, q[arm], [xy[0], xy[1], z_expect + TIP - p], None, q_other=q[_other(arm)],
                                     line_only=True).get("ok")), None)
    if aim is None:
        return None
    r = run.call("move", arm, xyz=[xy[0], xy[1], aim], speed=TOUCH_SPEED, path="line")
    tcp = ((r.get("result") or {}).get("tcp") or {}).get("xyz") if r.get("ok") else None
    run.move(arm, [xy[0], xy[1], z0], None, FAST, line=True)
    if tcp is None or float(tcp[2]) < aim + 0.001:
        return None
    return float(tcp[2])


def _bolt_top(run, arm, bxy, guess, things):
    run.phase = f"{arm}: touch the bolt's top"
    if not run.grip([arm], 0.0):
        return None
    zb = _touch(run, arm, bxy, guess, 0.0, BOLT_FROM, (BOLT_PAST,))
    if zb is None:
        return None
    for dx, dy in ((0.0, 0.08), (0.08, 0.0), (-0.08, 0.0), (0.0, -0.08)):
        t = [bxy[0] + dx, bxy[1] + dy]
        if _free(t, [p for p in things if math.hypot(p[0] - bxy[0], p[1] - bxy[1]) > 0.01]):
            zt = _touch(run, arm, t, TABLE_Z, 0.0, TABLE_FROM, TABLE_PAST)
            run.grip([arm], 1.0)
            return None if zt is None else TABLE_Z + zb - zt
    run.grip([arm], 1.0)
    return zb - TIP
