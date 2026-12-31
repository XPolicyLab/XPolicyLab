import math

import numpy as np

from robo import motion

LOW_Z = 0.773
GRIP_Z = 0.774
HOVER_Z = 0.81
LIFT_Z = 0.83
ARC_Z = 0.86
OVER_Z = 0.86
LET_Z = 0.815
TIP = 30.0
HEM_BACK = 0.03
HEM_Z = 0.83
FLIP_Z = 0.87
FLIP_TIP = 50.0
FLIP = 0.65
RISE = 0.04
FAST = 2.0
CARRY = 1.0
SLOW = 0.8
GRIP_IN = 0.02
ACROSS = 0.4
INWARD = 0.1
HEM_IN = 0.08
HEM_UP = 0.05
CORNER_IN = 0.0
LEANS = (20.0, 35.0)
PAST = 0.05
SLEEVE_OK = 0.3
HEM_OK = 0.2
GRIPPER = 15
HOME = 50
DONE_AFTER = 150
ASIDE = ((0.22, -0.30, 0.88), (0.30, -0.32, 0.90), (0.38, -0.32, 0.90))


def _res(r):
    return r.get("result") if isinstance(r, dict) and isinstance(r.get("result"), dict) else (r or {})


def _xy(p):
    if isinstance(p, dict):
        p = _res(p).get("xyz")
    try:
        v = np.array([float(p[0]), float(p[1])])
    except (TypeError, ValueError, IndexError):
        return None
    return v if np.all(np.isfinite(v)) else None


def _frame(g):
    try:
        hem = {s: _xy(g[f"{s}_hem"]) for s in ("left", "right")}
        sh = {s: _xy(g[f"{s}_shoulder"]) for s in ("left", "right")}
    except (KeyError, TypeError):
        return None
    if any(v is None for v in list(hem.values()) + list(sh.values())):
        return None
    across = hem["right"] - hem["left"]
    if np.linalg.norm(across) < 1e-3:
        return None
    t = math.degrees(math.atan2(across[1], across[0]))
    up = np.array([-across[1], across[0]]) / np.linalg.norm(across)
    length = float(np.dot((sh["left"] + sh["right"] - hem["left"] - hem["right"]) / 2.0, up))
    if length <= 0:
        return None
    return {"hem": hem, "sh": sh, "t": t, "up": up, "length": length}


def _other(arm):
    return "right" if arm == "left" else "left"


def _sleeve_target(f, arm):
    far, own = _other(arm), arm
    S, H, S_own = f["sh"][far], f["hem"][far], f["sh"][own]
    return S + ACROSS * (H - S) + INWARD * (S_own - S)


def _sleeve_grip(f, arm, cuff):
    d = cuff - f["sh"][arm]
    if np.linalg.norm(d) < 0.2 * _width(f):
        d = f["hem"][arm] - f["hem"][_other(arm)]
    d = d / np.linalg.norm(d)
    return cuff - GRIP_IN * d, math.degrees(math.atan2(d[1], d[0])) + 90.0


def _width(f):
    return float(np.linalg.norm(f["sh"]["right"] - f["sh"]["left"]))


def _sleeve_done(f, arm, cuff):
    mid = (f["sh"]["left"] + f["sh"]["right"] + f["hem"]["left"] + f["hem"]["right"]) / 4.0
    across = np.array([f["up"][1], -f["up"][0]])
    side = float(np.dot(cuff - mid, across)) * (1.0 if arm == "left" else -1.0)
    off = float(np.linalg.norm(cuff - _sleeve_target(f, arm))) / _width(f)
    return side > 0 and off <= SLEEVE_OK, round(off, 2)


def _grip_yaw(f, arm):
    return f["t"] - 45.0 if arm == "left" else f["t"] + 45.0


def _hem_points(f, side, corner=None, hem_in=HEM_IN):
    other = _other(side)
    H = f["hem"][side] if corner is None else corner
    Ho, S, So = f["hem"][other], f["sh"][side], f["sh"][other]
    grip = H + hem_in * (Ho - H) + HEM_UP * f["length"] * f["up"]
    goal = S + HEM_IN * (So - S) + PAST * f["length"] * f["up"]
    return grip, goal


def _lean(yaw, inward, deg):
    m = motion.rpy_matrix([0.0, 0.0, yaw]) @ motion.R_NEUTRAL
    a, fing = m[:, 0], m[:, 1]
    w = np.array([inward[0], inward[1], 0.0])
    w = w - np.dot(w, fing) * fing
    if np.linalg.norm(w) < 1e-6:
        return None
    a = math.cos(math.radians(deg)) * a + math.sin(math.radians(deg)) * w / np.linalg.norm(w)
    return [float(v) for v in motion.matrix_rpy(np.column_stack([a, fing, np.cross(a, fing)]))]


def _go(arm, q, q_other, xyz, rpy, speed, line):
    p = motion.plan_move(arm, q, xyz=[float(v) for v in xyz], rpy=[float(v) for v in rpy], q_other=q_other,
                         speed=speed, line_only=line)
    if not p.get("ok"):
        return None
    return np.asarray(p["path"][-1], float), int(p["steps"]) + 2


def _hem_done(f, side, corner):
    off = float(np.linalg.norm(corner - f["sh"][side])) / f["length"]
    low = float(np.dot(corner - f["hem"][side], f["up"])) < 0.5 * f["length"]
    return off <= HEM_OK, round(off, 2), low


def _chain(arm, q, q_other, legs):
    total, done = 0, []
    for name, xyz, rpy, speed, line in legs:
        r = _go(arm, q, q_other, xyz, rpy, speed, line)
        if r is None and line:
            r, line = _go(arm, q, q_other, xyz, rpy, speed, False), False
        if r is None:
            return None, None, name
        q, total = r[0], total + r[1]
        done.append((name, xyz, rpy, speed, line))
    return total, q, done


def _both(q, targets):
    t = {a: {"xyz": [float(v) for v in xyz], "rpy": [float(v) for v in rpy], "path": "line" if line else "auto"}
         for a, (xyz, rpy, line) in targets.items()}
    p = motion.plan_move_both(q, t)
    if not p.get("ok"):
        return None
    return int(p["steps"]) + 2, {a: np.asarray(p["paths"][a][-1], float) for a in ("left", "right")}


def _aside(arm, q, q_other):
    side = -1.0 if arm == "left" else 1.0
    for x, y, z in ASIDE:
        r = _go(arm, q, q_other, [side * x, y, z], [0, 0, 0], FAST, False)
        if r is not None:
            return [side * x, y, z], [0, 0, 0], r[1], r[0]
    return None


def _after_home(st):
    q = _joints(st)
    return (st.get("steps_used") or 0) >= DONE_AFTER and all(float(np.max(np.abs(q[a]))) < 0.05 for a in q)


def _joints(st):
    arms = _res(st).get("arms") or {}
    return {a: np.asarray(arms[a]["joints"], float) for a in ("left", "right")}


class _Run:

    def __init__(self, robo, fn, out):
        self.robo, self.fn, self.out = robo, fn, out
        first = robo.status()
        self.used0 = first.get("steps_used") or 0
        self.last = [first]

    def call(self, r):
        self.last.append(r)
        return r

    def move(self, leg, arm, **kw):
        kw = {k: [round(float(x), 4) for x in v] if k in ("xyz", "rpy") else v for k, v in kw.items()}
        r = self.call(self.robo.move(arm, **kw))
        if not r.get("ok"):
            e = r.get("error") or {}
            return self.reply(False, e.get("code") or "move_failed", e.get("message") or "", leg)
        return None

    def both(self, leg, targets):
        kw = {a: {"xyz": [round(float(v), 4) for v in xyz], "rpy": [round(float(v), 4) for v in rpy],
                  "path": "line" if line else "auto"} for a, (xyz, rpy, line) in targets.items()}
        r = self.call(self.robo.move_both(**kw))
        if not r.get("ok"):
            e = r.get("error") or {}
            return self.reply(False, e.get("code") or "move_failed", e.get("message") or "", leg)
        return None

    def reply(self, ok, code=None, message="", leg=None):
        r = self.last[-1]
        self.out["steps"] = (r.get("steps_used") or self.used0) - self.used0
        self.out["steps_left"] = r.get("steps_left")
        err = None if ok else {"code": code, "message": message, "leg": leg}
        return {"ok": ok, "fn": self.fn, "result": self.out, "error": err,
                "steps_used": r.get("steps_used"), "steps_left": r.get("steps_left")}
