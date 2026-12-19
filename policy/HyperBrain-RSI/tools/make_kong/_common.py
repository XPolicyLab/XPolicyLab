import math


def _r(v, n=3):
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        return [round(float(a), n) for a in v]
    return round(float(v), n)


class Run:

    def __init__(self, robo, name, budget=None):
        self.robo = robo
        self.name = name
        self.log = []
        self.budget = budget
        self.ended = False
        st = robo.status()
        self.start_left = st.get("steps_left")
        self.steps_left = self.start_left

    def _note(self, what, r):
        res = r.get("result") if isinstance(r.get("result"), dict) else {}
        entry = {"call": what, "ok": bool(r.get("ok"))}
        if not r.get("ok"):
            err = r.get("error") or {}
            entry["error"] = err.get("code")
            entry["message"] = str(err.get("message") or "")[:160]
        if res.get("off_target"):
            entry["off_target"] = res.get("off_target")
        if res.get("steps") is not None:
            entry["steps"] = res.get("steps")
        self.log.append(entry)
        if r.get("steps_left") is not None:
            self.steps_left = r.get("steps_left")
        if res.get("episode_ended") or r.get("ended"):
            self.ended = True
        return r

    def used(self):
        if self.start_left is None or self.steps_left is None:
            return 0
        return int(self.start_left) - int(self.steps_left)

    def over(self):
        return bool(self.budget) and self.used() > 2 * self.budget

    def move(self, arm, xyz=None, rpy=None, **kw):
        r = self.robo.move(arm, xyz=_r(xyz, 4), rpy=_r(rpy, 1), **kw)
        return self._note(f"move {arm} {_r(xyz)} {_r(rpy, 1)} {kw or ''}".strip(), r)

    def move_both(self, left=None, right=None):
        def clean(t):
            if t is None:
                return None
            t = dict(t)
            if t.get("xyz") is not None:
                t["xyz"] = _r(t["xyz"], 4)
            if t.get("rpy") is not None:
                t["rpy"] = _r(t["rpy"], 1)
            return t
        left, right = clean(left), clean(right)
        r = self.robo.move_both(left=left, right=right)
        return self._note(f"move_both left={left} right={right}", r)

    def gripper(self, arm, value):
        return self._note(f"gripper {arm} {value}", self.robo.gripper(arm, value))

    def wait(self, steps):
        return self._note(f"wait {steps}", self.robo.wait(int(steps)))

    def look_at(self, arm, point=None):
        return self._note(f"look_at {arm} {_r(point)}", self.robo.look_at(point=_r(point, 4), arm=arm))

    def arm(self, arm):
        r = self.robo.status()
        return ((r.get("result") or {}).get("arms") or {}).get(arm) or {}

    def tcp(self, arm):
        a = self.arm(arm).get("tcp") or {}
        return list(a.get("xyz") or [0.0, 0.0, 0.0]), list(a.get("rpy") or [0.0, 0.0, 0.0])

    def gap(self, arm):
        return float(self.arm(arm).get("gap") or 0.0)

    def opening(self, arm):
        return float(self.arm(arm).get("gripper") or 0.0)

    def _out(self, data):
        out = dict(data)
        out["log"] = self.log
        out["steps_used"] = self.used()
        out["budget"] = self.budget
        out["steps_left"] = self.steps_left
        out["episode_ended"] = self.ended
        return out

    def done(self, **data):
        return {"ok": True, "fn": self.name, "result": self._out(data), "error": None}

    def fail(self, code, message, **data):
        return {"ok": False, "fn": self.name, "result": self._out(data),
                "error": {"code": code, "message": message}}


def _rpy_close(a, b, tol=5.0):
    for x, y in zip(a, b):
        d = (float(x) - float(y) + 180.0) % 360.0 - 180.0
        if abs(d) > tol:
            return False
    return True


def _rot(rpy):
    r, p, y = (math.radians(float(a)) for a in rpy)
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr]]


def _mul(R, v):
    return [sum(R[i][j] * v[j] for j in range(3)) for i in range(3)]


def _mul_t(R, v):
    return [sum(R[j][i] * v[j] for j in range(3)) for i in range(3)]


def _axes(rpy):
    R = _rot(rpy)
    return [-R[0][2], -R[1][2], -R[2][2]], [R[0][0], R[1][0], R[2][0]]


def _add(a, b, k=1.0):
    return [float(x) + k * float(y) for x, y in zip(a, b)]
