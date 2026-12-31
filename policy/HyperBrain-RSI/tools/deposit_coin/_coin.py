import math

import numpy as np

from robo import kinematics as kin
from robo import motion
from tools.deposit_coin._vision import (TABLE_Z, _cam, _disc_depth, _gold_blob, _images, _line, _on_plane, _pixel,
                                        _rgb, _slot_blob, _strip_end, _triangulate)

ARMS = ("left", "right")
START = {"left": [-0.3, -0.2, 0.92], "right": [0.3, -0.2, 0.92]}
START_RPY = [90.0, 0.0, 0.0]
LOW_GRASP_Z = 0.773
LIFT = 0.05
SLOT_VIEW = 0.09
HOVER = 0.04
INSERT = 0.0146
RIM_DROP = 0.003
FAST = 2.0
RELEASE = 0.4


def _other(arm):
    return "right" if arm == "left" else "left"


def _side(arm):
    return -1.0 if arm == "left" else 1.0


def _wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def _down(yaw):
    r = motion.rpy_matrix([0.0, 0.0, yaw]) @ motion.R_NEUTRAL
    return [float(t) for t in motion.matrix_rpy(r)]


def _yaw_choice(axis_deg, prefer):
    a = _wrap180(axis_deg)
    cands = [a, _wrap180(a + 180.0)]
    return min(cands, key=lambda y: abs(_wrap180(y - prefer)))


def _natural_yaw(arm):
    return -90.0 if arm == "left" else 90.0


def _plan(arm, q, q_other, xyz, rpy, line=False):
    p = motion.plan_move(arm, q, xyz=[float(v) for v in xyz], rpy=[float(v) for v in rpy], q_other=q_other,
                         line_only=line)
    if not p.get("ok"):
        return None
    return np.asarray(p["path"][-1], float), int(p.get("steps") or 0) + 2


def _chain(arm, q, q_other, legs):
    total = 0
    for xyz, rpy, line in legs:
        r = _plan(arm, q, q_other, xyz, rpy, line)
        if r is None:
            return None
        q, n = r
        total += n
    return q, total


def _aim(arm, rpy, target, z_tcp, v_target, u_target=319.5):
    target = np.asarray(target, float)
    xy = target[:2].copy()

    def pix(p):
        t = kin.transform(np.array([p[0], p[1], z_tcp]), motion.rpy_matrix(rpy) @ motion.R_NEUTRAL)
        t6 = kin.link6_from_tcp(t)
        ee = np.r_[t6[:3, 3], kin.mat_to_quat(t6[:3, :3])]
        uv, _ = _pixel(_cam(arm, ee), target)
        return np.array(uv)

    goal = np.array([u_target, v_target])
    for _ in range(6):
        e = pix(xy) - goal
        if np.hypot(*e) < 1.0:
            break
        j = np.zeros((2, 2))
        for k in range(2):
            d = np.zeros(2)
            d[k] = 0.002
            j[:, k] = (pix(xy + d) - pix(xy)) / 0.002
        xy = xy - np.linalg.lstsq(j, e, rcond=None)[0]
    return [float(xy[0]), float(xy[1]), float(z_tcp)]


def _ended(reply):
    r = reply.get("result") if isinstance(reply, dict) else None
    r = r if isinstance(r, dict) else {}
    return bool(r.get("episode_ended") or r.get("interrupted")) or \
        ((reply or {}).get("error") or {}).get("code") == "episode_ended"


class _Run:

    def __init__(self, robo):
        self.robo = robo
        st = robo.status()
        self.last = st
        self.start = st.get("steps_used") or 0
        self.log = []
        self.phase = "start"
        self.ended = False

    def arms(self):
        st = self.robo.status()
        self.last = st
        return st["result"]["arms"]

    def q(self, arm):
        return np.asarray(self.arms()[arm]["joints"], float)

    def tcp(self, arm):
        a = self.arms()[arm]["tcp"]
        return [float(v) for v in a["xyz"]], [float(v) for v in a["rpy"]]

    def left(self):
        return self.last.get("steps_left")

    def reply(self, ok=True, code=None, message="", **extra):
        used = self.last.get("steps_used") or self.start
        res = {"phase": self.phase, "steps": used - self.start, "log": self.log[-12:], **extra}
        return {"ok": ok, "result": res, "error": None if ok else {"code": code, "message": message},
                "steps_used": used, "steps_left": self.last.get("steps_left")}

    def move(self, arm, xyz, rpy, line=False, speed=1.0):
        kw = dict(xyz=[float(v) for v in xyz], rpy=[float(v) for v in rpy], speed=float(speed))
        r = self.robo.move(arm, path="line" if line else "auto", **kw)
        if not r.get("ok") and line and not _ended(r) and (r.get("error") or {}).get("code") in ("no_line", "unreachable"):
            r = self.robo.move(arm, path="auto", **kw)
        self.last = r
        self.ended = self.ended or _ended(r)
        res = r.get("result") or {}
        self.log.append({"phase": self.phase, "arm": arm, "to": [round(v, 4) for v in kw["xyz"]],
                         "rpy": [round(v, 1) for v in kw["rpy"]], "ok": bool(r.get("ok")),
                         "steps": res.get("steps"), "off": res.get("off_target"),
                         "error": (r.get("error") or {}).get("code")})
        return bool(r.get("ok"))

    def move_both(self, targets):
        r = self.robo.move_both(**{a: {"xyz": [float(v) for v in x], "rpy": [float(v) for v in y]}
                                   for a, (x, y) in targets.items()})
        self.last = r
        self.ended = self.ended or _ended(r)
        self.log.append({"phase": self.phase, "arm": "both", "ok": bool(r.get("ok")),
                         "steps": (r.get("result") or {}).get("steps"), "error": (r.get("error") or {}).get("code")})
        if r.get("ok") or self.ended:
            return bool(r.get("ok"))
        for a, (x, y) in targets.items():
            if not self.move(a, x, y) or self.ended:
                return False
        return True

    def grip(self, arm, value):
        r = self.robo.gripper(arm, value)
        self.last = r
        self.ended = self.ended or _ended(r)
        self.log.append({"phase": self.phase, "arm": arm, "gripper": value, "ok": bool(r.get("ok"))})
        return bool(r.get("ok"))

    def home(self, arms=ARMS):
        here = self.arms()
        todo = [a for a in arms if np.linalg.norm(np.asarray(here[a]["tcp"]["xyz"]) - START[a]) > 0.02
                or abs(_wrap180(here[a]["tcp"]["rpy"][0] - 90)) > 3 or abs(_wrap180(here[a]["tcp"]["rpy"][2])) > 3]
        if not todo:
            return True
        ok = self.move_both({a: (START[a], START_RPY) for a in todo}) if len(todo) == 2 else \
            self.move(todo[0], START[todo[0]], START_RPY, speed=FAST)
        if not ok and not self.ended:
            r = self.robo.home(open_grippers=False)
            self.last = r
            self.ended = self.ended or _ended(r)
            ok = bool(r.get("ok"))
        return ok

    def look(self):
        r = self.robo.obs()
        if r.get("ok"):
            self.last = {**self.last, **{k: r[k] for k in ("steps_used", "steps_left") if k in r}}
        return _images(r)

    def coin_ray(self, arm, near_xyz=None, merge=40.0):
        imgs, arms = self.look()
        if not imgs or arm not in imgs:
            return None
        cam = _cam(arm, arms[arm]["ee_pose"])
        near = _pixel(cam, near_xyz)[0] if near_xyz is not None else None
        try:
            uv = _gold_blob(_rgb(imgs[arm]), near, merge=merge)
        except Exception:
            return None
        if uv is None:
            return None
        return cam, uv.mean(0), uv

    def held_depth(self, arm, radius):
        imgs, arms = self.look()
        if not imgs or arm not in imgs:
            return None
        a = arms[arm]
        cam = _cam(arm, a["ee_pose"])
        xyz = np.asarray(a["tcp"]["xyz"], float)
        rot = motion.rpy_matrix([float(v) for v in a["tcp"]["rpy"]]) @ motion.R_NEUTRAL
        try:
            row = _strip_end(_rgb(imgs[arm]), _pixel(cam, xyz)[0][0])
        except Exception:
            return None
        return None if row is None else _disc_depth(cam, xyz, rot, row, radius)

    def slot_seen(self, arm, near_xyz, z_hint):
        imgs, arms = self.look()
        if not imgs or arm not in imgs:
            return None
        cam = _cam(arm, arms[arm]["ee_pose"])
        near = _pixel(cam, near_xyz)[0] if near_xyz is not None else None
        try:
            uv, _ = _slot_blob(_rgb(imgs[arm]), near)
        except Exception:
            return None
        if uv is None:
            return None
        c = uv.mean(0)
        x = uv - c
        _, vecs = np.linalg.eigh(x.T @ x)
        d = vecs[:, 1]
        s = x @ d
        zs = []
        for f in (0.0, 0.3, -0.3):
            p = c + d * f * (s.max() - s.min())
            r = self.robo.point_at(arm, float(p[0]), float(p[1]))
            res = r.get("result") or {}
            if r.get("ok") and res.get("method") == "triangulated" and res.get("xyz"):
                z = float(res["xyz"][2])
                if TABLE_Z + 0.03 < z < TABLE_Z + 0.25:
                    zs.append(z)
        src = "triangulated"
        if zs:
            z = float(np.median(zs))
            if z_hint is not None and abs(z - z_hint) > 0.03 and len(zs) < 2:
                z, src = float(z_hint), "estimate"
        elif z_hint is not None:
            z, src = float(z_hint), "estimate"
        else:
            return None
        return self.slot_at({"cam": cam, "px": c, "pixels": uv, "z_source": src,
                             "uv": [round(float(c[0])), round(float(c[1]))],
                             "near_edge": bool(uv[:, 1].max() > 236 and abs(uv[:, 0].mean() - 319.5) < 60)}, z)

    @staticmethod
    def slot_at(s, z, source=None):
        mid, dvec, length = _line(_on_plane(s["cam"], s["pixels"], z))
        return {**s, "centre": [float(mid[0]), float(mid[1]), float(z)], "dir": math.degrees(math.atan2(dvec[1], dvec[0])),
                "length_m": round(length, 4), "z_source": source or s["z_source"]}
