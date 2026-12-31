import math

from tools.swap_T.grip_turn import _LIMIT, _MARGIN, _bearing, _wrap, grip_turn

_WAIT = {"left": (-0.2996, -0.2023), "right": (0.3004, -0.2023)}
_GRIP_Z = 0.775
_ABOVE = 0.045
_LIFT = 0.04
_CARRY_Z = 0.80
_WAIT_Z = 0.82
_CLEAR = 0.05
_OUT = 0.08
_AGREE = 15.0
_CLOSE = 4.0


class _Stop(Exception):
    pass


class _Run:
    def __init__(self, robo):
        self.robo, self.log = robo, []
        self.left0 = self.steps_left()

    def steps_left(self):
        return self.robo.status().get("steps_left")

    def arm(self, arm):
        return self.robo.status()["result"]["arms"][arm]

    def _note(self, what, r):
        res = r.get("result") if isinstance(r.get("result"), dict) else {}
        entry = {"call": what, "ok": bool(r.get("ok")), "steps": res.get("steps")}
        if not r.get("ok"):
            entry["error"] = (r.get("error") or {}).get("code")
        self.log.append(entry)
        return bool(r.get("ok"))

    def go(self, arm, xyz, yaw=None, what=""):
        rpy = None if yaw is None else [0.0, 0.0, float(yaw)]
        for path in ("line", "auto"):
            r = self.robo.move(arm, xyz=[float(v) for v in xyz], rpy=rpy, path=path)
            if self._note(f"{what} {arm} {path}", r):
                return
        raise _Stop(f"{what}: {arm} could not move ({(r.get('error') or {}).get('code')})")

    def both(self, left, right, order, what=""):
        targets = {a: {"xyz": [float(v) for v in t[0]], "rpy": None if t[1] is None else [0.0, 0.0, float(t[1])],
                       "path": "line"} for a, t in (("left", left), ("right", right)) if t is not None}
        if len(targets) == 2 and self._note(f"{what} both", self.robo.move_both(**targets)):
            return
        for a in order:
            t = left if a == "left" else right
            if t is not None:
                self.go(a, t[0], t[1], what)

    def grip(self, arm, close, what=""):
        self._note(f"{what} {arm} {'close' if close else 'open'}", self.robo.gripper(arm, 0 if close else 1))
        if close and float(self.arm(arm).get("gap") or 0.0) < 0.002:
            raise _Stop(f"{what}: the {arm} gripper closed on nothing")


def _second_look(robo, name, xy, bar):
    if not name:
        return bar, None
    try:
        r = robo.locate(name).get("result") or {}
        c, y = r.get("center_xyz"), r.get("yaw_deg")
        if not r.get("ok") or c is None or y is None or math.hypot(c[0] - xy[0], c[1] - xy[1]) > 0.02:
            return bar, None
    except (AttributeError, TypeError, ValueError):
        return bar, None
    d = _wrap(2.0 * (float(y) - bar)) / 2.0
    if abs(d) > _AGREE:
        return bar, round(bar + d, 1)
    if abs(d) <= _CLOSE:
        return bar + d / 2.0, round(bar + d, 1)
    return bar + d, round(bar + d, 1)


def swap_pair(robo, left_xy, left_bar_yaw, right_xy, right_bar_yaw, turn, left_name=None, right_name=None):
    """Swap the two T's: the left arm puts the left T on the right T's start spot, the right arm the right T on the
    left T's, each turned by its turn on the way. About 220-300 steps; the return home is left to you.

    Call it right after measuring (S1): both grippers open and pointing down (rpy [0, 0, 0]) above the T's, each arm
    out to its own side of its T. left_xy, right_xy: the T's start centres [x, y] (locate's center_xyz); left_bar_yaw,
    right_bar_yaw: their yaw_deg; turn: the left T's turn in degrees, from its own stem direction to the right T's
    (the right T turns by -turn). left_name, right_name: the words that found each T with locate (e.g. "red
    T-shaped block"): with them, each T is measured once more from straight above it, where its arm stops before
    going down to grip it (no steps): close to the first, the two are averaged; further apart, the one from above
    is used (one view is sometimes a few degrees off, enough to miss the target turn).

    The order: the right arm goes to its waiting spot (its start x, y) while the left picks its T up; the left steps
    out, goes to its waiting spot and the right comes over its T at once; the right picks its T up, carries it to the
    left T's spot, lets go and steps out; the left carries its T to the right T's spot while the right goes back to
    wait; the left lets go. Each gripper opens at the grip height and rises a few cm. grip_turn picks each grip yaw
    and turn so the wrist stays inside its range (a turn over 180 degrees is made in two halves), and a right wrist
    left near its end stop is turned back on its way to wait. A refused move_both runs as two moves.

    Returns {"ok", "result": {"left", "right": grip_turn's answers, "second_look": the second measurements and how
    far each grip was turned for them, "steps_used", "log"}, "error"}. ok False: error
    {"code": "stopped", "message": where and why}; the arms stay where they are (status() and obs() to see what each
    gripper holds).
    """
    run = _Run(robo)
    L = (float(left_xy[0]), float(left_xy[1]))
    R = (float(right_xy[0]), float(right_xy[1]))
    wl, wr = _WAIT["left"], _WAIT["right"]
    zg, zl = _GRIP_Z, _GRIP_Z + _LIFT
    gl = grip_turn(None, "left", left_bar_yaw, turn, [L, wl, wl, R], prefer=[1, 0, 2], state=run.arm("left"))
    gr = grip_turn(None, "right", right_bar_yaw, -float(turn), [R, L], state=run.arm("right"))
    out = {"left": gl, "right": gr}
    try:
        if "grip_yaw" not in gl or "grip_yaw" not in gr:
            raise _Stop(f"grip_turn: {gl.get('note') or gr.get('note')}")
        run.both(((L[0], L[1], zg + _ABOVE), gl["grip_yaw"]), ((wr[0], wr[1], _WAIT_Z), gr["grip_yaw"]),
                 ("right", "left"), "to grip")
        bar_l, seen_l = _second_look(robo, left_name, L, float(left_bar_yaw))
        d_l = bar_l - float(left_bar_yaw)
        run.go("left", (L[0], L[1], zg), gl["grip_yaw"] + d_l, "down")
        run.grip("left", True, "pick")
        run.go("left", (L[0], L[1], zl), None, "lift")
        left_waits_to_turn = gl["turn_leg"] == 1 or (gl["turn_leg"] == 0 and "mid_yaw" in gl)
        yl = gl["release_yaw"] if gl["turn_leg"] == 0 and "mid_yaw" not in gl else gl["grip_yaw"]
        run.go("left", (L[0] - _OUT, L[1], zl), None, "step out")
        run.both(((wl[0], wl[1], _WAIT_Z), yl), ((R[0], R[1], zg + _ABOVE), gr["grip_yaw"]), ("left", "right"),
                 "swap ends")
        bar_r, seen_r = _second_look(robo, right_name, R, float(right_bar_yaw))
        d_r = bar_r - float(right_bar_yaw)
        out["second_look"] = {"left": seen_l, "right": seen_r, "left_shift": round(d_l, 1), "right_shift": round(d_r, 1)}
        rel_l, rel_r = gl["release_yaw"] + d_r, gr["release_yaw"] + d_l
        run.go("right", (R[0], R[1], zg), gr["grip_yaw"] + d_r, "down")
        run.grip("right", True, "pick")
        run.go("right", (R[0], R[1], zl), None, "lift")
        if "mid_yaw" in gr:
            run.go("right", (R[0], R[1], _CARRY_Z + 0.01), gr["mid_yaw"] + d_l, "half turn")
        if left_waits_to_turn and "mid_yaw" in gl:
            run.go("left", (wl[0], wl[1], _WAIT_Z), gl["mid_yaw"] + d_r, "half turn")
        run.both(((wl[0], wl[1], _WAIT_Z), rel_l) if left_waits_to_turn else None,
                 ((L[0], L[1], _CARRY_Z), rel_r), ("right", "left"), "carry")
        run.go("right", (L[0], L[1], zg), None, "down")
        run.grip("right", False, "place")
        run.go("right", (L[0], L[1], zg + _CLEAR), None, "rise")
        if gl["turn_leg"] == 2 and "mid_yaw" in gl:
            run.go("left", (wl[0], wl[1], _WAIT_Z), gl["mid_yaw"] + d_r, "half turn")
        run.go("right", (L[0] + _OUT, L[1], zg + _CLEAR), None, "step out")
        st = run.arm("right")
        x, y = (float(v) for v in st["tcp"]["xyz"][:2])
        wrist = math.degrees(float(st["joints"][5])) - (_bearing("right", *wr) - _bearing("right", x, y))
        yr, rest = None, None
        if abs(wrist) > _LIMIT - _MARGIN:
            y0 = float(st["tcp"]["rpy"][2])
            yr = _wrap(y0 + wrist / 2) if abs(wrist) > 180 else _wrap(y0 + wrist)
            rest = _wrap(y0 + wrist) if abs(wrist) > 180 else None
        run.both(((R[0], R[1], _CARRY_Z), rel_l), ((wr[0], wr[1], _WAIT_Z), yr), ("right", "left"), "carry")
        if rest is not None:
            run.go("right", (wr[0], wr[1], _WAIT_Z), rest, "turn back")
        run.go("left", (R[0], R[1], zg), None, "down")
        run.grip("left", False, "place")
        run.go("left", (R[0], R[1], zg + _CLEAR), None, "rise")
    except _Stop as e:
        left = run.steps_left()
        out.update(steps_used=None if run.left0 is None or left is None else run.left0 - left, log=run.log)
        return {"ok": False, "result": out, "error": {"code": "stopped", "message": str(e)}}
    left = run.steps_left()
    out.update(steps_used=None if run.left0 is None or left is None else run.left0 - left, log=run.log)
    return {"ok": True, "result": out, "error": None}
