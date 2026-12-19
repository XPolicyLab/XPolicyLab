import math

import numpy as np

from robo import motion as mo

from tools.organize_table._common import (DOWN, EMPTY, LAG, LOW_Z, PARK, RESERVE, TIP, _box, _code, _half, _joints,
                                          _plan, _reply, _res, _status, _to_park, _wrap, _go)
from tools.organize_table.place_item import _items, _relocate

_GAP = 0.035
_PAD = 0.012
_TOL = 0.015
_TURN = 6.0
_APART = 0.23


def _edge_y(kb, x):
    t = math.radians(kb["yaw"])
    if abs(math.cos(t)) < 0.5:
        t += math.pi / 2
    return kb["y"] + (x - kb["x"]) * math.tan(t) - (min(kb["length"], kb["width"]) / 2.0) / abs(math.cos(t))


def _kb_turn(kb):
    a = _wrap(kb["yaw"] if kb["length"] >= kb["width"] else kb["yaw"] + 90.0)
    if a > 90:
        a -= 180
    if a < -90:
        a += 180
    return a


def _push_z(kb):
    return max(LOW_Z, kb["bottom"] + 0.45 * max(kb["h"], 0.0) + TIP)


def _x_push(robo, kb, fr, log):
    ex = fr["x"] - kb["x"]
    if abs(ex) < _TOL:
        return None
    sgn = 1.0 if ex > 0 else -1.0
    arm = "left" if sgn > 0 else "right"
    hx, _ = _half(kb)
    z = _push_z(kb)
    a = [kb["x"] - sgn * (hx + _GAP), kb["y"]]
    b = [fr["x"] - sgn * (hx + _PAD), kb["y"]]
    rpy = [0.0, 0.0, 90.0]
    for xyz, sp, line in (([a[0], a[1], z + 0.06], EMPTY, False), ([a[0], a[1], z], DOWN, True),
                          ([b[0], b[1], z], DOWN, True), ([b[0], b[1], z + 0.04], EMPTY, True)):
        r = _go(robo, arm, xyz, rpy, sp, line)
        if not r.get("ok"):
            _to_park(robo, arm)
            return r
    log.append(f"x:{ex * 1000:+.0f}mm")
    return r


def _y_push(robo, kb, fr, log):
    ey = fr["y"] - kb["y"]
    if ey < _TOL and abs(_kb_turn(kb)) < _TURN:
        return None
    L = max(kb["length"], kb["width"])
    W = min(kb["length"], kb["width"])
    d = max(0.4 * L, 0.5 * _APART)
    t = math.radians(_kb_turn(kb))
    xl, xr = kb["x"] - d * math.cos(t), kb["x"] + d * math.cos(t)
    z = _push_z(kb)
    goal = fr["y"] - W / 2.0 - _PAD
    starts = {"left": [xl, _edge_y(kb, xl) - _GAP], "right": [xr, _edge_y(kb, xr) - _GAP]}
    rpy = [0.0, 0.0, 0.0]
    for arm in ("left", "right"):
        s = starts[arm]
        for xyz, sp, line in (([s[0], s[1], z + 0.06], EMPTY, False), ([s[0], s[1], z], DOWN, True)):
            r = _go(robo, arm, xyz, rpy, sp, line)
            if not r.get("ok"):
                for a2 in ("left", "right"):
                    _to_park(robo, a2)
                return r
    r = robo.move_both(left={"xyz": [xl, goal, z], "rpy": rpy, "path": "line"},
                       right={"xyz": [xr, goal, z], "rpy": rpy, "path": "line"})
    mode = "both"
    if not r.get("ok"):
        mode = "steps"
        y = {a: starts[a][1] for a in ("left", "right")}
        while min(y.values()) < goal - 1e-3:
            for arm, x in (("left", xl), ("right", xr)):
                y[arm] = min(goal, y[arm] + 0.015)
                r = _go(robo, arm, [x, y[arm], z], rpy, DOWN, True)
            if not r.get("ok"):
                break
    for arm, x in (("left", xl), ("right", xr)):
        st = robo.status().get("result", {}).get("arms", {}).get(arm, {})
        p = (st.get("tcp") or {}).get("xyz") or [x, goal, z]
        _go(robo, arm, [p[0], p[1] - 0.01, z + 0.04], rpy, EMPTY, True)
    for arm in ("right", "left"):
        r2 = _to_park(robo, arm)
    log.append(f"y:{ey * 1000:+.0f}mm:{mode}")
    return r2 if r.get("ok") else r


def push_keyboard(robo, scene, rounds=2):
    """Push the keyboard into the frame. ~80-150 steps.

    scene: the result of survey (or its items); the keyboard and the frame are read from it and the keyboard is
    located again (free) before each push. First, when its middle is off the frame's middle along x, one hand
    (pointing down, open fingers spread along y, fingertips at 45 % of the keyboard's measured thickness) comes
    down beside its end and pushes it along x. Then both hands (open fingers spread along x) come down in front
    of its front edge, one near each end (0.4 of its length from its middle, the two hands at least 23 cm apart
    so the forearms stay clear of each other), and push together along y in one straight move until its
    middle is over the frame's middle: the front edge stays square to the frame (one hand at a time in 1.5 cm
    steps when robo refuses the joint move). Each hand rises and goes back to its look pose after a push. The
    keyboard is measured again and pushed once more when it is still more than 1.5 cm off or turned more than
    6 deg (rounds: at most this many rounds). Nothing starts while fewer than 45 + 80 steps are left.

    Returns result: steps, log, keyboard (its last reading), off_m [x, y] (frame middle minus keyboard middle),
    turn_deg. ok False with error: no_target (no reading of the keyboard or the frame: survey(robo, park=False)),
    no_budget (call robo.home() now), move_failed.
    """
    _, _, st = _joints(robo)
    start_left = st.get("steps_left") if st else None
    items = _items(scene)
    if "keyboard" not in items or "frame" not in items:
        return _reply(False, start_left, st or {}, "no_target", "no reading of the keyboard or the frame in scene: "
                      "call survey(robo, park=False) and pass its result")
    kb, fr = items["keyboard"], items["frame"]
    log, r = [], st
    for _ in range(max(1, int(rounds))):
        kb, _ = _relocate(robo, kb, near=0.12)
        _, s2 = _status(robo)
        left = (s2 or {}).get("steps_left")
        if left is not None and left - RESERVE < 80:
            return _reply(False, start_left, s2, "no_budget", "not enough steps left to push the keyboard: call "
                          "robo.home() now", log=log)
        done = True
        rx = _x_push(robo, kb, fr, log)
        if rx is not None:
            done = False
            r = rx
            if not rx.get("ok"):
                return _reply(False, start_left, rx, "move_failed", f"the x push was refused ({_code(rx)})", log=log)
            kb, _ = _relocate(robo, kb, near=0.15)
        ry = _y_push(robo, kb, fr, log)
        if ry is not None:
            done = False
            r = ry
            if not ry.get("ok"):
                return _reply(False, start_left, ry, "move_failed", f"the y push was refused ({_code(ry)})", log=log)
            kb, _ = _relocate(robo, kb, near=0.25)
        if rx is not None and ry is None:
            for a2 in ("left", "right"):
                _to_park(robo, a2)
        if done:
            break
    off = [round(fr["x"] - kb["x"], 4), round(fr["y"] - kb["y"], 4)]
    return _reply(True, start_left, r if isinstance(r, dict) and r.get("steps_left") is not None else robo.status(),
                  log=log, keyboard=kb, off_m=off, turn_deg=round(_kb_turn(kb), 1))
