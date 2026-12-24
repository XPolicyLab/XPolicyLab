PAD = 0.0076
DEPTH = 0.010
HOVER = 0.035
CLEAR = 0.045
DOWN = [0, 0, 0]


def _button(button):
    try:
        if isinstance(button, dict):
            res = button.get("result") if isinstance(button.get("result"), dict) else button
            centre, top = res.get("center_xyz"), res.get("top_z")
            if not centre or top is None:
                return None
            return float(centre[0]), float(centre[1]), float(top)
        x, y, top = (float(v) for v in button)
    except (TypeError, ValueError, IndexError):
        return None
    return x, y, top


def press_times(robo, arm, button, n, speed=0.5):
    """Press one button exactly n times with `arm`, then leave that arm lifted clear above it.

    arm: "left" or "right". button: the button's locate result (robo.locate(...)["result"] with ok
    True: center_xyz and top_z are used) or [x, y, top_z]. n: the number of presses (int >= 0).
    speed: of the downward pushes (0.05 .. 1).

    What it does, in this order: closes the gripper into a fist if it is open; lifts straight up
    if the TCP is below the approach height; moves (pointing down) to 4.5 cm above the measured
    top of the cap and then, in a move of its own, down to 3.5 cm above it, where it stops with
    the cap fully up; then n times: push down until the fingertips are 1 cm below the measured
    top, lift back to 3.5 cm above it; finally lifts to 4.5 cm above the top. Every push starts with
    the cap fully up and is counted, the first one included; nothing else touches the button.
    About 15 steps per press plus 10-40 for the approach.

    Returns a robo-style dict. result: presses_done (pushes made in this call), n, button
    [x, y, top_z], bottom_z (TCP height at the bottom of each push, for the record only: it does
    not tell whether a push counted), tcp (where the arm ended), steps (used by this call).
    ok True: exactly n presses were made. Do not press this button again, not even to check.
    ok False: error {code, message}; presses_done says how many pushes were made before it
    stopped (0 means the button was not touched). Fix the cause and call again with
    n - presses_done. Codes: bad_args (button not measured: locate it first), collision /
    unreachable / no_line (the approach was refused: move the other arm to its own side, e.g.
    TCP 0.1 m further out and z 0.9, then call again), blocked (the fist stopped above the cap
    before any push: measure the button again), lift_failed (the fist may still hold the cap
    down: lift this arm straight up with a relative move before anything else; that lift is not
    a press), episode_ended.
    """
    out = {"presses_done": 0, "n": n, "button": None, "bottom_z": [], "tcp": None, "steps": 0}
    last = robo.status()
    start = last.get("steps_used") or 0

    def reply(ok, code=None, message=""):
        arms = (last.get("result") or {}).get("arms") or {}
        tcp = (arms.get(arm) or {}).get("tcp") or ((last.get("result") or {}).get("tcp"))
        if tcp:
            out["tcp"] = tcp
        out["steps"] = (last.get("steps_used") or start) - start
        return {"ok": ok, "fn": "press_times", "result": out,
                "error": None if ok else {"code": code, "message": message},
                "steps_used": last.get("steps_used"), "steps_left": last.get("steps_left")}

    b = _button(button)
    try:
        n = int(n) if float(n) == int(n) else -1
    except (TypeError, ValueError):
        n = -1
    if arm not in ("left", "right") or b is None or n < 0:
        return reply(False, "bad_args", "need arm 'left' or 'right', a measured button (locate result with "
                     "center_xyz and top_z, or [x, y, top_z]) and an int n >= 0; nothing moved")
    x, y, top = b
    out["n"], out["button"] = n, [round(x, 4), round(y, 4), round(top, 4)]
    if n == 0:
        return reply(True)
    hover, clear, bottom = top + HOVER, top + CLEAR, top + PAD - DEPTH

    def failed(r, what):
        err = r.get("error") or {}
        return reply(False, err.get("code") or "move_failed",
                     f"{what}: {err.get('message', '')}; presses_done {out['presses_done']}")

    def ended(r):
        res = r.get("result") or {}
        return isinstance(res, dict) and (res.get("episode_ended") or res.get("interrupted"))

    def tcp_z(r):
        xyz = ((r.get("result") or {}).get("tcp") or {}).get("xyz")
        return round(float(xyz[2]), 4) if xyz else None

    st = (last.get("result") or {}).get("arms", {}).get(arm, {})
    if (st.get("gripper") or 0) > 0.05:
        last = robo.gripper(arm, 0)
        if not last["ok"]:
            return failed(last, "closing the gripper failed; the button was not touched")
    cur = (st.get("tcp") or {}).get("xyz")
    if cur and cur[2] < clear - 0.005:
        last = robo.move(arm, xyz=[cur[0], cur[1], clear], path="line")
        if not last["ok"]:
            return failed(last, "lifting before the approach failed; the button was not touched")

    last = robo.move(arm, xyz=[x, y, clear], rpy=DOWN, path="line")
    if not last["ok"] and (last.get("error") or {}).get("code") == "no_line":
        last = robo.move(arm, xyz=[x, y, clear + 0.05], rpy=DOWN)
        if last["ok"]:
            last = robo.move(arm, xyz=[x, y, clear], rpy=DOWN, path="line")
    if not last["ok"]:
        return failed(last, "approach refused; the button was not touched")
    if ended(last):
        return reply(False, "episode_ended", "the episode ended during the approach")

    last = robo.move(arm, xyz=[x, y, hover], rpy=DOWN, path="line")
    if not last["ok"]:
        return failed(last, "descent to the hover point refused; the button was not touched")
    if (tcp_z(last) or hover) > hover + 0.005:
        last = robo.move(arm, xyz=[x, y, clear], rpy=DOWN, path="line")
        return reply(False, "blocked", "the fist stopped above the cap before any push: measure the "
                     "button again (locate) and look; presses_done 0")

    for _ in range(n):
        last = robo.move(arm, xyz=[x, y, bottom], rpy=DOWN, path="line", speed=speed)
        if not last["ok"]:
            return failed(last, "a push was refused (nothing moved, not counted)")
        out["presses_done"] += 1
        out["bottom_z"].append(tcp_z(last))
        if ended(last):
            return reply(False, "episode_ended", "the episode ended during a push")
        last = robo.move(arm, xyz=[x, y, hover], rpy=DOWN, path="line")
        if not last["ok"]:
            return reply(False, "lift_failed", "the fist may still hold the cap down: lift this arm straight up "
                         f"with a relative move before anything else; presses_done {out['presses_done']}")
        if ended(last):
            return reply(False, "episode_ended", "the episode ended during a lift")

    last = robo.move(arm, xyz=[x, y, clear], rpy=DOWN, path="line")
    if not last["ok"]:
        out["note"] = "all n presses made; the final lift was refused, the arm waits above the cap with it up"
    return reply(True)
