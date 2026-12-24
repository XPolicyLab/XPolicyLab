from tools.make_kong._common import Run, _rpy_close

FIST = [0.0, 0.0, 90.0]
TILT = {"left": [45.0, 0.0, -20.0], "right": [45.0, 0.0, 20.0]}
START = {"left": [-0.3, -0.2, 0.92], "right": [0.3, -0.2, 0.92]}
START_RPY = [90.0, 0.0, 0.0]
REACH_X = 0.10
TILT_CLEAR = 0.06


def _other(arm):
    return "right" if arm == "left" else "left"


def _push_one(run, arm, x, rpy, y0, y1, zc, zp, speed):
    entry = {"x": round(x, 4), "arm": arm, "rpy": rpy}
    pos, ang = run.tcp(arm)
    near = abs(pos[0] - x) < 0.12 and abs(pos[1] - y0) < 0.08 and abs(pos[2] - zc) < 0.06 and _rpy_close(ang, rpy)
    r = run.move(arm, [x, y0, zc], rpy, path="line") if near else {"ok": False}
    if not r.get("ok"):
        r = run.move(arm, [x, y0 - 0.03, zc + 0.04], rpy)
        if r.get("ok"):
            r = run.move(arm, [x, y0, zc], rpy, path="line")
    if not r.get("ok"):
        err = r.get("error") or {}
        entry.update(stage="approach", error=err.get("code"), message=str(err.get("message") or "")[:120])
        return False, entry
    r = run.move(arm, [x, y0, zp], rpy, path="line")
    if not r.get("ok"):
        run.move(arm, [x, y0, zc], rpy, path="line")
        entry["stage"] = "down"
        return False, entry
    push = run.move(arm, [x, y1, zp], rpy, path="line", speed=speed)
    entry["pushed"] = bool(push.get("ok"))
    entry["off_target"] = (push.get("result") or {}).get("off_target")
    if run.ended:
        return True, entry
    up = run.move(arm, [x, y0, zc], rpy, path="line")
    if not up.get("ok"):
        run.move(arm, [x, y0, zp], rpy, path="line")
        up = run.move(arm, [x, y0, zc], rpy, path="line")
    if not up.get("ok"):
        here = run.tcp(arm)[0]
        up = run.move(arm, [here[0], here[1], zc], rpy, path="line")
        if not up.get("ok"):
            up = run.move(arm, [x, y0 - 0.03, zc + 0.04], rpy)
    if not up.get("ok"):
        entry["stage"] = "lift"
        return False, entry
    if not push.get("ok"):
        entry["stage"] = "push"
        return False, entry
    return True, entry


def _arms_collide(entry):
    return entry.get("error") == "collision" and "arms" in (entry.get("message") or "")


def _out_of_reach(entry):
    return entry.get("error") in ("unreachable", "no_line")


def _home(run, arm):
    return run.move(arm, START[arm], START_RPY).get("ok")


def _pick_arm(xs):
    left_ok, right_ok = max(xs) <= REACH_X, min(xs) >= -REACH_X
    if left_ok and (sum(xs) < 0 or not right_ok):
        return "left"
    return "right" if right_ok else "left"


def push_over(robo, xs, row_y, top_z, arm=None, row_xs=None, back=0.04, past=0.035, depth=0.02, clear=0.03,
              speed=0.6, budget=130):
    """Tip each tile at xs over away from you so it falls onto its back, face up, all with one arm. ~130 steps for three.

    xs: centre x of the tiles to push (row_layout's xs of the matching tiles). row_y, top_z: the
    row's centre line y and the standing tiles' top z (row_layout). row_xs: row_layout's xs (every
    standing tile), needed for the tilted fallback. arm: None takes one arm for all the tiles, the
    one on their side of the table when it reaches all of them;
    "left" or "right" forces it. Tiles go from that arm's side inward.
    Per tile, with the gripper closed into a fist pointing straight down, fingers closing across
    the row (rpy [0, 0, 90]): from back m in front of the row line and clear m above the tops,
    straight down to depth m below the tops, a straight push to past m behind the row line at
    speed, then back toward you while rising; never lifts at the far end of a push and never moves
    sideways at tile height. A refusal is read before anything else is tried: arms that would
    collide -> the other arm goes back to its start pose and the same pose is tried again; this arm
    cannot reach the tile -> it goes back to its start pose and the other arm pushes this tile and
    the rest. Only when neither arm reaches it straight down, and no standing tile is within
    TILT_CLEAR of it (row_xs given), is it pushed with the fist tilted forward (fingertips
    away from you, on its top edge).

    Returns result: arm, pushed (per tile: x, ok, tries with arm, rpy, pushed, off_target, stage
    and error of a failure), steps_used, budget, log. ok False with error push_failed (a tile could
    not be pushed; the arms are above the tops), stuck (an arm could not lift after a push: look
    before moving it), over_budget (twice the budget used; the tiles not tried are missing from
    pushed) or bad_args. A push that came back with off_target stopped on something: look whether
    the tile fell.
    """
    run = Run(robo, "push_over", budget)
    try:
        xs = [float(x) for x in xs]
        standing = [float(x) for x in row_xs] if row_xs is not None else None
    except (TypeError, ValueError):
        return run.fail("bad_args", "xs and row_xs must be lists of x values")
    if not xs or arm not in (None, "left", "right"):
        return run.fail("bad_args", "give at least one x; arm is None, 'left' or 'right'")
    y0, y1 = float(row_y) - back, float(row_y) + past
    zc, zp, zt = float(top_z) + clear, float(top_z) - depth, float(top_z) - 0.01
    a = arm or _pick_arm(xs)
    first = a

    def tried(a2, x, rpy, z, tries):
        if run.opening(a2) > 0.1:
            run.gripper(a2, 0)
        ok, entry = _push_one(run, a2, x, rpy, y0, y1, zc, z, speed)
        tries.append(entry)
        return ok, entry

    pushed = []
    for x in sorted(xs, reverse=(first == "right")):
        if run.over():
            return run.fail("over_budget", f"used {run.used()} steps, twice the budget", arm=first, pushed=pushed)
        tries = []
        ok, entry = tried(a, x, FIST, zp, tries)
        if not ok and _arms_collide(entry) and _home(run, _other(a)):
            ok, entry = tried(a, x, FIST, zp, tries)
        if not ok and _out_of_reach(entry) and _home(run, a):
            a = _other(a)
            ok, entry = tried(a, x, FIST, zp, tries)
        down = [p["x"] for p in pushed if p["ok"]] + [x]
        clear_beside = standing is not None and all(
            abs(s - x) >= TILT_CLEAR for s in standing if all(abs(s - d) > 0.005 for d in down))
        if not ok and _out_of_reach(entry) and clear_beside:
            ok, entry = tried(a, x, TILT[a], zt, tries)
        if entry.get("stage") == "lift":
            pushed.append({"x": round(x, 4), "ok": False, "tries": tries})
            return run.fail("stuck", f"the {a} arm could not lift after pushing x={x:.3f}", arm=first, pushed=pushed)
        pushed.append({"x": round(x, 4), "ok": ok, "tries": tries})
        if run.ended:
            break
    if not all(p["ok"] for p in pushed):
        return run.fail("push_failed", "a tile could not be pushed", arm=first, pushed=pushed)
    return run.done(arm=first, pushed=pushed)
