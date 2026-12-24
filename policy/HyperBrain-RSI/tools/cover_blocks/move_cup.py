import math

TRANSIT_Z = 0.88
GRIP_Z = 0.792
CARRY_Z = 0.855
SET_Z = 0.794
LIFT_SPEED = 0.5
CARRY_SPEED = 0.6
YAW = {"left": -30.0, "right": 25.0}
PARK_NEAR = 0.25
LOOK_NEAR = 0.04


def _look_again(robo, name, xy):
    try:
        r = robo.locate(name).get("result") or {}
    except (AttributeError, TypeError, ValueError):
        return None
    seen = [(r.get("center_xyz"), None)] if r.get("ok") and r.get("center_xyz") else []
    seen += [(c.get("table_xy"), c.get("uv")) for c in r.get("candidates") or [] if c.get("table_xy")]
    best = min(((math.hypot(p[0] - xy[0], p[1] - xy[1]), p, uv) for p, uv in seen if p), default=None)
    if best is None or best[0] > LOOK_NEAR + 0.03:
        return None
    if best[2] is not None:
        try:
            r = robo.locate(name, hint=best[2]).get("result") or {}
        except (AttributeError, TypeError, ValueError):
            return None
        if not r.get("ok") or not r.get("center_xyz"):
            return None
        best = (math.hypot(r["center_xyz"][0] - xy[0], r["center_xyz"][1] - xy[1]), r["center_xyz"], None)
    return (float(best[1][0]), float(best[1][1])) if best[0] <= LOOK_NEAR else None


def move_cup(robo, arm, cup, to, yaw=None, name=None):
    """Pick up one upside-down cup and set it down upside down at `to`, then lift the open gripper above the cups.

    arm: "left" or "right". cup: [x, y] of the cup's centre where it stands now (locate's center_xyz; for a cup
    that covers a block, the block's centre). to: [x, y] where to set it down (a block's centre to cover it; the
    cup's start spot to uncover). yaw: grip yaw (default -30 for the left arm, 25 for the right). name: the words
    that found the cups with locate (e.g. "yellow cup"): with it, the cup is measured again from straight above it
    before the gripper goes down (locate, no steps) and gripped where it really stands.

    What it does: opens the gripper if needed; if the other arm is near the cup's path and not at its start pose,
    moves it up to above its own start position at the same time; moves pointing down to 11.5 cm above the table
    over the cup (above the cups' bases), straight down, grips, lifts straight up at speed 0.5 until the rim is
    about 4 cm over the blocks, carries it level at 0.6 over `to`, lowers it at 0.5 until the rim is just above the
    table, lets go and rises straight up to 11.5 cm again. About 90-100 steps.

    Returns {"ok", "result": {"steps_used", "log"}, "error"}. ok False: error {"code", "message"}: bad_args (nothing
    moved), not_holding (closed on nothing: the gripper is open again above the cup; locate the cup and call again),
    move_failed (a move was refused; message says which; status() gap > 0 means the cup is still held).
    """
    log = []
    first = robo.status()
    start = first.get("steps_used") or 0

    def reply(ok, code=None, message=""):
        last = robo.status()
        return {"ok": ok, "result": {"steps_used": (last.get("steps_used") or start) - start, "log": log},
                "error": None if ok else {"code": code, "message": message}}

    try:
        cx, cy = float(cup[0]), float(cup[1])
        tx, ty = float(to[0]), float(to[1])
        g = float(YAW[arm] if yaw is None else yaw)
        arms = first["result"]["arms"]
        other = "right" if arm == "left" else "left"
    except (KeyError, IndexError, TypeError, ValueError):
        return reply(False, "bad_args", "need arm 'left' or 'right', cup [x, y] and to [x, y]; nothing moved")

    def note(what, r):
        log.append({"do": what, "ok": bool(r.get("ok")), "steps": (r.get("result") or {}).get("steps"),
                    "error": (r.get("error") or {}).get("code")})
        return bool(r.get("ok"))

    def go(xyz, rpy=None, speed=1.0, path="line", what=""):
        r = robo.move(arm, xyz=[round(v, 4) for v in xyz], rpy=rpy, path=path, speed=speed)
        return note(f"{what} {path}", r)

    if float(arms[arm].get("gripper") or 0.0) < 0.9:
        note("open", robo.gripper(arm, 1))
    over = [cx, cy, TRANSIT_Z]
    o_tcp = arms[other]["tcp"]
    o_home = abs(float(o_tcp["rpy"][0]) - 90.0) < 5.0
    near = min(abs(float(o_tcp["xyz"][0]) - x) for x in (cx, tx)) < PARK_NEAR
    moved = False
    if near and not o_home:
        park = [(-0.3 if other == "left" else 0.3), float(o_tcp["xyz"][1]), TRANSIT_Z]
        r = robo.move_both(**{arm: {"xyz": over, "rpy": [0.0, 0.0, g], "path": "auto"},
                              other: {"xyz": park, "path": "auto"}})
        moved = note("approach + other arm aside", r)
        if not moved:
            note("other arm aside", robo.move(other, xyz=park, path="auto"))
    if not moved and not (go(over, [0.0, 0.0, g], what="approach") or
                          go(over, [0.0, 0.0, g], path="auto", what="approach")):
        return reply(False, "move_failed", "could not get over the cup; nothing was gripped")
    if name:
        seen = _look_again(robo, name, (cx, cy))
        if seen is not None:
            log.append({"do": f"looked again: cup at [{seen[0]:.3f}, {seen[1]:.3f}] (was [{cx:.3f}, {cy:.3f}])", "ok": True,
                        "steps": 0, "error": None})
            if math.hypot(seen[0] - cx, seen[1] - cy) > 0.002:
                cx, cy = seen
                go([cx, cy, TRANSIT_Z], what="over the cup again")
    if not go([cx, cy, GRIP_Z], what="down"):
        return reply(False, "move_failed", "could not go down to the cup; nothing was gripped")
    note("grip", robo.gripper(arm, 0))
    if float(robo.status()["result"]["arms"][arm].get("gap") or 0.0) < 0.002:
        note("open again", robo.gripper(arm, 1))
        go(over, what="up")
        return reply(False, "not_holding", "closed on nothing; the gripper is open again above where the cup was")
    if not go([cx, cy, CARRY_Z], speed=LIFT_SPEED, what="lift"):
        return reply(False, "move_failed", "lift refused; the cup is in the gripper where it stood")
    if math.hypot(tx - cx, ty - cy) > 0.002 and not go([tx, ty, CARRY_Z], speed=CARRY_SPEED, what="carry"):
        return reply(False, "move_failed", "carry refused; the cup is in the gripper, lifted where it stood")
    if not go([tx, ty, SET_Z], speed=LIFT_SPEED, what="lower"):
        return reply(False, "move_failed", "lowering refused; the cup is in the gripper over the target")
    note("let go", robo.gripper(arm, 1))
    go([tx, ty, TRANSIT_Z], what="rise")
    return reply(True)
