import robo.motion as motion

PAD = 0.0076
ABOVE = 0.03
CLEAR = 0.015
RELEASE = 0.006
RISE = 0.04
CARRY_SPEED = 0.8
BACK_SPEED = 2.0


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def _grip_yaw(yaw, yaw0):
    g = min((yaw + 90.0 * k for k in range(4)), key=lambda a: abs(_wrap(a - yaw0)))
    return round(yaw0 + _wrap(g - yaw0), 1)


def move_block(robo, arm, block, target, mat_top, speed=CARRY_SPEED):
    """Pick one block up and set it down centred on a mat, then lift the open gripper clear above it.

    arm: "left" or "right", the arm meant to do it; if the robot's own planner (nothing moves) finds that it
    cannot get over the block or over the target and the other arm can do both, the other arm does the move
    and then goes back over its own start position (result arm says which arm moved it). block: the block's
    locate result (robo.locate(...)["result"] with ok True:
    center_xyz, top_z, bottom_z and yaw_deg are used). target: [x, y] of the mat's centre (locate's
    center_xyz). mat_top: the mats' measured top_z. speed: of the legs with the block in hand.

    What it does, in this order: opens the gripper if it is closed; moves pointing down over the
    block, turned to the one of the block's four face directions (yaw_deg + k * 90) nearest to where
    the wrist already points, 3 cm above its top; straight down to the block's centre height; closes;
    lifts straight up until the block's bottom is 3.5 cm above its own top (so it also passes over the
    other block); carries it level to above the target; straight down until its bottom is just above
    the mat; opens; rises 4 cm. The block is never dragged. About 90-110 steps.

    Returns a robo-style dict. result: arm, grip_yaw, released_at [x, y, z] (TCP), steps, log. ok False:
    error {code, message}: bad_args (nothing moved), not_holding (closed on nothing: the gripper is
    open again above the block; measure it again), move_failed (a move was refused; message says
    which; the block may still be in the gripper: status() gap > 0 means it is).
    """
    log, out = [], {"arm": arm, "grip_yaw": None, "released_at": None, "steps": 0, "log": None}
    first = robo.status()
    start = first.get("steps_used") or 0

    def reply(ok, code=None, message=""):
        last = robo.status()
        out["steps"], out["log"] = (last.get("steps_used") or start) - start, log
        return {"ok": ok, "fn": "move_block", "result": out, "error": None if ok else {"code": code, "message": message},
                "steps_used": last.get("steps_used"), "steps_left": last.get("steps_left")}

    try:
        res = block.get("result") if isinstance(block.get("result"), dict) else block
        bx, by, bz = (float(v) for v in res["center_xyz"][:3])
        top, bottom, yaw = float(res["top_z"]), float(res["bottom_z"]), float(res["yaw_deg"])
        tx, ty, mat = float(target[0]), float(target[1]), float(mat_top)
        st = first["result"]["arms"][arm]
    except (AttributeError, KeyError, IndexError, TypeError, ValueError):
        return reply(False, "bad_args", "need arm 'left' or 'right', block = a locate result (center_xyz, top_z, "
                     "bottom_z, yaw_deg), target [x, y] and mat_top; nothing moved")
    grip_z = max(bz, bottom + PAD + 0.0005)
    carry_z = grip_z + (top + CLEAR - bottom)
    release_z = grip_z + (mat + RELEASE - bottom)
    arms = first["result"]["arms"]

    def can(a, other_home=False):
        q, q_other = arms[a]["joints"], [0.0] * 6 if other_home else arms[motion.other_arm(a)]["joints"]
        g_a = _grip_yaw(yaw, float(arms[a]["tcp"]["rpy"][2]))
        return all(motion.plan_move(a, q, p, [0, 0, g_a], q_other=q_other)["ok"]
                   for p in ([bx, by, top + ABOVE], [tx, ty, carry_z]))

    def go(xyz, rpy=None, path="line", s=1.0, what=""):
        r = robo.move(arm, xyz=[round(float(v), 4) for v in xyz], rpy=rpy, path=path, speed=s)
        log.append({"move": what, "ok": bool(r.get("ok")), "steps": (r.get("result") or {}).get("steps"),
                    "error": (r.get("error") or {}).get("code")})
        return bool(r.get("ok"))

    def grip(value, what):
        r = robo.gripper(arm, value)
        log.append({"gripper": what, "ok": bool(r.get("ok"))})

    other, mine = motion.other_arm(arm), can(arm)
    other_now = not mine and can(other)
    stand_in = other_now or (not mine and can(other, other_home=True))
    if stand_in:
        if not other_now:
            go(motion.tcp_state(arm, [0.0] * 6)["xyz"], path="auto", s=BACK_SPEED, what="out of the way")
        arm = other
        st = arms[arm]
        out["arm"] = arm
        log.append({"switched": f"the {motion.other_arm(arm)} arm cannot reach: the {arm} arm does this move"})
    g = _grip_yaw(yaw, float(st["tcp"]["rpy"][2]))
    out["grip_yaw"] = _wrap(g)

    if float(st.get("gripper") or 0.0) < 0.9:
        grip(1, "open")
    over = [bx, by, top + ABOVE]
    if not (go(over, [0, 0, g], what="over the block") or go(over, [0, 0, g], path="auto", what="over the block")):
        return reply(False, "move_failed", "could not get over the block; nothing was gripped")
    if not go([bx, by, grip_z], what="down"):
        return reply(False, "move_failed", "could not go down to the block; nothing was gripped")
    grip(0, "close")
    if float(robo.status()["result"]["arms"][arm].get("gap") or 0.0) < 0.002:
        grip(1, "open")
        go(over, what="up")
        return reply(False, "not_holding", "closed on nothing; the gripper is open again above where the block was")
    if not go([bx, by, carry_z], s=speed, what="lift"):
        return reply(False, "move_failed", "lift refused; the block is in the gripper at the grip height")
    if not go([tx, ty, carry_z], s=speed, what="carry"):
        return reply(False, "move_failed", "carry refused; the block is in the gripper, lifted over where it was")
    if not go([tx, ty, release_z], s=speed, what="lower"):
        return reply(False, "move_failed", "lowering refused; the block is in the gripper above the target")
    grip(1, "open")
    out["released_at"] = [round(tx, 4), round(ty, 4), round(release_z, 4)]
    go([tx, ty, release_z + RISE], what="rise")
    if stand_in:
        go(motion.tcp_state(arm, [0.0] * 6)["xyz"], path="auto", s=BACK_SPEED, what="back over its start")
    return reply(True)
