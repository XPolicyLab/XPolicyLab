from tools.make_kong._common import Run, _add, _axes, _mul_t, _rot

LEFT_HOLD = [90.0, 0.0, -90.0]
RIGHT_TAKE = [-45.0, -45.0, 180.0]


def _left_to(run, c):
    if run.move("left", c, LEFT_HOLD, path="line", speed=0.6).get("ok"):
        return True
    if not run.move("left", c, None, path="line", speed=0.6).get("ok"):
        return False
    if run.move("left", c, LEFT_HOLD, path="line").get("ok"):
        return True
    return bool(run.move("left", c, LEFT_HOLD).get("ok"))


def hand_over(robo, row_y, top_z, x=-0.05, height=0.06, reach=0.08, settle=5, budget=85):
    """Pass the held drawn tile from the left to the right gripper in the air. ~85 steps.

    Call it right after take_stack_tile (left gripper holding the tile by its short ends, tilted).
    row_y, top_z: from row_layout. The meeting point is above your row near the middle of the table
    (x, row_y), height m above the row's tops; if both arms cannot reach it, nearby points (a few
    cm left or right, in front of or behind the row line, higher) are tried; refused poses cost no
    steps.
      1. The left rises straight up to the meeting height, then carries the tile to the meeting
         point while turning its wrist until its fingertips point horizontally to the right
         (rpy [90, 0, -90]); the tile hangs between them with its face toward the lower right.
         At the same time the right arm comes to wait reach m back along its fingers from there,
         fingertips pointing to the left, away from you and down (rpy [-45, -45, 180]).
      2. The right opens, comes in along its fingers until its grasp point meets the left's (stops
         up to 2 cm short if the full way is refused) and closes across the tile's face and back.
      3. After settle steps the left opens and backs away along its fingers and up.
    The left gripper is open at the end, as the score needs.

    Returns result: hold (where the tile sits in the right gripper: centre and top-end direction in
    the right gripper's frame; pass it to place_tile), meet (meeting point), right_gap, steps_used,
    log. ok False with error not_holding (the left holds nothing), no_pose (no meeting point
    reachable; the left still holds the tile), right_blocked (the right could not come in; both
    still where they met, left holding), right_empty (the right closed on nothing: it is open and
    back; the left still holds the tile), dropped (the right lost the tile after the left let go:
    look where it lies) or over_budget.
    """
    run = Run(robo, "hand_over", budget)
    if run.gap("left") < 0.004:
        return run.fail("not_holding", "the left gripper holds nothing")
    point_r, _ = _axes(RIGHT_TAKE)
    cands = [[x + dx, float(row_y) + dy, float(top_z) + dz]
             for dz in (height, height + 0.02, height + 0.04)
             for dx in (0.0, 0.05, -0.05, 0.10)
             for dy in (0.0, -0.04, 0.04)]

    pos, _ = run.tcp("left")
    if pos[2] < cands[0][2] - 0.005:
        run.move("left", [pos[0], pos[1], cands[0][2]], None, path="line", speed=0.6)
    meet = None
    for c in cands:
        r = run.move_both(left={"xyz": c, "rpy": LEFT_HOLD, "path": "line"},
                          right={"xyz": _add(c, point_r, -reach), "rpy": RIGHT_TAKE})
        if r.get("ok"):
            meet = c
            break
    if meet is None:
        for c in cands[:6]:
            if run.over():
                return run.fail("over_budget", f"used {run.used()} steps, twice the budget")
            if not _left_to(run, c):
                continue
            r = run.move("right", _add(c, point_r, -reach), RIGHT_TAKE)
            if not r.get("ok"):
                r = run.move("right", _add(c, [0.0, 0.0, reach]), RIGHT_TAKE)
            if r.get("ok"):
                meet = c
                break
    if meet is None:
        return run.fail("no_pose", "no meeting point both arms reach; the left still holds the tile")

    if run.opening("right") < 0.9:
        run.gripper("right", 1)
    lt, _ = run.tcp("left")
    came = None
    for short in (0.0, 0.01, 0.02):
        if run.move("right", _add(lt, point_r, -short), RIGHT_TAKE, path="line", speed=0.5).get("ok"):
            came = short
            break
    if came is None:
        return run.fail("right_blocked", "the right could not come in to the tile; the left still holds it",
                        meet=[round(v, 4) for v in meet])
    run.gripper("right", 0)
    gap_r = run.gap("right")
    if gap_r < 0.004:
        run.gripper("right", 1)
        run.move("right", _add(lt, point_r, -reach), RIGHT_TAKE, path="line")
        return run.fail("right_empty", "the right closed on nothing; the left still holds the tile",
                        meet=[round(v, 4) for v in meet])
    if settle:
        run.wait(settle)
    lt, lr = run.tcp("left")
    rt, rr = run.tcp("right")
    _, close_l = _axes(lr)
    R = _rot(rr)
    hold = {"center": [round(v, 4) for v in _mul_t(R, _add(lt, rt, -1.0))],
            "up": [round(v, 4) for v in _mul_t(R, close_l)]}

    run.gripper("left", 1)
    for d in ([-0.07, 0.0, 0.04], [-0.07, 0.0, 0.0], [0.0, 0.0, 0.06]):
        if run.move("left", d, relative=True, path="line").get("ok"):
            break
    gap_r = run.gap("right")
    if gap_r < 0.004:
        return run.fail("dropped", "the right lost the tile after the left let go", hold=hold)
    return run.done(hold=hold, meet=[round(v, 4) for v in meet], came_short=came, right_gap=round(gap_r, 4),
                    tcp_right=run.tcp("right")[0])
