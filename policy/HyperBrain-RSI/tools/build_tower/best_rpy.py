from tools.build_tower._common import _fail, _flip, _planned_steps, _status


def best_rpy(robo, arm, xyz, rpy, line=True):
    """Of rpy and the same grasp turned 180 deg about the vertical, the one robo's planner reaches in fewer steps.

    Every piece of this task (support, board end, plank, roof) is the same grasp at yaw and yaw + 180.
    Pass the rpy of a move that turns the wrist (to grasp a piece, or to carry it with move or
    move_both) through this first and move with the returned rpy: wrist turns the long way round
    cost 50-190 steps, and a wrist near the end of its range refused every straight move. transfer()
    and transfer_both() choose by themselves.

    arm: "left" or "right". xyz: the move's target TCP point [x, y, z]. rpy: the wanted orientation
    (degrees). line: plan a straight line (path="line") or not. Planning costs no steps; it uses
    both arms' current joints, so call it right before the move.

    Returns {"ok", "result": {"rpy": the cheaper orientation, "steps": its planned steps (None: the
    planner refuses both), "asked": [rpy, steps], "flipped": [rpy, steps]}, "error"}. With steps None
    the move with either orientation would be refused: choose another target or orientation.
    """
    if arm not in ("left", "right") or xyz is None or len(xyz) != 3 or rpy is None or len(rpy) != 3:
        return _fail("bad_arguments", "give arm 'left' or 'right', xyz [x, y, z] and rpy [r, p, y]")
    arms, st = _status(robo)
    if arms is None:
        return _fail("status_failed", "robo.status() failed", st)
    asked, flipped = [float(v) for v in rpy], _flip(rpy)
    n_asked, n_flipped = (_planned_steps(arms, arm, xyz, r, line) for r in (asked, flipped))
    use_flipped = n_flipped is not None and (n_asked is None or n_flipped < n_asked)
    chosen, steps = (flipped, n_flipped) if use_flipped else (asked, n_asked)
    return {"ok": True,
            "result": {"rpy": [round(v, 1) for v in chosen], "steps": steps,
                       "asked": [asked, n_asked], "flipped": [flipped, n_flipped]},
            "error": None, "steps_used": st.get("steps_used"), "steps_left": st.get("steps_left")}
