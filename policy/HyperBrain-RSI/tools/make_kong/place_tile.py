import math

from tools.make_kong._common import Run, _add, _axes, _mul, _mul_t, _rot

_DEMO_ROLL = 49.0


def _nominal_hold():
    _, close_l = _axes([90.0, 0.0, -90.0])
    return _mul_t(_rot([-45.0, -45.0, 180.0]), close_l)


def _upright(up, yaw):
    best = None
    for roll in range(15, 81):
        for pitch in range(-30, 31):
            u = _mul(_rot([roll, pitch, yaw]), up)
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, u[2]))))
            score = tilt + 0.02 * (abs(roll - _DEMO_ROLL) + abs(pitch))
            if best is None or score < best[0]:
                best = (score, float(roll), float(pitch), tilt)
    return best[1], best[2], best[3]


def place_tile(robo, slot_xy, top_z, tile_len, hold=None, clear=0.03, press=0.002, outward=0.002,
               table_z=0.765, budget=55):
    """Right gripper: carry the tile to above the slot while turning the wrist, stand it in the slot, open. ~55 steps.

    Call it after hand_over (the right gripper holds the tile, the left is open and away).
    slot_xy, top_z: from row_layout (slot one pitch beyond the rightmost tile; outward m is added
    in +x so the tile does not brush its neighbour). tile_len: the tile's long side
    (take_stack_tile's gap). hold: hand_over's result hold (how the tile sits in the right
    gripper); without it the nominal hand-over is assumed.
    The right arm carries the tile to the right while turning its wrist until its fingertips point
    down and to the left, about rpy [49, 0, 90] (roll and pitch are worked out from hold
    so the tile's top end points straight up; the wrist stays above and outside the row's right
    end, never over the row), stops above the slot with the tile's bottom clear m above the row's
    tops, goes straight down until the tile's bottom touches the table and opens. The episode ends
    by itself when everything is in place: then result episode_ended is True.

    Returns result: placed, rpy used, tilt (degrees the tile's top end is predicted off vertical),
    slot_xy, episode_ended, log. ok False with error not_holding, turn_failed (still holding it
    where hand_over left it; it tried yaw 90 and nearby yaws, turning on the way and in place),
    lower_failed (holding it above the slot) or over_budget.
    """
    run = Run(robo, "place_tile", budget)
    if run.gap("right") < 0.004:
        return run.fail("not_holding", "the right gripper holds nothing")
    L = float(tile_len)
    up = list(hold["up"]) if hold and hold.get("up") else _nominal_hold()
    centre = list(hold["center"]) if hold and hold.get("center") else [0.0, 0.0, 0.0]
    sx, sy = float(slot_xy[0]) + outward, float(slot_xy[1])

    roll, pitch, tilt = _upright(up, 90.0)
    r, rpy, above, low = {"ok": False}, None, None, None
    for yaw in (90.0, 80.0, 100.0, 70.0, 110.0):
        if run.over():
            return run.fail("over_budget", f"used {run.used()} steps, twice the budget")
        rpy = [roll, pitch, yaw]
        off = _mul(_rot(rpy), centre)
        above = [sx - off[0], sy - off[1], float(top_z) + clear + L / 2.0 - off[2]]
        low = [above[0], above[1], table_z + L / 2.0 - press - off[2]]
        r = run.move("right", above, rpy, path="line", speed=0.8)
        if not r.get("ok"):
            here, _ = run.tcp("right")
            lifted = [here[0], here[1], max(here[2], above[2])]
            r = run.move("right", lifted, rpy, path="line", speed=0.5)
            if not r.get("ok"):
                r = run.move("right", lifted, rpy)
            if r.get("ok"):
                r = run.move("right", above, rpy, path="line", speed=0.8)
        if r.get("ok"):
            break
    if not r.get("ok"):
        return run.fail("turn_failed", "could not turn the wrist and carry the tile above the slot; still holding it")

    r = run.move("right", low, rpy, path="line", speed=0.4)
    if not r.get("ok"):
        return run.fail("lower_failed", "holding the tile above the slot but could not lower it",
                        rpy=rpy, tilt=round(tilt, 1))
    run.gripper("right", 1)
    if not run.ended:
        point, _ = _axes(rpy)
        run.move("right", _add(run.tcp("right")[0], point, -0.05), rpy, path="line")
    return run.done(placed=True, rpy=[round(v, 1) for v in rpy], tilt=round(tilt, 1),
                    slot_xy=[round(sx, 4), round(sy, 4)])
