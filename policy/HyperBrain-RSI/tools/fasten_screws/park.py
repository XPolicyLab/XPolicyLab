from tools.fasten_screws._fs import FAST, PARK


def park(robo):
    """Move both (empty) arms to the look pose together at speed 2 (one at a time if together is refused). ~30 steps.

    The look pose (the robot's own): high over the start pose, fingertips tipped 30 deg away from you. Parked, the
    arms hide nothing of the table in the head image and each wrist camera sees its half of the table, so robo.locate
    measures the nuts and bolts there in two views (center_xyz, top_z) with no look_at. Call it first thing.

    Returns {"ok", "result": {"steps_left"}, "error"}; ok False with the refused move's error.
    """
    r = robo.move_both(left={"xyz": PARK["left"][0], "rpy": PARK["left"][1]},
                       right={"xyz": PARK["right"][0], "rpy": PARK["right"][1]}, speed=FAST)
    if not r.get("ok"):
        for a in ("right", "left"):
            r = robo.move(a, xyz=PARK[a][0], rpy=PARK[a][1], speed=FAST)
            if not r.get("ok"):
                return {"ok": False, "result": {"steps_left": r.get("steps_left")}, "error": r.get("error")}
    return {"ok": True, "result": {"steps_left": r.get("steps_left")}, "error": None}
