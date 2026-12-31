from tools.build_tower._top import _place

GRIP_DZ = 0.010


def place_plank(robo, arm, plank, center, top_z):
    """Grip the plank from the table, carry it high over the tower, set it flat at the middle board's centre
    along the boards, let go fully, leave and move the arm aside.

    arm: the arm on the plank's side of the table. plank: the plank's locate result (robo.locate(...)
    ["result"] with ok True) or its centre [x, y]. With a locate result whose height was measured, the tool
    also measures in the wrist image, after gripping, where along the plank the fingers closed, and shifts
    the placement so that the plank's own centre lands on center.
    center: the middle board's centre [x, y] from your records: the midpoint of the two TCPs when you let
    go of the middle board. top_z: the middle board's top: (TCP z when you let go of it) + (its top_z -
    TCP z when you gripped it on the table).

    Steps: opens the gripper; moves the other arm aside when it is near the tower; comes down on the plank
    with the fingers across it (the locate result's grasp_yaw, else closing along x); closes; carries it at
    the highest height robo's planner reaches over the tower, but at least 1.5 cm above top_z with the
    plank hanging below the fingers, turned so that the plank lies along the boards; goes straight down to
    3 cm above where it should rest; lowers slowly until the arm stops on contact; opens fully; goes
    straight up (first sliding out along the boards when straight up is out of reach) and moves the arm to
    above its own base's side. A top_z off by a centimetre or two costs only a few steps.

    Returns {"ok", "result": {"center": the plank's centre [x, y] as placed, "top_z": the plank's top
    (pass both to place_roof), "rest_dz_mm": how far above (+) or below (-) the expected height it came
    to rest, "measured": the wrist-image measurement or None, "done": stages done, "steps"},
    "error", "steps_used", "steps_left"}.
    On failure error {"code", "message"}, result {"done", "stage", "holding"}: "missed" or stage
    "approach"/"grip": nothing gripped (locate the plank again); stage "carry"/"lower" with holding True:
    the plank is still in the gripper; "no_contact": lowered 3 cm below the expected rest without touching
    anything: check top_z and the images; "holding": the gripper already held something.
    """
    return _place(robo, arm, plank, center, top_z, "plank", GRIP_DZ, grip_yaw=_grip_yaw(plank), place_yaw=90.0)


def _grip_yaw(plank):
    res = plank.get("result") if isinstance(plank, dict) and isinstance(plank.get("result"), dict) else plank
    if isinstance(res, dict) and res.get("grasp_yaw") is not None:
        L, W = res.get("length_m"), res.get("width_m")
        if None not in (L, W) and W < 0.75 * L:
            return float(res["grasp_yaw"])
    return 0.0
