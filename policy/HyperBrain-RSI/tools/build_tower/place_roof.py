from tools.build_tower._top import _place

GRIP_DZ = 0.016


def place_roof(robo, arm, roof, center, top_z, ridge_yaw=90.0):
    """Grip the roof from the table, carry it high over the tower, set it apex up at the plank's centre
    with its ridge across the plank, let go fully, leave and move the arm aside.

    arm: the arm on the roof's side of the table. roof: the roof's locate result or its centre [x, y];
    within a centimetre or two is enough: from above it, the tool finds the roof's two bottom edges in
    the wrist image and grips midway between them. center, top_z: the plank's centre [x, y] and top,
    from place_plank's result (result["center"], result["top_z"]).
    ridge_yaw: the direction of the roof's ridge on the table (degrees from +x). The roof starts apex up
    with its ridge pointing away from the robot (90): keep the default.

    The roof is gripped on its two triangular faces near their bottom, carried without rolling it and
    turned only about the vertical, so it stays apex up; the ridge ends across the plank (the boards and
    the plank lie left-right). Steps as in place_plank: the other arm aside when near the tower; down
    on the roof and close; carry at the highest height robo's planner reaches over the tower (at least
    1.5 cm above top_z with the roof hanging below the fingers); straight down to 3 cm above where it
    should rest; slowly down until the arm stops on contact; open fully; straight up (first sliding out
    along the boards when straight up is out of reach); the arm to above its own base's side.

    Returns {"ok", "result": {"center": the roof's centre [x, y] as placed, "rest_dz_mm": how far above
    (+) or below (-) the expected height it came to rest, "measured": the wrist-image measurement or
    None, "done": stages done, "steps"}, "error", "steps_used", "steps_left"}. Failures as in
    place_plank: "missed" or stage "approach"/"grip": nothing gripped; stage "carry"/"lower" with
    holding True: the roof is still in the gripper; "no_contact": lowered 3 cm below the expected rest
    without touching anything: check top_z and the images.
    """
    return _place(robo, arm, roof, center, top_z, "roof", GRIP_DZ, grip_yaw=float(ridge_yaw), place_yaw=90.0)
