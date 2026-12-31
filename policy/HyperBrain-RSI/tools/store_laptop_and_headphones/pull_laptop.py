import math

import numpy as np

IN = 0.013
FRONT = 0.05
OFF = 0.15
BACK = 0.085
HOLD = {"left": [-0.063, -0.235], "right": [0.063, -0.235]}
HELD = 0.004
OPEN = 0.55
SHORT = 0.005
THICK = 0.02
TIPS = (12.0, 20.0, 28.0)


def _fail(code, message, **result):
    return {"ok": False, "result": result or None, "error": {"code": code, "message": message}}


def _rpy(R):
    pitch = math.asin(float(np.clip(-R[2, 0], -1.0, 1.0)))
    if abs(R[2, 0]) < 1 - 1e-6:
        roll, yaw = math.atan2(R[2, 1], R[2, 2]), math.atan2(R[1, 0], R[0, 0])
    else:
        roll, yaw = 0.0, math.atan2(-R[0, 1], R[1, 1])
    return [round(math.degrees(v), 2) for v in (roll, pitch, yaw)]


def _level(direction, down_deg=0.0):
    d = np.array([direction[0], direction[1], 0.0], float)
    d /= np.linalg.norm(d)
    t = math.radians(down_deg)
    p = np.array([d[0] * math.cos(t), d[1] * math.cos(t), -math.sin(t)])
    x = np.array([0.0, 0.0, 1.0]) - p[2] * p
    x /= np.linalg.norm(x)
    return _rpy(np.column_stack([x, np.cross(-p, x), -p]))


def pull_laptop(robo, laptop, arm="left"):
    """Pull the shut laptop off its riser by its front edge with `arm` and hold it flat in front of the robot.

    laptop: the shut laptop's locate result (center_xyz, top_z, length_m, width_m): its outline's near side (toward the
    robot) is the front edge.

    What it does: opens the gripper half way; comes pointing away from the robot, square to the front edge, fingertips
    tipped 12 deg down (20, 28 when the planner refuses the way in), fingers one above the other, to
    5 cm in front of the front edge, 15% of the laptop's length to this arm's side of its middle, at the height of the
    laptop's middle (4 mm below its top); goes straight in until the TCP is 1.3 cm inside the edge (one finger over the
    lid, one under the base; the riser leaves no room for more); closes; draws back 8.5 cm toward the robot rising
    4.5 cm; carries it to the holding point in front of the robot on this arm's side of the middle; turns the hand in
    two steps until it points across the table to the other arm, level: the laptop then lies flat beyond the fingertips,
    its far edge toward the other arm. About 80-90 steps. Then call take_over.

    Returns {"ok", "result": {gap (after closing), gap_end (at the holding pose), tip (deg used), tcp, steps, steps_left}, "error"}.
    ok False: bad_args (nothing moved); front / in (a move refused: nothing held, the hand is open); blocked (the
    lower finger met the riser's front, or the fingers closed over 2 cm apart with the riser's plate between them:
    the laptop's front edge must reach out past the plate first); missed (the fingers
    closed on nothing: open again, back in front of the edge); lost (the laptop left the fingers on the way: the hand
    is open; look where it lies); carry / turn (a move refused: the laptop is still held where the hand stopped).
    """
    try:
        cx, cy = float(laptop["center_xyz"][0]), float(laptop["center_xyz"][1])
        top = float(laptop["top_z"])
        L, W = float(laptop["length_m"]), float(laptop["width_m"])
    except (KeyError, TypeError, ValueError, IndexError):
        return _fail("bad_args", "laptop must be the shut laptop's locate result; nothing moved")
    if L < W:
        L, W = W, L
    s0 = robo.status()
    left0 = s0.get("steps_left")
    side = -1.0 if arm == "left" else 1.0
    out = {"gap": None, "gap_end": None, "tip": None, "tcp": None, "steps": None, "steps_left": None}

    def gap():
        return float(robo.status()["result"]["arms"][arm].get("gap") or 0.0)

    def finish(ok, code=None, message=""):
        s = robo.status()
        left = s.get("steps_left")
        out.update(steps=left0 - left if left0 is not None and left is not None else None, steps_left=left,
                   tcp=[round(float(v), 4) for v in s["result"]["arms"][arm]["tcp"]["xyz"]])
        return {"ok": True, "result": out, "error": None} if ok else _fail(code, message, **out)

    yaw = math.radians(float(laptop.get("yaw_deg") or 0.0))
    u = np.array([math.cos(yaw), math.sin(yaw)])
    if abs(u[0]) < abs(u[1]):
        u = np.array([-u[1], u[0]])
    if u[0] < 0:
        u = -u
    n = np.array([-u[1], u[0]])
    c = np.array([cx, cy])
    z = top - 0.004
    pinch = c - 0.5 * W * n + side * OFF * L * u
    ang = math.degrees(math.atan2(n[1], n[0]))
    ang = float(np.clip(ang, 65.0, 92.0) if arm == "left" else np.clip(ang, 88.0, 115.0))
    n = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
    at = lambda k, dz=0.0: [round(float(pinch[0] + k * n[0]), 4), round(float(pinch[1] + k * n[1]), 4), round(z + dz, 4)]
    robo.gripper(arm, OPEN)
    why = ""
    for tip in TIPS:
        away = _level(n, tip)
        r = robo.move(arm, xyz=at(-FRONT, 0.02), rpy=away)
        if not r.get("ok"):
            why = why or f"front: {(r.get('error') or {}).get('message')}"
            continue
        r = robo.move(arm, xyz=at(-FRONT), rpy=away, path="line", speed=0.5)
        if r.get("ok"):
            r = robo.move(arm, xyz=at(IN), rpy=away, path="line", speed=0.4)
        if r.get("ok"):
            got = np.asarray(((r.get("result") or {}).get("tcp") or {}).get("xyz") or at(IN), float)
            short = float((np.asarray(at(IN))[:2] - got[:2]) @ n)
            if short > SHORT:
                robo.move(arm, xyz=at(-FRONT), rpy=away, path="line")
                return finish(False, "blocked", f"the way in stopped {short * 100:.1f} cm short: the lower finger met the "
                              "riser's front, the laptop's front edge does not reach out past it. The hand is back in "
                              "front of the edge, open. Draw the laptop toward the robot and call again")
            break
        why = why or f"in: {(r.get('error') or {}).get('message')}"
    else:
        return finish(False, "in" if why.startswith("in") else "front", why)
    out["tip"] = tip
    robo.gripper(arm, 0)
    g = gap()
    out["gap"] = round(g, 4)
    if g < HELD:
        robo.gripper(arm, 0.5)
        robo.move(arm, xyz=at(-FRONT), rpy=away, path="line")
        return finish(False, "missed", "the fingers closed on nothing at the front edge; open again in front of it")
    if g > THICK:
        robo.gripper(arm, 1)
        robo.move(arm, xyz=at(-FRONT), rpy=away, path="line")
        return finish(False, "blocked", f"the fingers closed {g * 100:.1f} cm apart, more than a shut laptop is thick: the "
                      "riser's plate is in the grip too, the laptop's front edge does not reach out past it. The hand is "
                      "back in front of the edge, open. Draw the laptop toward the robot and call again")
    hx, hy = HOLD[arm]
    for leg, xyz, rpy in (("carry", at(IN - BACK, 0.03), away), ("carry", [hx, hy, z + 0.06], away),
                          ("turn", [hx, hy, z + 0.06], _level([-side * 0.7, 0.7])), ("turn", [hx, hy, z + 0.06], _level([-side, 0.0]))):
        r = robo.move(arm, xyz=[round(float(v), 4) for v in xyz], rpy=rpy, path="line", speed=0.5)
        if not r.get("ok"):
            r = robo.move(arm, xyz=[round(float(v), 4) for v in xyz], rpy=rpy, speed=0.5)
        if gap() < HELD:
            robo.gripper(arm, 1)
            return finish(False, "lost", f"the laptop left the fingers during the {leg}; the hand is open: look where it lies")
        if not r.get("ok"):
            return finish(False, leg, f"{leg}: {(r.get('error') or {}).get('message')}")
    out["gap_end"] = round(gap(), 4)
    return finish(True)
