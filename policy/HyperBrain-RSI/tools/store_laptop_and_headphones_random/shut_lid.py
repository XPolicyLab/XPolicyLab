import math

import numpy as np

BEHIND = 0.04
OVER = 0.03
SIDES = (0.0, 0.1, 0.2)
TIP = 0.0075
HOOKS = (20.0, 30.0, 40.0, 50.0, 60.0)
ON_RISER = 0.03
TABLE_Z = 0.765
SHUT = 0.04
DEEP = 0.006
OUT = 0.015
SQUARE = 15.0
TIPS = (0.033, 0.055)
POKE = 0.03
LID_ONLY = 0.8
SAME = 0.015
RPYS = ([55.0, 25.0, 15.0], [45.0, 20.0, 12.0], [15.0, 8.0, 8.0], [8.0, 5.0, 5.0])


def _fail(code, message, **result):
    return {"ok": False, "result": result or None, "error": {"code": code, "message": message}}


def _far_side(corners, x0, x1):
    best = None
    for x in np.linspace(x0, x1, 12):
        for a, b in zip(corners, corners[1:] + corners[:1]):
            if min(a[0], b[0]) <= x <= max(a[0], b[0]) and abs(b[0] - a[0]) > 1e-9:
                y = float(a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0]))
                best = y if best is None else max(best, y)
    return best


def shut_lid(robo, laptop, arm="right", out_by=0.03, first=None):
    """Two calls. Given the open laptop: push its lid shut with `arm`'s closed fingers. Given the shut laptop: draw it
    out over the riser's front.

    First call, laptop = the open laptop's locate result, measured in two views (center_xyz, top_z, height_m,
    length_m, width_m): its outline's far side (away from the robot) is the lid's top edge, top_z the top of the lid,
    top_z - height_m the underside of the base. It closes the gripper; goes to 4 cm behind the outline's far side and
    3 cm above the lid's top, at the middle of the laptop's length, pointing down and away from the robot; lowers
    onto the lid's top edge; sweeps toward the robot to over the laptop's middle, 2.5 cm below the lid's top (the lid
    tips over); goes on to 1.5 cm inside the outline's near side, down to 2.5 cm above the base's underside; presses
    down to 8 mm above it (the shut lid stops the hand before that); rises 5 cm. About 75 steps. Return the arm to its
    start pose yourself, then locate the shut laptop. The push can turn the laptop on the riser (0-25 deg seen).

    Second call, laptop = the shut laptop's locate result (height_m under 4 cm) and first = the first call's reply. Its
    result depth (the shut laptop's depth, worked out from the open outline) checks the measurement: an outline whose
    depth is off it by over 1.5 cm holds part of the riser or misses part of the laptop and is refused (bad_args,
    nothing moved: locate the laptop again from a wrist camera's view). The front edge is to come to the first call's
    result front_y (out_by nearer the robot than the open laptop's front edge was). The riser is a plate on two legs and no
    finger gets under the laptop's front edge unless that edge reaches out past the plate (the push
    itself brings it 1-1.5 cm of the way). When the middle of the
    laptop's front edge already lies within 1.5 cm of front_y and the laptop is turned under 15 deg, nothing moves
    (result drawn False, note "out"). Else the fully open hand comes down behind the laptop's farthest corner (from
    the measured yaw), the fingertips 6 mm below the lid's top (inside the laptop's thickness), the two tips 8.8 cm
    apart, and pulls straight toward the robot until the front edge is at front_y: the fingertip that meets the laptop
    first turns it square, then both draw it; rises 7 cm. About 50 steps. Return the arm to its start pose and locate
    the laptop again. Without first it draws the laptop out_by further from where it lies: for when pull_laptop
    returns blocked.

    Returns {"ok", "result": {press (first call: TCP height where the press stopped), above_base (that height above
    the base's underside: about 2 cm when the lid lies shut), front_y (first call: where the front edge is to be drawn
    to; second call: where it was drawn to), depth (first call: the shut laptop's depth; second call: as measured), drawn (second call. True: the pull was made; False: see note), short
    (how far the front edge lay behind the target, m), turned (the shut laptop's yaw, deg), note ("out": already out
    and square; "no way": the planner accepted no pose behind the far corner, nothing touched), steps, steps_left},
    "error"}. ok False: bad_args (nothing moved), or the leg that was refused (behind / lower), with the planner's
    message.
    """
    try:
        cx, cy = float(laptop["center_xyz"][0]), float(laptop["center_xyz"][1])
        top = float(laptop["top_z"])
        height = float(laptop["height_m"])
        L, W = float(laptop["length_m"]), float(laptop["width_m"])
    except (KeyError, TypeError, ValueError, IndexError):
        return _fail("bad_args", "laptop must be the laptop's locate result (two views); nothing moved")
    shut = height < SHUT
    base = top - height
    if not shut and base < TABLE_Z + ON_RISER:
        return _fail("bad_args", f"this outline reaches down to {base - TABLE_Z:.3f} m above the table: it holds the riser "
                     "too (the laptop lies on the riser, well above the table). Locate the laptop alone: other words "
                     "(\"open laptop\", \"laptop\", \"laptop computer\", \"white laptop\") or hint= a pixel on its "
                     "keyboard; nothing moved")
    if not shut and min(L, W) < LID_ONLY * height:
        return _fail("bad_args", f"this outline is {min(L, W) * 100:.0f} cm deep and {height * 100:.0f} cm tall: it holds the "
                     "lid alone (an open laptop's outline, base and lid, is deeper than it is tall). Locate the whole "
                     "laptop with other words; nothing moved")
    left0 = robo.status().get("steps_left")
    side = 1.0 if arm == "right" else -1.0
    out = {"press": None, "above_base": None, "front_y": None, "depth": None, "drawn": None, "short": None, "turned": None, "note": None,
           "steps": None, "steps_left": None}

    def finish(ok, code=None, message=""):
        left = robo.status().get("steps_left")
        out.update(steps=left0 - left if left0 is not None and left is not None else None, steps_left=left)
        return {"ok": True, "result": out, "error": None} if ok else _fail(code, message, **out)

    yaw = [side * r[2] for r in RPYS]
    pitch = [side * r[1] for r in RPYS]
    if not shut:
        robo.gripper(arm, 0)
        x, r = cx, None
        for share in SIDES:
            x = cx + side * share * L
            r = robo.move(arm, xyz=[round(x + side * 0.01, 4), round(cy + 0.5 * W + BEHIND, 4), round(top + OVER, 4)],
                          rpy=[RPYS[0][0], pitch[0], yaw[0]])
            if r.get("ok"):
                break
        if not r.get("ok"):
            return finish(False, "behind", f"behind: {(r.get('error') or {}).get('message')}")
        legs = [("lower", [x + side * 0.01, cy + 0.5 * W + BEHIND - 0.01, top - 0.015], 0, 0.6),
                ("sweep", [x, cy - 0.01, top - 0.025], 1, 0.5),
                ("down", [x - side * 0.01, cy - 0.5 * W + 0.015, base + 0.025], 2, 0.5)]
        for leg, xyz, k, speed in legs:
            r = robo.move(arm, xyz=[round(v, 4) for v in xyz], rpy=[RPYS[k][0], pitch[k], yaw[k]], speed=speed, path="line")
            if not r.get("ok") and leg == "lower":
                return finish(False, leg, f"{leg}: {(r.get('error') or {}).get('message')}")
        robo.move(arm, xyz=[round(x - side * 0.01, 4), round(cy - 0.5 * W + 0.015, 4), round(base + 0.008, 4)],
                  rpy=[RPYS[3][0], pitch[3], yaw[3]], path="line", speed=0.4)
        z = float(robo.status()["result"]["arms"][arm]["tcp"]["xyz"][2])
        q = (height / W) ** 2
        out.update(press=round(z, 4), above_base=round(z - base, 4), front_y=round(cy - 0.5 * W - float(out_by), 4),
                   depth=round(W / (1.0 + (1.0 - q) / (1.0 + q)), 4))
        robo.move(arm, xyz=[0.0, 0.0, 0.05], relative=True, path="line")
        return finish(True)
    th = (float(laptop.get("yaw_deg") or 0.0) + 90.0) % 180.0 - 90.0
    u = np.array([math.cos(math.radians(th)), math.sin(math.radians(th))])
    n = np.array([-u[1], u[0]])
    long, depth = max(L, W), min(L, W)
    try:
        f = (first.get("result") or {}) if isinstance(first, dict) else {}
        front_y, expect = (float(f["front_y"]), float(f["depth"])) if f else (None, None)
    except (KeyError, TypeError, ValueError):
        return _fail("bad_args", "first must be the first call's reply (result front_y and depth); nothing moved")
    if expect is not None and abs(depth - expect) > SAME:
        return _fail("bad_args", f"this outline is {depth * 100:.1f} cm deep; the shut laptop is about {expect * 100:.1f} cm "
                     "(worked out from the open one): it holds part of the riser or misses part of the laptop. Point a "
                     "wrist camera at the laptop from the other side (robo.look_at) and locate it again; nothing moved")
    c = np.array([cx, cy])
    front_now = float(cy - 0.5 * depth * n[1])
    front = front_y if front_y is not None else front_now - float(out_by)
    out.update(short=round(front_now - front, 4), turned=round(th, 1), front_y=round(front, 4), depth=round(depth, 4), drawn=False)
    if front_now - front < OUT and abs(th) < SQUARE:
        out["note"] = "out"
        return finish(True)
    corners = [[float(v[0]), float(v[1])] for v in (c + 0.5 * a * long * u + 0.5 * b * depth * n
                                                     for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1)))]
    behind = [cy + 0.5 * depth + 0.02]
    for x0, x1, pad in ((cx - TIPS[1], cx - TIPS[0], 0.02), (cx + TIPS[0], cx + TIPS[1], 0.02), (cx - TIPS[0], cx + TIPS[0], -POKE)):
        y = _far_side(corners, x0, x1)
        if y is not None:
            behind.append(y + pad)
    hook_from = round(float(max(behind)), 4)
    hook_to = round(front + depth + 0.016, 4)
    for roll in HOOKS:
        rpy = [roll, pitch[3], yaw[3]]
        z_hook = round(top - DEEP + TIP * math.cos(math.radians(roll)), 4)
        r = robo.move(arm, xyz=[round(cx, 4), hook_from, round(top + 0.05, 4)], rpy=rpy)
        if not r.get("ok"):
            continue
        robo.gripper(arm, 1)
        robo.move(arm, xyz=[round(cx, 4), hook_from, z_hook], rpy=rpy, path="line", speed=0.3)
        robo.move(arm, xyz=[round(cx, 4), hook_to, z_hook], rpy=rpy, path="line", speed=0.3)
        robo.move(arm, xyz=[0.0, 0.0, 0.07], relative=True, path="line")
        out["drawn"] = True
        break
    else:
        out["note"] = "no way"
    robo.gripper(arm, 1)
    return finish(True)
