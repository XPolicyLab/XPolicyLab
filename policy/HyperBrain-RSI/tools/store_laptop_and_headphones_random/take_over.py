import math

import numpy as np

from robo import motion

APART = 0.065
DEEPER = 0.015
MIN_APART = 0.035
BACK = 0.08
OUT = (0.04, 0.03)
DOWN = 6.0
HELD = 0.004
SLIP = 0.006
SETTLE = 10
DEPTH = 0.04
TILT = 0.002


def _flat_pose(robo, texts, z, near):
    import cv2
    from PIL import Image
    from robo import calib
    cam = calib.head_camera()
    uv, _ = cam.project([[float(near[0]), float(near[1]), float(z)]])
    hint = [int(uv[0][0]), int(uv[0][1])]
    for text in texts:
        t = (robo.locate(text, hint=hint).get("result") or {})
        if not t.get("mask") or t.get("camera") not in (None, "head"):
            continue
        lab = np.asarray(Image.open(t["mask"]))
        lab = lab[..., 0] if lab.ndim == 3 else lab
        ys, xs = np.nonzero(lab == int(t.get("chosen") or 1))
        if len(xs) < 200:
            continue
        step = max(1, len(xs) // 600)
        o, d = cam.rays([[float(x), float(y)] for x, y in zip(xs[::step], ys[::step])])
        o, d = np.asarray(o, float).reshape(-1, 3), np.asarray(d, float).reshape(-1, 3)
        pts = (o + ((z - o[:, 2]) / d[:, 2])[:, None] * d)[:, :2]
        (cx, cy), (w, h), ang = cv2.minAreaRect((pts * 1000.0).astype(np.float32))
        e1 = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
        e2 = np.array([-e1[1], e1[0]])
        return {"c": np.array([cx, cy]) / 1000.0, "e1": e1, "e2": e2, "l1": w / 1000.0, "l2": h / 1000.0, "text": text}
    return None


def _fail(code, message, **result):
    return {"ok": False, "result": result or None, "error": {"code": code, "message": message}}


def _arms(robo):
    s = robo.status()
    if not s.get("ok"):
        return None, None
    return s["result"]["arms"], s.get("steps_left")


def _rpy(R):
    pitch = math.asin(float(np.clip(-R[2, 0], -1.0, 1.0)))
    if abs(R[2, 0]) < 1 - 1e-6:
        roll, yaw = math.atan2(R[2, 1], R[2, 2]), math.atan2(R[1, 0], R[0, 0])
    else:
        roll, yaw = 0.0, math.atan2(-R[0, 1], R[1, 1])
    return [round(math.degrees(v), 2) for v in (roll, pitch, yaw)]


def take_over(robo, giver="left", apart=APART, retries=2, text=("closed white laptop", "white laptop", "laptop"), depth=DEPTH,
              _turned=False):
    """Pass a flat object (the shut laptop) held level by one hand to the other hand, pinched deep.

    giver: the arm holding it now ("left"), its gripper level (horizontal), the object lying flat beyond its
    fingertips; the other arm takes it. apart: distance between the two TCPs when the taking hand closes (6.5 cm:
    the taking hand's fingers then reach about 4 cm over the far edge of a laptop).
    text: words for locate to find the held object in the head image (tried in turn); None: no measuring, the taking
    hand comes straight at the giving hand.

    With text it first measures how the object lies: its mask in the head image is put on the level plane at the
    giving hand's height and a rectangle fitted (result object: centre, sides, across = the side running from hand to
    hand, skew_deg = how far the object is turned from square to the giving hand). The taking hand then goes to the
    middle of the edge opposite the giving hand, square to that edge, `depth` (4 cm) over it: a laptop held askew is
    pinched on its edge, not on a corner. No mask found: as with text=None.

    What it does: opens the taking hand; brings it facing the giving hand on the same line, 8 cm out (pointing
    straight back at it; when the arm cannot, level or 6 deg down); goes straight in until the TCPs are `apart`
    from each other (no straight line: the planner's own way); closes and reads its gap (the object's thickness);
    opens the giving hand, waits a moment and reads the gap again. A gap that fell by over 6 mm to below the giving
    hand's own grip means the taking hand holds only the rim and the object is sliding out; one that opened up over
    2 mm past the giving hand's grip means the object tips in the pinch: either way the giving hand closes again, the taking hand opens,
    goes 1.5 cm deeper and closes again (up to `retries` times, the TCPs never nearer than 3.5 cm). Then the giving
    hand backs straight out 4 cm, open: return it to its start pose yourself. About 50-60 steps, about 35 more per
    retry.

    Returns {"ok", "result": {taker, apart (the last one), gap (the taking hand's, after the giving hand let go),
    gap_closed (before), tries, rpy (the taking hand's), object (see above; None when not measured), steps,
    steps_left}, "error"}. ok False with the result so
    far: bad_args, not_held (the giving hand holds nothing: nothing moved), not_level (the giving hand's gripper is
    not horizontal: nothing moved), approach / reach (a move refused, its message says why: the giving hand still
    holds the object, the taking hand is open; a giving hand that holds the object turned first turns it square to the
    taking arm and tries once more), missed (the taking hand closed on nothing: it is open again, the
    giving hand still holds), shallow (still sliding at the deepest pinch: the giving hand holds it again, the
    taking hand is open; or, when the giving hand could not take it back, the taking hand holds it by the rim: the
    message says which), lost (the object left both hands: both open: look where it lies).
    """
    if giver not in ("left", "right"):
        return _fail("bad_args", "giver must be 'left' or 'right'; nothing moved")
    taker = "right" if giver == "left" else "left"
    arms, left0 = _arms(robo)
    if arms is None:
        return _fail("status", "status() failed")
    out = {"taker": taker, "apart": None, "gap": None, "gap_closed": None, "tries": 0, "rpy": None, "steps": None,
           "steps_left": None, "object": None}

    def finish(ok, code=None, message=""):
        _, left = _arms(robo)
        out.update(steps=left0 - left if left0 is not None and left is not None else None, steps_left=left)
        return {"ok": True, "result": out, "error": None} if ok else _fail(code, message, **out)

    def gap(arm):
        a, _ = _arms(robo)
        return float((a or {}).get(arm, {}).get("gap") or 0.0)

    g = arms[giver]
    if float(g.get("gap") or 0.0) < HELD:
        return finish(False, "not_held", f"the {giver} hand holds nothing; nothing moved")
    p0 = np.asarray(g["tcp"]["xyz"], float)
    R = motion.rpy_matrix(g["tcp"]["rpy"])
    a = R @ np.array([0.0, 0.0, -1.0])
    if abs(a[2]) > 0.35:
        return finish(False, "not_level", f"the {giver} gripper must be level (horizontal), the object flat beyond "
                      "its fingertips; nothing moved")
    level = np.array([-a[0], -a[1], 0.0]) / math.hypot(a[0], a[1])
    low = math.radians(DOWN)
    d = max(float(apart), MIN_APART)
    origin, axis = p0, a
    edge = None
    if text:
        ah = np.array([a[0], a[1]]) / math.hypot(a[0], a[1])
        pose = _flat_pose(robo, [text] if isinstance(text, str) else list(text), float(p0[2]), p0[:2] + 0.07 * ah)
        if pose is not None:
            g = p0[:2] - pose["c"]
            k1, k2 = float(g @ pose["e1"]) / (0.5 * pose["l1"]), float(g @ pose["e2"]) / (0.5 * pose["l2"])
            e, half, k = (pose["e1"], 0.5 * pose["l1"], k1) if abs(k1) >= abs(k2) else (pose["e2"], 0.5 * pose["l2"], k2)
            n = -math.copysign(1.0, k) * e
            target = pose["c"] + (half - float(depth)) * n
            axis = np.array([n[0], n[1], 0.0])
            origin = np.array([target[0], target[1], p0[2]]) - d * axis
            level = -axis
            edge = n
            out["object"] = {"centre": [round(float(v), 3) for v in pose["c"]], "sides": [round(pose["l1"], 3), round(pose["l2"], 3)],
                             "across": round(2 * half, 3), "skew_deg": round(math.degrees(math.acos(min(1.0, abs(float(ah @ n))))), 1)}
    robo.gripper(taker, 1)
    for v in ((-a,) if not text or axis is a else ()) + (level, np.array([*(math.cos(low) * level[:2]), -math.sin(low)])):
        x = R[:, 0] - float(R[:, 0] @ v) * v
        x /= np.linalg.norm(x)
        rpy = _rpy(np.column_stack([x, np.cross(-v, x), -v]))
        r = robo.move(taker, xyz=list(origin + (d + BACK) * axis), rpy=rpy)
        if r.get("ok"):
            break
    else:
        if edge is not None and not _turned:
            want = np.array([1.0, 0.0]) if taker == "right" else np.array([-1.0, 0.0])
            phi = math.atan2(float(edge[0] * want[1] - edge[1] * want[0]), float(edge @ want))
            Rz = np.array([[math.cos(phi), -math.sin(phi), 0.0], [math.sin(phi), math.cos(phi), 0.0], [0.0, 0.0, 1.0]])
            turned = abs(math.degrees(phi)) > 5.0 and (
                robo.move(giver, xyz=list(p0), rpy=_rpy(Rz @ R), path="line", speed=0.3).get("ok")
                or robo.move(giver, xyz=list(p0), rpy=_rpy(Rz @ R), speed=0.3).get("ok"))
            if turned and gap(giver) >= HELD:
                again = take_over(robo, giver, apart, retries, text, depth, _turned=True)
                if isinstance(again.get("result"), dict):
                    _, left = _arms(robo)
                    again["result"].update(steps=left0 - left if left0 is not None and left is not None else None)
                return again
        return finish(False, "approach", f"the {taker} hand cannot come level facing the {giver} hand: "
                      f"{(r.get('error') or {}).get('message')}")
    out["rpy"] = rpy
    thick = gap(giver)
    while True:
        out["apart"] = round(d, 3)
        r = robo.move(taker, xyz=list(origin + d * axis), rpy=rpy, path="line", speed=0.3)
        if not r.get("ok"):
            r = robo.move(taker, xyz=list(origin + d * axis), rpy=rpy, speed=0.3)
        if not r.get("ok"):
            return finish(False, "reach", f"the {taker} hand cannot go straight in to {d * 100:.1f} cm from the "
                          f"{giver} hand: {(r.get('error') or {}).get('message')}")
        robo.gripper(taker, 0)
        closed = gap(taker)
        out["gap_closed"] = round(closed, 4)
        if closed < HELD:
            robo.gripper(taker, 1)
            return finish(False, "missed", f"the {taker} hand closed on nothing {d * 100:.1f} cm from the {giver} "
                          "hand; it is open again")
        robo.gripper(giver, 1)
        robo.wait(SETTLE)
        after = gap(taker)
        out["gap"] = round(after, 4)
        if after >= HELD and (closed - after <= SLIP or after >= thick) and after <= thick + TILT:
            break
        robo.gripper(giver, 0)
        if gap(giver) < HELD:
            robo.gripper(giver, 1)
            if after < HELD:
                robo.gripper(taker, 1)
                return finish(False, "lost", "the object left both hands; both are open: look where it lies")
            return finish(False, "shallow", f"the {taker} hand holds the object by its rim only (gap {closed:.3f} -> "
                          f"{after:.3f}) and the {giver} hand could not take it back: set it down before turning "
                          "the wrist")
        robo.gripper(taker, 1)
        if out["tries"] >= retries or d - DEEPER < MIN_APART:
            return finish(False, "shallow", f"the {taker} hand's pinch kept sliding (gap {closed:.3f} -> {after:.3f}); "
                          f"the {giver} hand holds the object again")
        out["tries"] += 1
        d -= DEEPER
    for back in OUT:
        if robo.move(giver, xyz=list(p0 - back * a), path="line", speed=0.5).get("ok"):
            break
    return finish(True)
