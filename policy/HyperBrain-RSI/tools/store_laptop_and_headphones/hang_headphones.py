import math

import numpy as np

TABLE_Z = 0.765
PHONES = ("headphones", "over-ear headphones", "white headphones", "red headphones", "blue headphones")
BASE = ("wooden base", "wooden board", "wooden tray", "stand base")
CUP = ("ear cup", "headphone ear cup", "ear pad")
GRIP_Z = 0.81
ROLL = 10.0
HELD = 0.012
REL_ALONG, REL_ACROSS, REL_Z = -0.077, 0.003, 0.932
CARRY = [68.0, -10.0]
YAW_PLUS = 13.0
MEASURE_HELD = False
SEAT = 0
RIGHT = 0.05
OVER_X = -0.10
ABOVE = 0.12


def _res(r):
    if isinstance(r, dict) and "center_xyz" not in r and isinstance(r.get("result"), dict):
        return r["result"]
    return r if isinstance(r, dict) else {}


def _fail(code, message, **result):
    return {"ok": False, "result": result or None, "error": {"code": code, "message": message}}


def _measure(robo, words, side_x=None, pick=None, z_look=0.82):
    looked = []
    for w in words:
        t = _res(robo.locate(w))
        if t.get("ok") and t.get("center_xyz") and (side_x is None or float(t["center_xyz"][0]) < side_x) and pick is None:
            return t
        cands = [c for c in (t.get("candidates") or []) if c.get("uv") and c.get("table_xy")]
        if side_x is not None:
            cands = [c for c in cands if float(c["table_xy"][0]) < side_x]
        cands.sort(key=lambda c: float(c["table_xy"][0]))
        for c in cands[:3]:
            hint = [int(c["uv"][0]), int(c["uv"][1])]
            r = _res(robo.locate(w, hint=hint))
            xy = [float(c["table_xy"][0]), float(c["table_xy"][1])]
            for side in (("left", "right") if xy[0] < 0 else ("right", "left")):
                if r.get("ok"):
                    break
                if not any(abs(xy[0] - a) + abs(xy[1] - b) < 0.08 and sd == side for a, b, sd in looked):
                    robo.look_at(point=[xy[0], xy[1], z_look], arm=side)
                    looked.append((xy[0], xy[1], side))
                    r = _res(robo.locate(w, hint=hint))
            if r.get("ok") and r.get("center_xyz") and (side_x is None or float(r["center_xyz"][0]) < side_x):
                return r
    return None


def _axis(ph):
    L, W = float(ph.get("length_m") or 0.18), float(ph.get("width_m") or 0.1)
    yaw = math.radians(float(ph.get("yaw_deg") or 0.0))
    u = np.array([math.cos(yaw), math.sin(yaw)])
    if abs(u[0]) < abs(u[1]):
        u, L, W = np.array([-u[1], u[0]]), W, L
    if u[0] < 0:
        u = -u
    return u, np.array([-u[1], u[0]]), L, W


def hang_headphones(robo, phones=None, base=None, arm="left"):
    """Hang the headphones lying on the table on the headphone stand with the left hand.

    phones: the headphones' locate result (two views); None: measured here ("headphones", other words). base: the
    headphone stand's base, locate("wooden base") (a flat board about 17 x 9 cm on the left of the table, the post rising
    from it); None: measured here.

    What it does: the left ear cup is the headphones' left end; the hand comes over it pointing down, fingers along the
    line through both cups, centres itself over the cup with the wrist camera (robo.align), goes down until the TCP is
    4.5 cm above the table and closes across the cup from shell to cushion (a gap under 1.2 cm: missed, opens and rises).
    It lifts the headphones and rolls the wrist forward until the gripper points away from the robot and down: the band
    stands up. It carries them over the stand, 7.7 cm left of the base's middle along its long side, its wrist yaw
    13 deg past the base's long side, lowers to TCP 0.932 (the band comes to rest on the stand's curved top), opens,
    backs 8 cm toward the robot and rises. It comes in from 8 cm in front of that point and 7 cm above it, forward and
    down (the band's top passes over the stand's curved top, the hand and cups stay in front of the post below it). About 140-180 steps. Both arms end where they stood when it was called; then look at
    the head image: the band should rest on the stand's top, one cup on each side of the post.

    Returns {"ok", "result": {cup (where it gripped), gap, base (centre and yaw used), release (TCP), steps, steps_left},
    "error"}. ok False: not_found (the headphones or the base not measured: nothing moved), right_side (the headphones
    lie right of the left hand's reach: nothing moved), missed (closed on nothing:
    open above the cup), lost (they left the fingers on the way: the hand is open; look where they lie), or the leg a
    move was refused on (above / down / lift / carry / lower) with the planner's message.
    """
    s0 = robo.status()
    left0 = s0.get("steps_left")
    out = {"cup": None, "cup_measured": None, "moved_over": None, "held": None, "gap": None, "base": None, "release": None, "steps": None, "steps_left": None}

    arms0 = (s0.get("result") or {}).get("arms") or {}

    def park(a):
        p0 = (arms0.get(a) or {}).get("tcp") or {}
        now = (((robo.status().get("result") or {}).get("arms") or {}).get(a) or {}).get("tcp") or {}
        if p0.get("xyz") and now.get("xyz") and np.linalg.norm(np.asarray(now["xyz"], float) - np.asarray(p0["xyz"], float)) > 0.02:
            robo.move(a, xyz=p0["xyz"], rpy=p0["rpy"], speed=2.0)

    def finish(ok, code=None, message=""):
        park("right")
        if ok:
            park(arm)
        left = robo.status().get("steps_left")
        out.update(steps=left0 - left if left0 is not None and left is not None else None, steps_left=left)
        return {"ok": True, "result": out, "error": None} if ok else _fail(code, message, **out)

    def gap():
        return float(((robo.status().get("result") or {}).get("arms") or {}).get(arm, {}).get("gap") or 0.0)

    ph = _res(phones) if phones is not None else _measure(robo, PHONES)
    bs = _res(base) if base is not None else _measure(robo, BASE, side_x=-0.1)
    if not ph or not ph.get("center_xyz") or not bs or not bs.get("center_xyz"):
        what = "the headphones" if not ph or not ph.get("center_xyz") else "the stand's base"
        return finish(False, "not_found", f"{what} not measured (locate(\"headphones\"), locate(\"wooden base\"): pass "
                      "them in, measured from a wrist camera's view); nothing moved")
    if float(ph["center_xyz"][0]) > RIGHT and arm == "left":
        return finish(False, "right_side", f"the headphones lie at x {float(ph['center_xyz'][0]):.2f}, right of the left "
                      "hand's reach: bring them left of the table's middle first; nothing moved")
    L, W = float(ph.get("length_m") or 0.18), float(ph.get("width_m") or 0.1)
    yaw = math.radians(float(ph.get("yaw_deg") or 0.0))
    u = np.array([math.cos(yaw), math.sin(yaw)])
    if abs(u[0]) < abs(u[1]):
        u, L, W = np.array([-u[1], u[0]]), W, L
    if u[0] < 0:
        u = -u
    n = np.array([-u[1], u[0]])
    c = np.asarray(ph["center_xyz"][:2], float)
    cup = c - (0.5 * L - 0.025) * u - max(0.0, 0.5 * W - 0.04) * n
    g = math.degrees(math.atan2(u[1], u[0]))
    ec = _measure(robo, CUP, side_x=float(c[0]) + 0.02, pick="left")
    if ec and np.linalg.norm(np.asarray(ec["center_xyz"][:2], float) - cup) < 0.08:
        cup = np.asarray(ec["center_xyz"][:2], float)
        if ec.get("grasp_yaw") is not None:
            gc = (float(ec["grasp_yaw"]) + 90.0) % 180.0 - 90.0
            if abs((gc - g + 90.0) % 180.0 - 90.0) <= 35.0:
                g = gc
        out["cup_measured"] = {"xyz": [round(float(v), 3) for v in ec["center_xyz"]], "L": ec.get("length_m"),
                               "W": ec.get("width_m"), "h": ec.get("height_m"), "grasp_yaw": ec.get("grasp_yaw")}
    rpy = [ROLL, 0.0, g]
    park("right")
    robo.gripper(arm, 1)
    r = robo.move(arm, xyz=[float(cup[0]), float(cup[1]), 0.90], rpy=rpy)
    if not r.get("ok"):
        return finish(False, "above", f"above: {(r.get('error') or {}).get('message')}")
    m = _res(robo.align(arm, "ear cup", mode="over_point", near=[float(cup[0]), float(cup[1]), GRIP_Z + 0.02], z=None, above=0.09))
    t = (m.get("measurement") or {}).get("target_xyz") if m.get("ok") else None
    if t is not None and np.linalg.norm(np.asarray(t[:2], float) - cup) < 0.04:
        cup = np.asarray(t[:2], float)
    out["cup"] = [round(float(v), 4) for v in cup]
    robo.move(arm, xyz=[float(cup[0]), float(cup[1]), 0.90], rpy=rpy)
    r = robo.move(arm, xyz=[float(cup[0]), float(cup[1]), GRIP_Z], rpy=rpy, path="line", speed=0.5)
    if not r.get("ok"):
        return finish(False, "down", f"down: {(r.get('error') or {}).get('message')}")
    robo.gripper(arm, 0)
    out["gap"] = round(gap(), 4)
    if out["gap"] < HELD:
        robo.gripper(arm, 1)
        robo.move(arm, xyz=[float(cup[0]), float(cup[1]), 0.90], rpy=rpy, path="line")
        return finish(False, "missed", f"the fingers closed {out['gap'] * 100:.1f} cm apart: not on the ear cup; open above it")
    by = math.radians(float(bs.get("yaw_deg") or 0.0))
    b = np.array([math.cos(by), math.sin(by)])
    if abs(b[0]) < abs(b[1]):
        b = np.array([-b[1], b[0]])
    if b[0] < 0:
        b = -b
    mm = np.array([-b[1], b[0]])
    bc = np.asarray(bs["center_xyz"][:2], float)
    rel = bc + REL_ALONG * b + REL_ACROSS * mm
    ryaw = math.degrees(math.atan2(b[1], b[0])) + YAW_PLUS
    out["base"] = {"centre": [round(float(v), 3) for v in bc], "yaw": round(math.degrees(math.atan2(b[1], b[0])), 1)}
    hold = [CARRY[0], CARRY[1], ryaw]
    legs = [("lift", [cup[0], cup[1], 0.88], rpy, True), ("lift", [cup[0], cup[1] + 0.03, 0.95], [40.0, -5.0, 0.5 * (g + ryaw)], False),
            ("carry", [*(rel - 0.11 * mm), REL_Z + 0.09], hold, False), ("in", [*(rel - 0.08 * mm), REL_Z + 0.07], hold, True),
            ("in", [*(rel - 0.035 * mm), REL_Z + 0.04], hold, True), ("lower", [rel[0], rel[1], REL_Z + 0.015], hold, True),
            ("lower", [rel[0], rel[1], REL_Z], hold, True)]
    for leg, xyz, rp, line in legs:
        if leg == "in" and MEASURE_HELD:
            tc = ((robo.status().get("result") or {}).get("arms") or {}).get(arm, {}).get("tcp", {}).get("xyz")
            robo.look_at(point=[float(rel[0]), float(rel[1]) + 0.05, float(REL_Z) + 0.12], arm="right")
            seen = {}
            for name, words in (("phones", ("headphones",)), ("top", ("curved wooden holder", "headphone stand"))):
                hm = _res(robo.locate(words[0]))
                if not hm.get("ok") and len(words) > 1:
                    hm = _res(robo.locate(words[1]))
                if hm.get("ok") and hm.get("center_xyz"):
                    seen[name] = {"centre": [round(float(v), 3) for v in hm["center_xyz"]], "top": hm.get("top_z"),
                                  "L": hm.get("length_m"), "W": hm.get("width_m"), "h": hm.get("height_m"), "yaw": hm.get("yaw_deg")}
            out["held"] = dict(seen, tcp=[round(float(v), 3) for v in (tc or [])])
            robo.move("right", xyz=[0.3, -0.202, 0.921], rpy=[90.0, 0.0, 0.0], speed=1.0)
        r = robo.move(arm, xyz=[round(float(v), 4) for v in xyz], rpy=rp, speed=0.3,
                      **({"path": "line"} if line else {}))
        if not r.get("ok") and line:
            r = robo.move(arm, xyz=[round(float(v), 4) for v in xyz], rpy=rp, speed=0.5)
        if gap() < 0.004:
            robo.gripper(arm, 1)
            return finish(False, "lost", f"the headphones left the fingers during the {leg}; the hand is open: look where they lie")
        if not r.get("ok"):
            return finish(False, leg, f"{leg}: {(r.get('error') or {}).get('message')}")
    def tcp_now():
        return np.asarray(((robo.status().get("result") or {}).get("arms") or {}).get(arm, {}).get("tcp", {}).get("xyz"), float)

    out["steps_back"] = 0
    for k in range(SEAT):
        t = tcp_now()
        if t[2] <= REL_Z + 0.02:
            break
        p = t[:2] + 0.025 * (k + 1) * mm
        robo.move(arm, xyz=[float(t[0]), float(t[1]), float(t[2]) + 0.02], rpy=hold, path="line", speed=0.3)
        robo.move(arm, xyz=[float(p[0]), float(p[1]), float(t[2]) + 0.02], rpy=hold, path="line", speed=0.3)
        robo.move(arm, xyz=[float(p[0]), float(p[1]), REL_Z], rpy=hold, path="line", speed=0.3)
        out["steps_back"] = k + 1
        if gap() < 0.004:
            break
    out["release"] = [round(float(v), 4) for v in tcp_now()]
    robo.gripper(arm, 1)
    back = tcp_now()[:2] - 0.07 * mm
    robo.move(arm, xyz=[float(back[0]), float(back[1]), float(tcp_now()[2]) + 0.02], rpy=hold, path="line", speed=0.3)
    return finish(True)
