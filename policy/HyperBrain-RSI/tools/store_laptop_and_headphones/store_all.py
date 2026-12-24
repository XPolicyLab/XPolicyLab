from .find_stand import find_stand
from .hang_headphones import hang_headphones
from .insert_laptop import insert_laptop
from .pull_laptop import pull_laptop
from .shut_lid import shut_lid
from .take_over import take_over

TABLE_Z = 0.765
OPEN_WORDS = ("open laptop", "silver laptop", "laptop", "laptop computer", "white laptop", "macbook")
SHUT_WORDS = ("closed white laptop", "closed laptop", "white laptop", "laptop")
MIDDLE = (0.06, 0.03)
OUT_BY = 0.03


def _res(r):
    return (r.get("result") or {}) if isinstance(r, dict) else {}


def _measure(robo, text, hint, arm, z):
    t = _res(robo.locate(text, hint=hint))
    if not t.get("ok") and t.get("approx_xy") and arm:
        robo.look_at(point=[float(t["approx_xy"][0]), float(t["approx_xy"][1]), z], arm=arm)
        t = _res(robo.locate(text, hint=hint))
    return t


def _find(robo, texts, shut, arm, expect):
    best = None
    for text in texts:
        for c in (_res(robo.locate(text)).get("candidates") or [])[:3 if shut else 1]:
            if not c.get("uv"):
                continue
            t = _measure(robo, text, [int(c["uv"][0]), int(c["uv"][1])], arm, 0.90)
            h = t.get("height_m")
            lo, hi = sorted((t.get("length_m") or 0, t.get("width_m") or 0))
            good = bool(t.get("ok") and hi > 0.12 and h is not None
                        and ((h < 0.04 and (expect is None or abs(lo - expect) <= 0.015)) if shut
                             else (h > 0.05 and float(t["top_z"]) - h > TABLE_Z + 0.03 and lo > 0.8 * h and hi < 0.22)))
            if good and (best is None or h * t["length_m"] * t["width_m"] < best["height_m"] * best["length_m"] * best["width_m"]):
                best = t
        if best is not None and shut:
            break
    return best


def store_all(robo, hang=True):
    """The whole task in one call, with this task's tools in the order of the notes: hang the headphones, find the
    vertical stand, shut the laptop's lid, draw the shut laptop out over the riser's front, pull it off with the left
    hand, hand it to the right hand, insert it into the vertical stand, open both grippers and home().

    Call it first, with both arms at their start pose and nothing moved. hang=False: the headphones already hang; only
    the laptop. It measures everything itself (the laptop by several words, from a wrist camera when no word gives it)
    and returns each arm to its start pose between the tools. About 600-790 steps of the episode's 800.

    Returns {"ok", "result": {stage, hang, stand, open, shut, taken, log, steps, steps_left}, "error"}. stage is how far
    it got: done (everything, home() included); hang (the headphones are not on the stand: result hang has
    hang_headphones' reply; nothing else was tried); measure_open (the vertical stand or the open laptop was not
    measured; the lid is untouched); measure_shut (the lid was pushed over but the shut laptop was not measured); pull,
    take, insert (that tool's reply is the last entry of log and error has its code and message). result stand, open,
    shut, taken are the replies the next tool needs (find_stand's, the two locates, take_over's); log lists every tool
    call's ok and error code in order.
    """
    s0 = robo.status()
    left0 = s0.get("steps_left")
    arms = _res(s0)["arms"]
    start = {a: (arms[a]["tcp"]["xyz"], arms[a]["tcp"]["rpy"]) for a in ("left", "right")}
    out = {"stage": None, "hang": None, "stand": None, "open": None, "shut": None, "taken": None, "log": [], "steps": None,
           "steps_left": None}

    def back(arm, speed=2.0):
        robo.move(arm, xyz=start[arm][0], rpy=start[arm][1], speed=speed)

    def note(name, r):
        e = r.get("error") or {}
        out["log"].append({"tool": name, "ok": bool(r.get("ok")), "code": e.get("code"), "message": (e.get("message") or "")[:200] or None})
        return r

    def finish(stage, code=None, message=""):
        left = robo.status().get("steps_left")
        out.update(stage=stage, steps=left0 - left if left0 is not None and left is not None else None, steps_left=left)
        if stage == "done":
            return {"ok": True, "result": out, "error": None}
        return {"ok": False, "result": out, "error": {"code": code or stage, "message": message}}

    def views(texts, shut, near, expect):
        best = _find(robo, texts, shut, "right", expect)
        for arm in ("right", "left"):
            if best is not None:
                break
            robo.look_at(point=[float(near[0]), float(near[1]), 0.86 if shut else 0.90], arm=arm)
            best = _find(robo, texts, shut, None, expect)
            back(arm)
        return best

    if hang:
        h = {}
        for _ in range(2):
            h = note("hang_headphones", hang_headphones(robo))
            if h.get("ok") or (h.get("error") or {}).get("code") not in ("lost", "missed"):
                break
            back("left", 1.0)
            robo.gripper("left", 1)
        out["hang"] = h
        back("left", 1.0)
        back("right", 1.0)
        if not h.get("ok"):
            e = h.get("error") or {}
            return finish("hang", e.get("code"), "the headphones are not on the stand: " + (e.get("message") or ""))
    fs = note("find_stand", find_stand(robo))
    out["stand"] = fs
    back("right")
    lap = views(OPEN_WORDS, False, MIDDLE, None)
    out["open"] = lap
    if lap is None or not fs.get("ok"):
        return finish("measure_open", None, "the vertical stand was not measured" if not fs.get("ok") else
                      "no word gave the open laptop alone (about 16 x 16 cm, 12-13 cm tall, clear of the table)")
    r = note("shut_lid", shut_lid(robo, lap, "right", out_by=OUT_BY))
    expect = _res(r).get("depth")
    back("right")
    shut = views(SHUT_WORDS, True, lap["center_xyz"], expect)
    back("right")
    if shut is not None and _res(r).get("front_y") is not None:
        d = note("shut_lid draw", shut_lid(robo, shut, "right", first=r))
        if _res(d).get("drawn"):
            back("right")
            shut = views(SHUT_WORDS, True, lap["center_xyz"], expect) or shut
            back("right")
    out["shut"] = shut
    if shut is None:
        return finish("measure_shut", None, "the lid was pushed over; the shut laptop (under 4 cm tall, about 18 x 12.5 cm) "
                      "was not measured")
    p = note("pull_laptop", pull_laptop(robo, shut, "left"))
    for _ in range(2):
        if p.get("ok") or (p.get("error") or {}).get("code") != "blocked":
            break
        back("left")
        note("shut_lid draw", shut_lid(robo, shut, "right"))
        back("right")
        shut = views(SHUT_WORDS, True, lap["center_xyz"], expect) or shut
        back("right")
        out["shut"] = shut
        p = note("pull_laptop", pull_laptop(robo, shut, "left"))
    if not p.get("ok"):
        e = p.get("error") or {}
        return finish("pull", e.get("code"), e.get("message") or "")
    t = note("take_over", take_over(robo, "left"))
    out["taken"] = t
    if not t.get("ok"):
        e = t.get("error") or {}
        return finish("take", e.get("code"), e.get("message") or "")
    back("left")
    i = note("insert_laptop", insert_laptop(robo, "right", fs, t))
    if not i.get("ok"):
        e = i.get("error") or {}
        return finish("insert", e.get("code"), e.get("message") or "")
    robo.gripper("left", 1)
    robo.gripper("right", 1)
    note("home", robo.home())
    left = robo.status().get("steps_left") or 0
    if left > 2:
        robo.wait(min(15, left - 1))
    return finish("done")
