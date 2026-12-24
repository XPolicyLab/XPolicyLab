from tools.organize_table._common import (EMPTY, LOOK_DRAWER, PARK, _box, _code, _reply, _res,
                                          _status)

TEXTS = {
    "clock": ("alarm clock", "small alarm clock", "clock", "small cream-colored box", "beige box"),
    "figurine": ("cartoon figurine", "figurine", "toy figure"),
    "mouse": ("computer mouse", "mouse"),
    "keyboard": ("computer keyboard", "keyboard"),
    "drawer": ("white drawer cabinet", "drawer cabinet", "drawer"),
    "pad": ("black mouse pad", "mouse pad", "black pad"),
    "stand": ("small grey square on the table", "grey square", "grey square pad"),
    "frame": ("thin white rectangular outline on the table", "white rectangle outline", "white frame"),
}
FLAT = ("pad", "stand", "frame")
FLAT_H = 0.002
STAND_MAX = 0.08


def _drawer_top(robo):
    from tools.organize_table._common import TABLE_Z
    first = _res(robo.locate("white drawer cabinet")) or {}
    cands = first.get("candidates") or []
    if not cands:
        return None
    c = cands[max((first.get("chosen") or 1) - 1, 0)]
    hints = []
    box = c.get("box")
    if box and len(box) == 4:
        hints.append([int(0.5 * (box[0] + box[2])), int(box[1] + 0.3 * (box[3] - box[1]))])
    if c.get("uv"):
        hints.append([int(c["uv"][0]), int(c["uv"][1])])
    for hint in hints:
        for text in ("white drawer cabinet top", "white top of the cabinet"):
            r = _res(robo.locate(text, hint=hint)) or {}
            if not (r.get("ok") and r.get("center_xyz") is not None):
                continue
            try:
                b = _box(r)
            except (KeyError, TypeError, ValueError):
                continue
            ok = b["top"] > TABLE_Z + 0.15 and max(b["length"], b["width"]) > 0.20
            print("drawer top", text, hint, round(b["top"], 3), round(b["length"], 3), round(b["width"], 3), ok, flush=True)
            if ok:
                b["text"] = text
                b["measured"] = True
                return b
    last = None
    for text in ("white top of the cabinet", "white drawer cabinet top"):
        r = _res(robo.locate(text, hint=hints[0])) or {}
        if r.get("approx_xy_range"):
            last = r
            break
    if last is None:
        return None
    import re
    (x0, y0), (x1, y1) = last["approx_xy_range"]
    m = re.search(r"heights 2-(\d+) cm", (last.get("error") or {}).get("message") or "")
    hmax = int(m.group(1)) / 100.0 if m else 0.38
    pt = [0.5 * (x0 + x1), 0.5 * (y0 + y1), TABLE_Z + 0.5 * (0.02 + hmax)]
    lk = robo.look_at(point=last.get("approx_xy") or pt[:2], segment=last["approx_xy_range"], arm="left")
    print("drawer look", [round(v, 3) for v in pt], lk.get("ok"), flush=True)
    for text in ("white top of the cabinet", "white drawer cabinet top"):
        r = _res(robo.locate(text, hint=hints[0])) or {}
        if not (r.get("ok") and r.get("center_xyz") is not None):
            print("drawer look try", text, (r.get("error") or {}).get("code"), flush=True)
            continue
        try:
            b = _box(r)
        except (KeyError, TypeError, ValueError):
            continue
        ok = b["top"] > TABLE_Z + 0.15 and max(b["length"], b["width"]) > 0.20
        print("drawer top (look)", text, round(b["top"], 3), round(b["length"], 3), round(b["width"], 3), ok, flush=True)
        if ok:
            b["text"] = text
            b["measured"] = True
            return b
    return None


def _find(robo, name, hint=None):
    kw = {"hint": [int(v) for v in hint]} if hint else {}
    seen = None
    for text in TEXTS[name]:
        r = _res(robo.locate(text, **kw)) or {}
        if not r.get("ok") and (r.get("error") or {}).get("code") == "needs_second_view":
            if name in FLAT:
                r = _res(robo.locate(text, height=FLAT_H, **kw)) or {}
            elif seen is None and r.get("approx_xy"):
                seen = [float(v) for v in r["approx_xy"]]
        if r.get("ok") and r.get("center_xyz") is not None:
            try:
                b = _box(r)
            except (KeyError, TypeError, ValueError):
                continue
            if name == "stand" and max(b["length"], b["width"]) > STAND_MAX:
                continue
            if name == "drawer" and not (b["top"] > 0.765 + 0.15 and min(b["length"], b["width"]) > 0.15):
                print("drawer reading dropped", text, round(b["top"], 3), round(b["length"], 3), round(b["width"], 3), flush=True)
                continue
            b["text"] = text
            return b, text
    return None, seen


def survey(robo, park=True):
    """Move both arms (empty) to the look pose and measure every item. ~40 steps (the park); the locates are free.

    The look pose (the robot's own): high over the start pose, fingertips tipped away from you. Parked arms hide
    nothing of the table in the head image and the two wrist cameras together see all of it, so robo.locate
    measures the items in two views (no look_at). For the drawer's top the left hand then turns onto it (~20 steps)
    and stays there; an item only the head camera sees is looked at from high in front of it by the nearer hand
    (~40 steps there and back). Measured: the alarm clock, the figurine, the
    mouse, the keyboard, the drawer (its top is where the clock goes), and the three
    marks on the table: the mouse pad, the stand (the small grey square) and the frame (the thin white outline);
    a flat mark the head camera alone sees is placed on the table plane. A "stand" wider than 8 cm is something
    else (the keyboard, once the figurine hides the stand) and is left out: keep the stand of the first survey. park=False: measure from where the
    arms are (after the arms are back at their look poses).

    Returns result: steps, items {name: reading} with each reading {x, y, top, bottom, h, length, width, yaw,
    grasp_yaw, measured, text} (pass the whole result, or items, to the other organize_table tools), missing
    [names robo.locate did not find]. ok False with error move_failed.
    """
    now, st = _status(robo)
    if now is None:
        return {"ok": False, "result": {}, "error": {"code": "status_failed", "message": "robo.status() failed"}}
    start_left = st.get("steps_left")
    r = st
    if park:
        for a in ("left", "right"):
            xyz = (now[a].get("tcp") or {}).get("xyz") or [0, 0, 1]
            if xyz[2] < 0.85:
                robo.move(a, xyz=[0.0, 0.0, 0.05], relative=True, speed=EMPTY, path="line")
        r = robo.move_both(left={"xyz": PARK["left"][0], "rpy": PARK["left"][1]},
                           right={"xyz": PARK["right"][0], "rpy": PARK["right"][1]})
        if not r.get("ok"):
            for a in ("left", "right"):
                r = robo.move(a, xyz=PARK[a][0], rpy=PARK[a][1], speed=EMPTY)
                if not r.get("ok"):
                    return _reply(False, start_left, r, "move_failed", f"{a} arm: {_code(r)}", arm=a)
    items, approx = {}, {}
    for name in TEXTS:
        b, seen = _find(robo, name)
        if b is not None and (name != "drawer" or b.get("measured")):
            items[name] = b
        elif seen:
            approx[name] = seen
    for name in ("clock", "figurine", "mouse", "keyboard"):
        if name in items or name not in approx or not park:
            continue
        x, y = approx[name]
        a = "left" if x < 0 else "right"
        r = robo.move(a, xyz=[x, y - 0.15, 1.08], rpy=[40.0, 0.0, 0.0], speed=EMPTY)
        if r.get("ok"):
            b, _ = _find(robo, name)
            if b is not None:
                items[name] = b
        robo.move(a, xyz=PARK[a][0], rpy=PARK[a][1], speed=EMPTY)
    if "drawer" not in items and park:
        r = robo.move("left", xyz=LOOK_DRAWER[0], rpy=LOOK_DRAWER[1], speed=EMPTY)
        b, _ = _find(robo, "drawer")
        if b is not None:
            items["drawer"] = b
    if "drawer" not in items:
        b = _drawer_top(robo)
        if b is not None:
            items["drawer"] = b
    if park:
        for name in ("clock", "figurine", "mouse", "keyboard"):
            if name in items:
                continue
            b, seen = _find(robo, name)
            how = "seen" if b is not None else None
            if b is None and seen:
                x, y = seen
                a = "left" if x < 0 else "right"
                for xyz, rpy in (([x, y - 0.15, 1.08], [40.0, 0.0, 0.0]), ([x, y, 1.0], [0.0, 0.0, 0.0])):
                    r = robo.move(a, xyz=xyz, rpy=rpy, speed=EMPTY)
                    if r.get("ok"):
                        b, _ = _find(robo, name)
                        how = "look" if b is not None else "look_failed"
                        if b is not None:
                            break
                robo.move(a, xyz=PARK[a][0], rpy=PARK[a][1], speed=EMPTY)
            print("refind", name, how, None if seen is None else [round(v, 3) for v in seen], flush=True)
            if b is not None:
                items[name] = b
    missing = [n for n in TEXTS if n not in items]
    st2 = robo.status()
    return _reply(True, start_left, st2 if st2.get("ok") else r, items=items, missing=missing)
