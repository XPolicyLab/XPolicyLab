import math

from tools.organize_table._common import _inside, _reply, _status
from tools.organize_table.place_item import _FIX, _items, _relocate


def check_items(robo, scene):
    """Locate the clock, the figurine, the mouse and the keyboard again (free, no steps) and compare each with its
    target as measured by survey. Call it with both arms at their look poses (after the last item).

    clock: standing (as tall as when it was measured first, within a quarter) with its bottom on the drawer top and
    its middle inside the top's edges. figurine: standing, its middle within a quarter of the stand's side of the
    stand's middle (at least 1 cm). mouse: its middle inside the pad by 1 cm. keyboard: lying over all four
    corners of the frame and turned less than 10 deg.

    Returns result: items {name: {ok, why, reading}}, todo [names not ok, in the order to fix them: mouse, clock,
    figurine, keyboard]. Fix an item with place_item / push_keyboard (pass the items of this result as scene, the
    targets are kept), as steps allow, then robo.home().
    """
    _, st = _status(robo)
    start_left = (st or {}).get("steps_left")
    items = _items(scene)
    out, todo = {}, []
    for name in ("mouse", "clock", "figurine", "keyboard"):
        if name not in items:
            out[name] = {"ok": False, "why": "never measured", "reading": None}
            todo.append(name)
            continue
        b0 = items[name]
        b, seen = _relocate(robo, b0, near=0.6)
        ok, why = True, ""
        if not seen:
            ok, why = False, "not found again"
        elif name == "mouse" and "pad" in items:
            d = _inside(items["pad"], b["x"], b["y"])
            ok, why = d >= 0.01, f"{d * 1000:.0f} mm inside the pad"
        elif name == "clock" and "drawer" in items:
            t = items["drawer"]
            up = b["h"] > 0.75 * b0["h"]
            on = b["bottom"] > t["top"] - 0.02 and _inside(t, b["x"], b["y"]) > 0.0
            ok, why = up and on, ("standing" if up else "lying") + (" on the drawer" if on else " not on the drawer")
        elif name == "figurine" and "stand" in items:
            t = items["stand"]
            off = math.hypot(b["x"] - t["x"], b["y"] - t["y"])
            tol = max(0.01, _FIX * min(t["length"], t["width"]))
            up = b["h"] > 0.8 * b0["h"]
            ok, why = up and off <= tol, f"{'standing' if up else 'fallen'}, {off * 1000:.0f} mm off the stand"
        elif name == "keyboard" and "frame" in items:
            fr = items["frame"]
            corners = []
            for su in (-1, 1):
                for sv in (-1, 1):
                    c, s = math.cos(math.radians(fr["yaw"])), math.sin(math.radians(fr["yaw"]))
                    u, v = su * fr["length"] / 2.0, sv * fr["width"] / 2.0
                    corners.append(_inside(b, fr["x"] + u * c - v * s, fr["y"] + u * s + v * c))
            a = (b["yaw"] if b["length"] >= b["width"] else b["yaw"] + 90.0) % 180.0
            turn = min(a, 180.0 - a)
            ok = min(corners) >= 0.0 and turn < 10.0
            why = f"frame corners {min(corners) * 1000:.0f} mm inside, turned {turn:.0f} deg"
        out[name] = {"ok": bool(ok), "why": why, "reading": b}
        if not ok:
            todo.append(name)
        items[name] = b
    return _reply(True, start_left, st or {}, items=out, todo=todo,
                  scene={"items": {**items}})
