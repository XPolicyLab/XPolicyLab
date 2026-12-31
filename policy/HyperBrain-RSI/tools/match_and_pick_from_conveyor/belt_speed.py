from tools.match_and_pick_from_conveyor._common import _fail, _done, _step, _wait


def belt_speed(robo, text, steps=20, hint=None, height=None):
    """locate the object, wait `steps` steps, locate it again: the belt's travel per step toward +x.

    text, hint, height: as for locate (e.g. the first object while it rides away). Costs `steps` steps of waiting
    (the belt moves only while steps run); over a longer wait the measurement errors weigh less. Returns a robo-style dict, result: belt_v (m per step), x (the object's
    x at both looks), steps. ok False: error not_found (locate failed at one look) or bad_motion (it did not move
    toward +x).
    """
    name = "belt_speed"
    a = robo.locate(text, hint=hint, height=height)
    ra = a.get("result") or {}
    if not ra.get("ok") or not ra.get("center_xyz"):
        return _fail(name, "not_found", f"locate failed: {ra.get('error')}", a)
    w = _wait(robo, int(steps))
    b = robo.locate(text, height=height or ra.get("height_m"))
    rb = b.get("result") or {}
    if not rb.get("ok") or not rb.get("center_xyz"):
        return _fail(name, "not_found", f"second locate failed: {rb.get('error')}", b)
    n = _step(b) - _step(a)
    dx = float(rb["center_xyz"][0]) - float(ra["center_xyz"][0])
    if n <= 0 or dx <= 0:
        return _fail(name, "bad_motion", f"it moved {dx:.3f} m in {n} steps", b)
    return _done(name, b, belt_v=round(dx / n, 5), x=[round(float(ra["center_xyz"][0]), 4), round(float(rb["center_xyz"][0]), 4)],
                 steps=n)
