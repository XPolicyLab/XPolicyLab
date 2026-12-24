import math

from tools.stack_bowls_random._geometry import (_CARRY_Z, _TABLE_Z, _GRIP, _fail, _arm, _res, _rot, _rpy, _tipped, _hang_model, _tilt, _held_fit)


def measure_hang(robo, arm, text, bowl, grip=None):
    """Locate the bowl this arm holds and measure how it hangs. Free: no steps.

    text: the words that found the bowls ("white bowl"); bowl: the held bowl's locate result from
    before the grasp (its width_m, top_z and bottom_z are used); grip: how far the TCP was below the
    rim's top_z at the grasp (default 1.5 cm). Lift the bowl clear of everything first. It calls
    locate(text), and when the chosen instance is not the held bowl, locate with hint= each other
    candidate in turn: the held bowl is the instance measured in two views, off the table, centred
    within 0.75 of its width from the TCP sideways and reaching from near the TCP downwards.
    Returns {"ok", "result": {lowest_z (the bowl's bottom_z as fitted), hang_m (TCP z - lowest_z),
    tilt_deg (estimated from hang_m and the bowl's size, far side down; 0 = level), center_xyz,
    tcp_z, locates}, "error"}. ok False with error code not_holding (gap under 2 mm), bad_args (bowl
    lacks width_m, top_z or bottom_z) or not_measured (no instance passed; result lists the locates
    tried).
    """
    a, _ = _arm(robo, arm)
    if a is None:
        return _fail("status", "status() failed")
    if a["gap"] is None or a["gap"] < 0.002:
        return _fail("not_holding", f"the {arm} gripper gap is {a['gap']} m: it holds no bowl", tcp=a["tcp"])
    b = _res(bowl)
    if not b.get("width_m") or "top_z" not in b or "bottom_z" not in b:
        return _fail("bad_args", "bowl: pass the held bowl's locate result from before the grasp (width_m, top_z, bottom_z)")
    tcp = a["tcp"]["xyz"]
    width = b["width_m"]
    height = b["top_z"] - b["bottom_z"]
    grip = _GRIP if grip is None else grip
    first = _res(robo.locate(text))
    tried, fit = 1, _held_fit(first, tcp, width)
    if fit is None:
        for c in (first.get("candidates") or [])[:5]:
            if c.get("index") == first.get("chosen"):
                continue
            tried += 1
            fit = _held_fit(_res(robo.locate(text, hint=c["uv"])), tcp, width)
            if fit is not None:
                break
    if fit is None:
        return _fail("not_measured", f"no {text!r} instance measured as the bowl hanging at the {arm} TCP",
                     locates=tried, tcp_z=round(tcp[2], 4))
    hang = round(tcp[2] - fit["bottom_z"], 4)
    return {"ok": True, "result": {"lowest_z": fit["bottom_z"], "hang_m": hang,
                                   "tilt_deg": _tilt(hang, width, height, grip),
                                   "center_xyz": fit["center_xyz"], "tcp_z": round(tcp[2], 4),
                                   "locates": tried}, "error": None}
