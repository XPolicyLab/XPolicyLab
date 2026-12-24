import math

from ._common import _fail, _steps_left, _wrap


def _measured(res):
    views = (res.get("quality") or {}).get("views") or []
    return bool(res.get("ok")) and len(views) >= 2 and res.get("length_m") and res.get("yaw_deg") is not None


def _rough_xy(res):
    if res.get("center_xyz"):
        return res["center_xyz"][:2]
    if res.get("approx_xy"):
        return res["approx_xy"][:2]
    cands = res.get("candidates") or []
    if cands and cands[0].get("table_xy"):
        return cands[0]["table_xy"][:2]
    return None


def measure_pegs(robo, arm="left", text="white stacking toy base"):
    """Measure the base from two cameras and return the four peg points, leftmost first.

    One camera alone puts the base's centre a few mm off, enough to leave a piece resting on a peg's
    tip; with a wrist camera as the second view the peg points come within about 1 mm. This locates
    the base from the head camera, turns `arm`'s wrist camera onto it (look_at, ~35-50 steps; then the
    other arm if that view did not measure it), locates it again and spaces the four pegs evenly along
    the measured long side: each peg sits in the middle of its quarter of the base's length.
    Call it once, before the first piece; the base cannot move.

    text: the words for locate (another wording if this one is not found).
    Returns {"ok", "result": {"pegs": [[x, y] x 4, leftmost (index 0) to rightmost (index 3)],
    "base_top_z": the top of the base's plate where the lowest piece rests, "base_yaw": the base's
    long side (deg), "release_yaw": the gripper yaw with the fingers closing across the row of pegs,
    "views", "steps"}, "error", "steps_left"}. Pass the whole result to stack_piece.
    """
    r = robo.locate(text)
    start_left = _steps_left(r)
    res = r.get("result") or {}
    if not _measured(res):
        xy = _rough_xy(res)
        if xy is None:
            return _fail("not_found", f"locate({text!r}) found no base; try other words", start_left, r)
        other = "right" if arm == "left" else "left"
        for a in (arm, other):
            look = robo.look_at(point=[float(xy[0]), float(xy[1])], arm=a)
            if not look.get("ok"):
                continue
            r = robo.locate(text)
            res = r.get("result") or {}
            if _measured(res):
                break
            xy = _rough_xy(res) or xy
    if not _measured(res):
        return _fail("not_measured", "the base was not seen by two cameras; look_at it with a wrist camera "
                     "and call again", start_left, r, locate=res.get("error"))
    yaw = float(res["yaw_deg"])
    ux, uy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    if ux < 0:
        ux, uy = -ux, -uy
    cx, cy = res["center_xyz"][0], res["center_xyz"][1]
    quarter = float(res["length_m"]) / 4.0
    pegs = [[round(cx + (k - 1.5) * quarter * ux, 4), round(cy + (k - 1.5) * quarter * uy, 4)] for k in range(4)]
    left = _steps_left(r, start_left)
    return {"ok": True, "error": None, "steps_left": left, "steps_used": r.get("steps_used"),
            "result": {"pegs": pegs, "base_top_z": round(float(res["top_z"]), 4), "base_yaw": round(_wrap(yaw, 90.0), 1),
                       "release_yaw": round(_wrap(yaw + 90.0, 90.0), 1), "views": (res.get("quality") or {}).get("views"),
                       "steps": (start_left - left) if start_left is not None and left is not None else None}}
