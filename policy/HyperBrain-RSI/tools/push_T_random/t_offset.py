import math


def _res(r):
    return r.get("result") if isinstance(r, dict) and isinstance(r.get("result"), dict) else (r or {})


def _fold(a):
    a = (a + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def _stem_yaw(res):
    try:
        fp = (res.get("params") or {}).get("footprint")
        pts = fp[0] if fp and hasattr(fp[0][0], "__len__") else fp
        cx, cy = res["center_xyz"][0], res["center_xyz"][1]
        y = math.radians(res["yaw_deg"])
    except (TypeError, KeyError, IndexError):
        return None
    if not pts or len(pts) < 4:
        return None
    ux, uy = math.cos(y), math.sin(y)
    a = [(px - cx) * ux + (py - cy) * uy for px, py in pts]
    b = [-(px - cx) * uy + (py - cy) * ux for px, py in pts]
    lo, hi = min(a), max(a)
    end = 0.25 * (hi - lo)
    spread_hi = [bb for aa, bb in zip(a, b) if aa > hi - end]
    spread_lo = [bb for aa, bb in zip(a, b) if aa < lo + end]
    if not spread_hi or not spread_lo:
        return None
    w_hi, w_lo = max(spread_hi) - min(spread_hi), max(spread_lo) - min(spread_lo)
    if abs(w_hi - w_lo) < 0.01:
        return None
    return round(_fold(res["yaw_deg"] if w_hi < w_lo else res["yaw_deg"] + 180.0), 1)


def t_offset(robo, block, pad, start=None, last=None, hint=None, flipped=None):
    """Locate the T and give the move and the turn that would put it on the pad. Free: no steps.

    block: the words that find the T, e.g. "red T-shaped block" (its colour changes between layouts).
    pad: the pad's locate result, measured once at the start with
    robo.locate("gray T-shaped pad", height=0.002) (flat: without height it is usually not found or
    the block is taken for it); the pad never moves. start: the T's locate result from the start
    (measured in two views): its height_m is passed to locate, so one camera is enough, and its size
    is checked against. last: this function's previous reply: its uv is the hint (keeps locate on
    the T when other objects look alike), and its stems settle the half turn when an outline does
    not show the stem (the T turns less than a quarter turn between two measurements; the pad never
    turns). hint: [u, v], a head pixel on the T, instead of last's. flipped: only when no stem
    direction is known for the T or the pad (stem_known False): True when the T's stem points the
    opposite way to the pad's stem in the head image.

    The stem direction of the T and of the pad comes from locate's outline (the narrow end along
    the long axis), else from last, so dyaw is the whole turn, -180 .. 180.

    Returns {"ok", "result": {dx, dy (m: move the T by this to put its centre on the pad's), dist_mm,
    dyaw (deg: turn the T by this, counter-clockwise > 0), stem_known, t_xy, t_stem, t_yaw (the T's long axis,
    deg), pad_xy,
    pad_stem, uv (head pixel of the T, for hint next time), size_change_mm (against start: more than
    ~10 mm off in length or width means a poor fit, e.g. an arm in view: measure again), shape,
    views}, "error"}. ok False: error code bad_args (pad is not a locate result) or not_found
    (locate failed: its error and candidates are in result; obs(), then call with hint=).
    """
    p = _res(pad)
    if "center_xyz" not in p or p.get("yaw_deg") is None:
        return {"ok": False, "result": {}, "error": {
            "code": "bad_args", "message": "pad: pass the pad's locate result (ok, center_xyz, yaw_deg), measured "
            "with robo.locate('gray T-shaped pad', height=0.002)"}}
    s = _res(start) if start is not None else {}
    prev = _res(last) if last is not None else {}
    kw = {}
    if s.get("height_m"):
        kw["height"] = s["height_m"]
    if hint is None:
        hint = prev.get("uv")
    if hint is not None:
        kw["hint"] = list(hint)
    r = _res(robo.locate(block, **kw))
    if not r.get("ok") or "center_xyz" not in r or r.get("yaw_deg") is None:
        return {"ok": False, "result": {"locate": {k: r.get(k) for k in ("error", "candidates", "chosen")}},
                "error": {"code": "not_found", "message": f"locate({block!r}) did not measure the T"}}
    tx, ty = r["center_xyz"][0], r["center_xyz"][1]
    px, py = p["center_xyz"][0], p["center_xyz"][1]
    ts, ps = _stem_yaw(r), _stem_yaw(p)
    if ts is None and prev.get("t_stem") is not None:
        ts = min((_fold(r["yaw_deg"]), _fold(r["yaw_deg"] + 180.0)), key=lambda c: abs(_fold(c - prev["t_stem"])))
    if ps is None:
        ps = prev.get("pad_stem")
    if ts is not None and ps is not None:
        turn, known = _fold(ps - ts), True
    else:
        turn = (p["yaw_deg"] - r["yaw_deg"] + 90.0) % 180.0 - 90.0
        turn, known = _fold(turn + (180.0 if flipped else 0.0)), False
    uv = None
    for c in r.get("candidates") or []:
        if c.get("index") == r.get("chosen"):
            uv = c.get("uv")
    out = {"dx": round(px - tx, 4), "dy": round(py - ty, 4), "dist_mm": round(math.hypot(px - tx, py - ty) * 1000, 1),
           "dyaw": round(turn, 1), "stem_known": known, "t_xy": [round(tx, 4), round(ty, 4)], "t_stem": ts,
           "t_yaw": round(_fold(r["yaw_deg"]), 1),
           "pad_xy": [round(px, 4), round(py, 4)], "pad_stem": ps, "uv": uv,
           "length_m": r.get("length_m"), "width_m": r.get("width_m"), "size_change_mm": None,
           "shape": r.get("shape"), "views": (r.get("quality") or {}).get("views")}
    if s.get("length_m") and s.get("width_m") and r.get("length_m") and r.get("width_m"):
        out["size_change_mm"] = round(1000 * max(abs(r["length_m"] - s["length_m"]), abs(r["width_m"] - s["width_m"])), 1)
    return {"ok": True, "result": out, "error": None}
