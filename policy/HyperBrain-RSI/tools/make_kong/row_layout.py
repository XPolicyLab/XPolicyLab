from tools.make_kong._common import Run

_TEXTS = ("white tile", "white mahjong tile", "mahjong tile")


def _measure(run, uv, text, height):
    last = None
    for t in ((text,) if text else _TEXTS):
        kw = {"hint": list(uv)}
        if height:
            kw["height"] = height
        r = run.robo.locate(t, **kw)
        res = r.get("result") or {}
        run.log.append({"call": f"locate {t!r} hint={list(uv)} height={height}", "ok": bool(res.get("ok")),
                        "error": (res.get("error") or {}).get("code")})
        if res.get("ok"):
            return res, None
        last = res.get("error") or {"code": "not_found", "message": "no result"}
    return None, last


def row_layout(robo, first_uv, last_uv, n, text=None, height=None, table_z=0.765):
    """Centres of all tiles of your standing row and the free slot after its right end. Uses no steps.

    first_uv, last_uv: head-image pixels [u, v] on the face of the LEFTMOST and the RIGHTMOST standing
    tile of your row (the ends are easy to pick; never a tile in the middle). n: how many tiles stand
    in the row (count them in the head image). The tiles stand at an even pitch, so tile i
    (0 = leftmost) is at first + i * pitch, and the slot for the drawn tile is one pitch beyond the
    rightmost tile. Best called after look_row (each end tile is then also in a wrist image).
    text: locate wording (default tries "white tile", "white mahjong tile", "mahjong tile").
    height: passed to locate; without it, an end tile that only one camera sees (needs_second_view)
    is located again with the height measured on the other end tile.

    Returns result: xs (n centre x, left to right), ys, row_y, pitch, top_z (tiles' top), tile_len
    (top_z - table_z: the tile's long side), slot_xy (where the drawn tile's centre must stand),
    ends (both raw locate results). ok False with error not_measured (which end, locate's error) or
    bad_pitch (the pitch is far from a measured tile width: wrong pixel or wrong n; check the overlay).
    """
    run = Run(robo, "row_layout")
    if n is None or int(n) < 2:
        return run.fail("bad_args", "n must count at least the two end tiles")
    n = int(n)
    uvs = {"first": first_uv, "last": last_uv}
    found = {name: _measure(run, uv, text, height) for name, uv in uvs.items()}
    for name, other in (("first", "last"), ("last", "first")):
        (res, error), (seen, _) = found[name], found[other]
        if res is None and seen is not None and (error or {}).get("code") == "needs_second_view" and seen.get("height_m"):
            found[name] = _measure(run, uvs[name], text, seen["height_m"])
    ends = []
    for name in ("first", "last"):
        res, error = found[name]
        if res is None:
            return run.fail("not_measured", f"{name} end tile: {error}", end=name)
        ends.append(res)
    (x0, y0, _), (x1, y1, _) = ends[0]["center_xyz"], ends[1]["center_xyz"]
    pitch = (x1 - x0) / (n - 1)
    dy = (y1 - y0) / (n - 1)
    xs = [round(x0 + i * pitch, 4) for i in range(n)]
    ys = [round(y0 + i * dy, 4) for i in range(n)]
    tops = [e.get("top_z") for e in ends if e.get("top_z") is not None]
    top_z = max(tops) if tops else None
    widths = [max(e.get("length_m") or 0.0, e.get("width_m") or 0.0) for e in ends]
    widths = [w for w in widths if w > 0.0]
    data = {
        "xs": xs, "ys": ys, "row_y": round((y0 + y1) / 2.0, 4), "pitch": round(pitch, 4),
        "top_z": round(top_z, 4) if top_z is not None else None,
        "tile_len": round(top_z - table_z, 4) if top_z is not None else None,
        "slot_xy": [round(x1 + pitch, 4), round(y1 + dy, 4)],
        "ends": [{k: e.get(k) for k in ("center_xyz", "top_z", "height_m", "length_m", "width_m", "quality")}
                 for e in ends],
    }
    if pitch <= 0:
        return run.fail("bad_pitch", "the last tile is not right of the first: swap the pixels", **data)
    if widths and not (0.6 * max(widths) < pitch < 1.6 * max(widths)):
        return run.fail("bad_pitch", f"pitch {pitch:.4f} m is far from the measured tile width "
                        f"{max(widths):.4f} m: wrong end pixel or wrong n", **data)
    return run.done(**data)
