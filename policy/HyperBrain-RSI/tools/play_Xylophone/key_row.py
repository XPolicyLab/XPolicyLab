import numpy as np

from tools.play_Xylophone._xylo import _candidates, _fail, _on_plane, _res

_TEXTS = ("xylophone key", "xylophone bar")


def _keys_from(cands, frame_box, top):
    x0, y0, x1, y1 = frame_box
    keys = []
    for uv, (bx0, by0, bx1, by1), score in cands:
        w, h = bx1 - bx0, by1 - by0
        if not (x0 - 4 <= uv[0] <= x1 + 4 and y0 - 4 <= uv[1] <= y1 + 4):
            continue
        if h < 1.3 * w or w > 0.3 * (x1 - x0):
            continue
        keys.append((uv, score))
    keys.sort(key=lambda k: k[0][0])
    merged = []
    for uv, score in keys:
        if merged and abs(uv[0] - merged[-1][0][0]) < 6:
            if score > merged[-1][1]:
                merged[-1] = (uv, score)
            continue
        merged.append((uv, score))
    pts = [(_on_plane(uv, top), uv) for uv, _ in merged]
    pts.sort(key=lambda p: p[0][0])
    return pts


def key_row(robo, first_uv=None, last_uv=None):
    """Measure the centres of the eight xylophone keys, key 0 (leftmost, longest) first; costs no steps.

    Finds the xylophone (its top height is the keys' top) and the keys with robo.locate in the head
    image, and puts each key's centre on the plane of the key tops. Needs the head camera to see the
    whole row: call it before the arms reach over the xylophone (or move them aside first).
    first_uv, last_uv: head-image pixels [u, v] of the centres of the leftmost and rightmost keys; give
    them only after a call without them failed: the eight keys are then taken evenly spaced between
    those two points.

    Returns {"ok", "result": {"keys": eight [x, y, top_z] key centres, left to right, "top_z",
    "pitch_m" (distance between neighbouring keys), "row_dir" (unit [dx, dy], key 0 towards key 7),
    "key_dir" (unit [dx, dy] along the keys, away from the robot), "uv" (each key's head-image pixel),
    "source" ("segmented" or "first_last")}, "error"}. Pass the whole result (or result["keys"]) to
    strike(). ok False: error code not_found (the xylophone was not found), bad_row (the keys were not
    found as eight evenly spaced bars; result "found" lists the pixels of those found: look at the
    head image and call again with first_uv and last_uv) or bad_arguments.
    """
    xr = robo.locate("xylophone")
    x = _res(xr)
    if not x.get("ok") or x.get("top_z") is None:
        return _fail("not_found", "locate('xylophone') failed: " + str((x.get("error") or {}).get("message", "")), xr)
    top = float(x["top_z"])
    cands = _candidates(xr)
    chosen = int(x.get("chosen") or 1) - 1
    if not cands or not 0 <= chosen < len(cands):
        return _fail("not_found", "the xylophone's head-image box is missing", xr)
    frame_box = cands[chosen][1]

    if first_uv is not None or last_uv is not None:
        try:
            a, b = _on_plane([float(v) for v in first_uv], top), _on_plane([float(v) for v in last_uv], top)
        except (TypeError, ValueError, IndexError):
            return _fail("bad_arguments", "first_uv and last_uv must both be head-image pixels [u, v]")
        pts = [a + (b - a) * i / 7.0 for i in range(8)]
        uvs = [[round(float(first_uv[0] + (last_uv[0] - first_uv[0]) * i / 7.0), 1),
                round(float(first_uv[1] + (last_uv[1] - first_uv[1]) * i / 7.0), 1)] for i in range(8)]
        source = "first_last"
    else:
        found = []
        for text in _TEXTS:
            pts_uv = _keys_from(_candidates(robo.locate(text)), frame_box, top)
            found = [[round(u, 1) for u in uv] for _, uv in pts_uv]
            if len(pts_uv) == 8:
                gaps = [float(np.linalg.norm(pts_uv[i + 1][0][:2] - pts_uv[i][0][:2])) for i in range(7)]
                med = float(np.median(gaps))
                if all(0.6 * med < g < 1.5 * med for g in gaps):
                    break
            pts_uv = None
        if not pts_uv:
            return _fail("bad_row", "the keys were not found as eight evenly spaced bars; call again with "
                         "first_uv and last_uv (head-image pixels of the leftmost and rightmost key centres)",
                         xr, found=found, top_z=round(top, 4))
        pts, uvs, source = [p for p, _ in pts_uv], [[round(u, 1) for u in uv] for _, uv in pts_uv], "segmented"

    row = np.asarray(pts[-1][:2]) - np.asarray(pts[0][:2])
    pitch = float(np.linalg.norm(row)) / 7.0
    row_dir = row / max(np.linalg.norm(row), 1e-9)
    key_dir = np.array([-row_dir[1], row_dir[0]])
    if key_dir[1] < 0:
        key_dir = -key_dir
    return {"ok": True,
            "result": {"keys": [[round(float(p[0]), 4), round(float(p[1]), 4), round(top, 4)] for p in pts],
                       "top_z": round(top, 4), "pitch_m": round(pitch, 4),
                       "row_dir": [round(float(v), 4) for v in row_dir], "key_dir": [round(float(v), 4) for v in key_dir],
                       "uv": uvs, "source": source},
            "error": None, "steps_used": xr.get("steps_used"), "steps_left": xr.get("steps_left")}
