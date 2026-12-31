import math

TABLE_Z = 0.765
WORDS = ("wooden block", "small wooden stand", "small wooden block", "wooden holder", "vertical laptop stand", "small stand",
         "small block", "holder", "block")


def find_stand(robo, arm="right", words=WORDS):
    """The vertical laptop stand (the small base with a slot, on `arm`'s side near the robot) and its slot's line.

    Call it at the start, while `arm` is free. words: what to call it for locate, tried in turn. A candidate counts only
    when it lies on `arm`'s side of the table's middle (at least 12 cm from it) and nearer the robot than the table's
    middle line; when only the head camera sees it, `arm`'s wrist camera looks at it once (look_at, ~10-20 steps) and
    it is measured again. It must come out small (under 25 cm long, under 12 cm tall), standing on the table and at
    least 1.5 times as long as wide (the slot's line is taken from its long side).

    Returns {"ok", "result": {center_xyz, top_z, length_m, width_m, yaw_deg, text, slot: [p1, p2] (the two ends of its long
    side's middle line at top_z: the slot runs along the stand's long side)}, "error"}. ok False: not_found.
    """
    side = 1.0 if arm == "right" else -1.0
    table = TABLE_Z
    looked = None
    for text in words:
        first = robo.locate(text).get("result") or {}
        for c in (first.get("candidates") or [])[:5]:
            xy = c.get("table_xy")
            if not c.get("uv") or not xy or side * xy[0] < 0.12 or xy[1] > 0.0:
                continue
            hint = [int(c["uv"][0]), int(c["uv"][1])]
            t = robo.locate(text, hint=hint).get("result") or {}
            if not t.get("ok") and t.get("approx_xy"):
                at = [float(t["approx_xy"][0]), float(t["approx_xy"][1])]
                if looked is not None and math.hypot(at[0] - looked[0], at[1] - looked[1]) < 0.05:
                    continue
                robo.look_at(point=[at[0], at[1], 0.80], arm=arm)
                looked = at
                t = robo.locate(text, hint=hint).get("result") or {}
            if not (t.get("ok") and max(t.get("length_m") or 9, t.get("width_m") or 9) < 0.25 and (t.get("height_m") or 9) < 0.12):
                continue
            if float(t["top_z"]) - float(t["height_m"]) > table + 0.02 or max(t["length_m"], t["width_m"]) < 1.5 * min(t["length_m"], t["width_m"]):
                continue
            c3, L = t["center_xyz"], float(max(t["length_m"], t["width_m"]))
            yaw = math.radians(float(t.get("yaw_deg") or 90.0))
            u = (math.cos(yaw), math.sin(yaw))
            top = float(t["top_z"])
            slot = [[round(c3[0] - 0.5 * L * u[0], 4), round(c3[1] - 0.5 * L * u[1], 4), top],
                    [round(c3[0] + 0.5 * L * u[0], 4), round(c3[1] + 0.5 * L * u[1], 4), top]]
            return {"ok": True, "result": {"center_xyz": c3, "top_z": top, "length_m": t["length_m"], "width_m": t["width_m"],
                                           "yaw_deg": t.get("yaw_deg"), "text": text, "slot": slot}, "error": None}
    return {"ok": False, "result": None, "error": {"code": "not_found", "message": "no small stand measured on the "
            f"{arm} side near the robot with {list(words)}; try other words"}}
