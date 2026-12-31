import math

from tools.stack_bowls_random._geometry import (_CARRY_Z, _TABLE_Z, _GRIP, _TILT, _LOW_TILT, _fail, _arm, _res, _rot, _rpy, _tipped, _hang_model, _tilt, _held_fit)
from tools.stack_bowls_random.measure_hang import measure_hang


def place_on(robo, arm, text, bowl, base, release_above=0.01, margin=0.02, level_from=20, speed=0.6,
             lower_speed=0.3):
    """Lift the bowl this arm holds by its rim, measure how it hangs, level it, carry it over the
    base (or stack), lower it straight in and let go; or carry it to a point on the table and set it
    down there (S1, moving the base).

    Call it right after closing the gripper on the rim, before lifting. text: the words that found
    the bowls ("white bowl"); bowl: the held bowl's locate result from before the grasp (its
    center_xyz, top_z, bottom_z and width_m are used); base: the locate result of the bowl to put it
    into (for the third bowl, the top bowl of the stack), or [x, y], the table point where the bowl's
    centre should stand. The release point is that centre minus the grasp-to-centre offset, so the
    bowl lands centred.
    Steps:
      1. lift straight up at the grasp point to the carry height of step 2 for an unmeasured hang,
         or as high as a straight line reaches there, the bowl's lowest point at least 1 cm above the
         table;
      2. wait 5 steps, then measure_hang (free); the carry height floor_z = base top_z + margin +
         hang_m, or, when the hang is not measured, + margin + how low this bowl (its measured width
         and height) reaches tilted 45 deg. Over a table point the
         carry clears bowls standing on the table (the held bowl's own top_z before the grasp);
      3. measured tilt_deg >= level_from: turn the wrist 10 deg at a time at lower_speed, tipping the
         fingertips towards the bowl's centre (that raises its far side), measuring after each turn;
         stops when the tilt is 10 deg or less, after 60 deg, when two turns in a row lower the tilt
         by less than 4 deg, or when a turn is out of reach (it tries once 3 cm lower first);
      4. carry on a straight line rising to floor_z 10 cm before the release point, then level to
         above it, so the bowl crosses the base's rim at floor_z; out of reach it tries via a
         midpoint, then 1 cm lower at a time down to the height for a 35 deg tilt (never lower);
      5. lower straight down at speed to 3 cm above the release, then at lower_speed to TCP z = base
         top_z + release_above (a table point: the TCP height of the grasp + 5 mm; stops early on
         contact), open, wait 3 steps, back off 6 cm straight up at full speed. The wrist stays
         turned: set rpy in the next move.
    The lift and the carry run at speed (0.6: about 16 steps per 10 cm of TCP travel; 0.3 takes
    about 35). Costs about 90-120 steps, plus about 20 per 10 deg turned. Returns {"ok", "result":
    {measured, hang_m, tilt_deg (first measurement), tilt_after, turned_deg, levels ([turned, tilt,
    hang] per turn), lift_z, floor_z, carry_z, clear_m (carry_z - hang_m - base top_z), release_xy,
    release_tcp, off_target, steps, steps_left}, "error"}. ok False, with the result so far, error code: not_holding (gap
    under 2 mm at the start), bad_args (bowl or base is not a locate result), bad_center (bowl
    centre not 2-15 cm from the TCP sideways), no_lift (nothing moved), dropped (the gap closed:
    the bowl fell), no_carry (no straight carry at a height that clears the base; the arm holds the
    bowl where the last try ended), no_descent. Look (obs) after it returns: it does not check
    that the bowl nested.
    """
    a, left0 = _arm(robo, arm)
    if a is None:
        return _fail("status", "status() failed")
    if a["gap"] is None or a["gap"] < 0.002:
        return _fail("not_holding", f"the {arm} gripper gap is {a['gap']} m: it holds no bowl")
    b = _res(bowl)
    if "center_xyz" not in b or "top_z" not in b or "bottom_z" not in b or not b.get("width_m"):
        return _fail("bad_args", "bowl: pass the held bowl's locate result from before the grasp (center_xyz, "
                     "top_z, bottom_z, width_m)")
    on_table = isinstance(base, (list, tuple)) and len(base) == 2
    s = {} if on_table else _res(base)
    if not on_table and ("center_xyz" not in s or "top_z" not in s):
        return _fail("bad_args", "base: pass the locate result (center_xyz, top_z, ...) of that bowl, or [x, y] on the table")
    x0, y0, z0 = a["tcp"]["xyz"]
    rpy0 = a["tcp"]["rpy"]
    off = [b["center_xyz"][0] - x0, b["center_xyz"][1] - y0]
    if not 0.02 <= math.hypot(*off) <= 0.15:
        return _fail("bad_center", f"the bowl's centre is {math.hypot(*off):.3f} m from the TCP sideways; "
                     "pass the held bowl's locate result from before the grasp")
    grip = b["top_z"] - z0 if 0.0 <= b["top_z"] - z0 <= 0.04 else _GRIP
    width, height = b["width_m"], b["top_z"] - b["bottom_z"]
    cx0, cy0 = (float(base[0]), float(base[1])) if on_table else (s["center_xyz"][0], s["center_xyz"][1])
    tx, ty = cx0 - off[0], cy0 - off[1]
    top = b["top_z"] if on_table else s["top_z"]

    def need(deg):
        return round(top + margin + _hang_model(math.radians(deg), width, height, grip), 3)
    out = {"release_xy": [round(tx, 4), round(ty, 4)], "turned_deg": 0, "levels": []}

    lift = need(_TILT)
    low = round(max(z0 + 0.04, _TABLE_Z + 0.01 + _hang_model(math.radians(_TILT), width, height, grip)), 3)
    lift_z = z0 if z0 >= lift - 1e-6 else None
    for z in [lift] + [round(lift - 0.01 * k, 3) for k in range(1, 40) if lift - 0.01 * k >= low - 1e-6]:
        if lift_z is not None:
            break
        if robo.move(arm, xyz=[x0, y0, z], path="line", speed=speed).get("ok"):
            lift_z = z
    if lift_z is None:
        return _fail("no_lift", f"no straight lift at the grasp point to a TCP z from {low:.3f} up", **out)
    out["lift_z"] = lift_z

    robo.wait(5)
    m = measure_hang(robo, arm, text, b, grip)
    if not m["ok"] and m["error"]["code"] == "not_holding":
        return _fail("dropped", "the bowl fell during the lift", **out)
    out["measured"] = m["ok"]
    hang = m["result"]["hang_m"] if m["ok"] else None
    tilt = m["result"]["tilt_deg"] if m["ok"] else None
    out.update(hang_m=hang, tilt_deg=tilt, tilt_after=tilt)

    if tilt is not None and tilt >= level_from:
        no_gain = misses = 0
        lowered = False
        while out["turned_deg"] < 60 and tilt > 10:
            d = out["turned_deg"] + 10
            if not robo.move(arm, xyz=[x0, y0, lift_z], rpy=_tipped(rpy0, off, d), path="line",
                             speed=lower_speed).get("ok"):
                if lowered or lift_z - 0.03 - hang < _TABLE_Z + 0.03 or not robo.move(
                        arm, xyz=[0, 0, -0.03], relative=True, path="line", speed=lower_speed).get("ok"):
                    break
                lowered, lift_z = True, round(lift_z - 0.03, 3)
                out["lift_z"] = lift_z
                continue
            out["turned_deg"] = d
            robo.wait(2)
            m = measure_hang(robo, arm, text, b, grip)
            if not m["ok"]:
                if m["error"]["code"] == "not_holding":
                    return _fail("dropped", f"the bowl fell during the wrist turn at {d} deg", **out)
                misses += 1
                if misses == 2:
                    break
                continue
            misses = 0
            t2, h2 = m["result"]["tilt_deg"], m["result"]["hang_m"]
            out["levels"].append([d, t2, h2])
            no_gain = no_gain + 1 if t2 > tilt - 4 else 0
            tilt, hang = t2, h2
            if no_gain == 2:
                break
        out.update(hang_m=hang, tilt_after=tilt)

    floor = round(top + margin + hang, 3) if hang is not None else need(_TILT)
    lowest = floor if hang is not None else need(_LOW_TILT)
    out["floor_z"] = floor
    d = math.hypot(tx - x0, ty - y0)
    ux, uy = ((tx - x0) / d, (ty - y0) / d) if d > 1e-6 else (0.0, 0.0)
    back = min(0.10, max(0.0, d - 0.02))
    wx, wy = tx - ux * back, ty - uy * back
    moved, z = False, lift_z
    for zc in [floor] + [round(floor - 0.01 * k, 3) for k in range(1, 10) if floor - 0.01 * k >= lowest - 1e-6]:
        a, _ = _arm(robo, arm)
        if a is None:
            break
        cx, cy, cz = a["tcp"]["xyz"]
        leg = robo.move(arm, xyz=[wx, wy, zc], path="line", speed=speed).get("ok")
        if not leg and math.hypot(wx - cx, wy - cy) > 0.08:
            leg = robo.move(arm, xyz=[(cx + wx) / 2, (cy + wy) / 2, (cz + zc) / 2], path="line",
                            speed=speed).get("ok") and robo.move(arm, xyz=[wx, wy, zc], path="line",
                                                                 speed=speed).get("ok")
        if leg and robo.move(arm, xyz=[tx, ty, zc], path="line", speed=speed).get("ok"):
            moved, z = True, zc
            break
    out.update(carry_z=z if moved else None, clear_m=None if hang is None or not moved else round(z - hang - top, 3))
    if not moved:
        a, _ = _arm(robo, arm)
        return _fail("no_carry", f"no straight carry to above ({tx:.3f}, {ty:.3f}) at a TCP z from {lowest:.3f} to "
                     f"{floor:.3f}", tcp=a and a["tcp"], **out)

    release = z0 + 0.005 if on_table else top + release_above
    if z - release > 0.04:
        robo.move(arm, xyz=[tx, ty, release + 0.03], path="line", speed=speed)
    r = robo.move(arm, xyz=[tx, ty, release], path="line", speed=lower_speed)
    if not r.get("ok"):
        return _fail("no_descent", f"cannot lower straight down: {r.get('error')}", **out)
    out.update(release_tcp=r["result"]["tcp"], off_target=r["result"].get("off_target"))
    robo.gripper(arm, 1)
    robo.wait(3)
    robo.move(arm, xyz=[0, 0, 0.06], relative=True, path="line")
    _, left1 = _arm(robo, arm)
    out.update(steps=left0 - left1 if left0 is not None and left1 is not None else None, steps_left=left1)
    return {"ok": True, "result": out, "error": None}
