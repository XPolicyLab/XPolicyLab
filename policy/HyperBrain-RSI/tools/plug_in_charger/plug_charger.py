import math

import numpy as np

from robo import calib
from tools.plug_in_charger import _plan as P
from tools.plug_in_charger import _see as S

RESERVE = 60
LOW = S.TABLE_Z + 0.009
PRESS = 0.0035
SEAT = 0.003
HIT = 0.0008
SEARCH = [(0.0, 0.0), (0.0, 1.2), (0.0, -1.2), (0.5, 0.0), (-0.5, 0.0), (0.0, 2.4), (0.0, -2.4),
          (0.5, 1.2), (-0.5, -1.2)]
_STRIP = {}


def _res(reply):
    r = reply.get("result") if isinstance(reply, dict) else None
    return r if isinstance(r, dict) else {}


def _code(reply):
    return ((reply or {}).get("error") or {}).get("code")


def _ended(reply):
    r = _res(reply)
    return bool(r.get("episode_ended") or r.get("interrupted")) or _code(reply) == "episode_ended"


def _loc(v):
    if isinstance(v, dict):
        r = v.get("result") if isinstance(v.get("result"), dict) else v
        c = r.get("center_xyz")
        if c is None:
            ap = r.get("approx_xy") or (r.get("error") or {}).get("approx_xy")
            return None if ap is None else {"c": [float(ap[0]), float(ap[1]), S.TABLE_Z], "yaw": None, "top": None,
                                            "length": None, "width": None, "measured": False}
        f = lambda k: None if r.get(k) is None else float(r[k])
        src = ((r.get("quality") or {}).get("height_source") or "measured")
        return {"c": [float(t) for t in c], "yaw": f("yaw_deg"), "top": f("top_z"), "length": f("length_m"),
                "width": f("width_m"), "measured": r.get("ok", True) is not False and src != "approx"}
    try:
        p = [float(t) for t in v]
        return {"c": (p + [S.TABLE_Z])[:3], "yaw": None, "top": None, "length": None, "width": None, "measured": False}
    except (TypeError, ValueError):
        return None


def _port_axis(yaw_deg):
    if yaw_deg is None:
        return np.array([0.0, 1.0])
    a = np.array([math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))])
    return a if a[1] >= 0 else -a


def plug_charger(robo, charger, strip, text="white charger"):
    """Pick up the charger lying on the table, plug it upright into the power strip, let go and send both arms home.

    charger: its locate reply or result; a failed locate with approx_xy is enough (the tool looks at it
    from right above itself), but a result whose top_z was measured in two views makes the grip
    better. strip: the power strip's successful locate result (center_xyz, yaw_deg, top_z, length_m,
    width_m). text: the words that found the charger. Call it with the charger lying on the table and
    both arms free; a second call in the same episode reuses the strip measurement. Plans the whole
    route first with robo's own planner (no steps): which arm plugs it in (the one on the strip's side
    when it can also reach the charger, else the other arm sets the charger down on the table near
    the middle first), then:
      strip: two wrist views from right above the strip, a few cm apart; the strip's top height is
        where the two top-down images agree, the slots are the dark openings on its top; the pair
        of parallel slots spaced like the prongs, in the outlet nearest the strip's middle, is the target;
      charger: a wrist view from right above it: body, port end and the two prongs (tips, spacing);
      grip: from above, fingers across the body's width a quarter of its length in from the port end,
        at the middle of its thickness (as low as the fingers may go when its top is unknown), the
        gripper tipped back towards the robot; lift, turn the gripper a quarter turn forward about the
        closing axis (the charger now hangs straight down, prongs down, its wide faces along the
        strip), over the strip and down until the prong tips are just above the target slots;
      check: the wrist camera finds the port opening on the charger's top end, which lies right above
        the prongs; the grip's two guesses (the prongs' height, from a top that locate may not have
        measured, and how far the port end is from the fingers) are fitted until the predicted
        opening falls on the seen one, and the hand comes back over the slots with that;
      probe: lower the tips a few mm below the strip's top; if the hand stopped short or the charger
        slid up between the fingers (wrist image of the port end), the prongs hit the top: lift,
        shift a mm or so, try again (at most nine places); else they went in: push on until the
        body rests on the strip, and once that push also met little resistance, open, lift, home().
    The episode ends by itself once the charger is in and both arms are home. About 220 steps when
    one arm does it all, about 320 with the handover on the table, about 8 more per extra probe.

    Returns {"ok", "result": {"route", "phase", "strip": {"top_z", "target", "yaw", ...}, "charger":
    {...}, "port_shift_mm", "probes": [[along_mm, across_mm, resistance_mm, in]], "steps"}, "error"}.
    ok False: error code bad_arguments (locate the strip, and the charger with hint= when locate
    returned the strip for it), no_route (no arm can do it from here: home() and call again),
    strip_not_measured / charger_not_measured (the views did not show the slots / the body and
    prongs: result "phase" says which; look at the images), missed (the fingers closed on nothing
    twice), refused (a move was refused: "phase" says where), not_inserted (every probe hit the top
    or the steps ran short; the charger is still held just above the strip), not_seated (released
    and both arms home but the episode did not end). ok True means the episode ended.
    """
    s, c = _loc(strip), _loc(charger)
    if s is None or None in (s["yaw"], s["top"], s["length"], s["width"]) or c is None:
        return {"ok": False, "result": {}, "error": {"code": "bad_arguments", "message":
                "strip: a successful locate result of the power strip; charger: its locate result or [x, y]"},
                "steps_used": None, "steps_left": None}
    if c["length"] is not None and abs(c["length"] - s["length"]) < 0.03 and \
            math.hypot(c["c"][0] - s["c"][0], c["c"][1] - s["c"][1]) < 0.03:
        return {"ok": False, "result": {}, "error": {"code": "bad_arguments", "message":
                "the charger's locate result is the power strip: locate the charger again with hint= a head pixel "
                "on it (a failed locate with approx_xy is fine)"}, "steps_used": None, "steps_left": None}
    st = robo.status()
    if not st.get("ok"):
        return {"ok": False, "result": {}, "error": {"code": "status_failed", "message": "robo.status() failed"},
                "steps_used": st.get("steps_used"), "steps_left": st.get("steps_left")}
    q = {a: np.asarray(st["result"]["arms"][a]["joints"], float) for a in P.ARMS}
    start = st.get("steps_used") or 0
    s_c = np.asarray(s["c"], float)
    c_c = np.asarray(c["c"], float)
    axis0 = _port_axis(c["yaw"])
    top_known = c["top"] if c["measured"] and c["top"] is not None else None
    plan_top = top_known if top_known is not None else s["top"]
    route = P._route(q, (c_c, axis0, plan_top, c["length"] or 0.0), (s_c, s["yaw"], s["top"]))
    out = {"route": route, "phase": "plan", "strip": None, "charger": None, "port_shift_mm": None, "probes": [],
           "steps": 0}
    last = st

    def reply(ok=True, code=None, message=""):
        used = last.get("steps_used") or start
        out["steps"] = used - start
        return {"ok": ok, "result": out, "error": None if ok else {"code": code, "message": message},
                "steps_used": used, "steps_left": last.get("steps_left")}

    if route is None:
        return reply(False, "no_route", "no arm can view the strip, grip the charger and reach the strip from the "
                                        "current poses: home() and call again")
    H, G, roll = route["hand"], route["giver"], route["roll"]

    class Stop(Exception):
        pass

    def check(r, phase):
        nonlocal last
        last = r
        if _ended(r):
            raise Stop(reply())
        if not r.get("ok"):
            raise Stop(reply(False, "refused", f"{phase}: {(r.get('error') or {}).get('message', '')}"))
        return r

    def move(arm, xyz, rpy, line=True, speed=1.0, phase=""):
        out["phase"] = phase
        xyz, rpy = [float(v) for v in xyz], [float(v) for v in rpy]
        r = robo.move(arm, xyz=xyz, rpy=rpy, speed=speed, path="line" if line else "auto")
        if not r.get("ok") and line is True and _code(r) in ("no_line", "unreachable", "collision"):
            r = robo.move(arm, xyz=xyz, rpy=rpy, speed=speed, path="auto")
        check(r, phase)
        reached = (_res(r).get("tcp") or {}).get("xyz")
        return 0.0 if not reached else float(reached[2]) - xyz[2]

    def both(targets, phase):
        out["phase"] = phase
        kw = {a: {"xyz": [float(v) for v in x], "rpy": [float(v) for v in r], "path": "line" if ln else "auto"}
              for a, (x, r, ln) in targets.items()}
        r = robo.move_both(**kw)
        if _ended(r):
            check(r, phase)
        if not r.get("ok"):
            for a, (x, r_, ln) in targets.items():
                move(a, x, r_, ln, 1.0, phase)
            return
        check(r, phase)

    def grip(arm, value, phase):
        out["phase"] = phase
        return check(robo.gripper(arm, value), phase)

    def gap(arm):
        nonlocal last
        last = robo.status()
        return float(last["result"]["arms"][arm].get("gap") or 0.0)

    def tcp(arm):
        nonlocal last
        last = robo.status()
        a = last["result"]["arms"][arm]
        return np.asarray(a["tcp"]["xyz"], float), [float(v) for v in a["tcp"]["rpy"]]

    def view(arm):
        nonlocal last
        img, cam, r = S._view(robo, arm)
        last = r if isinstance(r, dict) and r.get("steps_used") is not None else last
        return img, cam

    def locate_top(xy):
        uv, _ = calib.head_camera().project([[xy[0], xy[1], S.TABLE_Z + 0.015]])
        f = _loc(robo.locate(text, hint=[float(uv[0][0]), float(uv[0][1])]))
        if f is None or not f["measured"] or f["top"] is None or f["length"] is None or \
                math.hypot(f["c"][0] - xy[0], f["c"][1] - xy[1]) > 0.04 or abs(f["length"] - s["length"]) < 0.03:
            return None
        return f["top"]

    def measure_charger(arm, xy, top):
        img, cam = view(arm)
        if img is None:
            return None
        plane = top if top is not None else z_strip
        m = S._charger_top(img, cam, S._frame(xy, 0.0), plane, 0.5 * (plane + S.TABLE_Z), half=0.06)
        if m is not None:
            m["top_z"] = top
            m["view"] = (img, cam, [float(xy[0]), float(xy[1])], np.zeros(2))
        return m

    def look_charger(arm, xy, axis, top):
        aim = np.asarray(xy[:2], float) - axis * 0.25 * (c["length"] or 0.0)
        xyz, rpy = P._look_tcp(aim, top if top is not None else z_strip, P._forward_yaw(axis))
        move(arm, xyz, rpy, False, 1.0, "charger: view from above")
        return measure_charger(arm, aim, top)

    z_strip = s["top"]
    try:
        key = (round(float(s_c[0]), 2), round(float(s_c[1]), 2), round(float(s["yaw"])))
        cached = _STRIP.get(key)
        looks = P._strip_looks(s_c, s["yaw"], s["top"])
        m = None
        v1 = v2 = None
        if G is None:
            if cached is None:
                move(H, looks[0][0], looks[0][1], False, 1.0, "strip: first view")
                v1 = view(H)
                move(H, looks[1][0], looks[1][1], True, 1.0, "strip: second view")
                v2 = view(H)
            if top_known is None:
                top_known = locate_top(c_c)
        else:
            _, _, legs = P._give_legs(c_c, axis0, plan_top, route["spot"])
            first = {G: (legs[0][0], legs[0][1], False)}
            if cached is None:
                first[H] = (looks[0][0], looks[0][1], False)
            both(first, "strip view; giver's camera over the charger")
            if cached is None:
                v1 = view(H)
            m = measure_charger(G, c_c, top_known)
            if m is not None:
                c_c = np.r_[m["center"], c_c[2]]
                axis0 = np.asarray(m["axis"], float)
            _, _, legs = P._give_legs(c_c, axis0, plan_top, route["spot"])
            second = {G: (legs[1][0], legs[1][1], False)}
            if cached is None:
                second[H] = (looks[1][0], looks[1][1], True)
            both(second, "strip: second view; giver above the charger")
            if cached is None:
                v2 = view(H)
        out["phase"] = "strip: measure"
        if cached is None:
            if v1[0] is None or v2[0] is None:
                return reply(False, "strip_not_measured", "the wrist images could not be read")
            cached = _measure_strip(v1, v2, s_c, s["yaw"], s["top"], s["length"], s["width"])
            if cached[2]:
                _STRIP[key] = cached
        z_top, frame, outlets, info = cached
        out["strip"] = dict(info)
        z_strip = z_top
        if not outlets:
            return reply(False, "strip_not_measured", f"no outlet found on the strip's top ({info['slots']} dark spots)")

        if G is not None:
            z_g, rpy_gv, legs = P._give_legs(c_c, axis0, plan_top if top_known is None else top_known, route["spot"])
            if top_known is None:
                legs = legs[:1] + [([x[0], x[1], LOW + (x[2] - z_g)], r_, ln, sp) for x, r_, ln, sp in legs[1:]]
            move(G, *legs[2], "giver: down to the charger")
            grip(G, 0, "giver: grip")
            if gap(G) < 0.01:
                return reply(False, "missed", "the giver's fingers closed on nothing: open, locate the charger again")
            move(G, *legs[3], "giver: lift")
            move(G, *legs[4], "giver: across to the spot")
            move(G, *legs[5], "giver: set down")
            grip(G, 1, "giver: release")
            here, r_here = tcp(G)
            move(G, here + [0.0, 0.0, P.APPROACH], r_here, True, 1.0, "giver: straight up, clear of the charger")
            spot = np.asarray(route["spot"], float)
            wait = route["wait"]
            if m is not None:
                shift = spot - np.asarray(c_c[:2], float)
                m = _moved(m, shift)
                pre, rpy_g, _ = _grasp_point(m, roll, top_known)
                both({G: (wait[0], wait[1], False), H: (pre, rpy_g, False)}, "giver away; hand above the charger")
            else:
                move(G, wait[0], wait[1], False, 1.0, "giver away")
            c_c = np.r_[spot, c_c[2]]

        if m is None:
            m = look_charger(H, c_c, axis0, top_known)
        if m is None:
            return reply(False, "charger_not_measured", "the view from above did not show the charger's body and "
                                                        "two prongs: look at the wrist image")
        axis = np.asarray(m["axis"], float)
        out["charger"] = {"top_z": None if top_known is None else round(top_known, 4),
                          "axis": np.round(axis, 3).tolist(), "length": round(m["length"], 4),
                          "spacing": round(m["spacing"], 4)}
        if abs(P._forward_yaw(axis)) > 100:
            return reply(False, "charger_reversed", "the prongs point away from the robot: turn the charger round first")

        pair = None
        for g_ in outlets:
            a_, b_ = S._pair(g_, m["spacing"])
            if abs(abs(b_["x"] - a_["x"]) - m["spacing"]) < 0.15 * m["spacing"]:
                pair = (a_, b_)
                break
        if pair is None:
            return reply(False, "strip_not_measured", "no pair of slots on the strip is spaced like the prongs "
                                                      f"({m['spacing'] * 1000:.1f} mm)")
        dx, dy = S._axis_fit([s_ for g_ in outlets for s_ in g_])
        target = S._to_world(frame, 0.5 * (pair[0]["x"] + pair[1]["x"]), 0.5 * (pair[0]["y"] + pair[1]["y"]), z_top)
        yaw_s = P._wrap90(P._wrap90(s["yaw"]) + math.degrees(math.atan2(dy, dx)))
        out["strip"].update({"target": np.round(target, 4).tolist(), "yaw": round(yaw_s, 1)})

        for attempt in range(2):
            pre, rpy_g, grasp = _grasp_point(m, roll, top_known)
            move(H, pre, rpy_g, False, 1.0, "grip: above")
            move(H, grasp, rpy_g, True, 0.6, "grip: down")
            grip(H, 0, "grip: close")
            if gap(H) >= 0.01:
                break
            grip(H, 1, "grip: open after a miss")
            m = look_charger(H, m["center"], axis, top_known) if attempt == 0 else None
            if m is None:
                return reply(False, "missed", "the fingers closed on nothing: locate the charger and call again")
            axis = np.asarray(m["axis"], float)
        t_g, r_g = tcp(H)
        Rg = P._tcp_matrix(r_g)
        z_mid = 0.5 * ((z_strip if top_known is None else top_known) + S.TABLE_Z)
        tip, base, port = _hang(m, z_mid, t_g, Rg)

        rpy_p = P._plug_rpy(yaw_s, roll)
        Rp = P._tcp_matrix(rpy_p)
        u_s = np.array([math.cos(math.radians(yaw_s)), math.sin(math.radians(yaw_s))])
        v_s = np.array([-u_s[1], u_s[0]])

        def at(dx_mm, dy_mm, clear):
            w = Rp @ tip
            p = target[:2] + u_s * dx_mm / 1000 + v_s * dy_mm / 1000 - w[:2]
            return [p[0], p[1], z_top + clear - w[2]]

        hover = at(0, 0, 0.008)
        st_now = robo.status()
        q_now = {a: np.asarray(st_now["result"]["arms"][a]["joints"], float) for a in P.ARMS}
        carry = P._carry(H, q_now[H], q_now[P._other(H)], t_g, r_g, hover, rpy_p)
        if carry is None:
            return reply(False, "refused", "turn upright: no lift-turn-cross route to above the slots passes the planner")
        for xyz, rpy, line, speed in carry[0]:
            move(H, xyz, rpy, line, speed, "carry: lift, turn upright, over the slots")

        out["phase"] = "check the port end"
        img, cam = view(H)
        here, _ = tcp(H)
        fixed = None if img is None else _settle(img, cam, here, Rp, m, z_mid, t_g, Rg)
        if fixed is not None:
            moved_by = (Rp @ fixed[0])[:2] - (Rp @ tip)[:2]
            tip, base, port, z_fix, _ = fixed
            out["port_shift_mm"] = np.round(moved_by * 1000, 2).tolist()
            out["charger"]["mid_z"] = round(z_fix, 4)

        up_g = Rp.T @ np.array([0.0, 0.0, 1.0])
        inserted = False
        for dx_mm, dy_mm in SEARCH:
            if (last.get("steps_left") or 0) < RESERVE + 10:
                break
            move(H, at(dx_mm, dy_mm, 0.002), rpy_p, True, 0.5, "probe: above")
            ref = view(H)
            seat = (Rp @ base)[2] - (Rp @ tip)[2]
            short = move(H, at(dx_mm, dy_mm, -PRESS), rpy_p, True, 0.3, "probe: down")
            now = view(H)
            slid = _slip(ref, now, Rp, port, tcp(H)[0])
            resist = max(short, 0.0) + (PRESS if slid is None else slid)
            probe = [dx_mm, dy_mm, round(resist * 1000, 1), False]
            out["probes"].append(probe)
            if resist < HIT:
                short = move(H, at(dx_mm, dy_mm, -seat - SEAT), rpy_p, True, 0.3, "push in")
                end = view(H)
                pushed = _slip(now, end, Rp, port, tcp(H)[0])
                resist2 = max(short, 0.0) + (seat if pushed is None else pushed)
                probe.append(round(resist2 * 1000, 1))
                if resist2 < 0.6 * seat:
                    probe[3] = inserted = True
                    break
                shift = seat if pushed is None or pushed >= 0.02 else pushed
            else:
                shift = PRESS if slid is None or slid >= 0.02 else slid
            tip, base, port = tip + shift * up_g, base + shift * up_g, port + shift * up_g
        if not inserted:
            move(H, at(0, 0, 0.01), rpy_p, True, 0.5, "probe: give up")
            return reply(False, "not_inserted", f"{len(out['probes'])} probes hit the strip's top; the charger is "
                                                "held just above the slots")
        grip(H, 1, "release")
        here, _ = tcp(H)
        move(H, here + np.array([0.0, 0.0, 0.03]), rpy_p, True, 1.0, "back off: straight up")
        out["phase"] = "home"
        check(robo.home(), "home")
        return reply(False, "not_seated", "the episode did not end after home(): the charger is not fully in or "
                                          "tipped out; look at the images")
    except Stop as stop:
        return stop.args[0]


def _moved(m, shift):
    m = dict(m)
    for k in ("center", "port", "base"):
        m[k] = np.asarray(m[k], float) + shift
    m["tips"] = [np.asarray(t, float) + shift for t in m["tips"]]
    if m.get("view"):
        img, cam, xy, moved = m["view"]
        m["view"] = (img, cam, xy, moved + shift)
    return m


def _hang(m, z_mid, t_g, Rg):
    def local(p_xy):
        v = Rg.T @ (np.r_[p_xy, z_mid] - np.asarray(t_g, float))
        v[1] = 0.0
        return v
    return local(np.mean(m["tips"], axis=0)), local(m["base"]), local(m["port"])


def _settle(img, cam, here, Rp, m, z_mid, t_g, Rg, rounds=6):
    w = (Rp @ Rg.T @ np.array([0.0, 0.0, 1.0]))[:2]
    if float(w @ w) < 0.25:
        return None
    m0, zm, shift = m, float(z_mid), None
    for _ in range(rounds):
        mm = m0
        if m0.get("view"):
            v_img, v_cam, xy, moved = m0["view"]
            top = 2.0 * zm - S.TABLE_Z
            again = S._charger_top(v_img, v_cam, S._frame(xy, 0.0), top, zm, half=0.06)
            if again is not None:
                mm = _moved(again, moved)
        tip, base, port = _hang(mm, zm, t_g, Rg)
        p = np.asarray(here, float) + Rp @ port
        seen = S._port(img, cam, p[:2], p[2])
        if seen is None:
            return None
        shift = np.asarray(seen, float) - p[:2]
        dz = float(shift @ w) / float(w @ w)
        zm += dz
        if not S.TABLE_Z + 0.004 < zm < S.TABLE_Z + 0.03:
            return None
        if abs(dz) < 0.0002:
            break
    tip, base, port = _hang(mm, zm, t_g, Rg)
    p = np.asarray(here, float) + Rp @ port
    seen = S._port(img, cam, p[:2], p[2])
    if seen is None:
        return None
    rest = np.asarray(seen, float) - p[:2]
    if np.linalg.norm(rest) > 0.004:
        return None
    corr = Rp.T @ np.r_[rest, 0.0]
    return tip + corr, base + corr, port + corr, zm, shift


def _grasp_point(m, roll, top):
    axis = np.asarray(m["axis"], float)
    z = LOW if top is None else max(0.5 * (top + S.TABLE_Z), LOW)
    g = np.r_[np.asarray(m["port"], float) - axis * 0.25 * m["length"], z]
    return [g[0], g[1], g[2] + P.APPROACH], P._grasp_rpy(axis, roll), g


def _measure_strip(v1, v2, s_c, s_yaw, s_top, s_len, s_wid):
    frame = S._frame(s_c, P._wrap90(s_yaw))
    xs = np.arange(-0.5 * s_len - 0.012, 0.5 * s_len + 0.012, 0.0004)
    ys = np.arange(-0.5 * s_wid - 0.008, 0.5 * s_wid + 0.008, 0.0004)
    z_top, score = S._sweep([v1, v2], frame, xs, ys, s_top, 0.012)
    if score < 0.1:
        z_top = s_top
    xs, ys = np.arange(xs[0], xs[-1], S.RES), np.arange(ys[0], ys[-1], S.RES)
    rect = np.nanmean(np.stack([S._rectify(v[0], v[1], frame, xs, ys, z_top) for v in (v1, v2)]), axis=0)
    slots = S._strip_slots(rect, xs, ys)
    outlets = S._outlets(slots)
    return z_top, frame, outlets, {"top_z": round(z_top, 4), "match": round(score, 3), "slots": len(slots),
                                   "outlets": len(outlets)}


def _slip(ref, now, Rp, port, tcp_now):
    (img0, cam0), (img1, cam1) = ref, now
    if img0 is None or img1 is None:
        return None
    p = np.asarray(tcp_now, float) + Rp @ np.asarray(port, float)
    uv, _ = cam1.project([p, p + [0.0, 0.0, 0.001]])
    d = uv[1] - uv[0]
    s = S._shift(img0, img1, uv[0], 45, 30, reach=22)
    if s is None:
        return None
    du, dv, err = s
    if err > 4.0:
        return 0.02
    return max(float(np.dot([du, dv], d) / max(float(np.dot(d, d)), 1e-9)), 0.0) / 1000
