import math

import numpy as np

from robo import calib
from tools.insert_key._key import (ARMS, BACK, BLOCK_DZ, GIVE_AT, GRASP_Z, HALF_OPEN, HELD_GAP, LIFT, LOOK_Z, OFFSETS,
                                   PRE_UP, RETAKE, SLIP_DROP, SPEED_EMPTY, SPEED_GRASP, SPEED_LIFT, SPEED_NEAR,
                                   SPEED_PROBE, SPEED_PUSH, SPEED_TAKE, SPEED_TOUCH, SPEED_TURN_DOWN, START, START_RPY,
                                   TABLE, TAKE_AT, UP_AFTER, _code, _ended, _frame, _grasp_yaw, _plan, _plan_pair, _res,
                                   _turned, _xy)
from tools.insert_key._route import _insert_rpy, _plan_give, _take_rpy
from tools.insert_key._see import _bow_edge, _head_key, _hole_pixels, _img, _key_shape, _keyhole, _on_plane, _wrist

KEY_REACH = 0.05
HOLE_REACH = 0.025
HOLE_PX = 150
TOP_AGREE = 0.003


def _head_plan(robo, key_res):
    cands = key_res.get("candidates") or []
    box = next((c.get("box") for c in cands if c.get("index") == key_res.get("chosen")), None) or \
        (cands[0].get("box") if cands else None)
    if not box:
        return None
    o = robo.obs()
    if not o.get("ok"):
        return None
    return _head_key(_img(_res(o)["images"]["head"]), calib.head_camera(), box, TABLE)


def _point_z(robo, cam_name, cam, points, z):
    zs = []
    for p in points:
        uv, depth = cam.project([[p[0], p[1], z]])
        if depth[0] <= 0:
            continue
        r = _res(robo.point_at(cam_name, float(uv[0][0]), float(uv[0][1])))
        if r.get("method") == "triangulated" and r.get("xyz") is not None:
            zs.append(float(r["xyz"][2]))
    return float(np.median(zs)) if zs else None


def _measure_hole(robo, cam_name, img, cam, slot_xy, below=None):
    uv, depth = cam.project([[slot_xy[0], slot_xy[1], TABLE]])
    if depth[0] <= 0:
        return None
    hp = _hole_pixels(img, uv[0], HOLE_PX)
    if hp is None:
        return None
    zs = []
    for name in ("round", "mid", "slit"):
        r = _res(robo.point_at(cam_name, float(hp[name][0]), float(hp[name][1])))
        if r.get("method") == "triangulated" and r.get("xyz") is not None:
            z = float(r["xyz"][2])
            if TABLE < z and (below is None or z < below):
                zs.append(z)
    if not zs:
        return None
    mid = float(np.median(zs))
    good = [z for z in zs if abs(z - mid) <= TOP_AGREE]
    if len(good) < min(2, len(zs)):
        return None
    top = float(np.median(good))
    xy = _on_plane(cam, [hp["mid"]], top)[0, :2]
    hole = _keyhole(img, cam, top, xy, HOLE_REACH)
    if hole is None:
        return None
    e = np.asarray(hole["e"])
    P = np.asarray(hole["centre"]) - (0.5 * hole["length"] - 0.5 * hole["width"]) * e
    return {"top": top, "hole": hole, "P": P.tolist(), "e": e.tolist(), "zs": [round(z, 4) for z in zs]}


def insert_key(robo, key, slot):
    """Do the whole task: pick the key up, hand it to the other hand, insert it into the keyhole and turn it.

    key, slot: robo.locate results (or replies) for the key and the keyhole block, called from the start pose;
    a failed locate (needs_second_view) is fine, its rough place is used. Call it first thing, with both arms
    at the start pose. Plans the route with robo's own planner (no steps), then:
      1. the hand on the key's side (the other one if it cannot) goes above the key while the other hand
         turns at its own side for the take; the wrist camera above the key measures the bow, shaft, tip and
         teeth and the key's height (no steps);
      2. the giving hand grips the shaft a little short of its middle from above, as low as a
         grasp from above goes, lifts it slowly, then carries it level to a spot near the middle of the table,
         turning its wrist a quarter turn so the bow points at the other hand; that hand comes in horizontally
         along the shaft from the bow's side, fingers closing up-down, and closes on the bow a little beyond its
         centre (the planner may instead keep the bow toward the robot, the other hand then comes in from the
         robot's side, when that costs fewer steps); if it closed on nothing it opens halfway and tries a little
         further along the key either way; the giving hand lets go only once the taking hand holds the key, and
         rises clear of it;
      3. the taking hand alone turns slowly to point down (the key hangs tip down below its fingers) and holds
         the key beside the keyhole, high above the block (the giving hand stays where it rose, or goes back to
         its start pose first when it is in the way); the taking hand's wrist camera finds the keyhole in its
         image, its round end, middle and slit end are re-found in the other views (robo.point_at) for the
         height of the block's top, and the keyhole (round end and slit) is measured on that height; the same
         image shows where the key sits in the fingers (no steps);
      4. it turns so the fingers close across the slit and the teeth point to the slit's end and brings the tip
         just above the keyhole's round end (only when the top's height was not found that way, it first
         touches the top beside the keyhole with the tip: the height as the key feels it), then lowers the tip
         into the round end in small steps, after each checking (no steps) whether the key slid up between its
         fingers (wrist image, gripper reading) or the hand stopped above its target; pushes the key down until
         only the bow stands above the block and turns it 60 degrees clockwise. When blocked, or when the turn
         did not end the episode, it turns back, lifts the key out and tries again turned or shifted a little
         from the measured keyhole, while the steps left cover one more try.
    The episode ends by itself the moment the key counts as inserted and turned.

    Returns {"ok", "result": {"route", "phase": the last phase begun, "measured": key and keyhole
    measurements, "takes": closings of the taking hand, "tries": insertion tries [yaw deg, along, across (m,
    from the measured keyhole), outcome], "steps"},
    "error"}. ok False: error code bad_arguments (locate the key and the block first), no_route (no arm pair
    can do the handover from here: both arms to the start pose and call again), not_seen (a wrist camera did
    not find the key, the keyhole or the block's height: look at the images), missed_key (the giver closed on
    nothing), dropped (the taker lost the key after the handover: look where it lies), refused (a move was
    refused, or the taking hand closed on nothing at every try while the giving hand still holds the key;
    result "phase" says where), not_inserted (tries or steps used up without the episode ending: the taking
    hand still holds the key at the block), episode_ended.
    """
    key_xy, key_text, key_res = _xy(key, flat=True)
    slot_xy, slot_text, slot_res = _xy(slot)
    if key_xy is None or slot_xy is None:
        return {"ok": False, "result": {}, "error": {"code": "bad_arguments", "message":
                "give the key's and the block's locate results (a failed locate with candidates is fine)"},
                "steps_used": None, "steps_left": None}
    st = robo.status()
    if not st.get("ok"):
        return {"ok": False, "result": {}, "error": {"code": "status_failed", "message": "robo.status() failed"},
                "steps_used": st.get("steps_used"), "steps_left": st.get("steps_left")}
    start_used = st.get("steps_used") or 0
    out = {"route": None, "phase": "plan", "measured": {}, "takes": 0, "tries": [], "steps": 0}
    last = st

    def reply(ok=True, code=None, message=""):
        used = (last or {}).get("steps_used") or start_used
        out["steps"] = used - start_used
        return {"ok": ok, "result": out, "error": None if ok else {"code": code, "message": message},
                "steps_used": used, "steps_left": (last or {}).get("steps_left")}

    def arms_now():
        nonlocal last
        s = robo.status()
        last = s
        return _res(s).get("arms") or {}

    def joints():
        a = arms_now()
        return {k: np.asarray(a[k]["joints"], float) for k in ARMS}

    def tcp(arm):
        a = arms_now()[arm]
        return np.asarray(a["tcp"]["xyz"], float), [float(v) for v in a["tcp"]["rpy"]], float(a.get("gap") or 0.0)

    def reading(arm):
        return float(arms_now()[arm].get("gripper") or 0.0)

    def move(arm, xyz, rpy, line=True, speed=1.0, strict=False):
        nonlocal last
        kw = {"xyz": [float(v) for v in xyz], "speed": float(speed), "path": "line" if line else "auto",
              "steady": float(speed) <= 1.0}
        if rpy is not None:
            kw["rpy"] = [float(v) for v in rpy]
        r = robo.move(arm, **kw)
        if not r.get("ok") and line and not strict and _code(r) in ("no_line", "unreachable", "collision"):
            kw["path"] = "auto"
            r = robo.move(arm, **kw)
        last = r
        return r

    def both(targets):
        nonlocal last
        r = robo.move_both(**targets, steady=True)
        last = r
        return r

    def pair(targets, speeds):
        p = _plan_pair(joints(), targets, speeds)
        if p is None or p[2] == "both":
            r = both(targets)
            if r.get("ok") or _ended(r):
                return r
        for arm, tg in targets.items():
            r = move(arm, tg["xyz"], tg["rpy"], line=False, speed=speeds.get(arm, 1.0))
            if not r.get("ok"):
                return r
        return r

    def grip(arm, v):
        nonlocal last
        last = robo.gripper(arm, v)
        return last

    def stop(r, phase_code="refused"):
        if _ended(r):
            return reply()
        return reply(False, phase_code, f"{out['phase']}: {(r.get('error') or {}).get('message', '')}")

    def look():
        o = robo.obs()
        if not o.get("ok"):
            return None, None
        r = _res(o)
        return r.get("images") or {}, r.get("arms") or {}

    head = _head_plan(robo, key_res)
    q = joints()
    order = ["right", "left"] if key_xy[0] > 0 else ["left", "right"]
    route = None
    if head is not None:
        u0, bow0, len0 = np.asarray(head["u"]), np.asarray(head["bow"]), head["length"]
        for giver in order:
            route = _plan_give(q, giver, bow0, u0, len0, slot_xy)
            if route:
                break
    if route is not None:
        g, t, s = route["giver"], route["taker"], route["s"]
        out["route"] = {k: route[k] for k in ("giver", "taker", "spot", "phi", "s", "steps")}
        pre, yaw_pre, ready = route["pre"], route["yaw_g"], (route["ready"], route["rpy_t"])
    else:
        g, t, s = order[0], order[1], 1.0
        pre, yaw_pre, ready = [key_xy[0], key_xy[1], GRASP_Z + PRE_UP], 0.0, None

    out["phase"] = "out"
    targets = {g: {"xyz": list(pre), "rpy": [0.0, 0.0, yaw_pre]}}
    if ready is not None:
        targets[t] = {"xyz": list(ready[0]), "rpy": ready[1]}
    r = pair(targets, {g: SPEED_EMPTY, t: SPEED_EMPTY})
    if _ended(r):
        return reply()
    if not r.get("ok"):
        r = move(g, pre, [0.0, 0.0, yaw_pre], line=False, speed=SPEED_EMPTY)
        if not r.get("ok"):
            return stop(r)

    out["phase"] = "measure the key"
    key_z = TABLE
    if key_text:
        lk = _res(robo.locate(key_text))
        if lk.get("ok") and lk.get("top_z") is not None:
            key_z = float(lk["top_z"])
            key_xy = [float(lk["center_xyz"][0]), float(lk["center_xyz"][1])]
    images, arms = look()
    if images is None:
        return reply(False, "not_seen", "obs() failed")
    first_img, first_cam = _img(images[g]), _wrist(g, arms)
    guesses = [key_xy] + ([list(np.asarray(head["bow"]) + 0.5 * head["length"] * np.asarray(head["u"]))]
                          if head is not None else [])
    shape = next((sh for sh in (_key_shape(first_img, first_cam, key_z, xy, KEY_REACH) for xy in guesses) if sh),
                 None)
    if shape is None:
        return reply(False, "not_seen", f"the {g} wrist camera did not find the key near {key_xy}")
    zk = _point_z(robo, g, first_cam, [shape["bow"], np.asarray(shape["bow"]) + 0.3 * shape["length"] *
                                       np.asarray(shape["u"])], key_z)
    if zk is not None and TABLE < zk < TABLE + 4.0 * shape["bow_r"] and abs(zk - key_z) > 0.0005:
        key_z = zk
        shape = _key_shape(first_img, first_cam, key_z, shape["bow"], KEY_REACH) or shape
    out["measured"]["key_height_source"] = "point_at" if zk is not None else "locate" if key_z > TABLE else "table"
    u, L, Rb = np.asarray(shape["u"]), shape["length"], shape["bow_r"]
    sigma = 1.0 if np.dot(shape["teeth"], [u[1], -u[0]]) > 0 else -1.0
    out["measured"]["key"] = {k: (np.round(v, 4).tolist() if isinstance(v, (list, np.ndarray)) else round(v, 4))
                              for k, v in shape.items()}
    out["measured"]["key_top_z"] = round(key_z, 4)
    mid_dz = 0.5 * (TABLE + key_z) - GRASP_Z
    q = joints()
    again = _plan_give(q, g, shape["bow"], u, L, slot_xy, mid_dz, signs=(s,), seconds=20.0, sigma=sigma) or \
        _plan_give(q, g, shape["bow"], u, L, slot_xy, mid_dz, signs=(-s,), seconds=20.0, sigma=sigma)
    if route is None and again is None:
        return reply(False, "no_route", f"no handover route for the key as measured; the {g} hand is above it")
    if again is not None:
        moved = route is None or again["s"] != s or \
            np.linalg.norm(np.asarray(again["ready"]) - np.asarray(route["ready"])) > 0.005 or \
            np.asarray(_frame(again["rpy_t"])[0]) @ np.asarray(_frame(route["rpy_t"])[0]) < 0.999
        route, s = again, again["s"]
        out["route"] = {k: route[k] for k in ("giver", "taker", "spot", "phi", "s", "steps")}
        if moved:
            r = move(t, route["ready"], route["rpy_t"], line=False, speed=SPEED_EMPTY)
            if not r.get("ok"):
                return stop(r)
    yaw_g = _grasp_yaw(u)
    grasp = np.r_[np.asarray(shape["bow"]) + GIVE_AT * L * u, GRASP_Z]

    out["phase"] = "grasp"
    r = move(g, grasp, [0.0, 0.0, yaw_g], speed=SPEED_GRASP)
    if not r.get("ok"):
        return stop(r)
    r = grip(g, 0)
    if _ended(r) or not r.get("ok"):
        return stop(r)
    if tcp(g)[2] < HELD_GAP:
        grip(g, 1)
        return reply(False, "missed_key", f"the {g} fingers closed on nothing")
    out["phase"] = "carry"
    r = move(g, grasp + [0.0, 0.0, LIFT], [0.0, 0.0, yaw_g], speed=SPEED_LIFT)
    if not r.get("ok"):
        return stop(r)
    phi = route["phi"]
    c, sn = math.cos(math.radians(phi)), math.sin(math.radians(phi))
    u = np.array([c * u[0] - sn * u[1], sn * u[0] + c * u[1]])
    yaw_g += phi
    u3 = np.r_[u, 0.0]
    spot = np.asarray(route["spot"], float)
    rpy_t = _take_rpy(u, s)
    start = spot + [0.0, 0.0, mid_dz] - (GIVE_AT + TAKE_AT) * L * u3 - BACK * u3
    if np.linalg.norm(np.asarray(route["ready"]) - start) < 0.005:
        r = move(g, spot, [0.0, 0.0, yaw_g], line=False)
        if not r.get("ok"):
            return stop(r)
    else:
        qn = joints()
        for extra in ([0.0, 0.0, 0.0], -0.02 * u3, [0.0, 0.0, 0.01], -0.02 * u3 + [0.0, 0.0, 0.01]):
            if _plan_pair(qn, {g: {"xyz": list(spot), "rpy": [0.0, 0.0, yaw_g]},
                               t: {"xyz": list(start + extra), "rpy": rpy_t}}, {t: SPEED_EMPTY}):
                start = start + extra
                break
        r = pair({g: {"xyz": list(spot), "rpy": [0.0, 0.0, yaw_g]}, t: {"xyz": list(start), "rpy": rpy_t}},
                 {t: SPEED_EMPTY})
        if _ended(r):
            return reply()
        if not r.get("ok"):
            return stop(r)
    out["phase"] = "take"
    if tcp(g)[2] < HELD_GAP:
        return reply(False, "dropped", f"the {g} hand lost the key while carrying it; look where it lies")
    held, _, _ = tcp(g)
    take = held + [0.0, 0.0, mid_dz] - (GIVE_AT + TAKE_AT) * L * u3
    r = move(t, take, rpy_t, speed=SPEED_TAKE)
    if not r.get("ok"):
        return stop(r)
    for k, d in enumerate((0.0,) + RETAKE):
        if k:
            if tcp(g)[2] < HELD_GAP:
                break
            r = grip(t, HALF_OPEN)
            if _ended(r) or not r.get("ok"):
                return stop(r)
            r = move(t, take + d * u3, rpy_t, speed=SPEED_TAKE)
            if _ended(r):
                return reply()
            if not r.get("ok"):
                continue
        r = grip(t, 0)
        out["takes"] += 1
        if _ended(r) or not r.get("ok"):
            return stop(r)
        if tcp(t)[2] >= HELD_GAP:
            break
    if tcp(t)[2] < HELD_GAP:
        grip(t, 1)
        move(t, start, rpy_t)
        if tcp(g)[2] < HELD_GAP:
            return reply(False, "dropped", f"take: the key fell while the {t} hand closed; look where it lies")
        return reply(False, "refused", f"take: the {t} fingers closed on nothing; the {g} hand still holds the key")
    r = grip(g, 1)
    if _ended(r) or not r.get("ok"):
        return stop(r)
    r = move(g, held + [0.0, 0.0, UP_AFTER], [0.0, 0.0, yaw_g], speed=SPEED_EMPTY)
    if not r.get("ok"):
        return stop(r)
    if tcp(t)[2] < HELD_GAP:
        return reply(False, "dropped", f"the {t} hand lost the key after the {g} hand let go")

    out["phase"] = "over the block"
    a_down = np.array([0.0, 0.0, -1.0])
    h_bow = TAKE_AT * L
    drop = h_bow + L
    e = np.array([1.0, 0.0])
    rpy_i = _insert_rpy(s, sigma, e)
    aside = 1.6 * Rb
    n = np.array([-e[1], e[0]])
    hover = [slot_xy[0] + aside * n[0], slot_xy[1] + aside * n[1], LOOK_Z]
    q = joints()
    if _plan(t, q[t], q[g], hover, rpy_i, line=False, speed=SPEED_TURN_DOWN) is None:
        r = move(g, START[g], START_RPY, line=False, speed=SPEED_EMPTY)
        if _ended(r):
            return reply()
    r = move(t, hover, rpy_i, line=False, speed=SPEED_TURN_DOWN)
    if not r.get("ok"):
        return stop(r)
    if tcp(t)[2] < HELD_GAP:
        return reply(False, "dropped", f"the {t} hand lost the key on the way to the block; look where it lies")

    out["phase"] = "measure the keyhole"
    images, arms = look()
    if images is None:
        return reply(False, "not_seen", "obs() failed")
    look_img, look_cam = _img(images[t]), _wrist(t, arms)
    p0, _, _ = tcp(t)
    edge0 = _bow_edge(look_img, look_cam, p0, a_down, h_bow + Rb - 0.042, h_bow + Rb + 0.012, 0.4 * Rb)
    if edge0 is not None:
        drop = edge0 + (L - Rb)
    out["measured"]["tip_below_grasp"] = round(drop, 4)
    m = _measure_hole(robo, t, look_img, look_cam, slot_xy, below=p0[2] - drop)
    felt = m is None
    if m is not None:
        top_z, hole = m["top"], m["hole"]
        slot_xy = list(hole["centre"])
        out["measured"]["top_seen"] = m["zs"]
    else:
        top_z = None
        if slot_text:
            lr = _res(robo.locate(slot_text))
            if lr.get("ok") and lr.get("top_z") is not None and \
                    (lr.get("quality") or {}).get("height_source") == "measured":
                top_z = float(lr["top_z"])
                slot_xy = [float(lr["center_xyz"][0]), float(lr["center_xyz"][1])]
        if top_z is None and slot_res.get("top_z") is not None:
            top_z = float(slot_res["top_z"])
        if top_z is None:
            top_z = _point_z(robo, t, look_cam, [slot_xy], TABLE)
        hole = _keyhole(look_img, look_cam, top_z, slot_xy, HOLE_REACH) if top_z is not None else None
        if hole is not None:
            ends = [np.asarray(hole["centre"]) - (0.5 * hole["length"] - 0.5 * hole["width"]) *
                    np.asarray(hole["e"]), hole["centre"]]
            zh = _point_z(robo, t, look_cam, ends, top_z)
            if zh is not None and abs(zh - top_z) < 0.03:
                top_z = zh
                hole = _keyhole(look_img, look_cam, top_z, slot_xy, HOLE_REACH) or hole
        if top_z is None:
            return reply(False, "not_seen", f"the block's top height was not measured; the {t} hand holds the key")
        if hole is None:
            return reply(False, "not_seen", f"the {t} wrist camera did not find the keyhole near {slot_xy}; "
                         f"the {t} hand holds the key above the block")

    def target(top):
        h = _keyhole(look_img, look_cam, top, slot_xy, HOLE_REACH) or hole
        e_ = np.asarray(h["e"])
        return np.asarray(h["centre"]) - (0.5 * h["length"] - 0.5 * h["width"]) * e_, h

    P, hole = target(top_z)
    e = np.asarray(hole["e"])
    n = np.array([-e[1], e[0]])
    rpy_i = _insert_rpy(s, sigma, e)
    out["measured"]["keyhole"] = {k: (np.round(v, 4).tolist() if isinstance(v, (list, np.ndarray)) else round(v, 4))
                                  for k, v in hole.items()}
    out["measured"]["top_z"] = round(top_z, 4)

    def bow_h(span=0.012):
        im, ar = look()
        if im is None:
            return None
        p, _, _ = tcp(t)
        return _bow_edge(_img(im[t]), _wrist(t, ar), p, a_down, h_bow + Rb - span - 0.03, h_bow + Rb + span,
                         0.4 * Rb)

    def slide_since(edge_before):
        e1 = bow_h()
        if e1 is None or edge_before is None:
            return None, e1
        return edge_before - e1, e1

    def reached_z(r, z):
        xyz = (_res(r).get("tcp") or {}).get("xyz")
        return float(xyz[2]) if xyz else z

    if felt:
        out["phase"] = "touch"
        side = P + n * (2.0 * hole["width"])
        r = move(t, [side[0], side[1], top_z + drop + 0.6 * Rb], rpy_i, speed=SPEED_NEAR)
        if not r.get("ok"):
            return stop(r)
        edge = bow_h()
        for reach in (0.5 * Rb, Rb):
            z = top_z + drop - reach
            r = move(t, [side[0], side[1], z], rpy_i, speed=SPEED_TOUCH, strict=True)
            if not r.get("ok"):
                return stop(r)
            slid, _ = slide_since(edge)
            zr = reached_z(r, z)
            if (slid is not None and slid > 0.0005) or zr - z >= BLOCK_DZ:
                drop -= max(slid or 0.0, 0.0)
                top_z = zr - drop
                P, hole = target(top_z)
                e = np.asarray(hole["e"])
                n = np.array([-e[1], e[0]])
                break
            if slid is None:
                break
        out["measured"]["top_z_touched"] = round(top_z, 4)

    out["phase"] = "insert"
    shallow, deep = 0.25 * Rb, 0.65 * Rb
    full = L - 2.0 * Rb

    def pose(k, depth, turn=0.0):
        dyaw, dx, dy = OFFSETS[k]
        p = P + e * dx + n * dy
        return [float(p[0]), float(p[1]), top_z + drop - depth], _turned(rpy_i, dyaw + turn)

    def down(k, depth, speed, slide_max, stop_max):
        nonlocal drop
        edge, g0 = bow_h(), reading(t)
        xyz, rpy = pose(k, depth)
        r = move(t, xyz, rpy, speed=speed, strict=True)
        if not r.get("ok") or _ended(r):
            return r, []
        why = []
        slid, _ = slide_since(edge)
        if slid is not None and slid > slide_max:
            why.append(f"slid {slid * 1000:.1f} mm")
        if g0 - reading(t) >= SLIP_DROP:
            why.append("gripper reading fell")
        high = reached_z(r, xyz[2]) - xyz[2]
        if high >= stop_max:
            why.append(f"stopped {high * 1000:.1f} mm high")
        drop -= max(slid or 0.0, 0.0)
        return r, why

    def cost(chain):
        q = joints()
        qt, total = q[t], 0
        for (xyz, rpy), speed in chain:
            pl = _plan(t, qt, q[g], xyz, rpy, line=True, strict=True, speed=speed)
            if pl is None:
                return None
            qt, total = pl[0], total + pl[1]
        return total

    def one_try(k):
        return [(pose(k, -0.003), SPEED_NEAR), (pose(k, shallow), SPEED_PROBE), (pose(k, deep), SPEED_PROBE),
                (pose(k, full), SPEED_PUSH), (pose(k, full, -60.0), 1.0)]

    def note(k, outcome):
        dyaw, dx, dy = OFFSETS[k]
        out["tries"].append([dyaw, dx, dy, outcome])

    turned = False
    for k in range(len(OFFSETS)):
        if k:
            back = [(pose(k - 1, full), 1.0), (pose(k - 1, -0.003), SPEED_NEAR)] if turned else []
            need = cost(back + one_try(k))
            if need is None:
                note(k, "out of reach")
                continue
            if (last.get("steps_left") or 0) < need:
                break
            if turned:
                out["phase"] = "turn back"
                for xyz_rpy, speed in back:
                    r = move(t, *xyz_rpy, speed=speed, strict=True)
                    if _ended(r):
                        return reply()
                    if not r.get("ok"):
                        return stop(r)
                turned = False
        out["phase"] = "insert"
        r = move(t, *pose(k, -0.003), speed=SPEED_NEAR, strict=bool(k) or felt)
        if _ended(r):
            return reply()
        if not r.get("ok"):
            note(k, "refused")
            continue
        why = []
        for depth, speed, slide_max, stop_max in ((shallow, SPEED_PROBE, 0.4 * shallow, BLOCK_DZ),
                                                  (deep, SPEED_PROBE, 0.3 * deep, BLOCK_DZ),
                                                  (full, SPEED_PUSH, 0.5 * (full - deep), 0.5 * (full - deep))):
            r, why = down(k, depth, speed, slide_max, stop_max)
            if _ended(r):
                return reply()
            if not r.get("ok") or why:
                break
        if not r.get("ok") or why:
            note(k, "blocked: " + ", ".join(why) if why else "refused")
            r = move(t, *pose(k, -0.003), speed=SPEED_NEAR, strict=True)
            if _ended(r):
                return reply()
            if not r.get("ok"):
                return stop(r)
            continue
        out["phase"] = "turn"
        xyz, _ = pose(k, full)
        r = move(t, xyz, pose(k, full, -60.0)[1], strict=True)
        if _ended(r):
            return reply()
        if not r.get("ok"):
            note(k, "turn refused")
            return stop(r)
        note(k, "pushed and turned")
        turned = True
    return reply(False, "not_inserted", f"tries or steps used up without the key counting as inserted and turned "
                 f"({len(out['tries'])} tries); the {t} hand holds it at the block")
