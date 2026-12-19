import math

import numpy as np

from robo import motion
from tools.deposit_coin._coin import (FAST, HOVER, INSERT, LIFT, LOW_GRASP_Z, RELEASE, RIM_DROP, SLOT_VIEW, START,
                                      START_RPY, _aim, _chain, _down, _natural_yaw, _other, _plan, _side, _wrap180,
                                      _ended, _yaw_choice)
from tools.deposit_coin._vision import TABLE_Z, _elongation, _head, _head_coin, _line, _on_plane, _triangulate

LOOK_FAR = 0.085
LOOK_NEAR = 0.045
RAY_GAP = 0.004
NEARER = 0.02
HANDOVER_IN = (0.14, 0.10, 0.06, 0.0)
HANDOVER_Y = (-0.22, -0.16)
HANDOVER_Z = (TABLE_Z + 0.225, TABLE_Z + 0.185)
HANDOVER_GAP = 0.019
STAGE_BACK = 0.04
WIDER = 0.05
LOOK_UP = 0.02
SHIFT_MAX = 12.0
GAP_CLOSED = 0.01
FLAT_ELONG = 1.8
FLAT_MIN_LEFT = 70
FLAT_CLEAR = 1.1
FLAT_OPEN = 1.5
GAP_OPEN = 0.088
FLAT_LIFT = 0.13
SLIP_MAX = 0.0078
SLIP_TRIES = 2
REGRIP_LEFT = 180
LENGTH_AGREE = (0.8, 1.25)
SETTLE = 5


def _xyz(v):
    if isinstance(v, dict):
        r = v.get("result") if isinstance(v.get("result"), dict) else v
        c = r.get("center_xyz")
        return None if c is None else [float(t) for t in c]
    try:
        return [float(t) for t in v][:3]
    except (TypeError, ValueError):
        return None


def _bank(run, bank):
    b = _xyz(bank)
    top = None
    if isinstance(bank, dict):
        r = bank.get("result") if isinstance(bank.get("result"), dict) else bank
        top = r.get("top_z")
    if b is None:
        for words in ("pink piggy bank", "piggy bank", "pink pig"):
            r = run.robo.locate(words)
            res = r.get("result") or {}
            if r.get("ok") and res.get("ok") and res.get("center_xyz"):
                b, top = [float(t) for t in res["center_xyz"]], res.get("top_z")
                break
    if b is None:
        return None
    if top is None:
        top = b[2] + 0.04
    return b, float(top)


def _slot_guess(run, arm, bank_xyz, top):
    s = run.slot_seen(arm, [bank_xyz[0], bank_xyz[1], top], top)
    if s and s["z_source"] == "triangulated" and abs(s["centre"][2] - top) < 0.03 \
            and math.hypot(s["centre"][0] - bank_xyz[0], s["centre"][1] - bank_xyz[1]) < 0.06:
        return {"centre": s["centre"], "dir": s["dir"], "source": "wrist view"}
    return {"centre": [bank_xyz[0], bank_xyz[1], top], "dir": None, "source": "bank centre"}


def _coin_guess(run, coin_near, imgs):
    if coin_near is not None:
        c = _xyz(coin_near) or None
        if c:
            return {"xy": c[:2], "yaw": None, "source": "given"}
    if imgs and imgs.get("head"):
        r = _head_coin(imgs["head"])
        if r:
            return {"xy": r["xy"], "yaw": r["finger_yaw"], "head_uv": r["uv"], "source": "head image"}
    for words in ("gold coin", "coin in holder", "small gold object"):
        r = run.robo.locate(words)
        res = r.get("result") or {}
        xy = res.get("center_xyz") or res.get("approx_xy")
        if xy:
            return {"xy": [float(xy[0]), float(xy[1])], "yaw": None, "source": f"locate {words!r}"}
    return None


def _grasp_poses(cxy, grasp_z, finger_yaw):
    rpy = _down(finger_yaw)
    x, y = float(cxy[0]), float(cxy[1])
    z = float(grasp_z)
    return [([x, y, z + LOOK_FAR], rpy), ([x, y, z + LOOK_NEAR], rpy), ([x, y, z], rpy), ([x, y, z + LIFT], rpy)]


def _bank_poses(arm, slot, finger_yaw):
    rpy = _down(finger_yaw)
    c = slot["centre"]
    view = _aim(arm, rpy, c, c[2] + SLOT_VIEW, 125.0)
    hover = [c[0], c[1], c[2] + HOVER]
    ins = [c[0], c[1], c[2] + INSERT]
    return [(view, rpy), (hover, rpy), (ins, rpy), (hover, rpy)]


def _slot_yaw(arm, slot, q=None, q_other=None):
    if slot.get("dir") is None:
        base = _natural_yaw(arm)
    else:
        base = _yaw_choice(slot["dir"] + 90.0, _natural_yaw(arm))
    if q is None:
        return base
    best = None
    for fy in (base, _wrap180(base + 180.0)):
        got = _chain(arm, q, q_other, _legs(_bank_poses(arm, slot, fy)[:3], (False, True, True)))
        if got is not None and (best is None or got[1] < best[1]):
            best = (fy, got[1])
    return base if best is None else best[0]


def _legs(poses, lines):
    return [(x, r, ln) for (x, r), ln in zip(poses, lines)]


def _grasp_turn(arm, q, q_other, cxy, finger_yaw, grasp_z=LOW_GRASP_Z, then=None, both_turns=True):
    best = None
    for fy in ((finger_yaw, _wrap180(finger_yaw + 180.0)) if both_turns else (finger_yaw,)):
        legs = _legs(_grasp_poses(cxy, grasp_z, fy), (False, True, True, True))
        got = _chain(arm, q, q_other, legs + ([then] if then else []))
        if got is not None and (best is None or got[1] < best[2]):
            best = (fy, got[0], got[1])
    return best


def _route(q, coin, slot, bank_arm):
    b, a = bank_arm, _other(bank_arm)
    yaw0 = coin["yaw"] if coin.get("yaw") is not None else 90.0
    got = _grasp_turn(b, q[b], q[a], coin["xy"], _yaw_choice(yaw0, _natural_yaw(b)))
    if got is not None and all(_grasp_turn(b, q[b], q[a], coin["xy"], got[0] + d, both_turns=False)
                               for d in (-12.0, 12.0)):
        sy = _slot_yaw(b, slot, got[1], q[a])
        bank_legs = _legs(_bank_poses(b, slot, sy), (False, True, True, True)) + [(START[b], START_RPY, False)]
        rest = _chain(b, got[1], q[a], bank_legs)
        if rest is not None:
            return {"kind": "single", "pick": b, "drop": b, "finger_yaw": got[0], "steps": got[2] + rest[1] + 20}
    got = _grasp_turn(a, q[a], q[b], coin["xy"], _yaw_choice(yaw0, _natural_yaw(a)))
    if got is None:
        return None
    f1 = _plan(a, q[a], q[b], *_grasp_poses(coin["xy"], LOW_GRASP_Z, got[0])[0])
    xy = np.asarray(coin["xy"], float)
    to_head = _head().center[:2] - xy
    near = xy + NEARER * to_head / max(float(np.linalg.norm(to_head)), 1e-6)
    picks = [(q[a], _legs(_grasp_poses(xy, LOW_GRASP_Z, got[0]), (False, True, True, True))) for xy in (coin["xy"], near)]
    h = _handover_plan(a, got[1], b, q[b], slot, _slot_yaw(b, slot), f1[1] if f1 else 0, picks)
    if h is None:
        return None
    return {"kind": "handover", "pick": a, "drop": b, "finger_yaw": got[0], "handover": h,
            "steps": got[2] + h["steps"] + 50}


def _handover_poses(a, b, spot):
    s = _side(b)
    rpy_a = [90.0, 0.0, -90.0 * s]
    rpy_b = [90.0, 0.0, 90.0 * s]
    x, y, z = spot
    pa = [x - s * HANDOVER_GAP / 2, y, z]
    pb = [x + s * HANDOVER_GAP / 2, y, z]
    stage = [pb[0] + s * STAGE_BACK, y, z]
    return (pa, rpy_a), (pb, rpy_b), (stage, rpy_b)


def _handover_plan(a, qa_lifted, b, qb, slot, sy, first_steps=0, picks=()):
    best = None
    bank = _bank_poses(b, slot, sy)
    for d, y, z in [(d, y, z) for d in HANDOVER_IN for y in HANDOVER_Y for z in HANDOVER_Z]:
        spot = [_side(a) * d, y, z]
        (pa, ra), (pb, rb), (stage, _) = _handover_poses(a, b, spot)
        sb = _plan(b, qb, qa_lifted, stage, rb)
        if sb is None or any(_chain(a, qa, sb[0], legs) is None for qa, legs in picks):
            continue
        ga = _plan(a, qa_lifted, sb[0], pa, ra)
        if ga is None:
            continue
        inb = _plan(b, sb[0], ga[0], pb, rb, line=True)
        if inb is None:
            continue
        both = motion.plan_move_both({a: ga[0], b: inb[0]}, {a: {"xyz": START[a], "rpy": START_RPY},
                                                            b: {"xyz": bank[0][0], "rpy": bank[0][1]}})
        if not both.get("ok"):
            continue
        cost = max(0, sb[1] - first_steps) + ga[1] + inb[1] + both["steps"] + 2
        if best is None or cost < best["cost"]:
            best = {"spot": spot, "cost": cost, "both": both}
    if best is None:
        return None
    both = best.pop("both")
    rest = _chain(b, np.asarray(both["paths"][b][-1]), np.asarray(both["paths"][a][-1]),
                  _legs(bank[1:], (True, True, True)) + [(START[b], START_RPY, False)])
    if rest is None:
        return None
    best["steps"] = best["cost"] + rest[1]
    return best


def _midline(run, arm):
    got = run.coin_ray(arm, None)
    if got is None:
        return None
    uv = got[2]
    mid = uv[np.abs(uv[:, 0] - 319.5) < 45]
    return (got[1], mid) if len(mid) >= 40 else None


def _held(run, arm):
    got = _midline(run, arm)
    return got is not None and float(np.median(got[1][:, 1])) > 218.0


def _rose(run, arm, low):
    gap = run.arms()[arm].get("gap")
    if low is None or (gap is not None and float(gap) > GAP_CLOSED):
        return False
    got = _midline(run, arm)
    return got is not None and float(np.hypot(*(np.asarray(got[0]) - np.asarray(low[0])))) <= SHIFT_MAX


def _coin_state(run, arm, near_xyz):
    got = run.coin_ray(arm, near_xyz)
    if got is None:
        return None, None
    pts = _on_plane(got[0], got[2], TABLE_Z)[:, :2]
    return ("flat" if _elongation(pts) < FLAT_ELONG else "standing"), pts


def _pick_flat(run, arm, pts, holder_xy):
    mid, _, length = _line(pts)
    away = np.asarray(mid, float) - np.asarray(holder_xy, float)[:2]
    if float(np.linalg.norm(away)) < FLAT_CLEAR * length:
        return ("coin_flat", "the coin lies flat or leans against its holder; not tried")
    left = run.left()
    if left is not None and left < FLAT_MIN_LEFT:
        return ("coin_flat", "the coin lies flat on the table; too few steps left to try lifting it")
    axis = math.degrees(math.atan2(away[1], away[0])) + 90.0
    xyz, rpy = run.tcp(arm)
    here = rpy[2] if abs(rpy[0]) < 10 and abs(rpy[1]) < 10 else _natural_yaw(arm)
    fy = _turn_for(run, arm, mid, LOW_GRASP_Z, _yaw_choice(axis, here), None)
    run.phase = "flat coin: open a little, above it"
    if not run.grip(arm, min(1.0, FLAT_OPEN * length / GAP_OPEN)) or run.ended:
        return ("coin_flat", "the coin lies flat clear of its holder; a move was refused: opening for the flat coin")
    above = [float(mid[0]), float(mid[1]), LOW_GRASP_Z + LOOK_NEAR]
    if not run.move(arm, above, _down(fy), speed=FAST) and not run.ended:
        run.home((_other(arm),))
        run.move(arm, above, _down(fy), speed=FAST)
    if run.ended or run.log[-1].get("ok") is not True:
        return ("coin_flat", "the coin lies flat clear of its holder; a move was refused: above the flat coin")
    state, pts2 = _coin_state(run, arm, [float(mid[0]), float(mid[1]), TABLE_Z])
    if state == "flat":
        mid = _line(pts2)[0]
    run.phase = "flat coin: down, close, lift"
    if not run.move(arm, [float(mid[0]), float(mid[1]), LOW_GRASP_Z], _down(fy), line=True, speed=0.8) or run.ended:
        return ("coin_flat", "the coin lies flat clear of its holder; a move was refused: down to the flat coin")
    if not run.grip(arm, 0.0) or run.ended:
        return ("coin_flat", "the coin lies flat clear of its holder; a move was refused: closing on the flat coin")
    if not run.move(arm, [float(mid[0]), float(mid[1]), LOW_GRASP_Z + FLAT_LIFT], _down(fy), line=True,
                    speed=0.6) or run.ended:
        return ("coin_flat", "the coin lies flat clear of its holder; a move was refused: lifting the flat coin")
    return ("coin_flat", "the coin lay flat clear of its holder; tried once to lift it")


def _turn_for(run, arm, xy, z, fy, then):
    q, qo = run.q(arm), run.q(_other(arm))
    got = _grasp_turn(arm, q, qo, xy, fy, z, then, both_turns=False) or _grasp_turn(arm, q, qo, xy, fy, z, then)
    return fy if got is None else got[0]


def _meet(cams, uvs, gap_max=RAY_GAP):
    p, gap = _triangulate(cams, uvs)
    return p if gap < gap_max and TABLE_Z < p[2] < TABLE_Z + 0.08 else None


def _pick(run, arm, coin, finger_yaw, looked=False, then=None):
    poses = _grasp_poses(coin["xy"], LOW_GRASP_Z, finger_yaw)
    run.phase = "pick: look from above"
    if not looked and (not run.move(arm, *poses[0], speed=FAST) or run.ended):
        return ("refused", "the first look at the coin")
    v1 = run.coin_ray(arm, [coin["xy"][0], coin["xy"][1], TABLE_Z])
    if v1 is None:
        return ("coin_not_seen", "no gold coin in the wrist image from above the given place")
    cam1, uv1, px1 = v1
    if _elongation(_on_plane(cam1, px1, TABLE_Z)[:, :2]) < FLAT_ELONG:
        return ("coin_flat", "the coin does not stand on its edge in its holder (flat or leaning far over); not tried")
    head = [(_head(), coin["head_uv"])] if coin.get("head_uv") else []
    p1 = _meet([cam1, head[0][0]], [uv1, head[0][1]], 2 * RAY_GAP) if head else None
    if p1 is None:
        p1 = _on_plane(cam1, [uv1], TABLE_Z)[0]
        z_look = poses[1][0][2]
    else:
        z_look = p1[2] - RIM_DROP + LOOK_NEAR
    _, d, _ = _line(_on_plane(cam1, px1, p1[2]))
    fy = _yaw_choice(math.degrees(math.atan2(d[1], d[0])) + 90.0, finger_yaw)
    fy = _turn_for(run, arm, p1[:2], z_look - LOOK_NEAR, fy, then)
    run.phase = "pick: closer look"
    if not run.move(arm, [float(p1[0]), float(p1[1]), float(z_look)], _down(fy), line=True, speed=FAST) or run.ended:
        return ("refused", "the closer look at the coin")
    v2 = run.coin_ray(arm, p1)
    rim = None
    if v2 is not None:
        cam2, uv2, px2 = v2
        rim = _meet([cam1, cam2], [uv1, uv2])
        if rim is None and head:
            rim = _meet([cam1, cam2, head[0][0]], [uv1, uv2, head[0][1]])
    if rim is None:
        return ("coin_not_measured", "the two looks at the coin did not give its height")
    _, d, length = _line(_on_plane(cam2, px2, rim[2]))
    fy = _yaw_choice(math.degrees(math.atan2(d[1], d[0])) + 90.0, fy)
    run.measured = {"coin_rim": [round(float(t), 4) for t in rim], "finger_yaw": round(fy, 1)}
    radius = _radius(run, arm, p1, rim, _line(_on_plane(cam1, px1, rim[2]))[2], length)
    poses = _grasp_poses(rim[:2], rim[2] - RIM_DROP, fy)
    partway = [float(t) for t in np.asarray(poses[2][0], float) + [0.0, 0.0, LOOK_UP]]
    slips, rises = 0, 0
    while True:
        again = slips + rises > 0
        run.phase = "pick: down to the coin again" if again else "pick: down to the coin"
        if not run.move(arm, *poses[2], line=True, speed=0.8) or run.ended:
            return ("refused", "down to the coin")
        run.phase = "pick: grip again and lift" if again else "pick: close and lift"
        if not run.grip(arm, 0.0) or run.ended:
            return ("refused", "closing")
        if _ended(run.robo.wait(SETTLE)):
            run.ended = True
            return ("refused", "waiting after closing")
        h0 = run.held_depth(arm, radius) if radius else None
        if not run.move(arm, partway, poses[3][1], line=True, speed=0.6) or run.ended:
            return ("refused", "lifting")
        low = _midline(run, arm)
        h2 = run.held_depth(arm, radius) if h0 is not None else None
        if h2 is not None:
            run.log.append({"phase": run.phase, "depth_mm": [round(1000.0 * h0, 1), round(1000.0 * h2, 1)]})
            left = run.left()
            if h2 - h0 >= SLIP_MAX and slips < SLIP_TRIES and left is not None and left >= REGRIP_LEFT:
                slips += 1
                if not run.grip(arm, RELEASE) or run.ended:
                    return ("refused", "opening")
                continue
        if not run.move(arm, *poses[3], line=True, speed=0.6) or run.ended:
            return ("refused", "lifting")
        if _rose(run, arm, low):
            return None
        if not run.grip(arm, RELEASE) or run.ended:
            return ("refused", "opening")
        state, pts = _coin_state(run, arm, rim)
        run.log.append({"phase": run.phase, "note": f"the coin did not rise in the fingers; below: {state}"})
        if state == "flat":
            return _pick_flat(run, arm, pts, rim[:2])
        if state is None or rises == 1:
            break
        rises += 1
    return ("missed_coin", "the coin did not rise in the fingers")


def _radius(run, arm, near, rim, length1, length2):
    if length1 > 0 and LENGTH_AGREE[0] <= length2 / length1 <= LENGTH_AGREE[1]:
        return length2 / 2
    got = run.coin_ray(arm, near, merge=80.0)
    if got is None or length1 <= 0:
        return None
    length3 = _line(_on_plane(got[0], got[2], rim[2]))[2]
    return length3 / 2 if LENGTH_AGREE[0] <= length3 / length1 <= LENGTH_AGREE[1] else None


def _handover(run, route, coin, slot):
    a, b = route["pick"], route["drop"]
    (pa, ra), (pb, rb), (stage, _) = _handover_poses(a, b, route["handover"]["spot"])
    first = _grasp_poses(coin["xy"], LOW_GRASP_Z, route["finger_yaw"])[0]
    run.phase = "handover: first look at the coin, the taking hand to its wait"
    if not run.move_both({a: first, b: (stage, rb)}) or run.ended:
        return ("refused", "first look and the wait")
    err = _pick(run, a, coin, route["finger_yaw"], looked=True, then=(pa, ra, False))
    if err or run.ended:
        return err
    run.phase = "handover: giving hand to the spot"
    if not run.move(a, pa, ra) or run.ended:
        return ("refused", "giving hand to the handover spot")
    run.phase = "handover: taking hand in"
    if not run.move(b, pb, rb, line=True, speed=0.8) or run.ended:
        return ("refused", "taking hand in")
    if not run.grip(b, 0.0) or run.ended or not run.grip(a, RELEASE) or run.ended:
        return ("refused", "closing / opening")
    run.phase = "handover: giving hand home, taking hand to the bank"
    run.drop_yaw = _slot_yaw(b, slot, run.q(b), run.q(a))
    view = _bank_poses(b, slot, run.drop_yaw)[0]
    if not run.move_both({a: (START[a], START_RPY), b: view}) or run.ended:
        return ("refused", "giving hand home, taking hand to the bank")
    run.at_view = True
    if not _held(run, b):
        return ("lost_coin", "the taking hand shows no coin between its fingertips after the handover")
    return None


def _drop(run, arm, slot, at_view=False, given_z=None):
    if at_view:
        turn = run.tcp(arm)[1][2]
    else:
        turn = _slot_yaw(arm, slot, run.q(arm), run.q(_other(arm)))
    poses = _bank_poses(arm, slot, turn)
    run.phase = "drop: look at the slot"
    if not at_view and (not run.move(arm, *poses[0], speed=0.8) or run.ended):
        return ("refused", "to above the bank")
    s = run.slot_seen(arm, slot["centre"], slot["centre"][2])
    if s is None:
        run.phase = "drop: wider look at the bank"
        up = [poses[0][0][0], poses[0][0][1], poses[0][0][2] + WIDER]
        if not run.move(arm, up, poses[0][1], line=True) or run.ended:
            return ("refused", "up for a wider look")
        s = run.slot_seen(arm, slot["centre"], slot["centre"][2])
        if s is not None:
            s["near_edge"] = True
    if s is not None and (s["near_edge"] or s["z_source"] != "triangulated"):
        first = s
        slot = {"centre": s["centre"], "dir": s["dir"]}
        poses = _bank_poses(arm, slot, _yaw_choice(s["dir"] + 90.0, turn))
        run.phase = "drop: second look at the slot"
        if not run.move(arm, *poses[0], line=True) or run.ended:
            return ("refused", "to the second look")
        s = run.slot_seen(arm, slot["centre"], s["centre"][2]) or s
        if s["z_source"] != "triangulated" and s is not first and not first["near_edge"] and not s["near_edge"]:
            p, gap = _triangulate([first["cam"], s["cam"]], [first["px"], s["px"]])
            if gap < 0.004 and abs(p[2] - s["centre"][2]) < 0.04:
                s = run.slot_at(s, float(p[2]), "two looks")
    if s is None:
        return ("slot_not_seen", "no dark slot on the pink bank in the wrist image")
    if s["z_source"] == "estimate" and given_z is not None:
        s = run.slot_at(s, given_z, "given")
    if s["z_source"] == "estimate":
        run.slot = {k: v for k, v in s.items() if k not in ("cam", "px", "pixels")}
        return ("slot_not_measured", "the slot's height could not be measured")
    slot = {"centre": s["centre"], "dir": s["dir"]}
    run.slot = {k: v for k, v in s.items() if k not in ("cam", "px", "pixels")}
    poses = _bank_poses(arm, slot, _yaw_choice(s["dir"] + 90.0, turn))
    run.phase = "drop: hover over the slot"
    if not run.move(arm, *poses[1], line=True) or run.ended:
        return ("refused", "over the slot")
    run.phase = "drop: lower into the slot"
    if not run.move(arm, *poses[2], line=True, speed=0.5) or run.ended:
        return ("refused", "lowering into the slot")
    run.phase = "drop: release"
    if not run.grip(arm, RELEASE) or run.ended:
        return ("refused", "opening")
    run.phase = "drop: lift out"
    if not run.move(arm, *poses[3], line=True, speed=FAST) or run.ended:
        return ("refused", "lifting out")
    seen = run.coin_ray(arm, slot["centre"])
    run.coin_left_on_bank = bool(seen is not None and len(seen[2]) > 60)
    return None
