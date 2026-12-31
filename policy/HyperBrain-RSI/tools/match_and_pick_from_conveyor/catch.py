import math

from tools.match_and_pick_from_conveyor._common import (TABLE_Z, _arms, _code, _done, _ended, _fail, _grip_rpy,
                                                       _move_first, _relocate, _step, _wait)

SPOTS = {"left": (-0.45, -0.35, -0.25, -0.15, -0.05), "right": (0.15, 0.25, 0.35, 0.45)}
TILTS = (0, 20, 35, 50)
HOVER_Z = TABLE_Z + 0.14
LEAD = 3
FIRST_LIFT = 0.03
FIRST_SPEED = 0.3
LIFTS = ((0.07, "line"), (0.04, "line"), (0.02, "line"), (0.04, "auto"))
WALL_LIFTS = ((0.12, "line"), (0.09, "line"), (0.06, "line"), (0.09, "auto"))
TURN_STEPS = 45
LOW = 0.05
WALL_GRIP = 0.02
WALL_IN = 0.45
OPEN = 0.075
HELD = 0.003


def _travel(tcp, rpy_now, spot_xyz, rpy):
    same = rpy_now is not None and max(abs(((a - b) + 180) % 360 - 180) for a, b in zip(rpy_now, rpy)) < 3
    return (6 + math.dist(tcp, spot_xyz) / 0.02) if same else TURN_STEPS


def _grasp_z(bottom, top, wall=False):
    if wall:
        return max(TABLE_Z + 0.012, min(bottom + WALL_GRIP, top - 0.005))
    return max(TABLE_Z + 0.012, min(top - 0.025, (bottom + top) / 2))


def _wall_offset(gyaw, length, width, h):
    narrow = min(length, width)
    if narrow <= OPEN or h >= LOW:
        return 0.0, 0.0
    a = math.radians(gyaw)
    dx, dy = math.cos(a) * narrow * WALL_IN, math.sin(a) * narrow * WALL_IN
    return (-dx, -dy) if dy > 0 or (abs(dy) < 1e-9 and dx > 0) else (dx, dy)


def catch(robo, arm, text, belt_v, hint=None, height=None):
    """Grasp an object riding the belt with `arm` and lift it 10 cm (15 cm when held by its wall).

    arm: "left" (it reaches the belt from about x -0.5 to 0) or "right" (about x 0.1 to 0.5).
    text: words locate finds the object with, e.g. "purple yogurt cup". hint: a head-image pixel
    [u, v] on it now, as locate's hint, when several objects match the words. height: its height
    (m) if measured before, as locate's height=. belt_v: how far the belt carries things per step
    toward +x (belt_speed's result).

    What it does: locates the object (it must be in view, upstream of the grasp spot); picks the
    first spot along the belt it can reach before the object gets there; waits there, open, pointing
    down (tipped away from the robot where the belt is out of reach otherwise) with the fingers
    turned to close across the object's narrow side (one wider than the open fingers, such as a bowl: by its
    wall nearest the robot, one finger inside, when it is under 5 cm tall), high enough for the objects riding past;
    locates it again; lowers the fingers onto its path as it arrives; closes; lifts. Steps: the
    moves (10-45) plus the wait for the object to arrive.

    Returns a robo-style dict. result: tcp, gap, hang (how far the object's bottom hangs below the
    TCP), object {center_xyz, bottom_z, top_z} as measured, spot_x, steps.
    ok True: the gripper closed on something (gap > 0) and lifted it: look at the wrist image to
    confirm it is the right object.
    ok False: error {code, message}. Codes: bad_args, not_found (locate failed: wait until it is in
    view, or pass hint=/height=), too_late (it has passed every spot this arm reaches), unreachable,
    missed (closed on nothing; the gripper is open again and lifted: locate it and call again if it
    is still upstream of the arm's last spot), dropped (it slipped out while lifting and rides on: catch it
    with the other arm), episode_ended. The first 3 cm of the lift go at speed 0.3, the rest at 0.5 (all at 0.3
    when held by its wall).
    """
    name = "catch"
    if arm not in SPOTS:
        return _fail(name, "bad_args", "arm must be 'left' or 'right'")
    try:
        v = float(belt_v)
    except (TypeError, ValueError):
        return _fail(name, "bad_args", "belt_v must be the belt's travel per step (m), e.g. take_basket's belt_v")
    if v <= 1e-4:
        return _fail(name, "bad_args", f"belt_v {v} is not a forward travel")
    r = robo.locate(text, hint=hint, height=height)
    o = r.get("result") or {}
    if not o.get("ok") or not o.get("center_xyz"):
        return _fail(name, "not_found", f"locate failed: {o.get('error')}", r)
    (x0, y0, _), s0 = o["center_xyz"], _step(r)
    bottom, top = float(o.get("bottom_z") or TABLE_Z), float(o["top_z"])
    h = float(o.get("height_m") or (top - bottom))
    gyaw = float(o.get("grasp_yaw") if o.get("grasp_yaw") is not None else 90.0)
    length, width = float(o.get("length_m") or 0.0), float(o.get("width_m") or 0.0)
    if abs(length - width) < 0.015:
        gyaw = 90.0
    ox, oy = _wall_offset(gyaw, length, width, top - bottom)
    wall = (ox, oy) != (0.0, 0.0)
    zg = _grasp_z(bottom, top, wall)
    held = 0.0005 if wall else HELD
    hover = max(HOVER_Z, zg + 0.06)
    rpys = [_grip_rpy(yaw, t, 90) for t in TILTS for yaw in (gyaw, gyaw + 180)]
    measured = {"center_xyz": [round(c, 4) for c in o["center_xyz"]], "bottom_z": round(bottom, 4), "top_z": round(top, 4)}

    arms, st = _arms(robo)
    me = (arms.get(arm) or {}).get("tcp") or {}
    tcp, rpy_now = me.get("xyz") or [0.0, 0.0, 1.0], me.get("rpy")
    down_steps = math.ceil((hover - zg) / 0.02) + 3
    last = r
    for spot in SPOTS[arm]:
        now = _step(last)
        x_now = x0 + v * (now - s0)
        travel = min(_travel(tcp, rpy_now, [spot + ox, y0 + oy, hover], c) for c in rpys[:2])
        if x_now + v * (travel + down_steps + LEAD) > spot:
            continue
        order = sorted(rpys, key=lambda c: _travel(tcp, rpy_now, [spot + ox, y0 + oy, hover], c) > travel)
        last, xyz, rpy = _move_first(robo, arm, [[spot + ox, y0 + oy, hover]], order)
        if _ended(last):
            return _fail(name, "episode_ended", "the episode ended", last)
        if xyz is None:
            continue
        tcp, rpy_now = list(xyz), rpy
        now = _step(last)
        pred = x0 + v * (now - s0)
        again = _relocate(robo, text, (pred, y0), height=h)
        if again:
            x0, y0, s0 = again["center_xyz"][0], again["center_xyz"][1], now
            pred = x0
        if abs(y0 + oy - xyz[1]) > 0.01:
            m = robo.move(arm, xyz=[spot + ox, y0 + oy, hover], rpy=rpy, path="line")
            if m.get("ok"):
                last = m
            now = _step(last)
            pred = x0 + v * (now - s0)
        n = (spot - pred) / v - down_steps - LEAD
        if n < -down_steps / 2:
            continue
        w = _wait(robo, n)
        if w is not None:
            last = w
            if _ended(w):
                return _fail(name, "episode_ended", "the episode ended", w)
        last = robo.move(arm, xyz=[spot + ox, y0 + oy, zg], rpy=rpy, path="line")
        if _ended(last):
            return _fail(name, "episode_ended", "the episode ended", last)
        if not last.get("ok"):
            return _fail(name, _code(last) or "unreachable", f"the descent was refused: {(last.get('error') or {}).get('message')}",
                         last, object=measured, spot_x=spot)
        x_now = x0 + v * (_step(last) - s0)
        w = _wait(robo, (spot - x_now) / v - LEAD)
        if w is not None and _ended(w):
            return _fail(name, "episode_ended", "the episode ended", w)
        last = robo.gripper(arm, 0)
        if _ended(last):
            return _fail(name, "episode_ended", "the episode ended", last)
        arms, st = _arms(robo)
        gap = (arms.get(arm) or {}).get("gap") or 0.0
        if gap < held:
            robo.gripper(arm, 1)
            robo.move(arm, xyz=[0, 0, hover - zg], relative=True, path="line")
            return _fail(name, "missed", f"the fingers closed on nothing (gap {gap:.3f})", st, object=measured, spot_x=spot)
        last = robo.move(arm, xyz=[0, 0, FIRST_LIFT], relative=True, path="line", speed=FIRST_SPEED)
        if _ended(last):
            return _fail(name, "episode_ended", "the episode ended", last)
        for dz, path in (WALL_LIFTS if wall else LIFTS):
            last = robo.move(arm, xyz=[0, 0, dz], relative=True, path=path, speed=FIRST_SPEED if wall else 0.5)
            if _ended(last):
                return _fail(name, "episode_ended", "the episode ended", last)
            if last.get("ok"):
                break
        arms, st = _arms(robo)
        me = arms.get(arm) or {}
        if float(me.get("gap") or 0.0) < held:
            return _fail(name, "dropped", f"the object slipped out while lifting (gap {float(me.get('gap') or 0.0):.3f}); "
                         "it rides on: catch it with the other arm if it has not passed it", st, object=measured,
                         spot_x=spot)
        return _done(name, st, tcp=me.get("tcp"), gap=me.get("gap"), hang=round(zg - bottom, 4), object=measured,
                     spot_x=spot, steps=_step(st) - _step(r))
    return _fail(name, "too_late", f"the object (x {x0 + v * (_step(last) - s0):.2f} now) has passed every spot the "
                 f"{arm} arm reaches in time", last, object=measured)
