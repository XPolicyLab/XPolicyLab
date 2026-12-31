import math

import numpy as np

from robo import calib
from robo import kinematics as kin

from tools.fill_egg_holder._common import (EMPTY, LOOK, TABLE_Z, _approx, _box, _code, _joints, _plan, _reply,
                                           _res, _sees, _uv)

HOLDER = "egg holder"
CUPS = ("egg carton cups", "white egg tray with four round holes")


def _cups(base, arm):
    c, s = math.cos(math.radians(base["yaw"])), math.sin(math.radians(base["yaw"]))
    out = []
    for du in (-0.25, 0.25):
        for dv in (-0.25, 0.25):
            u, v = du * base["length"], dv * base["width"]
            out.append((base["x"] + u * c - v * s, base["y"] + u * s + v * c))
    side = 1.0 if arm == "right" else -1.0
    far = sorted(out, key=lambda p: -p[1])
    rows = [sorted(far[:2], key=lambda p: side * p[0]), sorted(far[2:], key=lambda p: side * p[0])]
    names = ["far_other", "far_same", "near_other", "near_same"]
    return [(n, round(p[0], 4), round(p[1], 4)) for n, p in zip(names, rows[0] + rows[1])]


def _block(holder):
    c, s = math.cos(math.radians(holder["yaw"])), math.sin(math.radians(holder["yaw"]))
    sign = -1.0 if s > 0 else 1.0
    if abs(s) < 0.3:
        return dict(holder)
    shift = 0.5 * (holder["length"] - holder["width"])
    return dict(holder, x=holder["x"] + sign * shift * c, y=holder["y"] + sign * shift * s,
                length=holder["width"], width=holder["width"], yaw=0.0)


def _lid(holder, base):
    far_block = base["y"] + 0.5 * min(base["length"], base["width"])
    c, s = math.cos(math.radians(holder["yaw"])), math.sin(math.radians(holder["yaw"]))
    hx, hy = 0.5 * holder["length"], 0.5 * holder["width"]
    far_print = holder["y"] + abs(hx * s) + abs(hy * c)
    depth = min(base["length"], base["width"])
    return {"hinge_y": round(far_block, 4), "far_y": round(max(far_print, far_block), 4),
            "x": round(base["x"], 4), "half": round(0.5 * max(base["length"], base["width"]), 4),
            "base_top": round(base["top"], 4), "depth": round(depth, 4)}


def _eggs(robo, hints, base=None):
    out = []
    for uv in hints:
        b = _box(robo.locate("egg", hint=[int(uv[0]), int(uv[1])]))
        if b is not None and base is not None and abs(b["x"] - base["x"]) < 0.5 * base["length"] + 0.01 \
                and abs(b["y"] - base["y"]) < 0.5 * base["width"] + 0.01:
            continue
        if b is not None and all(math.hypot(b["x"] - o["x"], b["y"] - o["y"]) > 0.02 for o, _ in out):
            out.append((b, [int(uv[0]), int(uv[1])]))
    return out


def _margin(arm, q, point):
    cam = calib.wrist_camera(arm, kin.ee_pose(arm, np.asarray(q, float)))
    uv, depth = cam.project([list(point)])
    if depth[0] <= 0:
        return -1.0
    u, v = float(uv[0][0]), float(uv[0][1])
    return min(u, calib.WIDTH - u, v, calib.HEIGHT - v)


def _not_basket(r, basket0):
    b = _res(basket0) or {}
    cands = b.get("candidates") or []
    box = cands[max((b.get("chosen") or 1) - 1, 0)].get("box") if cands else None
    for c in ((_res(r) or {}).get("candidates") or []):
        uv, xy = c.get("uv"), c.get("table_xy")
        if not uv or not xy:
            continue
        if box and box[0] <= uv[0] <= box[2] and box[1] <= uv[1] <= box[3]:
            continue
        return [float(xy[0]), float(xy[1])]
    return None


def survey(robo, arm=None):
    """Park the hand on the basket's side where its wrist camera sees the basket and the holder, and measure
    everything once (locate costs no steps; the park move ~25 steps). The other hand does not move.

    arm: the hand to use; None: the one on the basket's side (from the head camera). Returns result: arm, basket
    {x, y, top, radius}, eggs [{x, y, bottom, top, length, width, yaw, grasp_yaw, round, uv}], holder (the whole
    footprint, lid included), base (the cup block: x, y, top, length, width, yaw), cups [(name, x, y)] in the order
    to fill them (far row first, the cup away from the basket first), lid {hinge_y, far_y, x, half, base_top, depth},
    missing (what could not be measured), steps. ok False: status_failed, no_basket, move_failed.
    """
    arms, q, st = _joints(robo)
    if arms is None:
        return _reply(False, None, st, "status_failed", "robo.status() failed")
    start = st.get("steps_left")
    basket0, holder0 = robo.locate("woven basket"), robo.locate(HOLDER)
    bxy, hxy = _approx(basket0), _approx(holder0)
    if bxy is not None:
        hxy = _not_basket(holder0, basket0) or _not_basket(robo.locate(CUPS[0]), basket0) or hxy
    if bxy is None:
        return _reply(False, start, st, "no_basket", "the head camera does not find the woven basket")
    if arm is None:
        arm = "left" if bxy[0] < 0 else "right"
    other = "right" if arm == "left" else "left"
    pts = [[bxy[0], bxy[1], TABLE_Z]] + ([[hxy[0], hxy[1], TABLE_Z]] if hxy else [])
    r = st
    if (arms[arm].get("tcp") or {}).get("xyz", [0, 0, 1])[2] < 0.85:
        r = robo.move(arm, xyz=[0.0, 0.0, 0.05], relative=True, speed=EMPTY, path="line")
        arms, q, _ = _joints(robo)
    pose = None
    side = 1.0 if arm == "right" else -1.0
    looks = list(LOOK[arm]) + [([c[0][0] - side * dx, c[0][1], c[0][2]], c[1]) for dx in (0.06, 0.12, 0.18)
                               for c in LOOK[arm]]
    best = None
    for cand in looks:
        p = _plan(arm, q[arm], q[other], cand[0], cand[1], EMPTY)
        if p is None:
            continue
        room = min(_margin(arm, p[0], pt) for pt in pts)
        if best is None or room > best[0]:
            best = (room, cand)
    pose = best[1] if best is not None and best[0] > 0 else LOOK[arm][-1]
    r = robo.move(arm, xyz=pose[0], rpy=pose[1], speed=EMPTY)
    if not r.get("ok"):
        return _reply(False, start, r, "move_failed", f"{arm} arm to the look pose: {_code(r)}", arm=arm)
    missing = []
    b = _box(robo.locate("woven basket"))
    basket = None
    if b is not None:
        basket = {"x": round(b["x"], 4), "y": round(b["y"], 4), "top": round(b["top"], 4),
                  "radius": round(0.5 * min(b["length"], b["width"]), 4)}
    else:
        missing.append("basket")
        basket = {"x": round(bxy[0], 4), "y": round(bxy[1], 4), "top": None, "radius": None}
    holder = _box(robo.locate(HOLDER))
    base = None
    for text in CUPS:
        base = _box(robo.locate(text))
        if base is not None and (holder is None or math.hypot(base["x"] - holder["x"], base["y"] - holder["y"]) < 0.15):
            break
        base = None
    if holder is None and base is None and hxy is not None:
        robo.look_at(point=[hxy[0], hxy[1], TABLE_Z + 0.03], arm=arm)
        b0 = _res(basket0) or {}
        c0 = b0.get("candidates") or []
        box = c0[max((b0.get("chosen") or 1) - 1, 0)].get("box") if c0 else None
        rad = basket.get("radius") or 0.0
        for text in CUPS:
            first = robo.locate(text)
            cands = [_box(first)] + [None] * 0
            for c in ((_res(first) or {}).get("candidates") or []):
                uv = c.get("uv")
                if uv and not (box and box[0] <= uv[0] <= box[2] and box[1] <= uv[1] <= box[3]):
                    cands.append(_box(robo.locate(text, hint=[int(uv[0]), int(uv[1])])))
            for cand in cands:
                if cand is not None and math.hypot(cand["x"] - basket["x"], cand["y"] - basket["y"]) > rad + 0.02:
                    base = cand
                    break
            if base is not None:
                break
        r2 = robo.move(arm, xyz=pose[0], rpy=pose[1], speed=EMPTY)
        r = r2 if r2.get("ok") else r
    if holder is None and base is None:
        missing += ["holder", "cups"]
        return _reply(True, start, r, arm=arm, look=[list(pose[0]), list(pose[1])], basket=basket, eggs=[],
                      holder=None, base=None, cups=[], lid=None, missing=missing)
    if base is None:
        missing.append("cups (taken from the holder's footprint)")
        base = _block(holder)
    if holder is None:
        holder = dict(base)
    eggs = _eggs(robo, _uv(robo.locate("egg")), base)
    if len(eggs) < 4:
        missing.append(f"eggs ({len(eggs)} of 4 measured)")
    cups = _cups(base, arm)
    keep = ("x", "y", "bottom", "top", "h", "length", "width", "yaw", "grasp_yaw", "round")
    return _reply(True, start, r, arm=arm, look=[list(pose[0]), list(pose[1])], basket=basket,
                  eggs=[dict({k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items() if k in keep}, uv=uv)
                        for e, uv in eggs],
                  holder={k: round(holder[k], 4) for k in ("x", "y", "top", "length", "width", "yaw")},
                  base={k: round(base[k], 4) for k in ("x", "y", "top", "length", "width", "yaw")},
                  cups=cups, lid=_lid(holder, base), missing=missing)
