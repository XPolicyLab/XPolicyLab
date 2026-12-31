import math

import robo.motion as motion

PAD = 0.0076
ABOVE = 0.04
GRIP_DEPTH = 0.02
RIM_CLEAR = 0.03
TABLE_CLEAR = 0.02
CARRY_SPEED = 0.8
EMPTY_SPEED = 2.0
SPOT_FREE = 0.075
LOOK_NEAR = 0.06
RETREAT = 0.25
READY = 0.20
ASIDE = 0.10
FINGERS = 0.06
HELD = (0.002, 0.08)
CAUGHT = 0.02
SPOTS = [(dx, dy) for dx in (-0.10, -0.06, -0.02, 0.02) for dy in (0.0, -0.05, 0.05, -0.10, 0.10)]


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def _held(gap):
    return HELD[0] <= float(gap or 0.0) <= HELD[1]


def _obj(res):
    r = res.get("result") if isinstance(res.get("result"), dict) else res
    x, y, _ = (float(v) for v in r["center_xyz"][:3])
    return {"x": x, "y": y, "top": float(r["top_z"]), "bottom": float(r["bottom_z"]),
            "yaw": float(r.get("grasp_yaw", 0.0) or 0.0), "text": r.get("text")}


class _Run:
    def __init__(self, robo):
        self.robo, self.log, self.events = robo, [], set()
        self.clear_z = None
        st = robo.status()
        self.start = st.get("steps_used") or 0
        self.arms = st["result"]["arms"]

    def reach(self, arm, xyz, yaw):
        q = self.arms[arm]["joints"]
        return motion.plan_move(arm, q, list(xyz), [0.0, 0.0, yaw])["ok"]

    def easy_yaw(self, arm, xyz, yaws):
        best = None
        for yaw in yaws:
            r = motion.plan_move(arm, self.arms[arm]["joints"], list(xyz), [0.0, 0.0, yaw])
            if r["ok"] and (best is None or abs(r["path"][-1][5]) < best[0]):
                best = (abs(r["path"][-1][5]), _wrap(yaw))
        return None if best is None else best[1]

    def note(self, what, r):
        self.log.append({"do": what, "ok": bool(r.get("ok")), "steps": (r.get("result") or {}).get("steps"),
                         "error": (r.get("error") or {}).get("code")})
        return bool(r.get("ok"))

    @staticmethod
    def xyz(a):
        p = a.get("pos")
        return [round(float(v), 4) for v in ((p["x"], p["y"], a["z"]) if p else a["xyz"])]

    def relook(self, pos, force=False):
        if (pos.get("looked") and not force) or not pos.get("name"):
            return
        pos["looked"] = True
        try:
            res = self.robo.locate(pos["name"]).get("result") or {}
        except (AttributeError, TypeError, ValueError):
            return
        seen = [res["center_xyz"][:2]] if res.get("ok") and res.get("center_xyz") else []
        seen += [c["table_xy"] for c in res.get("candidates") or [] if c.get("table_xy")]
        near = pos["near"]
        best = min(seen, key=lambda c: math.hypot(c[0] - near[0], c[1] - near[1]), default=None)
        if best is not None and math.hypot(best[0] - near[0], best[1] - near[1]) <= LOOK_NEAR:
            pos["x"], pos["y"] = float(best[0]), float(best[1])
            self.log.append({"do": f"looked again: {pos['name']} at [{pos['x']:.3f}, {pos['y']:.3f}]", "ok": True,
                             "steps": 0, "error": None})

    def move(self, arm, a):
        if a.get("z_min") is not None:
            z = a["z"]
            while z >= a["z_min"] - 1e-6:
                if self._move(arm, dict(a, z=z)):
                    return True
                z -= 0.01
            return False
        return self._move(arm, a)

    def _move(self, arm, a, again=True):
        xyz = self.xyz(a)
        rpy = None if a.get("yaw") is None else [0.0, 0.0, round(float(a["yaw"]), 1)]
        for path in ("line", "auto"):
            r = self.robo.move(arm, xyz=xyz, rpy=rpy, path=path, speed=a.get("speed", 1.0))
            if self.note(f"{a['what']} {arm} {path}", r):
                res = r.get("result") or {}
                if not self.caught(arm, res, xyz):
                    return True
                if not again:
                    return False
                yaw = a.get("yaw") if a.get("yaw") is not None else ((res.get("target") or {}).get("rpy") or [0, 0, None])[2]
                return self._move(arm, dict(a, yaw=yaw), again=False)
        return False

    def caught(self, arm, res, xyz):
        tcp = (res.get("tcp") or {}).get("xyz")
        if tcp is None or math.hypot(tcp[0] - xyz[0], tcp[1] - xyz[1]) <= CAUGHT:
            return False
        self.log.append({"do": f"{arm} caught at [{tcp[0]:.3f}, {tcp[1]:.3f}] on the way to [{xyz[0]:.3f}, {xyz[1]:.3f}]",
                         "ok": False, "steps": 0, "error": "caught"})
        z = max(float(tcp[2]), self.clear_z or 0.0) + 0.02
        self.note(f"free {arm}", self.robo.move(arm, xyz=[tcp[0], tcp[1], round(z, 4)], path="line"))
        return True

    def both(self, la, ra):
        tgt = {arm: {"xyz": self.xyz(a),
                     "rpy": None if a.get("yaw") is None else [0.0, 0.0, round(float(a["yaw"]), 1)],
                     "path": a.get("path", "line")}
               for arm, a in (("left", la), ("right", ra))}
        r = self.robo.move_both(**tgt)
        if not self.note(f"{la['what']} + {ra['what']} both", r):
            return False
        res = r.get("result") or {}
        return not any([self.caught(arm, res.get(arm) or {}, tgt[arm]["xyz"]) for arm in ("left", "right")])

    def grip_both(self, value):
        self.note(f"{'grip' if value == 0 else 'let go'} both", self.robo.gripper("both", value))
        arms = self.robo.status()["result"]["arms"]
        return {arm: value != 0 or _held(arms[arm].get("gap")) for arm in ("left", "right")}

    def grip(self, arm, a):
        self.note(f"{a['what']} {arm}", self.robo.gripper(arm, a["value"]))
        if a["value"] == 0:
            return _held(self.robo.status()["result"]["arms"][arm].get("gap"))
        return True


def sort_into_basket(robo, objects, basket, start=0, names=None):
    """Put objects[start:] into your basket one at a time in list order; the two arms work at once.

    objects: your five objects' locate results (robo.locate(...)["result"] with ok True: center_xyz, top_z,
    bottom_z, grasp_yaw are used), in the recorded order. basket: your basket's locate result (center_xyz, top_z,
    length_m, width_m, yaw_deg). start: the index of the first object still to go in (after a stop: the one it
    names). names: the words that found each object with locate, in the same order (e.g. "yellow toy car"): with
    them, each object is measured again from straight above it just before the gripper goes down to it, and at the
    hand-over spot before the left arm takes it (locate, no steps), and gripped where it really lies; without
    names, the words each locate result carries are used. A gripper that closes on nothing, or has lost the object
    after lifting it, opens, rises, measures again and tries once more. Near the basket the open fingers stay above
    its rim; an arm that ends a move caught on something (more than 2 cm short) rises clear and tries once more.
    Call it with both arms where they are, grippers open, after the opposite arm has finished.

    For each object: the left arm moves pointing down over it, goes straight down, grips (rpy [0, 0, grasp_yaw]),
    lifts straight up, carries it level over its place in the basket (the first two in the half nearer the robot,
    the last three in the far half) and lets go there, its bottom just above the rim: it drops in, the hand never
    goes into the basket. An
    object the left arm cannot reach (checked with the robot's own planner, nothing moves) is first picked up by the
    right arm and set down on a free spot that both arms reach, near the middle of the table, then taken from
    there by the left arm with the same grip; the right arm does this while the left arm is busy with the earlier
    objects, and backs off to its own side before the left comes. Nothing but the next object passes over the
    basket. About 550-950 steps for five objects, more when more of them lie on the right.

    Returns {"ok", "result": {"placed": number of objects put in by this call, "next": index of the next object
    still to go in, "spot": the hand-over spot [x, y] or None, "steps_used", "log"}, "error"}. ok False: error
    {"code", "message"}: bad_args (nothing moved), unreachable (an object neither arm reaches, or no free hand-over
    spot: move it by hand), not_holding (a gripper closed on nothing: locate that object again and call again with
    start = result next), move_failed (a move was refused both ways: message says which). Objects before next
    are in the basket; status() shows what each gripper holds.
    """
    run = _Run(robo)

    def reply(ok, code=None, message="", placed=0, nxt=start, spot=None):
        last = robo.status()
        out = {"placed": placed, "next": nxt, "spot": spot, "steps_used": (last.get("steps_used") or run.start) - run.start,
               "log": run.log}
        return {"ok": ok, "result": out, "error": None if ok else {"code": code, "message": message}}

    try:
        objs = [_obj(o) for o in objects]
        b = basket.get("result") if isinstance(basket.get("result"), dict) else basket
        bx, by, _ = (float(v) for v in b["center_xyz"][:3])
        btop, blen, bwid = float(b["top_z"]), float(b["length_m"]), float(b["width_m"])
        byaw = math.radians(float(b.get("yaw_deg", 0.0) or 0.0))
        start = int(start)
    except (AttributeError, KeyError, IndexError, TypeError, ValueError):
        return reply(False, "bad_args", "need objects = a list of locate results (center_xyz, top_z, bottom_z, "
                     "grasp_yaw), basket = a locate result (center_xyz, top_z, length_m, width_m) and an int start")
    todo = list(range(start, len(objs)))

    def name_of(i):
        return names[i] if names and i < len(names) and names[i] else objs[i].get("text")
    if not todo:
        return reply(True)
    ax, ay = math.cos(byaw), math.sin(byaw)
    if ay < 0:
        ax, ay = -ax, -ay
    nx, ny = -ay, ax
    if ny > 0:
        nx, ny = -nx, -ny
    u, v = 0.18 * blen, 0.22 * bwid
    places = [(-u, v), (u, v), (-1.3 * u, -v), (0.0, -v), (1.3 * u, -v)]
    places = [(bx + s * ax + t * nx, by + s * ay + t * ny) for s, t in places]
    run.clear_z = btop + RIM_CLEAR

    def near_basket(x, y):
        s, t = (x - bx) * ax + (y - by) * ay, (x - bx) * nx + (y - by) * ny
        return abs(s) <= blen / 2 + FINGERS and abs(t) <= bwid / 2 + FINGERS

    def rim_safe(x, y, z):
        return max(z, run.clear_z) if near_basket(x, y) else z

    def grip_z(o):
        return max(o["bottom"] + PAD + 0.003, o["top"] - GRIP_DEPTH)

    def zcap(arm, x, y, yaw, want, low):
        z = want
        while z >= low - 1e-6:
            if run.reach(arm, (x, y, z), yaw):
                return z
            z -= 0.01
        return None

    top_all = max(o["top"] for o in objs)
    plan = {}
    for i in todo:
        o = objs[i]
        g = grip_z(o)
        for arm in ("left", "right"):
            yaw = run.easy_yaw(arm, (o["x"], o["y"], o["top"] + 0.012), (o["yaw"], o["yaw"] + 180.0))
            if yaw is None:
                continue
            over = zcap(arm, o["x"], o["y"], yaw, o["top"] + ABOVE, o["top"] + 0.012)
            lift = zcap(arm, o["x"], o["y"], yaw, g + (top_all + TABLE_CLEAR - o["bottom"]), g + 0.02)
            if over is not None and lift is not None and run.reach(arm, (o["x"], o["y"], g), yaw):
                plan[i] = {"arm": arm, "over": over, "lift": lift, "yaw": yaw}
                break
        else:
            return reply(False, "unreachable", f"object {i} at [{o['x']:.3f}, {o['y']:.3f}] is out of reach of both arms",
                         nxt=i)
    spot, z_spot = None, None
    if any(plan[i]["arm"] == "right" for i in todo):
        home = [motion.tcp_state(arm, [0.0] * 6)["xyz"] for arm in ("left", "right")]
        mx, my = (home[0][0] + home[1][0]) / 2, (home[0][1] + home[1][1]) / 2
        want = max(grip_z(objs[i]) - objs[i]["bottom"] for i in todo) + motion.TABLE_Z + (top_all + TABLE_CLEAR - motion.TABLE_Z)
        best = None
        for dx, dy in SPOTS:
            sx, sy = mx + dx, my + dy
            if any(math.hypot(objs[i]["x"] - sx, objs[i]["y"] - sy) < SPOT_FREE for i in todo):
                continue
            zs = [zcap(arm, sx, sy, 0.0, want, motion.TABLE_Z + 0.03) for arm in ("left", "right")]
            if None in zs or not all(run.reach(arm, (sx, sy, motion.TABLE_Z + 0.012), 0.0) for arm in ("left", "right")):
                continue
            if best is None or min(zs) > best[0] + 1e-6:
                best = (min(zs), (sx, sy))
        if best is None:
            return reply(False, "unreachable", "no free spot that both arms reach for handing objects over", nxt=start)
        z_spot, spot = best
        hand = []
        for g in (-45.0, 0.0, -90.0, 45.0, 90.0, -135.0):
            if run.easy_yaw("left", (spot[0], spot[1], z_spot), (g,)) is None:
                continue
            for gr in (g, g + 180.0):
                if run.easy_yaw("right", (spot[0], spot[1], z_spot), (gr,)) is not None:
                    hand.append((_wrap(gr), g))
        if not hand:
            return reply(False, "unreachable", "no grip both arms can make at the hand-over spot", nxt=start)

    left, right = [], []
    staged = [i for i in todo if plan[i]["arm"] == "right"]
    y_prev = 0.0
    for k, i in enumerate(staged):
        o, pl = objs[i], plan[i]
        g = grip_z(o)
        yr = min([y for y in (pl["yaw"], pl["yaw"] + 180.0)
                  if run.easy_yaw("right", (o["x"], o["y"], pl["over"]), (y,)) is not None] or [pl["yaw"]],
                 key=lambda y: abs(_wrap(y - y_prev)))
        ys, yl_i = min(hand, key=lambda h: abs(_wrap(h[0] - yr)))
        pl["yaw_left"], y_prev = yl_i, ys
        rest = g - o["bottom"]
        pos = {"x": o["x"], "y": o["y"], "near": (o["x"], o["y"]), "name": name_of(i)}
        right += [{"do": "move", "pos": pos, "z": pl["over"], "yaw": yr, "what": f"over {i}", "path": "auto",
                   "speed": EMPTY_SPEED},
                  {"do": "move", "pos": pos, "z": g, "what": f"down to {i}", "look": True},
                  {"do": "grip", "value": 0, "what": f"grip {i}", "obj": i, "pos": pos, "z_over": pl["over"], "z_down": g},
                  {"do": "move", "pos": pos, "z": pl["lift"], "speed": CARRY_SPEED, "what": f"lift {i}", "z_min": g + 0.02},
                  {"do": "check", "obj": i, "pos": pos, "z_over": pl["over"], "z_down": g, "z_lift": pl["lift"]}]
        if k > 0:
            right.append({"do": "wait", "event": f"spot free {staged[k - 1]}"})
        right += [{"do": "move", "xyz": (spot[0], spot[1], z_spot), "yaw": ys, "speed": CARRY_SPEED,
                   "what": f"carry {i} to spot"},
                  {"do": "move", "xyz": (spot[0], spot[1], motion.TABLE_Z + rest + 0.004), "speed": CARRY_SPEED,
                   "what": f"set {i} down"},
                  {"do": "grip", "value": 1, "what": f"let go {i}"},
                  {"do": "move", "xyz": (spot[0], spot[1], z_spot), "what": "rise", "speed": EMPTY_SPEED},
                  {"do": "event", "event": f"staged {i}"}]
        if k == len(staged) - 1:
            park = motion.tcp_state("right", [0.0] * 6)["xyz"]
            right += [{"do": "move", "xyz": (spot[0] + RETREAT, spot[1], z_spot), "what": "back off", "speed": EMPTY_SPEED},
                      {"do": "move", "xyz": (park[0], park[1], rim_safe(park[0], park[1], z_spot)), "what": "park",
                       "path": "auto", "speed": EMPTY_SPEED}]
    for i in todo:
        o, pl = objs[i], plan[i]
        g = grip_z(o)
        if pl["arm"] == "left":
            x, y, yaw, bottom, over, lift = o["x"], o["y"], pl["yaw"], o["bottom"], pl["over"], pl["lift"]
        else:
            bottom = motion.TABLE_Z
            rx, ry = spot[0] - READY, spot[1]
            ready = (rx, ry, rim_safe(rx, ry, bottom + (o["top"] - o["bottom"]) + ABOVE))
            left += [{"do": "move", "xyz": ready, "yaw": pl["yaw_left"], "what": "wait beside the spot", "path": "auto",
                      "speed": EMPTY_SPEED},
                     {"do": "wait", "event": f"staged {i}"}]
            x, y, yaw = spot[0], spot[1], pl["yaw_left"]
            over = bottom + (o["top"] - o["bottom"]) + ABOVE
            lift = z_spot
        g_here = bottom + (g - o["bottom"])
        carry = g_here + (btop + RIM_CLEAR - bottom)
        px, py = places[min(i, len(places) - 1)]
        pos = {"x": x, "y": y, "near": (x, y), "name": name_of(i)}
        left += [{"do": "move", "pos": pos, "z": over, "yaw": yaw, "what": f"over {i}", "obj": i, "path": "auto",
                  "speed": EMPTY_SPEED},
                 {"do": "move", "pos": pos, "z": g_here, "what": f"down to {i}", "look": True},
                 {"do": "grip", "value": 0, "what": f"grip {i}", "obj": i, "pos": pos, "z_over": over, "z_down": g_here},
                 {"do": "move", "pos": pos, "z": lift, "speed": CARRY_SPEED, "what": f"lift {i}", "z_min": g_here + 0.02},
                 {"do": "check", "obj": i, "pos": pos, "z_over": over, "z_down": g_here, "z_lift": lift}]
        if pl["arm"] == "right":
            left.append({"do": "event", "event": f"spot free {i}"})
        left += [{"do": "move", "xyz": (px, py, carry), "speed": CARRY_SPEED, "what": f"carry {i} to the basket"},
                 {"do": "check", "obj": i, "carried": True},
                 {"do": "grip", "value": 1, "what": f"let go {i}", "placed": i}]

    placed, nxt, li, ri = 0, start, 0, 0
    stuck = {}

    def holding(arm):
        return _held(robo.status()["result"]["arms"][arm].get("gap"))

    def still_holding(arm, a):
        if a.get("carried"):
            return holding(arm)
        """After the lift: the object must still be in the gripper (a grip can close on an object's edge and lose it
        as it rises); if not, grip it again where it lies now and lift once more."""
        if holding(arm):
            return True
        run.log.append({"do": f"lost {a['obj']} while lifting", "ok": False, "steps": 0, "error": "not_holding"})
        if not grip_again(arm, a):
            return False
        return run.move(arm, {"pos": a["pos"], "z": a["z_lift"], "speed": CARRY_SPEED, "what": f"lift {a['obj']} again"}) \
            and holding(arm)

    def grip_again(arm, a):
        run.grip(arm, {"value": 1, "what": "open again"})
        pos = a.get("pos")
        if pos is None:
            return False
        if not run.move(arm, {"pos": pos, "z": a["z_over"], "what": f"up over {a['obj']}", "speed": EMPTY_SPEED}):
            return False
        run.relook(pos, force=True)
        if not run.move(arm, {"pos": pos, "z": a["z_down"], "what": f"down to {a['obj']} again"}):
            return False
        return run.grip(arm, {"value": 0, "what": f"grip {a['obj']} again"})

    def ready(a):
        return a["do"] != "wait" or a["event"] in run.events

    while li < len(left) or ri < len(right):
        while li < len(left) and left[li]["do"] == "event":
            run.events.add(left[li]["event"]); li += 1
        while ri < len(right) and right[ri]["do"] == "event":
            run.events.add(right[ri]["event"]); ri += 1
        la = left[li] if li < len(left) else None
        ra = right[ri] if ri < len(right) else None
        if la and la["do"] == "wait" and ready(la):
            li += 1; continue
        if la and la["what" if "what" in la else "do"] == "wait beside the spot" and ready(left[li + 1]):
            li += 1; continue
        if ra and ra["do"] == "wait" and ready(ra):
            ri += 1; continue
        for a_ in (la, ra):
            if a_ is not None and a_.get("look"):
                run.relook(a_["pos"])
        l_ok = la is not None and la["do"] != "wait"
        r_ok = ra is not None and ra["do"] != "wait"
        if not l_ok and not r_ok:
            if la is None and ra is None:
                break
            return reply(False, "move_failed", "the two arms wait for each other (internal plan error)", placed, nxt, spot)
        if l_ok and r_ok and la["do"] == "grip" and ra["do"] == "grip" and la["value"] == ra["value"]:
            held = run.grip_both(la["value"])
            for arm, a in (("left", la), ("right", ra)):
                if not held[arm] and not grip_again(arm, a):
                    run.grip(arm, {"value": 1, "what": "open again"})
                    return reply(False, "not_holding", f"the {arm} gripper closed on nothing at object {a['obj']}, "
                                 "twice", placed, nxt, spot)
            if "placed" in la:
                placed += 1; nxt = la["placed"] + 1
            li += 1; ri += 1
            continue
        order = [arm for arm, ok_, a in (("left", l_ok, la), ("right", r_ok, ra)) if ok_ and a["do"] in ("grip", "check")]
        if not order and l_ok and r_ok and run.both(la, ra):
            li += 1; ri += 1
            continue
        order += [arm for arm, ok_ in (("right", r_ok), ("left", l_ok)) if ok_ and arm not in order]
        done = None
        for arm in order:
            a = la if arm == "left" else ra
            if a["do"] == "grip":
                if not run.grip(arm, a) and not (a["value"] == 0 and grip_again(arm, a)):
                    run.grip(arm, {"value": 1, "what": "open again"})
                    return reply(False, "not_holding", f"the {arm} gripper closed on nothing at object {a['obj']}, "
                                 "twice", placed, nxt, spot)
                if "placed" in a:
                    placed += 1; nxt = a["placed"] + 1
            elif a["do"] == "check":
                if not still_holding(arm, a):
                    if a.get("carried"):
                        return reply(False, "dropped", f"object {a['obj']} fell out of the {arm} gripper on the way to "
                                     "the basket: locate it and put it in, then call again with start = next + 1",
                                     placed, nxt, spot)
                    run.grip(arm, {"value": 1, "what": "open again"})
                    return reply(False, "not_holding", f"the {arm} gripper lost object {a['obj']} while lifting it, "
                                 "twice", placed, nxt, spot)
            elif not run.move(arm, a):
                continue
            done = arm
            break
        if done is None and l_ok != r_ok and spot is not None and not stuck.get((li, ri)):
            stuck[(li, ri)] = True
            waiting = "left" if r_ok else "right"
            park = motion.tcp_state(waiting, [0.0] * 6)["xyz"]
            aside = (park[0] + math.copysign(ASIDE, park[0]), park[1], park[2])
            if run.move(waiting, {"xyz": aside, "what": "out of the way", "path": "auto", "speed": EMPTY_SPEED}):
                continue
        if done is None:
            a = ra if r_ok else la
            return reply(False, "move_failed", f"{a['what']}: refused, and the other arm cannot go on first",
                         placed, nxt, spot)
        if done == "left":
            li += 1
        else:
            ri += 1
    return reply(True, placed=placed, nxt=nxt, spot=None if spot is None else [round(spot[0], 4), round(spot[1], 4)])
