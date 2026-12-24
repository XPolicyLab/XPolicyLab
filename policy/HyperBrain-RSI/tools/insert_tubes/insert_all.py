import math

import numpy as np

from tools.insert_tubes import _route as rt
from tools.insert_tubes._see import _holes, _res, _targets, _tubes

GAP_EMPTY = 0.004
FINISH = 50
GRIPS = 20
RETRIES = ((-1, 0), (1, 0), (0, 1), (0, -1))
SHIFT = 0.004
BLOCKED = 0.5
CAP_SHARE = 0.55
READY_OUT = (0.18, 0.24)
READY_UP = 0.05


class _Stop(Exception):
    def __init__(self, reply, ended):
        super().__init__("stop")
        self.reply, self.ended = reply, ended


def _code(reply):
    return ((reply or {}).get("error") or {}).get("code")


def _ended(reply):
    r = _res(reply)
    return bool(r.get("episode_ended") or r.get("interrupted")) or _code(reply) in ("episode_ended", "no_steps_left")


def _near(p, pts, tol=0.01):
    return any(math.hypot(p[0] - q[0], p[1] - q[1]) < tol for q in pts)


def _xyz3(c):
    return [round(float(v), 3) for v in c]


class _Runner:

    def __init__(self, robo, first):
        self.robo, self.last = robo, first

    def check(self, r):
        self.last = r
        if _ended(r):
            raise _Stop(r, True)
        if not r.get("ok"):
            raise _Stop(r, False)
        return r

    def status(self):
        s = self.robo.status()
        self.last = s
        return s["result"]["arms"]

    def joints(self):
        arms = self.status()
        return {a: np.asarray(arms[a]["joints"], float) for a in rt.ARMS}

    def move(self, arm, leg):
        kw = dict(xyz=[float(v) for v in leg["xyz"]], rpy=[float(v) for v in leg["rpy"]],
                  speed=float(leg.get("speed", 1.0)), steady=float(leg.get("speed", 1.0)) <= 1.0)
        line = leg.get("line", True)
        r = self.robo.move(arm, path="line" if line else "auto", **kw)
        if not r.get("ok") and line and _code(r) in ("no_line", "unreachable"):
            r = self.robo.move(arm, path="auto", **kw)
        return self.check(r)

    def together(self, legs):
        legs = {a: l for a, l in legs.items() if l is not None}
        if len(legs) == 2 and all(l.get("speed", 1.0) >= 1.0 for l in legs.values()):
            r = self.robo.move_both(**{a: {"xyz": [float(v) for v in l["xyz"]], "rpy": [float(v) for v in l["rpy"]],
                                           "path": "line" if l.get("line", True) else "auto"}
                                       for a, l in legs.items()}, steady=True)
            self.last = r
            if _ended(r):
                raise _Stop(r, True)
            if r.get("ok"):
                return
        pending = list(legs)
        while pending:
            refused = None
            for a in pending:
                try:
                    self.move(a, legs[a])
                except _Stop as stop:
                    if stop.ended:
                        raise
                    refused = stop
                    continue
                pending.remove(a)
                break
            else:
                raise refused

    def gripper(self, arms, value):
        arms = list(arms)
        if arms:
            self.check(self.robo.gripper("both" if len(arms) == 2 else arms[0], value))


def insert_all(robo, holes=None, filled=None):
    """Insert every tube lying on the table into the rack's near row and end with both arms at the start.

    Call it with the arms at the start pose (the head camera must see the rack and the tubes, and a wrist
    camera an end of the rack, as from the start pose);
    it does the whole task and the episode ends by itself when all three tubes are in and both arms are
    back. It measures (no steps): the rack's holes from the head image, the plate's height from the
    head and wrist images; each tube with robo.locate, its cap end from the orange in the head image.
    It fills the near row's middle hole and its two end holes. Each arm takes the tubes on its side of the
    table; the arm with two of them fills the middle hole first (nothing stands beside it yet), at the same
    time as the other arm fills the end hole on its side (move_both, gripper "both"); then it fills its own
    end hole while the other arm goes back. When all three lie on one side, the other arm turns its hand
    down and waits beside the middle of the table while that arm fills the middle hole; that arm then puts
    one tube down on the table where the waiting arm picks it up, and both fill their own end holes at once.
    Every move is planned first with robo's planner. Per tube: above it pointing down, the fingers across
    it a little towards the cap from its centre, the cap ahead of the hand; down, close, lift; the hand
    turns horizontal while carrying the tube over the hole (it stands up, cap on top; its tip kept above
    the plate; the tube and every link of the arm, fingers included, kept clear of tubes already in the
    rack, all the way down); the hand stops a little short of the hole along its pointing direction, as
    the hanging tip sits ahead of it; straight down at half speed until the tip rests on the rack's base;
    open; back out. When the hand stops high (the tip met the plate beside the hole) it lifts a little,
    shifts 4 mm and goes down again (up to four times). Finally both arms go back to the start pose.
    About 340-380 steps with tubes on both sides of the table, about 470 with all three on one side.
    It starts a tube only when the tube and the way back still fit (else error steps_short).

    holes, filled: only for a second call: the "holes" and "filled" of the earlier call's result (the
    holes are measured once, before any tube stands in the rack).

    Returns {"ok", "result": {"holes", "filled": hole centres it put a tube in, "unsure": of those, the
    ones where the hand stopped high (check them in the images), "missed": tubes it did not pick up,
    "tubes_found": tubes it measured lying on the table (fewer than you see lying there: locate the others
    and call again with holes and filled), "phase": the last phase begun, "steps"}, "error"}. ok False: error code no_holes (the rack's holes or
    the plate's height were not measured; message says why), no_tubes (no tube found lying on the
    table), no_route (some tube could not be picked up or inserted: result "missed"), refused (a move was
    refused: "phase" says where; look at the images and finish by hand), steps_short (not enough steps
    for another tube: the arms went back to the start), episode_ended.
    """
    filled = [list(p) for p in (filled or [])]
    out = {"holes": holes, "filled": filled, "unsure": [], "missed": [], "tubes_found": None, "phase": "measure",
           "steps": 0}
    st = robo.status()
    if not st.get("ok"):
        return {"ok": False, "result": out, "error": {"code": "status_failed", "message": "robo.status() failed"}}
    start = st.get("steps_used") or 0
    run = _Runner(robo, st)

    def reply(ok=True, code=None, message=""):
        used = run.last.get("steps_used") or start
        out["steps"] = used - start
        return {"ok": ok, "result": out, "error": None if ok else {"code": code, "message": message},
                "steps_used": used, "steps_left": run.last.get("steps_left")}

    if holes is None:
        holes, why = _holes(robo)
        out["holes"] = holes
        if holes is None:
            return reply(False, "no_holes", why)
    try:
        return _work(run, holes, filled, out, reply)
    except _Stop as stop:
        if stop.ended and (run.last.get("steps_left") or 0) > 0:
            return reply()
        if stop.ended:
            return reply(False, "episode_ended", f"the step limit was reached during {out['phase']}")
        return reply(False, "refused", f"{out['phase']}: {(stop.reply or {}).get('error')}")


def _assign(tubes, q, targets):
    can = {a: set() for a in rt.ARMS}
    for i, t in enumerate(tubes):
        for a in rt.ARMS:
            if rt._pick(a, q[a], q[rt._other(a)], t) is not None:
                can[a].add(i)
    jobs, lost = {a: [] for a in rt.ARMS}, []
    for i, t in enumerate(tubes):
        ok = [a for a in rt.ARMS if i in can[a]]
        if not ok:
            lost.append(i)
        else:
            jobs[ok[0] if len(ok) == 1 else ("left" if t["c"][0] < 0 else "right")].append(i)
    for a in rt.ARMS:
        b = rt._other(a)
        mine = [i for i in jobs[b] if i in can[a]]
        if not jobs[a] and len(jobs[b]) >= 2 and mine:
            i = min(mine, key=lambda i: abs(tubes[i]["c"][0]))
            jobs[b].remove(i)
            jobs[a].append(i)
    free = sorted(targets, key=lambda p: p[0])
    order = {a: [] for a in rt.ARMS}
    giver = None
    if len(free) == 3 and len(jobs["left"]) + len(jobs["right"]) == 3:
        end = {"left": free[0], "right": free[2]}
        many = max(rt.ARMS, key=lambda a: len(jobs[a]))
        order[many] = [free[1], end[many]]
        if jobs[rt._other(many)]:
            order[rt._other(many)] = [end[rt._other(many)]]
        else:
            order[many].append(end[rt._other(many)])
            giver = many
    else:
        if jobs["left"] and jobs["right"] and len(free) >= 2:
            order["left"].append(free.pop(0))
            order["right"].append(free.pop(-1))
        for a in rt.ARMS:
            n = max(len(jobs[a]) - len(order[a]), 0)
            take = (free if a == "right" else free[::-1])[:n]
            order[a] += take
            free = [p for p in free if p not in take]
    for a in rt.ARMS:
        lost += jobs[a][len(order[a]):]
        jobs[a] = jobs[a][:len(order[a])]
    return jobs, order, giver, lost


def _work(run, holes, filled, out, reply):
    targets = [t for t in _targets(holes) if not _near(t, filled)]
    if not targets:
        return _finish(run, out, reply)
    top = float(holes["top_z"])
    row_y = float(np.mean([p[1] for p in holes["near"]]))
    tubes = _tubes(run.robo, holes)
    out["tubes_found"] = len(tubes)
    if not tubes:
        return reply(False, "no_tubes", "no tube found lying on the table (robo.locate)")
    q0 = q = run.joints()
    jobs, order, giver, lost = _assign(tubes, q, targets)
    out["missed"] += [_xyz3(tubes[i]["c"]) for i in lost]
    standing = [list(p) for p in filled]
    tube_top, finger = None, None
    relay, ready = None, None
    if giver is not None:
        taker = rt._other(giver)
        relay, ready = _relay_choice(tubes, jobs[giver], giver, taker, q0, order[giver], top, row_y)
        if relay is None:
            order[giver] = [order[giver][2], order[giver][0], order[giver][1]]
            giver = None

    while jobs["left"] or jobs["right"]:
        q = run.joints()
        if giver is not None and len(order[giver]) == 2 and len(jobs[giver]) == 2:
            taker = rt._other(giver)
            done = _hand_over(run, tubes, jobs, order, giver, taker, q, q0[giver], top, row_y, standing, tube_top,
                              relay, out)
            giver, relay = None, None
            if not done:
                order[rt._other(taker)] = order[rt._other(taker)][::-1]
            q = run.joints()
        plans = {}
        out["phase"] = "plan"
        qp = dict(q)
        if ready is not None and not jobs[ready["arm"]]:
            w = ready["arm"]
            r = rt._plan(w, q[w], q[rt._other(w)], ready["leg"]["xyz"], ready["leg"]["rpy"], False)
            if r is None:
                ready = None
            else:
                qp[w] = np.asarray(r[0][-1], float)
        for a in rt.ARMS:
            best = None
            for i in jobs[a]:
                if i == relay:
                    continue
                pk = rt._pick(a, q[a], qp[rt._other(a)], tubes[i])
                if pk is None:
                    continue
                ins = rt._insert(a, pk[1], qp[rt._other(a)], tubes[i], order[a][0], top, standing, tube_top, finger)
                if ins is not None and (best is None or pk[2] + ins["steps"] < best["cost"]):
                    best = {"i": i, "pick": pk[0], "ins": ins, "cost": pk[2] + ins["steps"], "hole": order[a][0]}
            if jobs[a] and best is None:
                out["missed"] += [_xyz3(tubes[i]["c"]) for i in jobs[a]]
                jobs[a], order[a] = [], []
            elif best is not None:
                plans[a] = best
        if not plans:
            break
        need = max(p["cost"] for p in plans.values()) + GRIPS + FINISH
        left = run.last.get("steps_left")
        if left is not None and left < need:
            out["phase"] = "finish (steps short)"
            _finish(run, out, reply)
            return reply(False, "steps_short", f"{left} steps left; another tube needs about {need}")
        arms = list(plans)

        out["phase"] = "pick: over the tube"
        first = {a: plans[a]["pick"][0] for a in arms}
        for a in rt.ARMS:
            if a not in plans and ready is not None and a == ready["arm"]:
                first[a] = ready["leg"]
                ready = None
            elif a not in plans and _away(a, q[a]):
                first[a] = rt._home(a)[0]
        run.together(first)
        out["phase"] = "pick: down to the tube"
        run.together({a: plans[a]["pick"][1] for a in arms})
        out["phase"] = "pick: close"
        run.gripper(arms, 0.0)
        gaps = run.status()
        for a in list(arms):
            gap = float(gaps[a].get("gap") or 0.0)
            if gap < GAP_EMPTY:
                out["missed"].append(_xyz3(tubes[plans[a]["i"]]["c"]))
                run.gripper([a], 1.0)
                run.move(a, plans[a]["pick"][0])
                jobs[a].remove(plans[a]["i"])
                arms.remove(a)
            else:
                finger = 0.5 * gap
        if not arms:
            continue
        out["phase"] = "pick: lift"
        run.together({a: plans[a]["pick"][2] for a in arms})

        n_carry = max(len(plans[a]["ins"]["legs"]) - 2 for a in arms)
        for k in range(n_carry):
            legs = {a: plans[a]["ins"]["legs"][k] for a in arms if k < len(plans[a]["ins"]["legs"]) - 2}
            out["phase"] = "carry: " + "; ".join(f"{a} {l['name']}" for a, l in legs.items())
            run.together(legs)

        for a in arms:
            ins = plans[a]["ins"]
            down = ins["legs"][-2]
            out["phase"] = f"insert: {a} down into the hole"
            r = run.move(a, down)
            z = float(_res(r).get("tcp", {}).get("xyz", [0, 0, ins["z_in"]])[2])
            limit = ins["z_in"] + rt.PUSH + BLOCKED * (top - rt.TABLE_Z)
            h = rt._heading(ins["yaw"])
            across = np.array([-h[1], h[0]])
            tries = 0
            while z > limit and tries < len(RETRIES):
                da, dc = RETRIES[tries]
                tries += 1
                x = down["xyz"][0] + SHIFT * (da * h[0] + dc * across[0])
                y = down["xyz"][1] + SHIFT * (da * h[1] + dc * across[1])
                out["phase"] = f"insert: {a} retry {tries} (the tip met the plate)"
                run.move(a, {"xyz": [x, y, z + 0.015], "rpy": down["rpy"]})
                r = run.move(a, dict(down, xyz=[x, y, down["xyz"][2]]))
                z = float(_res(r).get("tcp", {}).get("xyz", [0, 0, ins["z_in"]])[2])
            if z > limit:
                out["unsure"].append(plans[a]["hole"])
            plans[a]["z_stop"] = z

        out["phase"] = "let go"
        run.gripper(arms, 1.0)
        for a in arms:
            filled.append(plans[a]["hole"])
            standing.append(plans[a]["hole"])
            t_top = plans[a]["z_stop"] + CAP_SHARE * float(tubes[plans[a]["i"]]["length"])
            tube_top = t_top if tube_top is None else max(tube_top, t_top)
            jobs[a].remove(plans[a]["i"])
            order[a].pop(0)
        out["phase"] = "back out"
        run.together({a: plans[a]["ins"]["legs"][-1] for a in arms})

    return _finish(run, out, reply)


def _relay_choice(tubes, mine, giver, taker, q0, holes, top, row_y):
    best = None
    for j in mine:
        p = rt._relay(giver, taker, q0, tubes, j, [k for k in range(len(tubes)) if k != j], holes[2], top, row_y,
                      q_aside=q0[giver])
        if p is not None and (best is None or p["cost"] < best[1]["cost"]):
            best = (j, p)
    if best is None:
        return None, None
    j, p = best
    x, y, _ = p["place"][1]["xyz"]
    for out in READY_OUT:
        leg = {"xyz": [x + rt._side(taker) * out, y, p["place"][0]["xyz"][2] + READY_UP],
               "rpy": p["place"][0]["rpy"], "line": False, "name": "wait pointing down beside the hand-over spot"}
        r = rt._plan(taker, q0[taker], q0[giver], leg["xyz"], leg["rpy"], False)
        if r is None:
            continue
        qw = dict(q0, **{taker: np.asarray(r[0][-1], float)})
        if rt._relay(giver, taker, qw, tubes, j, [k for k in range(len(tubes)) if k != j], holes[2], top, row_y,
                     q_aside=q0[giver]) is not None:
            return j, {"arm": taker, "leg": leg}
    return j, None


def _hand_over(run, tubes, jobs, order, giver, taker, q, q_aside, top, row_y, standing, tube_top, i, out):
    hole = order[giver][-1]
    plan = rt._relay(giver, taker, q, tubes, i, [k for k in range(len(tubes)) if k != i], hole, top, row_y,
                     standing, tube_top, q_aside)
    if plan is None:
        return False
    out["phase"] = f"hand over: {giver} picks a tube up"
    for leg in plan["pick"][:2]:
        run.move(giver, leg)
    run.gripper([giver], 0.0)
    if float(run.status()[giver].get("gap") or 0.0) < GAP_EMPTY:
        run.gripper([giver], 1.0)
        run.move(giver, plan["pick"][0])
        return False
    out["phase"] = f"hand over: {giver} puts it down for the {taker} arm"
    for leg in plan["pick"][2:] + plan["place"][:2]:
        run.move(giver, leg)
    run.gripper([giver], 1.0)
    run.move(giver, plan["place"][2])
    tubes[i] = plan["moved"]
    jobs[giver].remove(i)
    jobs[taker] = [i]
    order[taker] = [hole]
    order[giver] = order[giver][:1]
    out["phase"] = f"hand over: {giver} on to its last tube, out of the {taker} arm's way"
    q = run.joints()
    nxt = [p for p in (rt._pick(giver, q[giver], q[taker], tubes[j]) for j in jobs[giver]) if p is not None]
    if nxt:
        run.move(giver, min(nxt, key=lambda p: p[2])[0][0])
    return True


def _away(arm, q):
    here = rt.motion.tcp_state(arm, q)
    return np.linalg.norm(np.asarray(here["xyz"]) - np.asarray(rt.START[arm])) > 0.02 or abs(here["rpy"][0] - 90) > 3


def _finish(run, out, reply):
    out["phase"] = "finish: both arms to the start"
    q = run.joints()
    run.together({a: rt._home(a)[0] for a in rt.ARMS if _away(a, q[a])})
    arms = run.status()
    if min(float(arms[a].get("gripper") or 0.0) for a in rt.ARMS) < 0.95:
        run.gripper(rt.ARMS, 1.0)
    if out["missed"]:
        return reply(False, "no_route", "some tubes were not picked up or inserted (result missed): do them by hand")
    return reply()
