import itertools
import math

import numpy as np

from robo import kinematics as kin

from tools.classify_objects._common import CLEAR, DOWN, EMPTY, HELD, _basket, _chain, _grips, _obj, _res, _status

NAMES = ("left", "middle", "right")
_SPOTS = ((0.0, -0.20), (-0.05, -0.24), (0.05, -0.24), (0.0, -0.14), (-0.06, -0.16), (0.06, -0.16), (0.0, -0.26))
_SPOT_ROOM = 0.08
_STEPS = {"object": 60, "handover": 60, "switch": 20}


def _reach(arm, q, q_other, o, zc):
    x, y, top, bottom, length, width, g = _obj(o)
    for tilt, yaw, rpy, grasp, start in _grips(x, y, top, bottom, length, width, g):
        legs = [(start, rpy, EMPTY, False, kin.FINGER_MAX), (grasp, rpy, DOWN, True, kin.FINGER_MAX),
                ([grasp[0], grasp[1], max(zc, grasp[2] + 0.06)], rpy, HELD, True, kin.FINGER_MAX)]
        if _chain(arm, q, q_other, legs) is not None:
            return True
    return False


def plan_baskets(robo, objects, baskets):
    """Choose a basket for each kind and the order of the moves. Plans only (free); call it with both arms parked.

    objects: a list, one entry per object on the table: {"kind": your name for its kind (e.g. "pen"), "obj": its
    locate result} (other keys, e.g. "text", are kept). baskets: {"left": ..., "middle": ..., "right": ...}, the
    locate results of the three baskets. Any basket can take any kind.

    It asks robo's planner which arm can grasp each object, then tries the six ways to give the three kinds to
    the three baskets: the left basket is filled by the left arm, the right basket by the right arm, the middle
    basket by either (each object by the arm on its side when it reaches it). An object the right arm must
    put in but cannot reach (or the mirror) is handed over: the arm that reaches it sets it down on a free
    spot in front of the middle basket, and the other arm takes it from there. The best plan has the fewest
    hand-overs, then the fewest changes of the moving arm, then the shortest carries.
    Jobs come in order, one arm at a time: an arm sets down its hand-overs first, then fills its baskets;
    a job with "after" waits for that set-down.

    Returns result: baskets ({kind: "left" | "middle" | "right"}), jobs ([{"n": index into objects, "kind",
    "arm", "to": basket name or "spot", "spot": [x, y] (to "spot"), "k": objects that arm already put in that
    basket (pass it to sort_object), "after": n of the set-down a hand-over waits for}]), handovers, switches,
    unreachable (objects neither arm can grasp; they are left out of jobs). ok False with bad_args.
    """
    try:
        objs = [_res(o["obj"]) for o in objects]
        kinds = [str(o["kind"]) for o in objects]
        bk = {n: _basket(baskets[n]) for n in NAMES}
        pos = [_obj(o) for o in objs]
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        return {"ok": False, "result": {}, "error": {"code": "bad_args", "message": f"cannot read the input: {exc}"}}
    arms, st = _status(robo)
    if arms is None:
        return {"ok": False, "result": {}, "error": {"code": "status_failed", "message": "robo.status() failed"}}
    q = {a: np.asarray(arms[a]["joints"], float) for a in ("left", "right")}
    zc = max(b[2] for b in bk.values()) + CLEAR + 0.03
    reach = [{a: _reach(a, q[a], q["right" if a == "left" else "left"], o, zc) for a in ("left", "right")}
             for o in objs]
    kinds_u = sorted(set(kinds), key=kinds.index)

    best = None
    for perm in itertools.permutations(NAMES, min(3, len(kinds_u))):
        give = dict(zip(kinds_u, perm))
        plan, handovers, unreachable, carry = [], 0, [], 0.0
        for n, kind in enumerate(kinds):
            b = give.get(kind)
            x = pos[n][0]
            r = reach[n]
            if b is None or not (r["left"] or r["right"]):
                unreachable.append(n)
                continue
            if b == "middle":
                side = "left" if x < bk["middle"][0] else "right"
                arm = side if r[side] else ("right" if side == "left" else "left")
                plan.append((n, arm, None))
            else:
                own = b
                if r[own]:
                    plan.append((n, own, None))
                else:
                    plan.append((n, own, "right" if own == "left" else "left"))
                    handovers += 1
            carry += abs(x - bk[b][0])
        gives = {g for _, _, g in plan if g}
        used = {a for _, a, _ in plan} | gives
        switches = max(0, len(used) - 1) + (1 if len(gives) == 2 else 0)
        cost = (100 * len(unreachable) + _STEPS["handover"] * handovers + _STEPS["switch"] * switches
                + 50.0 * carry)
        if best is None or cost < best[0]:
            best = (cost, give, plan, handovers, unreachable, switches)
    _, give, plan, handovers, unreachable, switches = best

    taken = [p[:2] for p in pos]
    spots = {}
    for n, taker, giver in plan:
        if not giver:
            continue
        x, y, top, bottom, length, width, g = pos[n]
        for sx, sy in _SPOTS:
            if min([math.hypot(sx - tx, sy - ty) for tx, ty in taken] + [1.0]) < _SPOT_ROOM:
                continue
            probe = {"center_xyz": [sx, sy, 0.5 * (top + bottom)], "top_z": top, "bottom_z": bottom,
                     "length_m": length, "width_m": width, "grasp_yaw": g}
            if all(_reach(a, q[a], q["right" if a == "left" else "left"], probe, zc) for a in ("left", "right")):
                spots[n] = [sx, sy]
                taken.append((sx, sy))
                break
        if n not in spots:
            spots[n] = list(_SPOTS[len(spots) % len(_SPOTS)])

    outs = {a: [p for p in plan if p[2] == a] for a in ("left", "right")}
    first = "right" if (outs["right"] and not outs["left"]) else "left"
    second = "right" if first == "left" else "left"

    def direct(arm):
        rows = [p for p in plan if p[1] == arm and not p[2]]
        return sorted(rows, key=lambda p: (give[kinds[p[0]]] == "middle", abs(pos[p[0]][0] - bk[give[kinds[p[0]]]][0])))

    jobs, count = [], {}

    def drop_job(n, arm, after=None):
        b = give[kinds[n]]
        k = count.get((b, arm), 0)
        count[(b, arm)] = k + 1
        job = {"n": n, "kind": kinds[n], "arm": arm, "to": b, "k": k}
        if after is not None:
            job["after"] = after
        jobs.append(job)

    for n, taker, giver in outs[first]:
        jobs.append({"n": n, "kind": kinds[n], "arm": first, "to": "spot", "spot": spots[n]})
    for n, _, _ in direct(first):
        drop_job(n, first)
    for n, taker, giver in outs[second]:
        jobs.append({"n": n, "kind": kinds[n], "arm": second, "to": "spot", "spot": spots[n]})
    for n, taker, giver in outs[first]:
        drop_job(n, second, after=n)
    for n, _, _ in direct(second):
        drop_job(n, second)
    for n, taker, giver in outs[second]:
        drop_job(n, first, after=n)
    return {"ok": True, "error": None,
            "result": {"baskets": give, "jobs": jobs, "handovers": handovers, "switches": switches,
                       "unreachable": unreachable},
            "steps_used": st.get("steps_used"), "steps_left": st.get("steps_left")}
