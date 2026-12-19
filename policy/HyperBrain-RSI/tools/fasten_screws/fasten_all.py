import time

from tools.fasten_screws._fs import (ARMS, CARRY_Z, FAST, GRASP_Z, PARK, STROKE_STEPS, _Run, _bolt_top, _other,
                                     _pick, _pick_plan, _relay_spot, _set_down, _set_on, _side, _strokes)

PREP_STEPS = 110
RELAY_STEPS = 120
HOME_STEPS = 60
FEW = 5
STEPS_PER_S = 3.0


def fasten_all(robo, pairs, bolt_top_z=None, nut_yaw=0.0, n_strokes=6, done=(), time_budget_s=840.0):
    """Screw each nut down onto the bolt of its colour and send both arms to the start pose, grippers open.

    Call it after park(robo) and after locating every nut and bolt from there. pairs: one entry per colour,
    {"name": "red", "nut": the nut's robo.locate result (or [x, y]), "bolt": the bolt's robo.locate result measured
    in two views (center_xyz and top_z), or [x, y, top_z]}. bolt_top_z: the bolts' top (m) from an earlier reply, if
    any. nut_yaw: the yaw (deg) at which the open fingers meet two opposite flats of the nuts standing on the table
    (0 when two flats face left and right in the head image). done: names of pairs an earlier call finished.

    What it does:
      the bolts' top, once (all bolts alike): the closed fingertips touch one bolt's top slowly, then the free table
        beside it, same hand and speed; the top is the table's height plus the difference of the two stops;
      each bolt is screwed by the arm on its side. A nut that arm cannot reach is first stood by the other hand on a
        free spot in the middle of the table on the bolt's side and taken from there;
      in turn: a nut for a bolt on each side when there is one (both hands screw at once), else one nut; a nut whose
        hand finds the other hand in its way is left for the next turn, alone. Each hand
        grips its nut from above across two flats low on its sides, carries it over its bolt, turns its wrist to the
        start of a clockwise turn, sets the nut on the bolt's top and keeps holding it;
      n_strokes strokes (both hands together when two): turn 300 deg clockwise seen from above, open, turn back,
        grip; FEW strokes instead when the steps left would not cover the nuts still to come with n_strokes. The
        hand does not go down: on the thread the nut goes down between the fingers by itself;
      a new nut is started only when the steps left cover it and the way home, and only when it will be finished
        within time_budget_s of wall clock (about 3 steps a second), else it returns paused. Both arms go home at
        the end.
    About 1300-1500 steps for three nuts.

    Returns {"ok", "result": {"bolt_top_z", "pairs": [{"name", "arm", "relay", "state", "strokes"}] (this call's),
    "done" (names finished, this call and earlier), "log", "steps_left"}, "error"}. state: done (its strokes turned),
    short (fewer strokes: see log), failed (a move was refused or no grip reached: see log), waiting (not started).
    ok True: every pair done and both arms home. ok False with error: paused (both hands open, not home: call again
    with bolt_top_z= and done= from this result, in a new run_python call), out_of_steps (both arms home; the rest
    waits), not_done (some pair failed or short; both arms home), bad_arguments, no_top (the touch found no bolt top:
    give bolt_top_z if you can measure it).
    """
    run = _Run(robo)
    t0 = time.monotonic()
    finished = list(done or ())
    items = []
    for i, p in enumerate(pairs or []):
        if not isinstance(p, dict) or _xy(p.get("nut"), True) is None or _xy(p.get("bolt")) is None:
            return _fail("bad_arguments", f"pair {i}: give {{'name', 'nut': locate result, 'bolt': locate result}}")
        name = str(p.get("name") or f"pair {i}")
        if name not in finished:
            b = _xy(p["bolt"])
            items.append({"name": name, "nut": _xy(p["nut"], True), "bolt": b, "guess": _top(p["bolt"]), "arm": _side(b[0]),
                          "yaw": float(nut_yaw), "relay": False, "state": "waiting", "strokes": 0})
    if not items:
        return _reply(run, True, None, "", bolt_top_z, [], finished)
    todo = list(items)
    bolts = [it["bolt"] for it in items]

    top = None if bolt_top_z is None else float(bolt_top_z)
    if top is None:
        guesses = sorted(it["guess"] for it in items if it["guess"] is not None)
        if not guesses:
            return _fail("bad_arguments", "no bolt's top_z: locate the bolts in two views (after park) or give bolt_top_z")
        first = items[0]
        top = _bolt_top(run, first["arm"], first["bolt"], guesses[len(guesses) // 2],
                       [it["nut"] for it in todo] + bolts)
        if top is None:
            return _reply(run, False, "no_top", "the fingertips found no bolt top", None, items, finished)

    while todo and not run.ended():
        lefts = [it for it in todo if it["arm"] == "left"]
        rights = [it for it in todo if it["arm"] == "right"]
        later = [it for it in todo if it.get("later")]
        group = [later[0]] if later else [lefts[0], rights[0]] if lefts and rights else [todo[0]]
        group.sort(key=_across, reverse=True)
        _park_low(run)
        q = run.q()
        if q is None:
            break
        for it in group:
            it["relay"] = _pick_plan(it["arm"], q, it["nut"], it["yaw"]) is None
        n = int(n_strokes)
        later = [it for it in todo if it not in group]
        if run.left() < _need(group, n) + _rest(later):
            n = min(n, FEW)
        while group and run.left() < _need(group, n):
            group = group[:-1]
        if not group:
            _home(run)
            return _reply(run, False, "out_of_steps", f"{run.left()} steps left, too few for another nut", top, items,
                          finished)
        if time.monotonic() - t0 + _need(group, n) / STEPS_PER_S > float(time_budget_s):
            return _reply(run, False, "paused", "call again with bolt_top_z and done from this result", top, items,
                          finished)
        for it in group:
            todo.remove(it)
        for it in group:
            if it["relay"] and not _relay(run, it, [j["nut"] for j in todo + group if j is not it] + bolts):
                it["state"] = "failed"
        group.sort(key=_across, reverse=True)
        held = []
        for it in group:
            if it["state"] == "failed":
                continue
            got = _prepare(run, it, top)
            if got is True:
                held.append(it["arm"])
            elif got == "blocked" and held and not it.get("later"):
                it["later"] = True
                todo.append(it)
                run.log.append({"phase": f"{it['arm']}: pick", "note": f"{it['name']} left for the next turn"})
            else:
                it["state"] = "failed"
                run.grip([it["arm"]], 1.0)
                _park_low(run, [it["arm"]])
        if held:
            turned = _strokes(run, held, n)
            for it in group:
                if it["arm"] in held:
                    it["strokes"], it["state"] = turned, ("done" if turned >= n else "short")
                    if it["state"] == "done":
                        finished.append(it["name"])
            _lift(run, held)
    _home(run)
    bad = [it["name"] for it in items if it["state"] != "done"]
    if bad:
        return _reply(run, False, "not_done", f"not done: {', '.join(bad)}", top, items, finished)
    return _reply(run, True, None, "", top, items, finished)


def _need(group, n_strokes):
    return sum(PREP_STEPS + (RELAY_STEPS if it["relay"] else 0) for it in group) + int(n_strokes) * STROKE_STEPS + HOME_STEPS


def _rest(later):
    if not later:
        return 0
    turns = max(sum(it["arm"] == a for it in later) for a in ARMS)
    return len(later) * (PREP_STEPS + RELAY_STEPS) + turns * FEW * STROKE_STEPS


def _across(it):
    return it["nut"][0] if it["arm"] == "left" else -it["nut"][0]


def _park_low(run, arms=ARMS):
    cur = run.arms()
    low = [a for a in arms if cur is not None and float(cur[a]["tcp"]["xyz"][2]) < CARRY_Z + 0.05]
    run.phase = "up to wait"
    if len(low) == 2:
        if run.call("move_both", left={"xyz": PARK["left"][0], "rpy": PARK["left"][1]},
                    right={"xyz": PARK["right"][0], "rpy": PARK["right"][1]}, speed=FAST).get("ok"):
            return
    for a in low:
        run.move(a, PARK[a][0], PARK[a][1], FAST)


def _relay(run, it, things):
    a, o = it["arm"], _other(it["arm"])
    q = run.q()
    got = _pick_plan(o, q, it["nut"], it["yaw"]) if q is not None else None
    spot = _relay_spot(a, q, things, got[0]) if got is not None else None
    down = _pick_plan(o, q, spot, got[0], GRASP_Z + 0.001) if spot is not None else None
    if got is None or down is None:
        run.log.append({"phase": "relay", "note": "no grip by the other hand" if got is None else "no free spot"})
        return False
    if not (_pick(run, o, it["nut"], got[0], got[2]) and _set_down(run, o, spot, down[2])):
        return False
    _park_low(run, [o])
    it.update({"nut": spot, "yaw": got[0]})
    return True


def _prepare(run, it, top):
    a = it["arm"]
    q = run.q()
    got = _pick_plan(a, q, it["nut"], it["yaw"]) if q is not None else None
    if got is None:
        run.log.append({"phase": f"{a}: pick", "note": "no reachable grip"})
        return "blocked"
    return bool(_pick(run, a, it["nut"], got[0], got[2]) and _set_on(run, a, it["bolt"], top))


def _lift(run, arms):
    run.phase = "up off the nuts"
    t = {"xyz": [0.0, 0.0, 0.05], "relative": True, "path": "line"}
    if len(arms) == 2:
        run.call("move_both", left=dict(t), right=dict(t), speed=FAST)
    else:
        run.move(arms[0], [0.0, 0.0, 0.05], None, FAST, line=True, relative=True)


def _home(run):
    run.phase = "home"
    run.grip(list(ARMS), 1.0)
    run.call("home")


def _res(v):
    if isinstance(v, dict):
        return v["result"] if isinstance(v.get("result"), dict) else v
    return None


def _xy(v, rough=False):
    r = _res(v)
    c = (r.get("center_xyz") or (r.get("approx_xy") if rough else None)) if r is not None else v
    try:
        return [float(c[0]), float(c[1])]
    except (TypeError, ValueError, IndexError):
        return None


def _top(v):
    r = _res(v)
    try:
        return float(r["top_z"]) if r is not None else float(v[2])
    except (TypeError, ValueError, IndexError, KeyError):
        return None


def _fail(code, message):
    return {"ok": False, "result": {}, "error": {"code": code, "message": message}}


def _reply(run, ok, code, message, top, items, finished):
    return {"ok": ok, "result": {"bolt_top_z": None if top is None else round(float(top), 4),
                                 "pairs": [{k: it[k] for k in ("name", "arm", "relay", "state", "strokes")} for it in items],
                                 "done": list(finished), "log": run.log[-12:], "steps_left": run.last.get("steps_left")},
            "error": None if ok else {"code": code, "message": message}}
