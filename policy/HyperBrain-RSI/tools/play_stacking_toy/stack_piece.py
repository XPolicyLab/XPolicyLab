import math

import numpy as np

from robo import kinematics as kin

from . import _see
from ._common import (CARRY_Z, CLEAR, EMPTY, EMPTY_GAP, GRIP_DEPTH, HELD, HOVERS, LOWER, OPEN_ALONG, PARK, RESERVE,
                      RETRY_LIFT, TABLE_MIN_Z, _arms, _chain, _code, _cost, _fail, _finger, _grasp_yaws, _nudges,
                      _piece, _plan, _res, _star_tries, _steps_left, _to_grip, _to_world, _wrap)

LOOK_UP = 0.06
LOOK_BACK = 0.05
SEAT_XY = 0.08
RELAY_OUT = (-0.11, 0.11, -0.15)
RELAY_ALONG = (0.0, -0.05, 0.05, -0.10, 0.10)
RELAY_ROOM = 0.07
STEP_GUESS = {"piece": 85, "star": 110, "relay": 90}


def _other(arm):
    return "right" if arm == "left" else "left"


def _q(arms, arm):
    return np.asarray(arms[arm]["joints"], float)


def _legs_pick(p, g, grip_z, hover):
    return [([p["x"], p["y"], hover], [0.0, 0.0, g], EMPTY, False, kin.FINGER_MAX),
            ([p["x"], p["y"], grip_z], [0.0, 0.0, g], EMPTY, True, kin.FINGER_MAX)]


def _pick(arm, q, q_other, p, g, grip_z):
    for hover in HOVERS:
        plan = _chain(arm, q, q_other, _legs_pick(p, g, grip_z, hover))
        if plan is not None:
            return plan, hover
    return None, None


def _look(arm, x, y):
    return [x + (-LOOK_BACK if arm == "left" else LOOK_BACK), y, CARRY_Z + LOOK_UP]


def _legs_place(arm, p, g, ry, fin, xy, release_z, hover):
    return [([p["x"], p["y"], hover], [0.0, 0.0, g], HELD, True, fin),
            ([xy[0], xy[1], CARRY_Z], [0.0, 0.0, ry], HELD, False, fin),
            ([xy[0], xy[1], release_z], [0.0, 0.0, ry], LOWER, True, fin),
            (_look(arm, xy[0], xy[1]), [0.0, 0.0, ry], EMPTY, True, kin.FINGER_MAX)]


def _release_yaws(g, release_yaw):
    across = sorted((_wrap(release_yaw), _wrap(release_yaw + 180.0)), key=lambda a: abs(_wrap(a - g)))
    along = sorted((_wrap(release_yaw + 90.0), _wrap(release_yaw - 90.0)), key=lambda a: abs(_wrap(a - g)))
    return [(a, 1.0) for a in across] + [(a, OPEN_ALONG) for a in along]


def _best(arms, cands, p, shape, grip_z, xy, release_z, release_yaw):
    fin = _finger(p["length"])
    best = None
    for arm in cands:
        o = _other(arm)
        starts = [(None, _q(arms, o), 0)]
        park = _plan(o, _q(arms, o), _q(arms, arm), list(PARK[o]) + [CARRY_Z], None, EMPTY)
        if park is not None:
            starts.append(("park", park[0], park[1]))
        for park_mode, q_o, park_steps in starts:
            found = None
            for g in _grasp_yaws(p, shape, release_yaw):
                pick, hover = _pick(arm, _q(arms, arm), q_o, p, g, grip_z)
                if pick is None:
                    continue
                for ry, opening in _release_yaws(g, release_yaw):
                    place = _chain(arm, pick[0], q_o, _legs_place(arm, p, g, ry, fin, xy, release_z, hover))
                    if place is None:
                        continue
                    cost = park_steps + _cost(pick[1] + place[1], pick[2] + place[2], 2)
                    if found is None or cost < found["cost"]:
                        found = {"arm": arm, "park": park_mode, "g": g, "ry": ry, "opening": opening, "cost": cost,
                                 "hover": hover}
            if found is not None:
                if best is None or found["cost"] < best["cost"]:
                    best = found
                break
    return best


def _verify(robo, text, peg, top_expected, p):
    if not text:
        return None, None
    hint = _see._head_pixel(peg[0], peg[1], top_expected)
    r = robo.locate(text, hint=hint) if hint else robo.locate(text)
    res = r.get("result") or {}
    if not res.get("ok") or (res.get("quality") or {}).get("height_source") != "measured":
        return None, res if res.get("ok") else None
    c = res["center_xyz"]
    off = math.hypot(c[0] - peg[0], c[1] - peg[1])
    high = float(res["top_z"]) - top_expected
    narrow = min(float(v) for v in (res.get("length_m"), res.get("width_m"), p["length"]) if v)
    ok = off <= max(SEAT_XY * max(p["length"], 1e-3), 0.3 * narrow) and high <= 0.75 * p["thick"]
    return ok, dict(res, off_peg_mm=round(off * 1000, 1), high_mm=round(high * 1000, 1))


def _grasp(robo, arm, p, g, shape, start_left, hover=CARRY_Z):
    r = robo.move(arm, xyz=[p["x"], p["y"], hover], rpy=[0.0, 0.0, g], speed=EMPTY)
    if not r.get("ok"):
        return None, None, _fail(_code(r) or "move_failed", "cannot get above the piece", start_left, r,
                                 holding=False)
    colour = _see._piece_colour(robo, arm, p["x"], p["y"], p["top"], p["length"]) if shape == "star" else None
    grip_z = max(p["top"] - GRIP_DEPTH, TABLE_MIN_Z)
    r = robo.move(arm, xyz=[p["x"], p["y"], grip_z], rpy=[0.0, 0.0, g], speed=EMPTY, path="line")
    if not r.get("ok"):
        return None, None, _fail(_code(r) or "move_failed", "cannot go down to the piece", start_left, r,
                                 holding=False)
    robo.gripper(arm, 0.0)
    gap = (_arms(robo).get(arm) or {}).get("gap")
    r = robo.move(arm, xyz=[p["x"], p["y"], hover], speed=HELD, path="line")
    if gap is not None and gap < EMPTY_GAP:
        robo.gripper(arm, 1.0)
        return None, None, _fail("empty", "the fingers closed on nothing; locate the piece again and call again",
                                 start_left, r, holding=False, gap=gap)
    if not r.get("ok"):
        return None, None, _fail(_code(r) or "move_failed", "cannot lift the piece", start_left, r, holding=True,
                                 gap=gap)
    return gap, colour, None


LOOK_TURN = 30.0


def _offsets(robo, arm, p, shape, g, gap, colour):
    if shape != "star":
        return _nudges((0.0, 0.0), p["length"])[:3], "centred"
    seen = _see._held_offset(robo, arm, colour, GRIP_DEPTH, p["length"])
    if seen is not None:
        return _nudges(_to_grip(seen["offset"], g), p["length"])[:5], "seen"
    t = (_arms(robo).get(arm) or {}).get("tcp") or {}
    if t.get("xyz"):
        g2 = _wrap(g + LOOK_TURN)
        r = robo.move(arm, xyz=[float(v) for v in t["xyz"]], rpy=[0.0, 0.0, g2], speed=HELD)
        if r.get("ok"):
            seen = _see._held_offset(robo, arm, colour, GRIP_DEPTH, p["length"])
            if seen is not None:
                return _nudges(_to_grip(seen["offset"], g2), p["length"]), "seen"
    return _star_tries(gap, p["length"]), "guessed"


def _lower(robo, arm, peg, release_z, ry, opening, thick, offsets):
    tried, tcp, reply = [], None, {}
    for i, off in enumerate(offsets):
        dx, dy = _to_world(off, ry)
        x, y = peg[0] - dx, peg[1] - dy
        if i == 0:
            reply = robo.move(arm, xyz=[x, y, CARRY_Z], rpy=[0.0, 0.0, ry], speed=HELD)
        else:
            reply = robo.move(arm, xyz=[x, y, release_z + RETRY_LIFT + thick], rpy=[0.0, 0.0, ry], speed=HELD,
                              path="line")
        if not reply.get("ok"):
            return False, reply, {"tried": tried, "stage": "carry"}
        reply = robo.move(arm, xyz=[x, y, release_z], rpy=[0.0, 0.0, ry], speed=LOWER, path="line")
        tcp = ((reply.get("result") or {}).get("tcp") or {}).get("xyz")
        tried.append([round(off[0] * 1000, 1), round(off[1] * 1000, 1)])
        if not reply.get("ok"):
            return False, reply, {"tried": tried, "stage": "lower", "release_tcp": tcp}
        if tcp and tcp[2] - release_z <= 2 * thick / 3:
            robo.gripper(arm, opening)
            up = robo.move(arm, xyz=_look(arm, x, y), speed=EMPTY, path="line")
            return True, up, {"tried": tried, "release_tcp": [round(v, 4) for v in tcp], "release_yaw": round(ry, 1)}
        robo.move(arm, xyz=[x, y, release_z + RETRY_LIFT + thick], rpy=[0.0, 0.0, ry], speed=HELD, path="line")
    return False, reply, {"tried": tried, "stage": "blocked", "release_tcp": tcp, "release_yaw": round(ry, 1)}


def _relay_spots(pegs, others):
    a, b = np.asarray(pegs[0], float), np.asarray(pegs[3], float)
    mid = (a + b) / 2
    u = (b - a) / max(np.linalg.norm(b - a), 1e-6)
    n = np.array([-u[1], u[0]])
    if n[1] > 0:
        n = -n
    out = []
    for s in RELAY_OUT:
        for t in RELAY_ALONG:
            xy = mid + s * n + t * u
            if all(math.hypot(xy[0] - o[0], xy[1] - o[1]) >= RELAY_ROOM for o in others):
                out.append([float(xy[0]), float(xy[1])])
    return out


def _set_down(robo, arm, p, grip_z, pegs_r, others):
    arms = _arms(robo)
    fin = _finger(p["length"])
    for spot in _relay_spots(pegs_r["pegs"], others):
        legs = [([spot[0], spot[1], CARRY_Z], None, HELD, False, fin),
                ([spot[0], spot[1], grip_z + CLEAR], None, LOWER, True, fin)]
        if _chain(arm, _q(arms, arm), _q(arms, _other(arm)), legs) is None:
            continue
        r = robo.move(arm, xyz=[spot[0], spot[1], CARRY_Z], speed=HELD)
        if r.get("ok"):
            r = robo.move(arm, xyz=[spot[0], spot[1], grip_z + CLEAR], speed=LOWER, path="line")
        if not r.get("ok"):
            return None
        robo.gripper(arm, 1.0)
        robo.move(arm, xyz=[spot[0], spot[1], CARRY_Z], speed=EMPTY, path="line")
        return spot
    return None


def _relay(robo, arms, p, shape, grip_z, pegs_r, k, xy, release_z, release_yaw, others, start_left):
    fin = _finger(p["length"])
    best = None
    spots = _relay_spots(pegs_r["pegs"], others)
    for giver in ("left", "right"):
        taker = _other(giver)
        starts = [(None, _q(arms, taker), 0)]
        park = _plan(taker, _q(arms, taker), _q(arms, giver), list(PARK[taker]) + [CARRY_Z], None, EMPTY)
        if park is not None:
            starts.append(("park", park[0], park[1]))
        for park_mode, q_t, park_steps in starts:
            for g in _grasp_yaws(p, shape, release_yaw):
                pick, hover = _pick(giver, _q(arms, giver), q_t, p, g, grip_z)
                if pick is None:
                    continue
                for spot in spots:
                    put = _chain(giver, pick[0], q_t,
                                 [([p["x"], p["y"], hover], [0.0, 0.0, g], HELD, True, fin),
                                  ([spot[0], spot[1], CARRY_Z], [0.0, 0.0, g], HELD, False, fin),
                                  ([spot[0], spot[1], grip_z + CLEAR], [0.0, 0.0, g], LOWER, True, fin),
                                  (list(PARK[giver]) + [CARRY_Z], None, EMPTY, False, kin.FINGER_MAX)])
                    if put is None:
                        continue
                    moved = dict(p, x=spot[0], y=spot[1])
                    take = _best({giver: {"joints": put[0]}, taker: {"joints": q_t}}, (taker,), moved, shape,
                                 grip_z, xy, release_z, release_yaw)
                    if take is None:
                        continue
                    best = (park_steps + _cost(pick[1] + put[1], pick[2] + put[2], 2) + take["cost"], giver, g, spot,
                            park_mode, hover)
                    break
                if best is not None:
                    break
            if best is not None:
                break
        if best is not None:
            break
    if best is None:
        return None, None, _fail("unreachable", "no hand can take this piece to its peg, not even through a relay "
                                 "spot; leave it for last", start_left, {"steps_left": start_left}, holding=False)
    _, giver, g, spot, park_mode, hover = best
    if park_mode:
        robo.move(_other(giver), xyz=list(PARK[_other(giver)]) + [CARRY_Z], speed=EMPTY)
    gap, colour, err = _grasp(robo, giver, p, g, shape, start_left, hover)
    if err:
        return None, None, err
    off = (0.0, 0.0)
    if shape == "star":
        seen = _see._held_offset(robo, giver, colour, GRIP_DEPTH, p["length"])
        off = seen["offset"] if seen else (0.0, 0.0)
    r = robo.move(giver, xyz=[spot[0], spot[1], CARRY_Z], rpy=[0.0, 0.0, g], speed=HELD)
    if r.get("ok"):
        r = robo.move(giver, xyz=[spot[0], spot[1], grip_z + CLEAR], rpy=[0.0, 0.0, g], speed=LOWER, path="line")
    if not r.get("ok"):
        return None, None, _fail(_code(r) or "move_failed", "cannot set it down at the relay spot", start_left, r,
                                 holding=True, gap=gap)
    robo.gripper(giver, 1.0)
    robo.move(giver, xyz=[spot[0], spot[1], CARRY_Z], speed=EMPTY, path="line")
    robo.move(giver, xyz=list(PARK[giver]) + [CARRY_Z], speed=EMPTY)
    return dict(p, x=spot[0] + off[0], y=spot[1] + off[1], relayed=spot), _other(giver), None


def stack_piece(robo, piece, pegs, k, n_below, shape, text=None, arm=None, others=None):
    """Put one piece lying on the table onto peg k with one hand, and check it went down over the peg.

    The whole chain (above the piece, down, close, up, across to over the peg with the fingers closing across
    the row of pegs, down onto the stack, open, up) is planned for both hands, every grasp direction and both
    release directions before anything moves, and the cheapest is run: empty hand at speed 2, holding 1.5, the
    last way down at 1. When the other hand is in the way it first goes back over its own start pose. A star
    does not sit centred in the fingers: after the lift the wrist camera finds its hole and the star is lowered
    by that point over the peg (when the hole is not seen, its likely places are tried in turn). When the
    lowering stops on the peg's tip, it backs up and tries small shifts. After letting go the hand rises a
    little and the piece is located from two cameras: seated only when it lies on the peg at its layer.
    When no hand can do the whole chain, the hand that can pick it sets it down at a relay spot in front of or
    behind the base and the other hand takes it from there. About 75-90 steps (a relay about 150).

    piece: the piece's locate result (two views, or height= from a measured piece of the same shape).
    pegs: measure_pegs(robo)["result"]. k: the peg, 0 = leftmost .. 3 = rightmost. n_below: how many pieces
    that peg holds already (seated ones). shape: "disc", "square", "rectangle" or "star". text: the words that
    found the piece with locate (used to check it after letting go; without it the result is unchecked).
    arm: "left"/"right" to force a hand (default: the cheaper). others: locate results (or [x, y]) of the
    pieces still on the table, kept clear of when a relay spot is chosen.

    Returns {"ok", "result": {"seated", "arm", "grasp_yaw", "gap", "centre" (seen / guessed / centred),
    "tried", "release_tcp", "check" (the fresh locate of the piece), "relayed", "steps"}, "error",
    "steps_left"}. ok False with error code: "not_seated" (let go, but the check finds it off the peg or high:
    result.check is its new locate result; call stack_piece again with it), "empty" (closed on nothing; the hand
    is up and open), "blocked" (every try stopped on the peg's tip; it is set down flat at result.set_down, in
    front of or behind the base: locate it there and put it again later; set_down None: still held),
    "unreachable" (no hand, not even through a relay spot), "no_budget" (not enough steps for this piece and
    the way home: go home now), "bad_input", or a move's code (result.holding says if it is still held).
    """
    try:
        p = _piece(piece)
        peg = [float(v) for v in pegs["pegs"][int(k)]]
        base_top = float(pegs["base_top_z"])
        release_yaw = float(pegs["release_yaw"])
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        return _fail("bad_input", f"pegs must be measure_pegs()['result'] and piece a locate result ({exc})")
    if p["thick"] <= 0:
        return _fail("bad_input", "the piece's height is not measured (top_z <= bottom_z); locate it from two cameras")
    others = [(_res(o)["center_xyz"][:2] if isinstance(_res(o), dict) else list(o)[:2]) for o in (others or [])]
    st = robo.status()
    start_left = _steps_left(st)
    arms = (st.get("result") or {}).get("arms") or {}
    grip_z = max(p["top"] - GRIP_DEPTH, TABLE_MIN_Z)
    release_z = base_top + int(n_below) * p["thick"] + (grip_z - p["bottom"]) + CLEAR
    top_expected = base_top + (int(n_below) + 1) * p["thick"]
    need = STEP_GUESS["star" if shape == "star" else "piece"] + RESERVE
    if start_left is not None and start_left < need:
        return _fail("no_budget", f"{start_left} steps left, this piece needs about {need - RESERVE} and the way "
                     f"home about {RESERVE}: open both grippers and go home now", start_left, st)

    cands = (arm,) if arm in ("left", "right") else ("left", "right")
    plan = _best(arms, cands, p, shape, grip_z, peg, release_z, release_yaw)
    relayed = None
    if plan is None:
        if start_left is not None and start_left < 2 * STEP_GUESS["relay"] + RESERVE:
            return _fail("no_budget", "a relay needs about 180 steps; go home now", start_left, st)
        moved, taker, err = _relay(robo, arms, p, shape, grip_z, pegs, k, peg, release_z, release_yaw, others,
                                   start_left)
        if err:
            return err
        relayed = moved.get("relayed")
        if text:
            hint = _see._head_pixel(moved["x"], moved["y"], p["top"])
            r = robo.locate(text, hint=hint) if hint else robo.locate(text)
            res = r.get("result") or {}
            if res.get("ok") and math.hypot(res["center_xyz"][0] - moved["x"], res["center_xyz"][1] - moved["y"]) < 0.04:
                moved = dict(_piece(res), relayed=relayed)
        p = moved
        grip_z = max(p["top"] - GRIP_DEPTH, TABLE_MIN_Z)
        release_z = base_top + int(n_below) * p["thick"] + (grip_z - p["bottom"]) + CLEAR
        arms = _arms(robo)
        plan = _best(arms, (taker,), p, shape, grip_z, peg, release_z, release_yaw)
        if plan is None:
            return _fail("unreachable", "set down at the relay spot, but the other hand cannot take it to the peg; "
                         "locate it there and call again", start_left, robo.status(), holding=False, relayed=relayed)

    arm = plan["arm"]
    if plan["park"]:
        robo.move(_other(arm), xyz=list(PARK[_other(arm)]) + [CARRY_Z], speed=EMPTY)
    if ((_arms(robo).get(arm) or {}).get("gripper") or 0.0) < 0.95:
        robo.gripper(arm, 1.0)
    gap, colour, err = _grasp(robo, arm, p, plan["g"], shape, start_left, plan["hover"])
    if err:
        err["result"]["relayed"] = relayed
        return err
    offsets, how = _offsets(robo, arm, p, shape, plan["g"], gap, colour)
    ok, reply, info = _lower(robo, arm, peg, release_z, plan["ry"], plan["opening"], p["thick"], offsets)
    if not ok:
        code = "blocked" if info.get("stage") == "blocked" else (_code(reply) or "move_failed")
        if code == "blocked":
            spot = _set_down(robo, arm, p, grip_z, pegs, others)
            msg = ("every try stopped on the peg's tip; " + (
                "it is set down flat at result.set_down: locate it there and put it again once the other pieces "
                "are done (a new grasp is measured anew)" if spot else
                "the hand still holds it above the peg: set it down flat away from the base and come back to it last"))
            st = robo.status()
            return _fail(code, msg, start_left, st, holding=spot is None, gap=gap, arm=arm, centre=how,
                         relayed=relayed, set_down=spot, **info)
        return _fail(code, "cannot carry or lower the piece onto the peg", start_left, reply, holding=True, gap=gap,
                     arm=arm, centre=how, relayed=relayed, **info)
    seated, check = _verify(robo, text, peg, top_expected, p)
    left = _steps_left(reply)
    result = {"seated": seated, "arm": arm, "grasp_yaw": round(plan["g"], 1), "gap": gap, "centre": how,
              "check": check, "relayed": relayed,
              "steps": (start_left - left) if start_left is not None and left is not None else None, **info}
    if seated is False:
        return {"ok": False, "result": result, "steps_left": left, "steps_used": reply.get("steps_used"),
                "error": {"code": "not_seated", "message": "let go, but it is off the peg or high; call stack_piece "
                          "again with result.check (its new locate result) and the same n_below"}}
    return {"ok": True, "error": None, "steps_left": left, "steps_used": reply.get("steps_used"), "result": result}
