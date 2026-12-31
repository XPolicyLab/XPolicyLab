import math

import numpy as np

from robo import kinematics as kin

from tools.play_tic_tac_toe._common import (ABOVE, CARRY, DOWN, EMPTY, EMPTY_GAP, HELD, LOOKS, LOW_Z, RELEASE, RING_TEXT,
                                            SLIP, TILTS, TIP, TIP_CLEAR, TURNS, UP, _code, _ended, _head_pixel, _on_board,
                                            _plan, _res, _reply, _ring, _rpy, _status)

REPLACE = 0.012
_HOME = 0.02


def _grip_z(ring, tilt):
    return max(LOW_Z + 0.001, ring["bottom_z"] + TIP * math.cos(math.radians(tilt)) + TIP_CLEAR)


def _legs(ring, cell, board, tilt, rpy, start):
    rx, ry = ring["xy"]
    zg = _grip_z(ring, tilt)
    hang = zg - ring["bottom_z"]
    zc = board["top_z"] + CARRY + hang
    zr = board["top_z"] + RELEASE + hang
    held = float(np.clip(0.5 * (ring["width"] or 0.0), 0.0, kin.FINGER_MAX))
    op = kin.FINGER_MAX
    cx, cy = cell
    return [("above", [rx, ry, max(zg, ring["top_z"]) + ABOVE], rpy, EMPTY, False, op),
            ("down", [rx, ry, zg], rpy, DOWN, True, op),
            ("lift", [rx, ry, zc], rpy, HELD, True, held),
            ("carry", [cx, cy, zc], rpy, HELD, True, held),
            ("lower", [cx, cy, zr], rpy, DOWN, True, held),
            ("up", [cx, cy, zr + UP], rpy, EMPTY, True, op),
            ("back", start["xyz"], start["rpy"], EMPTY, False, op)], zg, zr


def _plan_legs(arm, q, q_other, legs):
    steps, lines = 0, []
    for name, xyz, rpy, speed, line, finger in legs:
        r = _plan(arm, q, q_other, xyz, rpy, speed, line, finger)
        if r is None and name == "carry":
            line = False
            r = _plan(arm, q, q_other, xyz, rpy, speed, False, finger)
        if r is None:
            return None
        q, n = r
        steps += n
        lines.append(line)
    return steps, lines


def _gap(robo, arm):
    a, _ = _status(robo)
    return None if a is None else float(a[arm].get("gap") or 0.0)


def _measured_ring(robo, xy, z):
    h = _head_pixel(xy[0], xy[1], z)
    loc = _res(robo.locate(RING_TEXT, **({"hint": h} if h else {}))) or {}
    if not loc.get("ok") or loc.get("center_xyz") is None:
        return None
    if (loc.get("quality") or {}).get("height_source") != "measured":
        return None
    return _ring(loc)


def _find_again(robo, arm, near, survey):
    xyz, rpy = LOOKS[arm]
    robo.move(arm, xyz=xyz, rpy=rpy, speed=EMPTY)
    loc = _res(robo.locate(RING_TEXT)) or {}
    board = survey["board"]
    known = [g["xy"] for g in survey.get("rings") or []] + [board["cells"][c] for c in survey.get("taken") or []]
    best = None
    for cand in loc.get("candidates") or []:
        xy, uv = cand.get("table_xy"), cand.get("uv")
        if not xy or not uv or any(math.dist(xy, k) < 0.02 for k in known):
            continue
        d = math.dist(xy, near)
        if best is None or d < best[0]:
            best = (d, uv)
    if best is None:
        return None
    t = _res(robo.locate(RING_TEXT, hint=[int(v) for v in best[1]])) or {}
    if not t.get("ok") or t.get("center_xyz") is None or (t.get("quality") or {}).get("height_source") != "measured":
        return None
    m = _ring(t)
    return m if _on_board(m["xy"], board, 0.2) else None


def place_ring(robo, survey, cell=None, arm=None):
    """Take a ring from the table and set it flat on one cell, then bring the hand back to its start pose. ~65-90 steps.

    survey: survey_board's result (this call takes its ring out of survey["rings"] and adds the cell to
    survey["taken"]). cell: 0-8, row by row from the row nearest you, left to right (as survey["board"]["cells"]);
    None: the empty cell the planner reaches cheapest, nearest row first. arm: "left", "right" or None (either).
    Never call it again before wait_opponent has seen the opponent's piece: one ring per turn. When it fails, call it
    again (it measures the ring again itself); do not write ring dicts or grasps of your own.

    Before anything moves, robo's planner checks the whole chain for both hands, the two rings nearest each hand and
    the hand tipped 30 or 45 degrees, turned 0 or 30: over the ring, down until the fingertips nearly touch what the
    ring rests on, close, up to the carry height (the ring's bottom 5 cm above the board top, over every piece on
    it; do not lower it), straight over the cell's centre, down until the ring nearly rests on the board, open,
    straight up, back to the start pose (the pose survey_board recorded). It runs the cheapest: empty-handed at speed
    2, holding the ring at 1 (faster carries let it slip). The finger gap is checked after closing, after the lift
    (a ring slipping in the fingers is set back down and taken again with the other tilt) and after the carry.
    Only when the ring may have shifted in the fingers is it located after letting go, and only a two-view reading
    farther than 12 mm from the cell's centre makes it pick the ring up and set it down once more. A ring missed or
    dropped on the way is located again from above (two views) and the placement done once more. A hand that is not
    at its start (the left one after survey_board) is brought back.

    Returns result: steps, arm, cell, ring (the ring taken), tilt, slipped (True when the gap closed while holding),
    offset_m (the ring's two-view distance from the cell's centre when it was checked, else None), replaced, retried
    (how many times the placement was started again), taken, rings_left, episode_ended (True when the episode
    ended, e.g. on the last ring: the game is complete). ok False with error: bad_args, no_ring (no ring left off
    the board), no_plan (no chain the planner accepts: nothing moved), missed or dropped (twice, or the ring not
    found again: robo.obs(), find it, locate it from above with a wrist camera, put it into survey["rings"] only as
    that locate result read by the tool's helpers, and call place_ring again), move_failed (a planned move was
    refused: see leg).
    """
    board = (survey or {}).get("board")
    if not board or "start" not in survey or arm not in (None, "left", "right"):
        return {"ok": False, "result": {}, "error": {"code": "bad_args",
                                                     "message": "pass survey_board's result; arm 'left', 'right' or None"}}
    taken = survey.setdefault("taken", [])
    if cell is not None and (not isinstance(cell, int) or not 0 <= cell <= 8 or cell in taken):
        return {"ok": False, "result": {}, "error": {"code": "bad_args", "message": f"cell {cell} is not an empty cell"}}
    rings = survey.get("rings") or []
    if not rings:
        return {"ok": False, "result": {}, "error": {"code": "no_ring", "message": "no ring left off the board"}}
    arms, st = _status(robo)
    if arms is None:
        return {"ok": False, "result": {}, "error": {"code": "status_failed", "message": "robo.status() failed"}}
    start_left = st.get("steps_left")
    start = survey["start"]
    out = {"offset_m": None, "replaced": False, "slipped": False, "retried": 0, "episode_ended": False}

    def done(reply, **more):
        out.update(more, taken=list(taken), rings_left=len(rings))
        return _reply(True, start_left, reply, **out)

    def fail(reply, code, message, **more):
        out.update(more)
        return _reply(False, start_left, reply, code, message, taken=list(taken), rings_left=len(rings), **out)

    skip_tilts, only_ring, chosen_cell = set(), None, cell
    reply = st
    for attempt in range(3):
        arms, _ = _status(robo)
        q = {a: np.asarray(arms[a]["joints"], float) for a in ("left", "right")}

        def away(a):
            return math.dist(arms[a]["tcp"]["xyz"], start[a]["xyz"]) > _HOME

        if chosen_cell is None:
            empty = [c for c in range(9) if c not in taken]
            cells = sorted(empty, key=lambda c: (c // 3, abs(c % 3 - 1)))[:3]
        else:
            cells = [chosen_cell]
        best = None
        for a in ([arm] if arm else ["left", "right"]):
            o = "right" if a == "left" else "left"
            extra, q_o = 0, q[o]
            if away(o) and arms[o].get("gripper", 1.0) >= 0.9:
                r = _plan(o, q[o], q[a], start[o]["xyz"], start[o]["rpy"], EMPTY)
                if r is None:
                    continue
                q_o, extra = r
            near = [only_ring] if only_ring else sorted(
                rings, key=lambda g: g["xy"][0] if a == "left" else -g["xy"][0])[:2]
            for c in cells:
                for g in near:
                    for tilt in [t for t in TILTS if t not in skip_tilts] or list(TILTS):
                        for turn in TURNS:
                            rpy = _rpy(tilt, turn, a)
                            legs, zg, zr = _legs(g, board["cells"][c], board, tilt, rpy, start[a])
                            p = _plan_legs(a, q[a], q_o, legs)
                            if p is None:
                                continue
                            cost = p[0] + extra
                            if best is None or cost < best[0]:
                                best = (cost, a, c, g, tilt, rpy, legs, p[1], zg, zr, extra > 0)
        if best is None:
            return fail(reply, "no_plan", "no chain the planner accepts for "
                        + (f"cell {chosen_cell}" if chosen_cell is not None else "the nearest empty cells")
                        + "; nothing moved")
        cost, a, c, g, tilt, rpy, legs, lines, zg, zr, other_back = best
        o = "right" if a == "left" else "left"
        out.update(arm=a, cell=c, ring=g, tilt=tilt, planned_steps=cost)

        def move(i, line=None):
            name, xyz, rpy_, speed, ln, _ = legs[i]
            return robo.move(a, xyz=[round(float(v), 4) for v in xyz], rpy=rpy_, speed=speed,
                             path="line" if (lines[i] if line is None else line) else "auto")

        if other_back:
            reply = robo.move(o, xyz=start[o]["xyz"], rpy=start[o]["rpy"], speed=EMPTY)
            if not reply.get("ok"):
                return fail(reply, "move_failed", f"the {o} hand could not go back first: {_code(reply)}", leg="other_back")
        if (arms[a].get("gripper") or 0.0) < 0.9:
            robo.gripper(a, 1)
        for i in (0, 1):
            reply = move(i)
            if not reply.get("ok"):
                return fail(reply, "move_failed", f"{legs[i][0]} refused: {_code(reply)}", leg=legs[i][0])
        robo.gripper(a, 0)
        g0 = _gap(robo, a)
        if g0 is None or g0 < EMPTY_GAP:
            robo.gripper(a, 1)
            reply = move(0, line=True)
            if g in rings:
                rings.remove(g)
            m = _find_again(robo, a, g["xy"], survey)
            out["retried"] += 1
            if m is None or attempt == 2:
                return fail(reply, "missed", "the fingers closed on nothing and the ring was not measured again")
            rings.append(m)
            only_ring, chosen_cell = m, c
            continue
        rings.remove(g) if g in rings else None
        reply = move(2)
        g1 = _gap(robo, a)
        if reply.get("ok") and g1 is not None and g1 >= EMPTY_GAP and g0 - g1 > SLIP:
            move(1)
            robo.gripper(a, 1)
            reply = move(0, line=True)
            rings.append(g)
            skip_tilts.add(tilt)
            only_ring, chosen_cell = g, c
            out["retried"] += 1
            continue
        if not reply.get("ok") and g1 is not None and g1 >= EMPTY_GAP:
            return fail(reply, "move_failed", f"lift refused: {_code(reply)}; the ring is held", leg="lift")
        lost = g1 is None or g1 < EMPTY_GAP
        if not lost:
            for i in (3, 4):
                reply = move(i)
                if not reply.get("ok"):
                    return fail(reply, "move_failed", f"{legs[i][0]} refused: {_code(reply)}; the ring is held",
                                leg=legs[i][0])
            g2 = _gap(robo, a)
            lost = g2 is None or g2 < EMPTY_GAP
            out["slipped"] = bool(not lost and g0 - g2 > SLIP)
        if lost:
            robo.gripper(a, 1)
            now, _ = _status(robo)
            here = now[a]["tcp"]["xyz"] if now else g["xy"] + [0.0]
            m = _find_again(robo, a, here[:2], survey)
            out["retried"] += 1
            if m is None or attempt == 2:
                return fail(reply, "dropped", "the ring fell on the way and was not measured again: look where it lies")
            rings.append(m)
            only_ring, chosen_cell = m, c
            continue
        reply = robo.gripper(a, 1)
        taken.append(c)
        if _ended(reply):
            return done(reply, episode_ended=True)
        reply = move(5)
        if _ended(reply):
            return done(reply, episode_ended=True)
        if out["slipped"]:
            cx, cy = board["cells"][c]
            m = _measured_ring(robo, [cx, cy], board["top_z"] + 0.005)
            if m is not None:
                off = math.hypot(m["xy"][0] - cx, m["xy"][1] - cy)
                out["offset_m"] = round(off, 4)
                if REPLACE < off <= 0.05:
                    zb = _grip_z(m, tilt)
                    ok = True
                    for xyz, speed in (([m["xy"][0], m["xy"][1], zr + UP], EMPTY), ([m["xy"][0], m["xy"][1], zb], DOWN)):
                        ok = ok and robo.move(a, xyz=[round(float(v), 4) for v in xyz], rpy=rpy, speed=speed,
                                              path="line").get("ok")
                    if ok:
                        robo.gripper(a, 0)
                        gg = _gap(robo, a)
                        ok = gg is not None and gg >= EMPTY_GAP
                    if ok:
                        for xyz in ([m["xy"][0], m["xy"][1], zr + 0.01], [cx, cy, zr]):
                            ok = ok and robo.move(a, xyz=[round(float(v), 4) for v in xyz], rpy=rpy, speed=HELD,
                                                  path="line").get("ok")
                    reply = robo.gripper(a, 1)
                    if _ended(reply):
                        return done(reply, episode_ended=True, replaced=True)
                    robo.move(a, xyz=[cx, cy, zr + UP], rpy=rpy, speed=EMPTY, path="line")
                    out["replaced"] = bool(ok)
        reply = move(6)
        if _ended(reply):
            return done(reply, episode_ended=True)
        if not reply.get("ok"):
            return fail(reply, "move_failed", f"back to the start pose refused: {_code(reply)}; call robo.home()",
                        leg="back")
        return done(reply)
    return fail(reply, "dropped", "the ring could not be placed in three tries")
