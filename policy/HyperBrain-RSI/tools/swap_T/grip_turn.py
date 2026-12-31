import math

_LIMIT = math.degrees(3.1)
_MARGIN = 3.0
_BASE = {"left": (-0.30, -0.45), "right": (0.30, -0.45)}


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def _bearing(arm, x, y):
    bx, by = _BASE[arm]
    return math.degrees(math.atan2(x - bx, y - by))


def grip_turn(robo, arm, bar_yaw, turn, stops, prefer=None, state=None):
    """Pick the grip yaw, the turn and where to make it, for carrying a flat object to a new heading.

    A two-finger grip closing along an object's bar holds it the same way at the bar's yaw and at
    that yaw + 180, and a turn of t degrees can also be made as t - 360 (or t + 360). Only some of
    these keep the wrist joint inside its range from the grip to the release, and the range also
    depends on where the arm is: the same yaw needs a different wrist angle on the far side of the
    table. With a bad choice the move refuses (path "line": no_line) or swings the wrist the long
    way round (path "auto": 60-120 steps for one move). This picks the shortest turn that fits and
    of those the one that turns the wrist least; no robot motion, no steps.

    robo: the robo client (its status() gives the arm's joints; call it while that gripper points
    straight down, rpy [0, 0, yaw], e.g. above the object), or None with state given.
    arm: "left" or "right". bar_yaw: locate's yaw_deg of the object (either of its two values).
    turn: degrees the object must turn about the vertical (counter-clockwise positive), any form.
    stops: the [x, y] points the TCP goes through with the object in hand, in order: the grip
    point first, the release point last. The turn is made on one leg, while moving from one stop
    to the next; give a point twice for a turn in place there (e.g. [grip, park, park, release]).
    prefer: leg numbers to try first, in order (e.g. [1, 0, 2]); by default the earliest leg.
    state: that arm's entry of robo.status()["result"]["arms"], instead of asking robo.

    Returns {"ok", "grip_yaw", "turn", "release_yaw", "turn_leg", "wrist_deg", "note"}.
    turn_leg i: make the turn while moving from stops[i] to stops[i + 1] (that move's rpy is
    [0, 0, release_yaw]); hold grip_yaw before and release_yaw after. grip_yaw and release_yaw are
    in -180..180; |turn| > 180 only when no shorter turn fits: then make that leg in two moves,
    the first to [0, 0, mid_yaw] (also returned), since an absolute rpy turns the short way.
    wrist_deg: the lowest and highest wrist angle on the route. ok False: no choice keeps the
    wrist inside its range; the values are the least bad one.
    """
    if arm not in _BASE:
        return {"ok": False, "note": "arm must be 'left' or 'right'"}
    try:
        if state is None:
            state = robo.status()["result"]["arms"][arm]
        x0, y0 = (float(v) for v in state["tcp"]["xyz"][:2])
        yaw0 = float(state["tcp"]["rpy"][2])
        wrist0 = math.degrees(float(state["joints"][5]))
        pts = [(float(p[0]), float(p[1])) for p in stops]
        bar, t0 = float(bar_yaw), _wrap(float(turn))
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return {"ok": False, "note": "needs robo (or state with tcp xyz, tcp rpy and joints) and stops as a list of [x, y]"}
    if len(pts) < 2:
        return {"ok": False, "note": "stops needs at least the grip point and the release point"}
    b0 = _bearing(arm, x0, y0)
    rank = {leg: i for i, leg in enumerate(prefer or [])}

    def wrist(x, y, yaw):
        return wrist0 - (yaw - yaw0) - (_bearing(arm, x, y) - b0)

    options = []
    for g in (bar, bar + 180.0):
        g_u = yaw0 + _wrap(g - yaw0)
        for t in (t0, t0 - math.copysign(360.0, t0) if t0 else 360.0):
            for leg in range(len(pts) - 1):
                seen = [wrist0] + [wrist(x, y, g_u if i <= leg else g_u + t) for i, (x, y) in enumerate(pts)]
                worst = max(abs(w) for w in seen)
                cost = abs(seen[1] - wrist0) + abs(t) + abs(seen[-1])
                options.append((worst, abs(t), rank.get(leg, len(rank) + leg), cost, leg, g_u, t, seen))
    for margin in (_MARGIN, 0.0):
        fit = [o for o in options if o[0] <= _LIMIT - margin]
        if fit:
            worst, _, _, cost, leg, g_u, t, seen = min(fit, key=lambda o: o[1:4])
            ok, note = True, "" if margin else "fits only without the usual margin"
            break
    else:
        worst, _, _, cost, leg, g_u, t, seen = min(options, key=lambda o: o[0])
        ok, note = False, "no grip and turn keep the wrist inside its range on this route; add a stop nearer the release point"
    out = {"ok": ok, "grip_yaw": round(_wrap(g_u), 1), "turn": round(t, 1), "release_yaw": round(_wrap(g_u + t), 1),
           "turn_leg": leg, "wrist_deg": [round(min(seen), 1), round(max(seen), 1)], "note": note}
    if abs(t) > 180:
        out["mid_yaw"] = round(_wrap(g_u + t / 2), 1)
    return out
