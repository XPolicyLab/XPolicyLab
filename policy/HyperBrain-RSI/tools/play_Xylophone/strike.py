import numpy as np

from tools.play_Xylophone._xylo import (CLEAR, GAP_HELD, LOWER_CLEAR, PRESS, _candidates, _code, _ended, _fail,
                                        _m_per_px, _on_plane, _pixel, _res)

_HEAD_TEXTS = ("red mallet head", "mallet head")


def _status(robo, arm):
    st = robo.status()
    if not st.get("ok"):
        return None, st
    a = st["result"]["arms"][arm]
    return a, st


def _find_head(robo, z, pred_uv=None):
    for text in _HEAD_TEXTS:
        best = None
        for uv, (x0, y0, x1, y1), score in _candidates(robo.locate(text)):
            w, h = x1 - x0, y1 - y0
            if max(w, h) > 40 or min(w, h) < 0.5 * max(w, h):
                continue
            d = 0.0 if pred_uv is None else float(np.hypot(uv[0] - pred_uv[0], uv[1] - pred_uv[1]))
            if pred_uv is not None and d > 40:
                continue
            rank = (d, -score)
            if best is None or rank < best[0]:
                best = (rank, uv, min(w, h))
        if best:
            _, uv, diam_px = best
            return np.asarray(_on_plane(uv, z)[:2]), 0.5 * diam_px * _m_per_px(uv, z), [round(v, 1) for v in uv]
    return None


def strike(robo, arm, keys, first=0, last=7, rpy=None, clear=CLEAR, press=PRESS, tol=0.006, offset=None):
    """Strike keys first..last in order with the mallet held by `arm`, lifting the head far above the keys after each.

    Call it with the mallet held in `arm` (gripper pointing down, the head ahead of the hand), e.g. as
    grab_mallet() leaves it, passing its rpy and offset. rpy: the gripper orientation for all strikes,
    turned to slowly while lifting at the start (None keeps the current one); it sets where the head points.

    For each key: move the head (at clear height above the key tops) over the key, lower it at
    moderate speed until it rests on the key and the hand presses `press` m further (the mallet tips
    in the fingers), then find the head in the head image and compare it with the key's centre; if it
    is off by more than `tol` m across the key (or 2 cm along it) lift a little, shift by the error and
    lower again (at most twice). Then go diagonally up to clear height above the next key (a little lower
    where that is out of reach). The head's position relative to the hand is measured on every key and used
    for the next one. A strike counts when the head comes down onto the key; the lift to clear height is
    what the next strike needs. Before each key, and again on it, the gripper gap is checked: a dropped
    mallet stops it (mallet_dropped). Two keys in a row without the head seen stop it too (head_lost).

    arm: "left" or "right". keys: key_row()'s result (or its "keys": eight [x, y, top_z], key 0 first).
    first, last: key indices (0..7) of the first and last key to strike, in order. clear: height of the
    head above the key tops between strikes (m). offset: [dx, dy] of the head from the TCP as estimated
    (grab_mallet's): the head is looked for near there at the start and the measurement used when found;
    without it the head is looked for anywhere in the head image. About 15-25 steps per key.

    Returns {"ok", "result": {"struck": key indices lowered onto, in order, "next": the key to start
    from on a further call, "unsure": struck keys whose last check saw the head off the key or did not
    see the head (strike again from the first of them if the episode does not end), "checks": per key
    [index, error across m, error along m, corrections] (None: head not seen), "offset", "head_r",
    "episode_ended", "steps"}, "error"}. The episode ends by itself the moment the last key counts.
    ok False: error code bad_arguments, head_not_found (move the head into the head camera's view, or
    pass offset), mallet_dropped (the gap says the fingers hold nothing: pick the mallet up again and call
    with first=next), head_lost (the head was not seen on two keys in a row: result "next" is the key
    after them; look whether the mallet still sits in the fingers with the head ahead), unreachable /
    no_line / collision (a move was refused: result "next" is the key it stopped at; move the arm or turn
    the wrist and call again with first=next), episode_ended.
    """
    row = keys.get("result", keys) if isinstance(keys, dict) else {"keys": keys}
    try:
        P = np.asarray(row["keys"], float).reshape(8, 3)
        first, last = int(first), int(last)
    except (KeyError, TypeError, ValueError):
        return _fail("bad_arguments", "keys: key_row()'s result or eight [x, y, top_z]")
    if arm not in ("left", "right") or not 0 <= first <= last <= 7:
        return _fail("bad_arguments", "arm 'left' or 'right' and 0 <= first <= last <= 7")
    row_dir = (P[7, :2] - P[0, :2]) / max(np.linalg.norm(P[7, :2] - P[0, :2]), 1e-9)
    key_dir = np.array([-row_dir[1], row_dir[0]]) * (1 if row_dir[0] >= 0 else -1)
    top = float(P[:, 2].max())
    z_clear = top + clear

    a, st = _status(robo, arm)
    if a is None:
        return _fail("status_failed", "robo.status() failed", st)
    start = st.get("steps_used") or 0
    rpy = [float(v) for v in (rpy if rpy is not None else a["tcp"]["rpy"])]
    if abs(rpy[0]) > 25 or abs(rpy[1]) > 25:
        return _fail("bad_arguments", f"the gripper must point down (rpy {rpy})", st)
    out = {"struck": [], "next": first, "unsure": [], "checks": [], "offset": None, "head_r": None,
           "episode_ended": False, "steps": 0}
    last_reply = st

    def done(ok=True, code=None, message=""):
        used = (last_reply.get("steps_used") or start)
        out["steps"] = used - start
        if ok:
            return {"ok": True, "result": out, "error": None, "steps_used": used,
                    "steps_left": last_reply.get("steps_left")}
        return {"ok": False, "result": out, "error": {"code": code, "message": message},
                "steps_used": used, "steps_left": last_reply.get("steps_left")}

    def move(xyz, speed=1.0, line=True):
        nonlocal last_reply
        r = robo.move(arm, xyz=[float(v) for v in xyz], rpy=rpy, speed=speed, path="line" if line else "auto")
        if not r.get("ok") and line and _code(r) in ("no_line", "unreachable"):
            r = robo.move(arm, xyz=[float(v) for v in xyz], rpy=rpy, speed=speed, path="auto")
        last_reply = r
        return r

    if float(a.get("gap") or 0.0) < GAP_HELD:
        return done(False, "mallet_dropped", "the gripper holds nothing: pick the mallet up again")

    tcp = np.asarray(a["tcp"]["xyz"], float)
    if tcp[2] < z_clear - 0.005 or max(abs(((x - y) + 180) % 360 - 180) for x, y in zip(rpy, a["tcp"]["rpy"])) > 1:
        r = move([tcp[0], tcp[1], max(z_clear, tcp[2])], speed=0.5)
        if not r.get("ok"):
            return done(False, _code(r) or "failed", "lifting to clear height was refused: " +
                        str((r.get("error") or {}).get("message", "")))
        tcp = np.asarray(_res(r).get("tcp", {}).get("xyz") or [tcp[0], tcp[1], max(z_clear, tcp[2])], float)
    guess = None if offset is None else np.asarray(offset, float)[:2]
    pred = None if guess is None else _pixel([*(tcp[:2] + guess), tcp[2]])
    h = _find_head(robo, tcp[2], pred)
    if h is not None:
        off, head_r = h[0] - tcp[:2], h[1]
    elif guess is not None:
        off, head_r = guess, None
    else:
        return done(False, "head_not_found", "the head camera does not see the mallet head: hold it above "
                    "the xylophone's near edge with the hand nearer the robot, or pass offset")
    out["offset"] = [round(float(v), 4) for v in off]
    out["head_r"] = None if head_r is None else round(float(head_r), 4)

    r = move([*(P[first, :2] - off), z_clear])
    if not r.get("ok"):
        return done(False, _code(r) or "failed", f"moving over key {first} was refused: " +
                    str((r.get("error") or {}).get("message", "")))

    unseen = 0
    for k in range(first, last + 1):
        out["next"] = k
        key = P[k]
        a, _ = _status(robo, arm)
        if a is not None and float(a.get("gap") or 0.0) < GAP_HELD:
            return done(False, "mallet_dropped", f"the gripper holds nothing before key {k}: pick the mallet up "
                        "again and call with first=next")
        rest_head = key[2] + (head_r or 0.0)
        tgt = key[:2] - off
        r = move([tgt[0], tgt[1], rest_head - press], speed=0.6)
        if _ended(r):
            out["struck"].append(k)
            out["episode_ended"] = True
            return done()
        if not r.get("ok"):
            return done(False, _code(r) or "failed", f"lowering onto key {k} was refused: " +
                        str((r.get("error") or {}).get("message", "")))
        out["struck"].append(k)
        tries, check = 0, None
        while True:
            a, _ = _status(robo, arm)
            if float(a.get("gap") or 0.0) < GAP_HELD:
                out["struck"].pop()
                hand = a["tcp"]["xyz"]
                move([hand[0], hand[1], z_clear])
                return done(False, "mallet_dropped", f"the gripper holds nothing on key {k}: pick the mallet up "
                            "again and call with first=next")
            hand = np.asarray(a["tcp"]["xyz"], float)
            h = _find_head(robo, rest_head, _pixel([*(hand[:2] + off), rest_head]))
            if h is None:
                check = [k, None, None, tries]
                break
            if head_r is None:
                head_r, rest_head = h[1], key[2] + h[1]
                out["head_r"] = round(float(head_r), 4)
            err = key[:2] - h[0]
            off = h[0] - hand[:2]
            across, along = float(err @ row_dir), float(err @ key_dir)
            check = [k, round(across, 4), round(along, 4), tries]
            if (abs(across) <= tol and abs(along) <= 0.02) or tries >= 2:
                break
            tries += 1
            r = move([hand[0], hand[1], rest_head + 0.015])
            if r.get("ok"):
                r = move([hand[0] + err[0], hand[1] + err[1], rest_head + 0.015])
            if r.get("ok"):
                r = move([hand[0] + err[0], hand[1] + err[1], rest_head - press], speed=0.6)
            if _ended(r):
                out["checks"].append(check)
                out["episode_ended"] = True
                return done()
            if not r.get("ok"):
                break
        out["checks"].append(check)
        if check[1] is None or abs(check[1]) > tol or abs(check[2]) > 0.02:
            out["unsure"].append(k)
        out["offset"] = [round(float(v), 4) for v in off]
        unseen = unseen + 1 if check[1] is None else 0
        stop = unseen >= 2 and k < last
        nxt = P[k + 1, :2] - off if k < last and not stop else hand[:2]
        r = move([nxt[0], nxt[1], z_clear])
        if not r.get("ok") and not _ended(r) and k < last:
            r = move([nxt[0], nxt[1], top + LOWER_CLEAR])
        if _ended(r):
            out["episode_ended"] = True
            return done()
        if stop and r.get("ok"):
            out["next"] = k + 1
            return done(False, "head_lost", f"the head was not seen on keys {k - 1} and {k}: look whether the "
                        "mallet still sits in the fingers with the head ahead (if not, set it down and pick it up "
                        "again), then call with first=next")
        if not r.get("ok"):
            out["next"] = k + 1
            return done(False, _code(r) or "failed", f"lifting after key {k} was refused: " +
                        str((r.get("error") or {}).get("message", "")))
    out["next"] = last + 1
    return done()
