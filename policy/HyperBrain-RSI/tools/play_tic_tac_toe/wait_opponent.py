from tools.play_tic_tac_toe._common import (AWAY, CALM, NEW_PIECE, SETTLED, _changes, _ended, _res, _reply, _rgb,
                                            _status, _watch_masks)

_FAR = 6
_NEAR = 2
_START = 40
_LIMIT = 200


def wait_opponent(robo, survey):
    """Wait, both arms still at the start pose, until the opponent has set its piece down and its arm is back. ~105-130 steps.

    Call it right after place_ring (both hands back at the start pose). It only waits (robo.wait, a few steps at a
    time) and looks at the head image (free): the area beyond the board's near edge, less the cells and the places
    the opponent's pieces started from, is compared with the episode's first head image (survey["start_image"]).
    The opponent arm out over the table changes much of it; once that area is back to the least it changed during
    this wait (pieces left lying about change it too, and stay), has stopped changing, and one empty cell holds a new
    piece, the opponent is done: that cell is added to survey["taken"].

    Returns result: steps, cell (where the opponent put its piece), taken, waited. ok False with error: bad_args,
    no_move (nothing moved in that area within 40 steps: your last ring is probably not counted as on its cell, or
    a hand is not at its start pose; check the ring, set it right, bring both hands back, then wait again),
    timeout (still not settled after 200 steps; cell is the best guess), episode_ended.
    """
    board, ref_path = (survey or {}).get("board"), (survey or {}).get("start_image")
    if not board or not ref_path:
        return {"ok": False, "result": {}, "error": {"code": "bad_args", "message": "pass survey_board's result"}}
    taken = survey.setdefault("taken", [])
    arms, st = _status(robo)
    if arms is None:
        return {"ok": False, "result": {}, "error": {"code": "status_failed", "message": "robo.status() failed"}}
    start_left = st.get("steps_left")
    ref = _rgb(ref_path)
    watch, middles = _watch_masks(board, survey.get("crosses") or [])
    empty = [c for c in range(9) if c not in taken]
    waited, seen, last, r = 0, False, None, st
    best, low, high, active = None, None, None, False
    while waited < _LIMIT:
        step = _NEAR if (seen and last is not None and last - low < AWAY) else _FAR
        r = robo.wait(step)
        waited += step
        if _ended(r) or not r.get("ok"):
            return _reply(False, start_left, r, "episode_ended" if _ended(r) else "wait_failed",
                          "the episode has ended" if _ended(r) else f"robo.wait failed: {(r.get('error') or {})}",
                          waited=waited, taken=list(taken))
        ob = robo.obs()
        path = ((_res(ob) or {}).get("images") or {}).get("head")
        if not path:
            continue
        moved, cells = _changes(_rgb(path), ref, watch, middles)
        low = moved if low is None else min(low, moved)
        high = moved if high is None else max(high, moved)
        seen = seen or high - low > AWAY
        best = max(empty, key=lambda c: cells[c]) if empty else None
        piece = best is not None and cells[best] > NEW_PIECE
        settled = last is not None and abs(moved - last) <= SETTLED
        active = active or (last is not None and abs(moved - last) > 4 * SETTLED)
        if seen and moved <= low + CALM and settled and piece:
            taken.append(best)
            return _reply(True, start_left, r, cell=best, taken=list(taken), waited=waited)
        last = moved
        if not seen and not active and high < AWAY and waited >= _START:
            return _reply(False, start_left, r, "no_move", "no sign of the opponent arm: your last ring is probably "
                          "not counted as on its cell, or a hand is not at its start pose", waited=waited,
                          taken=list(taken))
    return _reply(False, start_left, r, "timeout", "the opponent did not settle; cell is the best guess", cell=best,
                  waited=waited, taken=list(taken))
