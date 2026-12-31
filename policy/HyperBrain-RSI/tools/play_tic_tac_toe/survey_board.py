from tools.play_tic_tac_toe._common import (BOARD_TEXTS, CROSS_TEXT, EMPTY, LOOK, RING_TEXT, _board, _code, _on_board,
                                            _res, _reply, _ring, _status)


def survey_board(robo):
    """Measure the board and the rings in two views; call it once, first thing (both arms at the start pose). ~25 steps.

    It first records the start pose of both arms and the head image (the opponent arm at rest, the board empty:
    wait_opponent compares later head images with it). Then the left hand moves to a look pose high in front of its
    start (the robot's own pose: fingertips tipped well away from you), where its wrist camera sees the whole board
    and the row of rings while the arm hides nothing from the head camera, and locates the board (top height,
    centre, side and turn measured in two views), each ring on the table, and the opponent's pieces (where they
    start, from the head camera). The nine cells are the board's centre plus or minus a third of its measured side
    along its edges. The left hand stays at the look pose: place_ring takes it from there.

    Returns result: steps, board {center, top_z, side, yaw_deg, cells: nine [x, y], row by row from the row nearest
    you, left to right}, rings (list of {xy, top_z, bottom_z, width} on the table, left to right), crosses ([x, y]
    of the opponent's pieces), start {left, right: {xyz, rpy, joints}}, start_image (path of the first head
    image), taken (cells holding a piece: [] now; place_ring and wait_opponent add to it). Pass this whole result
    to place_ring and wait_opponent. ok False with error status_failed, look_failed (the look pose was refused:
    nothing measured), board_not_measured (no two-view reading of the board: see message), rings_not_found.
    """
    arms, st = _status(robo)
    if arms is None:
        return {"ok": False, "result": {}, "error": {"code": "status_failed", "message": "robo.status() failed"}}
    start_left = st.get("steps_left")
    start = {a: {"xyz": arms[a]["tcp"]["xyz"], "rpy": arms[a]["tcp"]["rpy"], "joints": arms[a]["joints"]}
             for a in ("left", "right")}
    ob = robo.obs()
    start_image = ((_res(ob) or {}).get("images") or {}).get("head")
    out = {"start": start, "start_image": start_image, "taken": []}

    arm, xyz, rpy = LOOK
    r = robo.move(arm, xyz=xyz, rpy=rpy, speed=EMPTY)
    if not r.get("ok"):
        return _reply(False, start_left, r, "look_failed", f"the look pose was refused: {_code(r)}", **out)

    board, notes = None, []
    for text in BOARD_TEXTS:
        b = _res(robo.locate(text)) or {}
        q = b.get("quality") or {}
        if b.get("ok") and q.get("height_source") == "measured":
            board = _board(b)
            break
        notes.append(f"{text!r}: {(b.get('error') or {}).get('code') or q.get('height_source')}")
    if board is None:
        return _reply(False, start_left, r, "board_not_measured", "no two-view reading of the board ("
                      + "; ".join(notes) + "); look at the left wrist image and locate the board with hint=, then "
                      "build the cells yourself only as a last resort", **out)
    out["board"] = board

    first = _res(robo.locate(RING_TEXT)) or {}
    rings = []
    for c in first.get("candidates") or []:
        uv = c.get("uv")
        if not uv:
            continue
        t = _res(robo.locate(RING_TEXT, hint=[int(v) for v in uv])) or {}
        if not t.get("ok") or t.get("center_xyz") is None:
            continue
        g = _ring(t)
        if _on_board(g["xy"], board, 0.02):
            continue
        if all(abs(g["xy"][0] - o["xy"][0]) + abs(g["xy"][1] - o["xy"][1]) > 0.02 for o in rings):
            rings.append(g)
    if not rings:
        return _reply(False, start_left, r, "rings_not_found", "locate found no gold ring off the board", **out)
    out["rings"] = sorted(rings, key=lambda g: g["xy"][0])

    crosses = []
    cr = _res(robo.locate(CROSS_TEXT)) or {}
    for c in cr.get("candidates") or []:
        xy = c.get("table_xy")
        if xy and not _on_board(xy, board, 0.02):
            crosses.append([round(float(xy[0]), 4), round(float(xy[1]), 4)])
    out["crosses"] = crosses
    return _reply(True, start_left, r, **out)
