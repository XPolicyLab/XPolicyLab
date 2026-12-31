from tools.make_kong.hand_over import hand_over
from tools.make_kong.place_tile import place_tile


def stand_tile(robo, row_y, top_z, slot_xy, tile_len, x=-0.05, height=0.06):
    """Hand the drawn tile to the right arm in the air, then stand it in the slot and open. ~140 steps.

    Call it right after take_stack_tile (left gripper holding the tile). row_y, top_z, slot_xy:
    from row_layout; tile_len: take_stack_tile's gap; x, height: hand_over's meeting point.
    Runs hand_over(robo, row_y, top_z, x, height) and, only if that succeeded,
    place_tile(robo, slot_xy, top_z, tile_len, hold) with its hold. Nothing else moves in between.

    Returns result: stage ("hand_over" or "place_tile": the last one run), hand_over and
    place_tile (each that tool's own result), hold, episode_ended. ok False with the failing tool's
    error (see hand_over and place_tile for what each means and where the tile is then); after a
    place_tile failure call place_tile again with result hold, not hand_over.
    """
    h = hand_over(robo, row_y, top_z, x=x, height=height)
    hres = h.get("result") or {}
    if not h.get("ok"):
        return {"ok": False, "fn": "stand_tile", "error": h.get("error"),
                "result": {"stage": "hand_over", "hand_over": hres, "place_tile": None,
                           "hold": hres.get("hold"), "episode_ended": bool(hres.get("episode_ended"))}}
    p = place_tile(robo, slot_xy, top_z, tile_len, hold=hres.get("hold"))
    pres = p.get("result") or {}
    return {"ok": bool(p.get("ok")), "fn": "stand_tile", "error": p.get("error"),
            "result": {"stage": "place_tile", "hand_over": hres, "place_tile": pres,
                       "hold": hres.get("hold"), "episode_ended": bool(pres.get("episode_ended"))}}
