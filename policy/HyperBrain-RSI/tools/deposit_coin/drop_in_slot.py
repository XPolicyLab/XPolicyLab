from tools.deposit_coin._coin import _Run
from tools.deposit_coin._steps import _bank, _drop


def drop_in_slot(robo, arm, bank=None, slot_xyz=None):
    """Drop the coin that `arm` holds (gripper pointing down, fingers on the coin's faces, the coin's
    lower part below the fingertips) through the bank's slot, then send both arms to the start.

    Use it when coin_to_bank stopped after the coin was picked (slot_not_seen, refused while
    dropping) or after you picked the coin yourself.
    bank: robo.locate result of the bank or [x, y, z] (default: robo.locate("pink piggy bank")).
    slot_xyz: optional [x, y, z] of the slot's middle (e.g. robo.point_at on it in a wrist image);
      default: the bank's centre at its top.
    Moves the hand above the bank, finds the dark slot in the pink in the wrist image (its height
    from robo.point_at), turns the fingers across it, hovers over its middle, lowers the coin's edge
    into it, opens, lifts out; then both arms go to the start. About 50-60 steps.

    Returns {"ok", "result": {"phase", "slot" (as measured), "coin_left_on_bank", "steps", "log"},
    "error", "steps_used", "steps_left"}. ok False, error code: bank_not_found, slot_not_seen or
    slot_not_measured (pass slot_xyz from robo.point_at on the slot's middle in a wrist image), coin_on_bank
    (gold still shows on the bank after the release; the arms are left where they are), refused,
    episode_ended.
    """
    run = _Run(robo)
    run.slot, run.coin_left_on_bank = None, None
    if slot_xyz is not None:
        slot = {"centre": [float(t) for t in slot_xyz][:3], "dir": None}
    else:
        found = _bank(run, bank)
        if found is None:
            return run.reply(False, "bank_not_found", "robo.locate found no pink piggy bank; pass bank= or slot_xyz=")
        (bx, by, _), top = found
        slot = {"centre": [bx, by, top], "dir": None}
    err = _drop(run, arm, slot, given_z=slot["centre"][2] if slot_xyz is not None else None)
    extra = {"slot": run.slot, "coin_left_on_bank": run.coin_left_on_bank}
    if run.ended:
        return run.reply(True, **extra)
    if err:
        return run.reply(False, err[0], f"{run.phase}: {err[1]}", **extra)
    if run.coin_left_on_bank:
        return run.reply(False, "coin_on_bank", "after the release the wrist image still shows gold on the bank", **extra)
    run.phase = "finish"
    run.home()
    return run.reply(True, **extra)
