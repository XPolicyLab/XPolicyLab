from tools.deposit_coin._coin import _Run, _other
from tools.deposit_coin._steps import (_bank, _bank_poses, _coin_guess, _drop, _handover, _pick, _route, _slot_guess,
                                      _slot_yaw)


def coin_to_bank(robo, coin_near=None, bank=None):
    """Do the whole task: pick the coin out of its holder, drop it through the bank's slot, and end
    with both arms at the start (the episode then ends by itself when the coin is in).

    coin_near: optional rough [x, y] of the coin (a few cm off is fine), e.g. from robo.point_at on
      the coin in the head image; without it the tool finds the gold coin in the head image.
    bank: optional robo.locate result of the bank (or [x, y, z]); without it the tool calls
      robo.locate("pink piggy bank").
    Measures first (no steps): the bank, the slot as the bank-side arm's wrist camera sees it, the
    coin in the head image. Plans the whole route with robo's planner (no steps): the arm on the
    bank's side picks the coin when it can reach it pointing straight down, else the other arm picks
    it and hands it over in the air in front of the robot. Then:
      pick: looks straight down at the coin from two heights (its gold pixels; the two views and the
        head image give its place, height and turn), grips its top part with the fingers on its
        faces, lifts it straight up, looking partway up and at the top whether the coin rose in the
        fingers (the gripper closed and the coin between the fingertips, staying put in the wrist
        image while the hand rises); when it slid out and still stands in its holder, grips it again
        once at the same place; when it lies flat (or leans far over on its holder), tries once to
        lift it if it lies clear of the holder and enough steps are left, then both arms go to the
        start (error coin_flat);
      handover: the giving hand points level at the taking hand, which closes on the coin's free
        half; the giving hand opens and goes back to the start while the other carries the coin;
      drop: looks down at the bank from above (the dark slot in the pink, its height from
        robo.point_at), turns the fingers across the slot, hovers over its middle, lowers the coin's
        lower edge into it, opens, lifts out;
      finish: the arms go back to the start pose (an empty arm moving alone at the fast speed).
    About 130-150 steps alone, about 220-240 with the handover, about 30 more when the coin is
    gripped a second time (of the episode's step budget).

    Returns {"ok", "result": {"route", "phase" (the last stage begun), "measured", "slot",
    "coin_left_on_bank", "steps", "log"}, "error", "steps_used", "steps_left"}.
    ok False, error code: bank_not_found / coin_not_found (pass bank= or coin_near=), no_route (no arm
    can do it from here: put both arms at the start and call again), coin_not_seen (the wrist camera
    did not see the coin from above: pass coin_near= closer), coin_not_measured (the looks did not
    give the coin's height: look, then call again), missed_coin (the coin did not rise in the
    fingers, twice or with no coin seen below: look; it stands in its holder -> call again),
    coin_flat (the coin lies flat on the table or leans on its holder and cannot go into the slot any
    more; the message says whether the tool tried to lift it; both arms were sent to the start),
    lost_coin (the coin was not in the taking hand after the handover: look),
    slot_not_seen / slot_not_measured (the coin is held above the bank: look, then call drop_in_slot
    with slot_xyz from robo.point_at on the slot), coin_on_bank (the
    coin was released but still shows on the bank: look; the arms are left where they are),
    refused (a move was refused; result phase says where), episode_ended.
    """
    run = _Run(robo)
    imgs, _ = run.look()
    found = _bank(run, bank)
    if found is None:
        return run.reply(False, "bank_not_found", "robo.locate found no pink piggy bank; pass bank=")
    bank_xyz, top = found
    drop_arm = "right" if bank_xyz[0] > 0 else "left"
    slot = _slot_guess(run, drop_arm, bank_xyz, top)
    coin = _coin_guess(run, coin_near, imgs)
    if coin is None:
        return run.reply(False, "coin_not_found", "no gold coin in the head image; pass coin_near=[x, y]")
    q = {a: run.q(a) for a in ("left", "right")}
    route = _route(q, coin, slot, drop_arm)
    out = {"route": route, "coin_guess": coin, "slot_guess": slot}
    if route is None:
        return run.reply(False, "no_route", "no arm can pick the coin and drop it in from here", **out)
    run.measured, run.slot, run.coin_left_on_bank = None, None, None

    def done(ok=True, code=None, message=""):
        if run.ended:
            return run.reply(True, **out, measured=run.measured, slot=run.slot, coin_left_on_bank=run.coin_left_on_bank)
        return run.reply(ok, code, message, **out, measured=run.measured, slot=run.slot,
                         coin_left_on_bank=run.coin_left_on_bank)

    if route["kind"] == "handover":
        err = _handover(run, route, coin, slot)
    else:
        arm = route["pick"]
        view = _bank_poses(arm, slot, _slot_yaw(arm, slot))[0]
        err = _pick(run, arm, coin, route["finger_yaw"], then=(view[0], view[1], False))
    if run.ended:
        return done()
    if err and err[0] == "coin_flat":
        where, run.phase = run.phase, "finish"
        run.home()
        if run.ended:
            return done()
        return done(False, err[0], f"{where}: {err[1]}")
    if err:
        return done(False, err[0], f"{run.phase}: {err[1]}")
    err = _drop(run, route["drop"], slot, at_view=bool(getattr(run, "at_view", False)))
    if run.ended:
        return done()
    if err:
        return done(False, err[0], f"{run.phase}: {err[1]}")
    if run.coin_left_on_bank:
        return done(False, "coin_on_bank", "after the release the wrist image still shows gold on the bank")
    run.phase = "finish"
    run.home(("left", "right") if route["kind"] == "handover" else (route["drop"], _other(route["drop"])))
    return done()
