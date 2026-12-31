from tools.make_kong._common import Run

LOOK = [65.0, 0.0, 0.0]
STACKS = "stack of green mahjong tiles"


def look_row(robo, front=-0.33, spread=0.17, height=0.94, wait=0):
    """One look at every face of your row, the discard and the flat stacks, from both wrist cameras. ~45 steps.

    Moves both arms together to a raised pose in front of your row (left at x -spread, right at
    x +spread, y front, z height, fingertips tilted down toward the row), waits until wait steps
    have passed since the call began, then takes the images (they arrive in the next message,
    like robo.obs()). The left wrist image shows the left half of the row and the flat stacks, the
    right one the right half and the discard. From this view it also measures the flat stacks with
    locate (the head and the left wrist camera both see them), so take_stack_tile usually needs no
    look of its own. Call it once, as the first thing of the episode with wait=65: the arms rise
    while the opponent discards (its arm stays far from them) and the images come after the
    discard; then call row_layout from the same images. wait=0 when you already waited.

    Returns result: images (head, left, right paths), tcp of both arms, stacks (the locate result
    of the stacks, for take_stack_tile; None when it was not measured in two views, see
    stacks_error). ok False with error unreachable when no height worked (nothing moved; call
    robo.obs() and read the head image).
    """
    run = Run(robo, "look_row", budget=50)
    r = {"ok": False}
    for z in (height, height - 0.03, height - 0.06):
        r = run.move_both(left={"xyz": [-spread, front, z], "rpy": LOOK},
                          right={"xyz": [spread, front, z], "rpy": LOOK})
        if r.get("ok"):
            break
    if not r.get("ok"):
        return run.fail("unreachable", "no raised look pose was reachable; nothing moved")
    if int(wait) > run.used():
        run.wait(int(wait) - run.used())
    o = robo.obs()
    res = o.get("result") or {}
    st = (robo.locate(STACKS).get("result") or {})
    measured = bool(st.get("ok")) and (st.get("quality") or {}).get("height_source") == "measured"
    return run.done(images=res.get("images"), tcp={a: run.tcp(a)[0] for a in ("left", "right")},
                    stacks=st if measured else None, stacks_error=None if measured else (st.get("error") or
                                                                                          "height not measured"))
