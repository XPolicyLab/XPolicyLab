from tools.insert_tubes._see import _holes, _targets


def find_holes(robo):
    """Measure the centres of the rack's tube holes and the height of its top plate; costs no steps.

    The holes are the large openings in the blue top plate, found in the head image; the plate's height
    comes from matching the head image against both wrist images (they see an end of the plate from the
    start pose), or from robo.locate("blue plate") when that fails. Call it before any tube stands in
    the rack and before an arm reaches over it (both block the view).

    Returns {"ok", "result": {"near": the row nearer the robot, "far": the other row, each a list of
    [x, y, z] hole centres on the plate's top sorted along +x; "targets": the near row's left end, middle
    and right end hole; "top_z": the plate's top; "row_dir": [dx, dy] along the rows; "height_from"},
    "error"}. ok False: error code no_holes, message says why (an arm in the way, or no wrist view of the
    plate: move a wrist camera so it sees the rack and call again).
    """
    holes, why = _holes(robo)
    st = robo.status()
    if holes is None:
        return {"ok": False, "result": None, "error": {"code": "no_holes", "message": why},
                "steps_used": st.get("steps_used"), "steps_left": st.get("steps_left")}
    return {"ok": True, "result": dict(holes, targets=_targets(holes)), "error": None,
            "steps_used": st.get("steps_used"), "steps_left": st.get("steps_left")}
