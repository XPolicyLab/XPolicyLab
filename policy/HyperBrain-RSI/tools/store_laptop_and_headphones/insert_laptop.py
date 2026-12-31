import math

import numpy as np

from robo import motion

RISE = 0.05
ABOVE = 0.03
LOWER = 0.3
UP = 0.08
HELD = 0.004
PINCH = 0.04
TABLE_Z = 0.765


def _fail(code, message, **result):
    return {"ok": False, "result": result or None, "error": {"code": code, "message": message}}


def _arm(robo, arm):
    s = robo.status()
    if not s.get("ok"):
        return None, None
    return s["result"]["arms"][arm], s.get("steps_left")


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def insert_laptop(robo, arm, slot, hang, table_z=None, tilt=5.0):
    """Stand the flat object `arm` holds level by one edge (after take_over) upright in a slot, and let go.

    arm: the hand holding it, gripper level, the object lying flat beyond its fingertips. slot: find_stand's reply, or
    two points [x, y, z] along the slot's top (its ends, or two points on its line; z the stand's top). hang:
    take_over's reply (the object's measured side across the hands, minus the 4 cm of it the fingers hold), or a
    number: how far the object reaches below the fingertips once it hangs down, in m. table_z: the table's height
    (None: 0.765; table_plane() reads up to 3 cm high on a patterned table).

    What it does: rises 5 cm, moving 14 cm back along its own pointing direction, while the wrist turns half way down;
    turns the rest of the way until the gripper points down (tipped `tilt` deg), the object hanging upright below the
    fingers with its long side along the slot (of the two gripper yaws that do that, the one nearer the hand's own);
    carries it over the slot's middle, its lower edge 3 cm above the slot's top; goes straight down slowly until the
    lower edge would be 5 mm above the table: the slot's bottom stops it at about that (a stop more than 1.5 cm above the
    table means it rests on the stand's rim: it rises 2 cm, shifts 5 mm across the slot and tries again, once
    to each side); opens and rises 8 cm. About 90-120 steps.

    Returns {"ok", "result": {yaw, lowest (TCP height where it stopped), above_table (the lower edge's height then),
    tries, gap (before letting go), steps, steps_left}, "error"}. ok False with the result so far: bad_args, not_held
    (nothing in the hand: nothing moved), turn / carry / lower (a move refused: the hand still holds the object unless
    the message says it was lost), lost (the fingers closed on nothing on the way: the hand is open), rim (it rested on
    the stand's rim every time: still held, 2 cm above it).
    """
    try:
        if isinstance(slot, dict):
            slot = (slot.get("result") or slot)["slot"]
        if isinstance(hang, dict):
            hang = float(((hang.get("result") or hang).get("object") or {})["across"]) - PINCH
        if table_z is None:
            table_z = TABLE_Z
        a, b = np.asarray(slot[0], float), np.asarray(slot[1], float)
        hang, table_z = float(hang), float(table_z)
    except (TypeError, ValueError, IndexError, KeyError):
        return _fail("bad_args", "slot: find_stand's reply or two points [x, y, z]; hang: take_over's reply (with its "
                     "object measure) or a number; nothing moved")
    st, left0 = _arm(robo, arm)
    if st is None:
        return _fail("status", "status() failed")
    out = {"yaw": None, "lowest": None, "above_table": None, "tries": 0, "gap": None, "steps": None, "steps_left": None}

    def finish(ok, code=None, message=""):
        _, left = _arm(robo, arm)
        out.update(steps=left0 - left if left0 is not None and left is not None else None, steps_left=left)
        return {"ok": True, "result": out, "error": None} if ok else _fail(code, message, **out)

    def gap():
        s, _ = _arm(robo, arm)
        return float((s or {}).get("gap") or 0.0)

    if float(st.get("gap") or 0.0) < HELD:
        return finish(False, "not_held", f"the {arm} hand holds nothing; nothing moved")
    p0 = np.asarray(st["tcp"]["xyz"], float)
    R = motion.rpy_matrix(st["tcp"]["rpy"])
    point = R @ np.array([0.0, 0.0, -1.0])
    back = -np.array([point[0], point[1], 0.0]) / (math.hypot(point[0], point[1]) or 1.0)
    along = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
    natural = math.degrees(math.atan2(-point[1], -point[0]))
    yaw = min((_wrap(along - 90.0), _wrap(along + 90.0)), key=lambda y: abs(_wrap(y - natural)))
    out["yaw"] = round(yaw, 1)
    mid = 0.5 * (a + b)
    top = max(float(a[2]), float(b[2]))
    z_carry = max(top + ABOVE + hang, float(p0[2]) + RISE)
    half = [float(p0[0] + 0.14 * back[0]), float(p0[1] + 0.14 * back[1]), z_carry]
    steps = [("turn", dict(xyz=half, rpy=[tilt, 60.0, yaw], path="line", speed=0.5)),
             ("turn", dict(rpy=[tilt, 30.0, yaw], path="line", speed=0.5)),
             ("turn", dict(rpy=[tilt, 0.0, yaw], path="line", speed=0.5)),
             ("carry", dict(xyz=[float(mid[0]), float(mid[1]), z_carry], rpy=[tilt, 0.0, yaw], path="line", speed=0.6))]
    for leg, kw in steps:
        r = robo.move(arm, **kw)
        if not r.get("ok") and leg == "turn" and "rpy" in kw and kw.get("path") == "line":
            r = robo.move(arm, **{k: v for k, v in kw.items() if k != "path"})
        if not r.get("ok"):
            return finish(False, leg, f"the {leg} move was refused: {(r.get('error') or {}).get('message')}")
        if gap() < HELD:
            robo.gripper(arm, 1)
            return finish(False, "lost", f"the object left the fingers during the {leg}; the hand is open: look where it lies")
    across = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
    z_low = table_z + hang + 0.005
    for k, shift in enumerate((0.0, 0.005, -0.005)):
        out["tries"] = k + 1
        x, y = float(mid[0] + shift * across[0]), float(mid[1] + shift * across[1])
        if shift:
            robo.move(arm, xyz=[x, y, float(out["lowest"]) + 0.02], rpy=[tilt, 0.0, yaw], path="line", speed=LOWER)
        robo.move(arm, xyz=[x, y, z_low], rpy=[tilt, 0.0, yaw], path="line", speed=LOWER)
        s, _ = _arm(robo, arm)
        z = float(s["tcp"]["xyz"][2])
        out["lowest"] = round(z, 4)
        out["above_table"] = round(z - hang - table_z, 4)
        if z - hang < table_z + 0.015 or z - hang < top - 0.02:
            break
    else:
        return finish(False, "rim", f"the object rested on the stand's rim every time (its lower edge "
                      f"{out['above_table'] * 100:.1f} cm above the table); still held")
    out["gap"] = round(gap(), 4)
    robo.gripper(arm, 1)
    robo.move(arm, xyz=[0.0, 0.0, UP], relative=True, path="line", speed=0.5)
    return finish(True)
