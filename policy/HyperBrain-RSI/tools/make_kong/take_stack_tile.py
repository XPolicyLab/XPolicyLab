import math

from tools.make_kong._common import Run, _add, _axes

STACKS = "stack of green mahjong tiles"


def _measure(run, arm, hint=None):
    kw = {"hint": [int(v) for v in hint]} if hint else {}
    res = run.robo.locate(STACKS, **kw).get("result") or {}
    if res.get("ok") and (res.get("quality") or {}).get("height_source") == "measured":
        return res
    rough = res.get("approx_xy") or (res.get("center_xyz") or [])[:2] or None
    if not run.look_at(arm).get("ok") and not (rough and run.look_at(arm, rough).get("ok")):
        return None
    res = run.robo.locate(STACKS, **kw).get("result") or {}
    return res if res.get("ok") and (res.get("quality") or {}).get("height_source") == "measured" else None


def _near_stack(box):
    cx, cy, _ = box["center_xyz"]
    top = float(box["top_z"])
    h = float(box.get("height_m") or 0.0)
    length = float(box.get("length_m") or 0.0)
    width = float(box.get("width_m") or 0.0)
    yaw = math.radians(float(box.get("yaw_deg") or 0.0))
    if abs(math.sin(yaw)) > 0.7:
        ext_x, ext_y = width, length
    else:
        ext_x, ext_y = length, width
    if ext_y > ext_x:
        if ext_x > 0 and ext_y / ext_x > 1.8:
            raise ValueError(f"box {ext_x:.3f} x {ext_y:.3f} m is too long for two stacks side by side")
        cy = cy - ext_y / 4.0
    return [float(cx), float(cy)], top, h / 2.0


def take_stack_tile(robo, stack, tilt=42.0, depth=None, reach=0.08, lift=0.03, arm="left", budget=50, hint=None):
    """Grasp the top tile of the nearer flat stack by its two short ends and lift it a little. ~50 steps.

    stack: look_row's stacks (a locate result of the flat stacks measured in two views), or the
    result dict of another successful robo.locate of them (robo.locate("stack of green mahjong
    tiles", hint=[u, v])["result"] with ok True; when one box covers both stacks, the nearer stack
    is taken as the half of the box toward you), or a dict
    {"xy": [x, y], "top_z": z, "thick": t} you measured yourself (centre of the nearer stack's
    top tile, its top face, one tile's thickness). None (look_row's stacks was None): it measures
    them itself first, locating them from the head camera and, when that alone does not measure
    them, turning the left wrist camera onto them (look_at, ~35-50 steps) and locating again.
    With stack None pass hint=[u, v], a pixel on the nearer stack in the head image: the words
    alone can pick another object, and the wrist camera then turns to the wrong place.
    The gripper is tilted forward by tilt degrees, fingertips away from you, fingers closing along
    the tile's long axis (along your row) on its two short ends: rpy [tilt, 0, 0]. It goes to a
    point reach m back along its fingers from the grasp point (in front of and above the tile),
    opens, comes in along the direction its fingers point to the middle of the top tile's
    thickness (depth m below its top face; default half a tile's thickness), closes, checks the
    gap and lifts lift m straight up at half speed. This grip is the one hand_over expects.

    Returns result: gap (jaw opening on the tile = the tile's long side; pass it as tile_len to
    place_tile), thick, xy, top_z, grasp (the grasp point), rpy, tcp, stack (the locate result it
    measured itself, when stack was None). ok False with error not_measured (stack None and the
    stacks were not measured in two views: look at them in the head image, locate with a hint from
    a left wrist view and pass that), bad_stack (cannot read the stack dict, or the box is not the
    two stacks: locate again with the hint on the nearer stack, from a left wrist view if needed),
    approach_failed, move_failed, or empty (the jaws closed on nothing: the gripper is open again,
    back in front of the stack; measure the stack again before retrying).
    """
    run = Run(robo, "take_stack_tile", budget)
    measured = None
    if stack is None:
        measured = stack = _measure(run, arm, hint)
        if stack is None:
            return run.fail("not_measured", "the stacks were not measured in two views")
    try:
        if isinstance(stack.get("result"), dict):
            stack = stack["result"]
        if "center_xyz" in stack:
            xy, top, thick = _near_stack(stack)
        else:
            xy, top, thick = list(stack["xy"]), float(stack["top_z"]), float(stack.get("thick") or 0.0)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        return run.fail("bad_stack", f"cannot read stack: {exc}")
    if depth is None:
        depth = min(max(thick / 2.0, 0.012), 0.025)
    rpy = [float(tilt), 0.0, 0.0]
    point, _ = _axes(rpy)
    grasp = [xy[0], xy[1], top - depth]
    pre = _add(grasp, point, -reach)

    r = run.move(arm, pre, rpy, path="line")
    if not r.get("ok"):
        r = run.move(arm, _add(pre, [0.0, 0.0, 0.04]), rpy)
        if r.get("ok"):
            r = run.move(arm, pre, rpy, path="line")
    if not r.get("ok"):
        r = run.move(arm, pre, rpy)
    if not r.get("ok"):
        return run.fail("approach_failed", "could not get in front of and above the nearer stack",
                        xy=xy, top_z=top, pre=[round(v, 4) for v in pre])
    if run.opening(arm) < 0.9:
        run.gripper(arm, 1)
    r = run.move(arm, grasp, rpy, path="line", speed=0.5)
    if not r.get("ok"):
        run.move(arm, pre, rpy, path="line")
        return run.fail("move_failed", "could not come in along the fingers to the tile", xy=xy, top_z=top)
    run.gripper(arm, 0)
    gap = run.gap(arm)
    if gap < 0.004:
        run.gripper(arm, 1)
        run.move(arm, pre, rpy, path="line")
        return run.fail("empty", "the jaws closed on nothing", xy=xy, top_z=top, gap=gap)
    r = run.move(arm, _add(grasp, [0.0, 0.0, lift]), rpy, path="line", speed=0.5)
    if not r.get("ok"):
        return run.fail("move_failed", "holding the tile but could not lift it", xy=xy, top_z=top, gap=gap)
    return run.done(gap=round(gap, 4), thick=round(thick, 4), xy=[round(v, 4) for v in xy],
                    top_z=round(top, 4), grasp=[round(v, 4) for v in grasp], rpy=rpy, tcp=run.tcp(arm)[0],
                    stack=measured)
