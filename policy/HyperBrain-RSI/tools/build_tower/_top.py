import numpy as np
from PIL import Image

from robo import calib, motion
from tools.build_tower._common import _REACH_ERRORS, _TILTS, _code, _fail, _flip, _leg, _planned_steps, _status, _turn
from tools.build_tower.transfer import transfer

TABLE_Z = 0.765
HOVER_DZ = 0.09
FINGER_DZ = 0.008
CLEAR = 0.015
CROSS_UP = (0.04, 0.03, 0.02, 0.01, 0.0)
NEAR = 0.02
SLOW = 0.3
PRESS = 0.006
STEP_DOWN = 0.006
MAX_DOWN = 0.03
CONTACT = 0.003
ASIDE = 0.17
SLIDES = (0.03, 0.06, 0.09)
MAX_SHIFT = 0.025
HOLDING_GAP = 0.004

_SAMPLE = 0.0005
_RUN = 6
_REACH = 0.09


def _camera_axis(rpy=None, ee_pose=None):
    R = calib.quat_wxyz(ee_pose[3:7]) if ee_pose is not None else motion.rpy_matrix(rpy) @ motion.R_NEUTRAL
    a = np.array([R[0, 2], R[1, 2], 0.0])
    return a / max(np.linalg.norm(a), 1e-9)


def _look(robo, arm):
    reply = robo.obs()
    res = reply.get("result") if reply.get("ok") else None
    if not isinstance(res, dict):
        return None
    path = (res.get("images") or {}).get(arm)
    state = (res.get("arms") or {}).get(arm) or {}
    if not path or state.get("ee_pose") is None:
        return None
    try:
        img = np.asarray(Image.open(path).convert("RGB"))
    except Exception:
        return None
    return arm, img, [float(v) for v in state["ee_pose"]], [float(v) for v in state["tcp"]["xyz"]]


def _feature(rgb):
    rgb = np.asarray(rgb, float) + 1.0
    s = rgb.sum(axis=-1, keepdims=True)
    return np.concatenate([rgb / s, 0.1 * np.log(s)], axis=-1)


def _profile(img, cam, origin, axis, s):
    h, w = img.shape[:2]
    uv, depth = cam.project(np.asarray(origin, float) + s[:, None] * axis)
    inside = (depth > 0) & (uv[:, 0] >= 1) & (uv[:, 0] <= w - 2) & (uv[:, 1] >= 1) & (uv[:, 1] <= h - 2)
    n = len(s) if inside.all() else int(np.argmin(inside))
    u, v = np.round(uv[:n, 0]).astype(int), np.round(uv[:n, 1]).astype(int)
    acc = sum(img[v + dv, u + du].astype(float) for du in (-1, 0, 1) for dv in (-1, 0, 1)) / 9.0
    return _feature(acc)


def _ends(view, xy, plane_z, sides):
    arm, img, ee_pose, _ = view
    cam = calib.wrist_camera(arm, ee_pose)
    axis = _camera_axis(ee_pose=ee_pose)
    origin = np.array([xy[0], xy[1], plane_z])
    ref = _profile(img, cam, origin, axis, np.arange(-0.004, 0.0045, _SAMPLE))
    if len(ref) < 5:
        return {}, axis
    ref = np.median(ref, axis=0)
    out = {}
    for side in sides:
        s = side * np.arange(0.0, _REACH, _SAMPLE)
        f = _profile(img, cam, origin, axis, s)
        n = len(f)
        if n < _RUN + 10:
            continue
        bg = np.median(f[n - 10:], axis=0)
        if np.linalg.norm(ref - bg) < 0.03:
            continue
        piece = np.linalg.norm(f - ref, axis=1) < np.linalg.norm(f - bg, axis=1)
        for i in range(n - _RUN):
            if not piece[i:i + _RUN].any():
                out[side] = float(s[i] + side * _SAMPLE / 2)
                break
    return out, axis


def _carry_plan(arms, arm, center, offset, place_yaw, z_low):
    other = "right" if arm == "left" else "left"
    q, q_o = np.asarray(arms[arm]["joints"], float), np.asarray(arms[other]["joints"], float)
    x0, y0, z0 = arms[arm]["tcp"]["xyz"]
    rpy0 = arms[arm]["tcp"]["rpy"]
    cands = sorted(([0.0, 0.0, float(place_yaw)], _flip([0.0, 0.0, float(place_yaw)])), key=lambda r: _turn(r, rpy0))
    targets = []
    for r in cands:
        a = _camera_axis(rpy=r)
        targets.append((r, [center[0] - offset * a[0], center[1] - offset * a[1]]))
    for groups in (([(0, 0)], _TILTS[:4]), (_TILTS[4:],)):
        for dz in CROSS_UP:
            z = max(z_low + dz, z0)
            for group in groups:
                best = None
                for r, t in targets:
                    for dr, dp in group:
                        up = motion.plan_move(arm, q, xyz=[x0, y0, z], rpy=[rpy0[0] + dr, rpy0[1] + dp, rpy0[2]],
                                              q_other=q_o, line_only=True)
                        if not up.get("ok"):
                            continue
                        lev = motion.plan_move(arm, np.asarray(up["path"][-1]), xyz=[t[0], t[1], z],
                                               rpy=[r[0] + dr, r[1] + dp, r[2]], q_other=q_o, line_only=True)
                        if lev.get("ok") and (best is None or up["steps"] + lev["steps"] < best[0]):
                            best = (up["steps"] + lev["steps"], r, t, z, (dr, dp))
                        if lev.get("ok"):
                            break
                if best is not None:
                    return best[1:]
    r, t = targets[0]
    return r, t, max(z_low, z0), None


def _grip_rpy(arms, arm, xyz, grip_yaw):
    best = ([0.0, 0.0, float(grip_yaw)], None)
    for cand in (best[0], _flip(best[0])):
        n = _planned_steps(arms, arm, xyz, cand, line=False)
        if n is not None and (best[1] is None or n < best[1]):
            best = (cand, n)
    return best[0]


def _steps(st):
    return st.get("steps_used") if isinstance(st, dict) else None


def _done(ok, robo, start, code=None, message="", reply=None, **result):
    arms, st = _status(robo)
    if arms is not None:
        result.setdefault("tcp", {a: arms[a]["tcp"] for a in ("left", "right")})
    used = _steps(st)
    result["steps"] = (used - start) if None not in (used, start) else None
    if not ok:
        out = _fail(code, message, reply or st, **result)
        out["steps_used"], out["steps_left"] = used, (st or {}).get("steps_left")
        return out
    return {"ok": True, "result": result, "error": None, "steps_used": used, "steps_left": (st or {}).get("steps_left")}


def _aside(robo, arm, center, z):
    arms, _ = _status(robo)
    x, y, z0 = arms[arm]["tcp"]["xyz"]
    x_aside = center[0] + (ASIDE if arm == "right" else -ASIDE)
    if (x - x_aside) * (1 if arm == "right" else -1) >= -0.005:
        return {"ok": True, "moved": False}
    return transfer(robo, arm, [x_aside, y, max(z, z0)], clear_z=max(z, z0), either_yaw=False)


def _piece_info(piece):
    if isinstance(piece, dict):
        res = piece.get("result") if isinstance(piece.get("result"), dict) else piece
        c = res.get("center_xyz")
        return ([float(c[0]), float(c[1])] if c else None), res
    if piece is not None and len(piece) >= 2:
        return [float(piece[0]), float(piece[1])], {}
    return None, {}


def _message(r):
    return (r.get("error") or {}).get("message", "")


def _place(robo, arm, piece, center, top_z, kind, grip_dz, grip_yaw, place_yaw):
    if arm not in ("left", "right"):
        return _fail("bad_arguments", "arm must be 'left' or 'right'")
    other = "right" if arm == "left" else "left"
    xy, info = _piece_info(piece)
    if xy is None or center is None or len(center) < 2 or top_z is None:
        return _fail("bad_arguments", "give the piece (its locate result or [x, y]), center [x, y] and top_z")
    center, top_z = [float(center[0]), float(center[1])], float(top_z)
    arms, st = _status(robo)
    if arms is None:
        return _fail("status_failed", "robo.status() failed", st)
    start = _steps(st)
    me = arms[arm]
    if me.get("gripper", 1.0) < 0.5 and (me.get("gap") or 0.0) > HOLDING_GAP:
        return _fail("holding", f"the {arm} gripper holds something; the tool grips the {kind} itself: "
                                "set the held piece down and open the gripper first", st)
    empty_clear = top_z + FINGER_DZ + CLEAR
    done = []

    r = _aside(robo, other, center, empty_clear)
    if not r.get("ok"):
        return _done(False, robo, start, _code(r) or "failed", f"moving the {other} arm aside: {_message(r)}", r,
                     stage="other_arm_aside", done=done)
    if r.get("moved", True):
        done.append("other_arm_aside")
    if me.get("gripper", 1.0) < 0.99:
        robo.gripper(arm, 1)
    arms, _ = _status(robo)
    grip_z = TABLE_Z + grip_dz
    first_z = TABLE_Z + HOVER_DZ if kind == "roof" else grip_z
    grip_rpy = _grip_rpy(arms, arm, [xy[0], xy[1], TABLE_Z + HOVER_DZ], grip_yaw)
    rpy0 = arms[arm]["tcp"]["rpy"]
    if abs(rpy0[0]) > 30 or abs(rpy0[1]) > 30:
        x0, y0, z0 = arms[arm]["tcp"]["xyz"]
        r = robo.move(arm, xyz=[x0, y0, max(z0, empty_clear)], rpy=grip_rpy)
        if not r.get("ok"):
            return _done(False, robo, start, _code(r), "turning to point down: " + _message(r), r,
                         stage="point_down", done=done)

    r = transfer(robo, arm, [xy[0], xy[1], first_z], rpy=grip_rpy, clear_z=empty_clear, either_yaw=False)
    if not r.get("ok"):
        return _done(False, robo, start, _code(r), "to the piece: " + _message(r), r, stage="approach", done=done)
    done.append("approach")
    measured = None
    if kind == "roof":
        grip_xy = list(xy)
        view = _look(robo, arm)
        if view is not None:
            here = view[3]
            ends, axis = _ends(view, here[:2], TABLE_Z, (-1, 1))
            if -1 in ends and 1 in ends and ends[-1] < -0.005 < 0.005 < ends[1]:
                shift = (ends[-1] + ends[1]) / 2.0
                if abs(shift) <= MAX_SHIFT:
                    grip_xy = [here[0] + shift * axis[0], here[1] + shift * axis[1]]
                    measured = {"shift_mm": round(shift * 1000, 1),
                                "ends_mm": [round(ends[-1] * 1000, 1), round(ends[1] * 1000, 1)]}
        r, tilt = _leg(robo, arm, [grip_xy[0], grip_xy[1], grip_z], grip_rpy, 1.0)
        if tilt is None:
            return _done(False, robo, start, _code(r), "down to the roof: " + _message(r), r, stage="grip", done=done)
    robo.gripper(arm, 0)
    arms, _ = _status(robo)
    if (arms[arm].get("gap") or 0.0) <= HOLDING_GAP:
        robo.gripper(arm, 1)
        return _done(False, robo, start, "missed", f"the gripper closed on nothing at "
                     f"{[round(v, 4) for v in arms[arm]['tcp']['xyz']]}: locate the {kind} again", stage="grip",
                     done=done)
    done.append("grip")
    hang = arms[arm]["tcp"]["xyz"][2] - TABLE_Z
    L, W, top = info.get("length_m"), info.get("width_m"), info.get("top_z")
    sure = ((info.get("quality") or {}).get("height_source") == "measured" and None not in (L, W, top)
            and W < 0.75 * L and abs((arms[arm].get("gap") or 0.0) - W) < 0.3 * W)
    thick = float(top) - TABLE_Z if sure else 2.0 * hang
    offset = 0.0
    if kind == "plank" and sure:
        view = _look(robo, arm)
        if view is not None:
            ends, _ = _ends(view, view[3][:2], float(top), (-1,))
            if -1 in ends and abs(ends[-1] + float(L) / 2.0) <= MAX_SHIFT:
                offset = ends[-1] + float(L) / 2.0
                measured = {"offset_mm": round(offset * 1000, 1), "far_end_mm": round(ends[-1] * 1000, 1)}

    z_rest = top_z + hang
    arms, _ = _status(robo)
    place_rpy, target, cross, _ = _carry_plan(arms, arm, center, offset, place_yaw, z_rest + CLEAR)
    above = min(z_rest + NEAR, cross)
    r = transfer(robo, arm, [target[0], target[1], above], rpy=place_rpy, clear_z=cross, either_yaw=False)
    if not r.get("ok") and _code(r) == "collision" and "other_arm_aside" not in done:
        p = transfer(robo, other, [center[0] + (ASIDE if other == "right" else -ASIDE),
                                   arms[other]["tcp"]["xyz"][1], max(empty_clear, arms[other]["tcp"]["xyz"][2])],
                     clear_z=max(empty_clear, arms[other]["tcp"]["xyz"][2]), either_yaw=False)
        if p.get("ok"):
            done.append("other_arm_aside")
            r = transfer(robo, arm, [target[0], target[1], above], rpy=place_rpy, clear_z=cross, either_yaw=False)
    if not r.get("ok"):
        return _done(False, robo, start, _code(r), "carrying it: " + _message(r), r, stage="carry", done=done,
                     holding=True, cross_z=round(cross, 4))
    done.append("carry")
    reached = (r.get("result") or {}).get("tcp") or {}
    z_now = reached.get("xyz", [0, 0, above])[2]
    hold_rpy = list(reached.get("rpy") or place_rpy)

    rested = z_now > above + CONTACT
    goal = z_rest - PRESS
    while not rested and goal >= z_rest - MAX_DOWN - 1e-9:
        r, tilt = _leg(robo, arm, [target[0], target[1], goal], hold_rpy, SLOW)
        if tilt is None:
            return _done(False, robo, start, _code(r), "lowering it: " + _message(r), r, stage="lower", done=done,
                         holding=True)
        z_now = r["result"]["tcp"]["xyz"][2]
        rested = z_now > goal + CONTACT
        goal -= STEP_DOWN
    if not rested:
        return _done(False, robo, start, "no_contact", f"lowered {round(MAX_DOWN * 1000)} mm below the expected rest "
                     "without touching anything; still holding it: look at the images", stage="lower", done=done,
                     holding=True)
    done.append("rest")
    robo.gripper(arm, 1)
    done.append("release")
    arms, _ = _status(robo)
    rest = arms[arm]["tcp"]["xyz"]
    axis = _camera_axis(rpy=place_rpy)
    piece_c = [rest[0] + offset * axis[0], rest[1] + offset * axis[1]]

    r = transfer(robo, arm, [rest[0], rest[1], cross], clear_z=cross, either_yaw=False)
    if not r.get("ok") and _code(r) in _REACH_ERRORS:
        side = 1.0 if arm == "right" else -1.0
        arms, _ = _status(robo)
        for d in SLIDES:
            slide = [rest[0] + side * d, rest[1], rest[2]]
            if _planned_steps(arms, arm, slide, arms[arm]["tcp"]["rpy"]) is None:
                continue
            s, t = _leg(robo, arm, slide, arms[arm]["tcp"]["rpy"], 1.0)
            if t is None:
                continue
            r = transfer(robo, arm, [slide[0], slide[1], cross], clear_z=cross, either_yaw=False)
            break
    if not r.get("ok"):
        return _done(False, robo, start, _code(r), "leaving after the release: " + _message(r), r, stage="leave",
                     done=done, center=[round(v, 4) for v in piece_c], rest_z=round(rest[2], 4))
    done.append("leave")
    if _aside(robo, arm, center, cross).get("ok"):
        done.append("aside")
    return _done(True, robo, start, center=[round(v, 4) for v in piece_c], top_z=round(rest[2] - hang + thick, 4),
                 rest_z=round(rest[2], 4), rest_dz_mm=round((rest[2] - z_rest) * 1000, 1), hang=round(hang, 4),
                 cross_z=round(cross, 4), rpy=[round(v, 1) for v in place_rpy],
                 grip_rpy=[round(v, 1) for v in grip_rpy], measured=measured, done=done)
