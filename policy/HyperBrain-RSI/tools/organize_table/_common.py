import math

import numpy as np

from robo import calib
from robo import kinematics as kin
from robo import motion as mo

TABLE_Z = 0.765
LOW_Z = 0.775
TIP = 0.0076
OPEN_GAP = 2 * kin.FINGER_MAX
BASE = {"left": (-0.30, -0.45), "right": (0.30, -0.45)}
PARK = {"left": ([-0.30, -0.20, 1.12], [45.0, 0.0, -15.0]), "right": ([0.30, -0.12, 1.10], [30.0, 0.0, 20.0])}
LOOK_DRAWER = ([-0.30, -0.12, 1.15], [60.0, 0.0, 50.0])
EMPTY = 2.0
HELD = 1.5
DOWN = 1.0
CLEAR = 0.03
ROOM = 0.05
SET = 0.003
EMPTY_GAP = 0.004
RESERVE = 45
LAG = 3
CLOSE_STEPS, OPEN_STEPS = 6, 8


def _res(x):
    return x["result"] if isinstance(x, dict) and isinstance(x.get("result"), dict) else x


def _code(reply):
    return (reply.get("error") or {}).get("code") if isinstance(reply, dict) else None


def _status(robo):
    st = robo.status()
    if not st.get("ok"):
        return None, st
    return (st.get("result") or {}).get("arms"), st


def _reply(ok, start_left, reply, code=None, message="", **result):
    left = reply.get("steps_left") if isinstance(reply, dict) else None
    if start_left is not None and left is not None:
        result["steps"] = start_left - left
    error = None if ok else {"code": code, "message": message}
    return {"ok": ok, "result": result, "error": error, "steps_used": (reply or {}).get("steps_used"),
            "steps_left": left}


def _wrap(a):
    a = (float(a) + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def _box(r):
    t = _res(r)
    if t is None:
        raise ValueError("no reading")
    if "top" in t and "x" in t:
        return dict(t)
    if not t.get("ok", True) or t.get("center_xyz") is None:
        raise ValueError("locate did not measure it")
    x, y, zc = (float(v) for v in t["center_xyz"])
    top = float(t["top_z"]) if t.get("top_z") is not None else zc
    if t.get("bottom_z") is not None:
        bottom = float(t["bottom_z"])
    elif t.get("height_m") is not None:
        bottom = top - float(t["height_m"])
    else:
        bottom = TABLE_Z
    bottom = max(TABLE_Z, min(bottom, top))
    yaw = float(t.get("yaw_deg") or 0.0)
    gy = t.get("grasp_yaw")
    src = (t.get("quality") or {}).get("height_source")
    return {"x": x, "y": y, "top": top, "bottom": bottom, "h": top - bottom,
            "length": float(t.get("length_m") or 0.0), "width": float(t.get("width_m") or 0.0), "yaw": yaw,
            "grasp_yaw": _wrap(float(gy)) if gy is not None else _wrap(yaw + 90.0),
            "measured": src in ("measured", "given") or (src or "").startswith("sibling")}


def _half(b):
    c, s = abs(math.cos(math.radians(b["yaw"]))), abs(math.sin(math.radians(b["yaw"])))
    L, W = b["length"] / 2.0, b["width"] / 2.0
    return L * c + W * s, L * s + W * c


def _inside(b, x, y, margin=0.0):
    c, s = math.cos(math.radians(b["yaw"])), math.sin(math.radians(b["yaw"]))
    dx, dy = x - b["x"], y - b["y"]
    u, v = dx * c + dy * s, -dx * s + dy * c
    return min(b["length"] / 2.0 - abs(u), b["width"] / 2.0 - abs(v)) - margin


def _in_box_frame(b, u, v):
    c, s = math.cos(math.radians(b["yaw"])), math.sin(math.radians(b["yaw"]))
    return b["x"] + u * c - v * s, b["y"] + u * s + v * c


def _over_path(items, a, b, room=0.06):
    ax, ay, bx, by = float(a[0]), float(a[1]), float(b[0]), float(b[1])
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    best = None
    for o in items:
        t = 0.0 if L2 < 1e-9 else max(0.0, min(1.0, ((o["x"] - ax) * dx + (o["y"] - ay) * dy) / L2))
        d = math.hypot(o["x"] - ax - t * dx, o["y"] - ay - t * dy)
        if d < room + 0.5 * max(o["length"], o["width"]) and (best is None or o["top"] > best):
            best = o["top"]
    return best


def _pointing(rpy):
    return mo.rpy_matrix(rpy) @ np.array([0.0, 0.0, -1.0])


def _hits(arm, q, boxes, margin=0.005, finger=kin.FINGER_MAX):
    seg = mo.capsules(arm, np.asarray(q, float), finger)
    for i, name in enumerate(mo.NAMES):
        if name not in ("link5", "link6", "link7", "link8"):
            continue
        for t in np.linspace(0.0, 1.0, 5):
            p = seg[i, 0] + t * (seg[i, 1] - seg[i, 0])
            for bname, b in boxes:
                if p[2] - mo.RADII[i] < b["top"] + margin and _inside(b, p[0], p[1], -(margin + mo.RADII[i])) > 0:
                    return bname
    return None


def _dips(arm, path, zmin):
    if isinstance(zmin, tuple):
        low, box, high = zmin
    else:
        low, box, high = zmin, None, None
    for qq in path:
        x, y, z = kin.tcp_pose(arm, qq)[:3, 3]
        need = high if box is not None and _inside(box, x, y, -0.03) > 0 else low
        if z < need:
            return True
    return False


def _plan(arm, q, q_other, xyz, rpy, speed, line=False, finger=kin.FINGER_MAX, zmin=None, boxes=()):
    p = mo.plan_move(arm, np.asarray(q, float), xyz=[float(v) for v in xyz],
                     rpy=None if rpy is None else [float(v) for v in rpy], finger=finger,
                     q_other=np.asarray(q_other, float), finger_other=kin.FINGER_MAX, speed=speed, line_only=line)
    if not p.get("ok"):
        return None
    path = p["path"]
    if zmin is not None and _dips(arm, path, zmin):
        if line or p.get("mode") == "line":
            return None
        return _plan(arm, q, q_other, xyz, rpy, speed, True, finger, zmin, boxes)
    if boxes:
        for qq in path[::3] + [path[-1]]:
            if _hits(arm, qq, boxes, finger=finger):
                return None
    return np.asarray(path[-1], float), len(path) + 2


def _cost(arm, q, q_other, plan, boxes=()):
    steps, moves = 0, 0
    for s in plan:
        if s[0] == "grip":
            steps += CLOSE_STEPS if s[1] == 0 else OPEN_STEPS
            continue
        if s[0] != "move":
            continue
        _, xyz, rpy, speed, line, finger, zmin = s
        r = _plan(arm, q, q_other, xyz, rpy, speed, line, finger, zmin, boxes)
        if r is None:
            return None
        q, n = r
        steps += n
        moves += 1
    return q, steps, moves


def _keep_rpy(arm, q):
    return mo.tcp_state(arm, np.asarray(q, float))["rpy"]


def _tcp(arm, q):
    return [float(v) for v in kin.tcp_pose(arm, np.asarray(q, float))[:3, 3]]


def _head_pixel(x, y, z):
    uv, depth = calib.head_camera().project([[x, y, z]])
    u, v = float(uv[0][0]), float(uv[0][1])
    if depth[0] <= 0 or not (0 <= u < calib.WIDTH and 0 <= v < calib.HEIGHT):
        return None
    return [int(round(u)), int(round(v))]


def _joints(robo):
    arms, st = _status(robo)
    if arms is None:
        return None, None, st
    return np.asarray(arms["left"]["joints"], float), np.asarray(arms["right"]["joints"], float), st


def _gap(robo, arm):
    arms, _ = _status(robo)
    return float((arms or {}).get(arm, {}).get("gap") or 0.0)


def _go(robo, arm, xyz, rpy, speed, line):
    return robo.move(arm, xyz=[round(float(v), 4) for v in xyz], rpy=None if rpy is None else [float(v) for v in rpy],
                     speed=speed, path="line" if line else "auto")


def _to_park(robo, arm):
    arms, _ = _status(robo)
    xyz = ((arms or {}).get(arm, {}).get("tcp") or {}).get("xyz") or [0, 0, 1]
    if xyz[2] < 0.90:
        robo.move(arm, xyz=[xyz[0], xyz[1], 0.95], speed=EMPTY, path="line")
    return robo.move(arm, xyz=PARK[arm][0], rpy=PARK[arm][1], speed=EMPTY)
