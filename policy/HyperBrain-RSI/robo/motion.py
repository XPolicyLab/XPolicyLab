import math

import numpy as np

from robo import kinematics as kin

MAX_JOINT_STEP = 0.10
JOINT_END_CAP = 0.15
WRIST_CAP = 0.25
CHECK_JOINT_STEP = 0.05
MAX_TCP_STEP = 0.02
RAMP_STEPS = 2
CRUISE = 2.0
STEADY_JOINT_STEP = 0.05
LINE_POS_RES = 0.005
LINE_ROT_RES = math.radians(2.0)
LINE_JUMP = 0.25
LINE_TOL = (1e-3, math.radians(0.5))
TABLE_Z = 0.765
TABLE_MARGIN = 0.005
FINGER_MARGIN = -0.004
SELF_MARGIN = 0.005
ARM_MARGIN = 0.02
HANDOVER_MARGIN = -0.02

R_NEUTRAL = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])

CAPSULES = [
    ("base_link", (0, 0, 0), (0, 0, 0.06), 0.035),
    ("link1", (0, 0, 0), (0.02, 0, 0.04), 0.04),
    ("link2", (0, 0, 0), (-0.262, 0, 0), 0.038),
    ("link3", (0, 0, 0), (0.05, 0, -0.054), 0.03),
    ("link3", (0.05, 0, -0.055), (0.25, 0, -0.055), 0.033),
    ("link4", (0.02, 0, -0.012), (0.065, 0, -0.06), 0.043),
    ("link5", (0, 0, 0.025), (0.005, 0, 0.092), 0.035),
    ("link6", (0.01, 0, 0), (0.06, 0, 0), 0.035),
    ("link6", (0.07, -0.077, 0), (0.07, 0.077, 0), 0.012),
    ("link6", (0.06, -0.03, 0.045), (0.06, 0.03, 0.045), 0.025),
    ("link7", (0.0, -0.005, 0), (0.063, -0.02, 0), 0.008),
    ("link8", (0.0, 0.005, 0), (0.063, 0.02, 0), 0.008),
]
RADII = np.array([c[3] for c in CAPSULES])
NAMES = [c[0] for c in CAPSULES]
IS_FINGER = np.array([n in ("link7", "link8") for n in NAMES])
IS_GRIPPER = np.array([n in ("link6", "link7", "link8") for n in NAMES])
TABLE_CHECKED = np.array([n not in ("base_link", "link1") for n in NAMES])
TABLE_MARGINS = np.where(IS_FINGER, FINGER_MARGIN, TABLE_MARGIN)
SELF_I, SELF_J = np.array([(i, j) for i in np.flatnonzero(IS_GRIPPER) for j, n in enumerate(NAMES)
                           if n in ("base_link", "link1", "link2", "link3")]).T
ARM_I, ARM_J = np.repeat(np.arange(len(NAMES)), len(NAMES)), np.tile(np.arange(len(NAMES)), len(NAMES))
ARM_MARGINS = np.where(IS_GRIPPER[ARM_I] & IS_GRIPPER[ARM_J], HANDOVER_MARGIN, ARM_MARGIN)


def finger_from_command(value):
    return float(np.clip(-0.01 + 0.054 * float(value), 0.0, kin.FINGER_MAX))


def rpy_matrix(rpy_deg):
    r, p, y = np.radians(np.asarray(rpy_deg, float))
    return kin.rot_axis(2, y) @ kin.rot_axis(1, p) @ kin.rot_axis(0, r)


def matrix_rpy(R):
    M = R @ R_NEUTRAL.T
    pitch = math.asin(float(np.clip(-M[2, 0], -1.0, 1.0)))
    if abs(M[2, 0]) < 1 - 1e-9:
        roll, yaw = math.atan2(M[2, 1], M[2, 2]), math.atan2(M[1, 0], M[0, 0])
    else:
        roll, yaw = 0.0, math.atan2(-M[0, 1], M[1, 1])
    return np.degrees([roll, pitch, yaw])


def tcp_state(arm, q):
    T = kin.tcp_pose(arm, np.asarray(q, float))
    return {"xyz": np.round(T[:3, 3], 4).tolist(), "rpy": np.round(matrix_rpy(T[:3, :3]), 1).tolist()}


def target_pose(arm, q_now, xyz=None, rpy=None, relative=False):
    T = kin.tcp_pose(arm, q_now)
    p, R = T[:3, 3].copy(), T[:3, :3].copy()
    if xyz is not None:
        xyz = np.asarray(xyz, float).reshape(-1)
        if xyz.shape != (3,) or not np.all(np.isfinite(xyz)):
            raise ValueError("xyz must be three numbers (metres)")
        p = p + xyz if relative else xyz
    if rpy is not None:
        rpy = np.asarray(rpy, float).reshape(-1)
        if rpy.shape != (3,) or not np.all(np.isfinite(rpy)):
            raise ValueError("rpy must be three angles in degrees")
        R = rpy_matrix(rpy) @ (R if relative else R_NEUTRAL)
    return p, R


def capsules(arm, q, finger=kin.FINGER_MAX):
    frames = kin.fk(arm, q, finger)
    seg = np.empty((len(CAPSULES), 2, 3))
    for i, (link, a, b, _) in enumerate(CAPSULES):
        T = frames[link]
        seg[i, 0] = T[:3, :3] @ a + T[:3, 3]
        seg[i, 1] = T[:3, :3] @ b + T[:3, 3]
    return seg


def segment_distance(p1, q1, p2, q2):
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a = np.einsum("ij,ij->i", d1, d1)
    e = np.einsum("ij,ij->i", d2, d2)
    b = np.einsum("ij,ij->i", d1, d2)
    c = np.einsum("ij,ij->i", d1, r)
    f = np.einsum("ij,ij->i", d2, r)
    denom = a * e - b * b
    s = np.clip((b * f - c * e) / np.where(denom > 1e-12, denom, np.inf), 0, 1)
    t = (b * s + f) / e
    s = np.where(t < 0, np.clip(-c / a, 0, 1), np.where(t > 1, np.clip((b - c) / a, 0, 1), s))
    t = np.clip(t, 0, 1)
    return np.linalg.norm(p1 + d1 * s[:, None] - p2 - d2 * t[:, None], axis=1)


def clearances(arm, q, finger=kin.FINGER_MAX, other=None):
    seg = capsules(arm, q, finger)
    low = np.where(TABLE_CHECKED, np.minimum(seg[:, 0, 2], seg[:, 1, 2]) - RADII - TABLE_Z - TABLE_MARGINS, np.inf)
    i = int(np.argmin(low))
    out = {"table": (float(low[i]), NAMES[i])}
    d = segment_distance(seg[SELF_I, 0], seg[SELF_I, 1], seg[SELF_J, 0], seg[SELF_J, 1]) - RADII[SELF_I] - RADII[SELF_J] - SELF_MARGIN
    k = int(np.argmin(d))
    out["self"] = (float(d[k]), f"{NAMES[SELF_I[k]]} vs {NAMES[SELF_J[k]]}")
    if other is not None:
        seg2 = capsules(*other)
        d = segment_distance(seg[ARM_I, 0], seg[ARM_I, 1], seg2[ARM_J, 0], seg2[ARM_J, 1]) - RADII[ARM_I] - RADII[ARM_J] - ARM_MARGINS
        k = int(np.argmin(d))
        out["arms"] = (float(d[k]), f"{arm} {NAMES[ARM_I[k]]} vs {other[0]} {NAMES[ARM_J[k]]}")
    return out


def violation(arm, check, value, detail):
    cm = -value * 100
    if check == "table":
        return f"the {detail} of the {arm} arm would go {cm:.1f} cm too low (table top z = {TABLE_Z})"
    if check == "self":
        return f"the {arm} gripper would hit its own arm ({detail}, {cm:.1f} cm too close)"
    return f"the arms would collide ({detail}, {cm:.1f} cm too close)"


def first_violation(arm, qs, start, finger, other=None):
    for n, q in enumerate(qs):
        o = None if other is None else (other[0], other[1][n], other[2])
        for check, (value, detail) in clearances(arm, q, finger, o).items():
            if value < 0 and value < start[check][0] - 1e-4:
                return {"code": "collision", "check": check, "step": n + 1, "message": violation(arm, check, value, detail)}
    return None


def step_marks(total, cruise=1.0):
    n = max(1, math.ceil(total - 1e-9))
    middle = total - 2 * RAMP_STEPS
    if cruise > 1.0 and middle > 0:
        m = max(1, math.ceil(middle / cruise - 1e-9))
        if 2 * RAMP_STEPS + m < n:
            head = np.arange(1, RAMP_STEPS + 1, dtype=float)
            return np.r_[head, RAMP_STEPS + middle * np.arange(1, m + 1) / m, total - RAMP_STEPS + head]
    return np.linspace(0, total, n + 1)[1:]


def cruise_factor(speed):
    return max(1.0, min(CRUISE, 2.0 / speed))


def retime(qs, tcp, speed=1.0, ramp=True, joint_step=None, steady=False):
    qs, tcp = np.asarray(qs, float), np.asarray(tcp, float)
    step = MAX_JOINT_STEP if joint_step is None else joint_step
    limit = np.full(qs.shape[1], min(step * min(speed, 2.0), JOINT_END_CAP))
    if speed > 2.0:
        limit[-1] = max(limit[-1], min(step * speed, WRIST_CAP))
    if steady:
        limit = np.full(qs.shape[1], STEADY_JOINT_STEP * min(speed, 2.0))
        limit[-1] = STEADY_JOINT_STEP * speed
    cost = np.maximum((np.abs(np.diff(qs, axis=0)) / limit).max(axis=1),
                      np.linalg.norm(np.diff(tcp, axis=0), axis=1) / (MAX_TCP_STEP * min(speed, 2.0)))
    cum = np.r_[0.0, np.cumsum(cost)]
    s = step_marks(cum[-1], cruise_factor(speed) if ramp and not steady else 1.0)
    path = np.stack([np.interp(s, cum, qs[:, j]) for j in range(qs.shape[1])], axis=1)
    path[-1] = qs[-1]
    return list(path)


def checked(arm, qs, tcp, speed, start, finger, other, steady=False):
    path = retime(qs, tcp, speed=speed, steady=steady)
    fine = retime(qs, tcp, speed=min(speed, 1.0), ramp=False, joint_step=CHECK_JOINT_STEP)
    held = None if other is None else (other[0], [other[1]] * len(fine), other[2])
    return path, first_violation(arm, fine, start, finger, held)


def line_waypoints(arm, q_now, p1, R1):
    T0 = kin.tcp_pose(arm, q_now)
    p0, R0 = T0[:3, 3], T0[:3, :3]
    w = kin.rotvec(R0.T @ R1)
    n = max(1, math.ceil(np.linalg.norm(p1 - p0) / LINE_POS_RES), math.ceil(np.linalg.norm(w) / LINE_ROT_RES))
    qs, pts, q = [q_now], [p0], q_now
    for i in range(1, n + 1):
        s = i / n
        T6 = kin.link6_from_tcp(kin.transform(p0 + (p1 - p0) * s, R0 @ kin.rotvec_to_mat(w * s)))
        q_next, dp, dr = kin.ik_local(arm, T6[:3, 3], T6[:3, :3], q, iters=30)
        if dp > LINE_TOL[0] or dr > LINE_TOL[1] or np.abs(q_next - q).max() > LINE_JUMP:
            return None
        q = q_next
        qs.append(q)
        pts.append(p0 + (p1 - p0) * s)
    return np.array(qs), np.array(pts)


def goal_solutions(arm, q_now, p1, R1, ik):
    T6 = kin.link6_from_tcp(kin.transform(p1, R1))
    pos, quat = T6[:3, 3], kin.mat_to_quat(T6[:3, :3])
    if hasattr(ik, "solutions"):
        sols = ik.solutions(arm, pos, quat, q_now)
    else:
        sol = ik.solve(arm, pos, quat, q_now)
        sols = [] if sol is None else [np.asarray(sol, float)]
    sols = [q for q in sols if kin.in_limits(q)]
    return sorted(sols, key=lambda q: np.abs(q - q_now).max())


def failed(code, message, target=None):
    return {"ok": False, "path": [], "mode": None, "steps": 0, "target": target, "error": {"code": code, "message": message}}


def plan_arm(arm, q_now, xyz=None, rpy=None, relative=False, ik=None, finger=kin.FINGER_MAX, other=None, speed=1.0,
             line_only=False, steady=False):
    ik = ik or default_ik()
    q_now = np.asarray(q_now, float).reshape(-1)
    try:
        p1, R1 = target_pose(arm, q_now, xyz, rpy, relative)
    except ValueError as exc:
        return failed("bad_arguments", str(exc))
    target = {"xyz": np.round(p1, 4).tolist(), "rpy": np.round(matrix_rpy(R1), 1).tolist()}
    start = clearances(arm, q_now, finger, other)

    error = None

    line = line_waypoints(arm, q_now, p1, R1)
    if line is not None:
        path, error = checked(arm, *line, speed, start, finger, other, steady)
        if error is None:
            return {"ok": True, "path": path, "mode": "line", "steps": len(path), "target": target, "error": None}
    if line_only:
        if error is not None:
            return failed(error["code"], error["message"] + " on the straight line", target)
        return failed("no_line", f"no straight line for the {arm} arm to xyz={target['xyz']} rpy={target['rpy']}: "
                      "part of it is out of reach. Nothing moved. Lift or back away first, or split the move", target)

    sols = goal_solutions(arm, q_now, p1, R1, ik)
    if not sols:
        last = getattr(ik, "last", None)
        hint = f"; the nearest pose IK found is {last[0] * 100:.1f} cm / {math.degrees(last[1]):.0f} deg off" if last else ""
        return failed("unreachable", f"the {arm} arm cannot reach xyz={target['xyz']} rpy={target['rpy']}{hint}", target)
    for q1 in sols[:4]:
        n = max(2, math.ceil(np.abs(q1 - q_now).max() / CHECK_JOINT_STEP))
        qs = q_now + (q1 - q_now) * np.linspace(0, 1, n + 1)[:, None]
        pts = np.array([kin.tcp_pose(arm, q)[:3, 3] for q in qs])
        path, bad = checked(arm, qs, pts, speed, start, finger, other, steady)
        if bad is None:
            return {"ok": True, "path": path, "mode": "joint", "steps": len(path), "target": target, "error": None}
        error = error or bad
    return failed(error["code"], error["message"], target)


def plan_move(arm, q_now, xyz=None, rpy=None, relative=False, ik=None, finger=kin.FINGER_MAX, q_other=None,
              finger_other=kin.FINGER_MAX, speed=1.0, line_only=False, steady=False):
    if arm not in kin.ARMS:
        return failed("bad_arguments", f"arm must be 'left' or 'right', not {arm!r}")
    other = None if q_other is None else (other_arm(arm), np.asarray(q_other, float).reshape(-1), finger_other)
    return plan_arm(arm, q_now, xyz, rpy, relative, ik, finger, other, speed, line_only, steady)


def path_offset(arm, q_start, path, target_xyz):
    p0, p1 = kin.tcp_pose(arm, np.asarray(q_start, float))[:3, 3], np.asarray(target_xyz, float)
    pts = np.array([kin.tcp_pose(arm, np.asarray(q, float))[:3, 3] for q in path]) if len(path) else p0[None]
    d = p1 - p0
    t = np.clip((pts - p0) @ d / max(float(d @ d), 1e-12), 0.0, 1.0)
    return float(np.linalg.norm(pts - (p0 + t[:, None] * d), axis=1).max())


def goal_clear(arm, q_now, xyz=None, rpy=None, relative=False, ik=None, finger=kin.FINGER_MAX, q_other=None,
               finger_other=kin.FINGER_MAX):
    ik = ik or default_ik()
    q_now = np.asarray(q_now, float).reshape(-1)
    try:
        p1, R1 = target_pose(arm, q_now, xyz, rpy, relative)
    except ValueError:
        return False
    other = None if q_other is None else (other_arm(arm), np.asarray(q_other, float).reshape(-1), finger_other)
    start = clearances(arm, q_now, finger, other)
    held = None if other is None else (other[0], [other[1]], other[2])
    return any(first_violation(arm, [q], start, finger, held) is None for q in goal_solutions(arm, q_now, p1, R1, ik))


def reachable_instead(arm, q_now, xyz=None, rpy=None, relative=False, ik=None, finger=kin.FINGER_MAX, q_other=None,
                      finger_other=kin.FINGER_MAX):
    ik = ik or default_ik()
    q_now = np.asarray(q_now, float).reshape(-1)
    try:
        p1, R1 = target_pose(arm, q_now, xyz, rpy, relative)
    except ValueError:
        return []
    roll, pitch, yaw = (float(v) for v in matrix_rpy(R1))
    p = [round(float(v), 4) for v in p1]

    def fits(a, q, point, angles, f, q_o, f_o):
        return goal_clear(a, q, point, angles, False, ik, f, q_o, f_o)

    def first(candidates):
        for point, angles, text in candidates:
            if fits(arm, q_now, point, angles, finger, q_other, finger_other):
                return [{"what": text, "arm": arm, "xyz": point, "rpy": angles}]
        return []

    same = [round(roll, 1), round(pitch, 1), round(yaw, 1)]
    out = first(([p[0], p[1], round(p[2] + dz, 4)], same, f"xyz=[{p[0]}, {p[1]}, {round(p[2] + dz, 3)}] ({abs(dz) * 100:.0f} cm "
                 f"{'lower' if dz < 0 else 'higher'}, same rpy)") for dz in (-0.03, -0.06, -0.10) if p[2] + dz >= TABLE_Z + 0.015)
    out += first(([p[0], p[1], round(p[2] + dz, 4)], same, f"xyz=[{p[0]}, {p[1]}, {round(p[2] + dz, 3)}] ({dz * 100:.0f} cm higher, "
                  "same rpy)") for dz in (0.03, 0.06))
    out += first((p, [t, round(pitch, 1), round(yaw, 1)], f"rpy=[{t:.0f}, {pitch:.0f}, {yaw:.0f}] at the same xyz (the hand leans "
                  "further forward)") for t in (30.0, 45.0, 60.0, 90.0) if t > roll + 5.0)
    turned = [((yaw + t + 180.0) % 360.0 - 180.0, t) for t in (90.0, -90.0, 45.0, -45.0, 180.0)]
    out += first((p, [round(roll, 1), round(pitch, 1), round(y, 1)], f"rpy=[{roll:.0f}, {pitch:.0f}, {y:.0f}] at the same xyz (yaw "
                  f"turned {t:+.0f})") for y, t in turned)
    if q_other is not None:
        o = other_arm(arm)
        if fits(o, np.asarray(q_other, float).reshape(-1), p, same, finger_other, q_now, finger):
            out.append({"what": f"the {o} arm reaches this exact pose", "arm": o, "xyz": p, "rpy": same})
    return out


def arm_gap(arm, q_start, path, finger, other):
    seg2 = capsules(*other)
    best = np.inf
    for q in [q_start, *path]:
        seg = capsules(arm, q, finger)
        d = segment_distance(seg[ARM_I, 0], seg[ARM_I, 1], seg2[ARM_J, 0], seg2[ARM_J, 1]) - RADII[ARM_I] - RADII[ARM_J]
        best = min(best, float(d.min()))
    return max(0.0, best)


def plan_curobo(arm, q_now, planner, xyz=None, rpy=None, relative=False, finger=kin.FINGER_MAX, q_other=None,
                finger_other=kin.FINGER_MAX, speed=1.0, steady=False):
    q_now = np.asarray(q_now, float).reshape(-1)
    try:
        p1, R1 = target_pose(arm, q_now, xyz, rpy, relative)
    except ValueError as exc:
        return failed("bad_arguments", str(exc))
    target = {"xyz": np.round(p1, 4).tolist(), "rpy": np.round(matrix_rpy(R1), 1).tolist()}
    other = None if q_other is None else (other_arm(arm), np.asarray(q_other, float).reshape(-1), finger_other)
    T6 = kin.link6_from_tcp(kin.transform(p1, R1))
    r = planner.plan(arm, q_now, T6[:3, 3], kin.mat_to_quat(T6[:3, :3]), other_q=None if other is None else other[1])
    if not r["ok"] or len(r["path"]) == 0:
        return failed("collision", f"cuRobo found no collision-free path for the {arm} arm either", target)
    qs = np.vstack([q_now[None], np.asarray(r["path"], float)])
    path, bad = checked(arm, qs, [kin.tcp_pose(arm, q)[:3, 3] for q in qs], speed, clearances(arm, q_now, finger, other),
                        finger, other, steady)
    if not all(kin.in_limits(q) for q in path):
        return failed("collision", "cuRobo's path leaves the joint limits", target)
    if bad is not None:
        return failed(bad["code"], "on cuRobo's path " + bad["message"], target)
    return {"ok": True, "path": path, "mode": "curobo", "steps": len(path), "target": target, "error": None}


def plan_move_both(q_now, targets, ik=None, finger=None, speed=1.0, steady=False):
    ik = ik or default_ik()
    finger = {a: kin.FINGER_MAX for a in kin.ARMS} | (finger or {})
    q_now = {a: np.asarray(q_now[a], float).reshape(-1) for a in kin.ARMS}
    plans = {}
    for arm in kin.ARMS:
        t = targets.get(arm)
        if t is None:
            plans[arm] = {"path": [q_now[arm]], "mode": "hold", "target": tcp_state(arm, q_now[arm])}
            continue
        o = other_arm(arm)
        plans[arm] = plan_arm(arm, q_now[arm], t.get("xyz"), t.get("rpy"), bool(t.get("relative", False)), ik,
                              finger[arm], (o, q_now[o], finger[o]), speed, line_only=t.get("path") == "line",
                              steady=steady)
        if not plans[arm]["ok"]:
            return {"ok": False, "paths": {}, "steps": 0, "modes": {}, "targets": {}, "error": plans[arm]["error"]}
    n = max(len(p["path"]) for p in plans.values())
    paths = {a: stretch(plans[a]["path"], q_now[a], n) for a in kin.ARMS}
    start = clearances("left", q_now["left"], finger["left"], ("right", q_now["right"], finger["right"]))["arms"][0]
    for i in range(n):
        value, detail = clearances("left", paths["left"][i], finger["left"], ("right", paths["right"][i], finger["right"]))["arms"]
        if value < 0 and value < start - 1e-4:
            return {"ok": False, "paths": {}, "steps": 0, "modes": {}, "targets": {},
                    "error": {"code": "collision", "message": violation("left", "arms", value, detail)
                              + f" at step {i + 1} of {n}; move the arms one at a time"}}
    return {"ok": True, "paths": paths, "steps": n, "modes": {a: plans[a]["mode"] for a in kin.ARMS},
            "targets": {a: plans[a]["target"] for a in kin.ARMS}, "error": None}


def stretch(path, q_start, n):
    if len(path) == n:
        return [np.asarray(q, float) for q in path]
    qs = np.r_[np.asarray(q_start, float)[None], np.asarray(path, float)]
    s_old = np.linspace(0, 1, len(qs))
    s_new = np.linspace(0, 1, n + 1)[1:]
    out = np.stack([np.interp(s_new, s_old, qs[:, j]) for j in range(qs.shape[1])], axis=1)
    out[-1] = qs[-1]
    return list(out)


def other_arm(arm):
    return "right" if arm == "left" else "left"


_IK = None


def default_ik():
    global _IK
    if _IK is None:
        _IK = kin.NumpyIK()
    return _IK
