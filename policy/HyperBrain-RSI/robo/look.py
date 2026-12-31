import math

import numpy as np

from robo import calib, motion
from robo import kinematics as kin

TABLE_Z = motion.TABLE_Z
APPROX_Z = TABLE_Z + 0.03
ELEVATIONS = np.radians([35.0, 50.0, 65.0, 80.0])
AZIMUTHS = np.radians(np.arange(0.0, 360.0, 30.0))
ROLLS = np.radians(np.arange(-180.0, 180.0, 30.0))
N_DIST = 4
MIN_ANGLE = 25.0
FALLBACK_ANGLE = 15.0
EDGE_PX = 80
FINGER_V = 255
KEEPOUT = (0.08, 0.12)
GRIPPER_HALF = 0.045
REACH = 0.62
SHOULDER = {arm: kin.chain(arm, np.zeros(6))[1][:3, 3] for arm in kin.ARMS}
MIN_Z = TABLE_Z + 0.08
HIGH = (0.08, 0.20)
SIGHT_MARGIN = 0.01
N_IK = 40
N_PLAN = 3
MAX_PLAN = 10
STEP_SCALE = 100.0
ANGLE_CAP = 60.0
NEAR_WEIGHT = 0.2
HIGH_WEIGHT = 0.2
T_WRIST_LINK6 = np.linalg.inv(calib.T_LINK6_WRIST)
HEAD = calib.head_camera()


class _FixedIK:

    def __init__(self, q):
        self.q = np.asarray(q, float)
        self.last = None

    def solve(self, arm, pos, quat, seed=None):
        return self.q

    def solutions(self, arm, pos, quat, seed=None):
        return [self.q]


def _joints(state, arm):
    if f"{arm}_arm_joint_state" in state:
        return np.asarray(state[f"{arm}_arm_joint_state"], float).reshape(-1)
    return np.asarray(state[arm]["joints"], float).reshape(-1)


def _finger(state, arm):
    if f"{arm}_ee_joint_state" in state:
        g = float(np.asarray(state[f"{arm}_ee_joint_state"]).reshape(-1)[0])
    else:
        g = float(state[arm]["gripper"])
    return motion.finger_from_command(g)


def _point(p):
    p = np.asarray(p, float).reshape(-1)
    if p.shape == (2,):
        return np.r_[p, APPROX_Z]
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise ValueError("a point is [x, y] or [x, y, z] in metres")
    return p


def _views(aim, distances):
    az, el, ro, di = (a.reshape(-1) for a in np.meshgrid(AZIMUTHS, ELEVATIONS, ROLLS, distances, indexing="ij"))
    d = np.c_[np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), -np.sin(el)]
    x0 = np.c_[np.sin(az), -np.cos(az), np.zeros_like(az)]
    y0 = np.cross(d, x0)
    x = np.cos(ro)[:, None] * x0 + np.sin(ro)[:, None] * y0
    y = np.cross(d, x)
    R = np.stack([x, y, d], axis=2)
    return R, aim - di[:, None] * d, np.c_[az, el, ro, di]


def _project(R, C, pts):
    pc = np.einsum("nji,nmj->nmi", R, pts[None] - C[:, None])
    f, cx, cy = calib.K_WRIST[0, 0], calib.K_WRIST[0, 2], calib.K_WRIST[1, 2]
    z = pc[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.stack([f * pc[..., 0] / z + cx, f * pc[..., 1] / z + cy], axis=-1)
    return uv, z


def _seg_dist(p1, q1, p2, q2):
    eps = np.array([1e-9, 0, 0])
    return motion.segment_distance(p1, np.where(np.all(np.isclose(p1, q1), axis=1, keepdims=True), p1 + eps, q1),
                                   p2, np.where(np.all(np.isclose(p2, q2), axis=1, keepdims=True), p2 + eps, q2))


def _angle_to_head(d, aim):
    h = aim - HEAD.center
    h /= np.linalg.norm(h)
    return np.degrees(np.arccos(np.clip(d @ h, -1.0, 1.0)))


def _geometry(arm, aim, pts, distances, q_other, f_other, min_angle):
    R, C, par = _views(aim, distances)
    T6 = np.zeros((len(R), 4, 4))
    T6[:, :3, :3] = R @ T_WRIST_LINK6[:3, :3]
    T6[:, :3, 3] = C + R @ T_WRIST_LINK6[:3, 3]
    T6[:, 3, 3] = 1.0
    p6, ax = T6[:, :3, 3], T6[:, :3, 0]
    tcp = p6 + ax * kin.TCP_X
    tip = p6 + ax * kin.TIP_X
    ang = _angle_to_head(R[:, :, 2], aim)
    uv, z = _project(R, C, pts)
    inside = np.all((z > 0.05) & (uv[..., 0] >= EDGE_PX) & (uv[..., 0] <= calib.WIDTH - 1 - EDGE_PX)
                    & (uv[..., 1] >= EDGE_PX) & (uv[..., 1] <= FINGER_V), axis=1)
    low = np.minimum(np.minimum(C[:, 2], p6[:, 2]), tip[:, 2]) >= MIN_Z
    reach = np.linalg.norm(p6 - SHOULDER[arm], axis=1) <= REACH
    keep = np.ones(len(R), bool)
    for p in pts:
        a = np.repeat([[p[0], p[1], TABLE_Z]], len(R), 0)
        b = np.repeat([[p[0], p[1], TABLE_Z + KEEPOUT[1]]], len(R), 0)
        keep &= _seg_dist(p6, tip, a, b) >= KEEPOUT[0] + GRIPPER_HALF
    ok = (ang >= min_angle) & inside & low & reach & keep
    if q_other is not None and ok.any():
        seg = motion.capsules(motion.other_arm(arm), q_other, f_other)
        idx = np.flatnonzero(ok)
        for p in pts:
            for (s0, s1), r in zip(seg, motion.RADII):
                n = len(idx)
                dist = _seg_dist(C[idx], np.repeat(p[None], n, 0), np.repeat(s0[None], n, 0), np.repeat(s1[None], n, 0))
                ok[idx[dist < r + SIGHT_MARGIN]] = False
    i = np.flatnonzero(ok)
    return {"R": R[i], "C": C[i], "T6": T6[i], "tcp": tcp[i], "par": par[i], "angle": ang[i], "uv": uv[i],
            "tip_z": tip[i, 2]}


def _quality(angle, dist, tip_z, distances):
    span = max(distances[-1] - distances[0], 1e-9)
    high = np.clip((tip_z - TABLE_Z - HIGH[0]) / (HIGH[1] - HIGH[0]), 0.0, 1.0)
    return (np.minimum(angle, ANGLE_CAP) / ANGLE_CAP + NEAR_WEIGHT * (distances[-1] - dist) / span
            + HIGH_WEIGHT * high)


def _ik(arm, T6, q_now):
    seeds = [q_now] + [np.array(s, float) for s in ([0, 1.2, 1.0, 0, 0, 0], [0, 1.8, 1.6, -0.4, 0, 0],
                                                     [0, 0.6, 0.6, 0.6, 0, 0], [0, 2.2, 1.4, 0.8, 0, 0])]
    for s in seeds:
        q, dp, dr = kin.ik_local(arm, T6[:3, 3], T6[:3, :3], s, iters=60)
        if dp < 1e-3 and dr < math.radians(0.5) and kin.in_limits(q):
            return q
    return None


def view_poses(state, point_xyz=None, arm=None, distance=(0.18, 0.35), segment=None, min_angle=MIN_ANGLE,
               n_keep=N_PLAN):
    if point_xyz is None and segment is None:
        raise ValueError("give point_xyz or segment")
    pts = [] if segment is None else [_point(p) for p in segment]
    if point_xyz is not None:
        pts = [_point(point_xyz)] + pts
    pts = np.array(pts)
    aim = pts.mean(axis=0) if point_xyz is None else pts[0]
    if point_xyz is not None and len(pts) > 1:
        aim = (pts[0] + pts[1:].mean(axis=0)) / 2
    arms = kin.ARMS if arm is None else (arm,)
    if any(a not in kin.ARMS for a in arms):
        raise ValueError(f"arm must be 'left', 'right' or None, not {arm!r}")
    distances = np.linspace(distance[0], distance[1], N_DIST)
    q = {a: _joints(state, a) for a in kin.ARMS}
    f = {a: _finger(state, a) for a in kin.ARMS}

    def candidate_pool(angle_min, angle_max=None):
        pool = []
        for a in arms:
            o = motion.other_arm(a)
            g = _geometry(a, aim, pts, distances, q[o], f[o], angle_min)
            if not len(g["R"]):
                continue
            R_now = kin.chain(a, q[a])[-1][:3, :3]
            tcp_now = kin.tcp_pose(a, q[a])[:3, 3]
            rot = np.array([np.linalg.norm(kin.rotvec(R_now.T @ T[:3, :3])) for T in g["T6"]])
            est = np.maximum(np.linalg.norm(g["tcp"] - tcp_now, axis=1) / motion.MAX_TCP_STEP, rot / 0.06)
            pre = _quality(g["angle"], g["par"][:, 3], g["tip_z"], distances) - est / STEP_SCALE
            for i in range(len(pre)):
                if angle_max is not None and g["angle"][i] >= angle_max:
                    continue
                pool.append((pre[i], a, i, g))
        pool.sort(key=lambda t: -t[0])
        return pool

    primary = candidate_pool(min_angle)
    out, n_ik, n_plan = [], 0, 0
    def attempt(pool, reserve_fallback=False, start=0):
        nonlocal n_ik, n_plan
        for index in range(start, len(pool)):
            pre, a, i, g = pool[index]
            reserve = int(reserve_fallback and not out)
            if n_ik >= N_IK - reserve or n_plan >= MAX_PLAN - reserve or len(out) >= n_keep:
                return index
            o = motion.other_arm(a)
            n_ik += 1
            qg = _ik(a, g["T6"][i], q[a])
            if qg is None:
                continue
            cl = motion.clearances(a, qg, f[a], (o, q[o], f[o]))
            if min(v for v, _ in cl.values()) < 0:
                continue
            T_tcp = kin.tcp_pose(a, qg)
            xyz, rpy = T_tcp[:3, 3], motion.matrix_rpy(T_tcp[:3, :3])
            n_plan += 1
            plan = motion.plan_move(a, q[a], xyz, rpy, ik=_FixedIK(qg), finger=f[a], q_other=q[o], finger_other=f[o])
            if not plan["ok"]:
                continue
            q_end = np.asarray(plan["path"][-1], float)
            cam = calib.wrist_camera(a, kin.ee_pose(a, q_end))
            uv, _ = cam.project(pts)
            uv_aim, _ = cam.project(aim)
            az, el, _, dist = g["par"][i]
            qual = float(_quality(g["angle"][i], dist, g["tip_z"][i], distances))
            out.append({"arm": a, "xyz": np.round(xyz, 4).tolist(), "rpy": np.round(rpy, 1).tolist(),
                        "uv": np.round(uv[0] if point_xyz is not None else uv_aim[0], 1).tolist(),
                        "uv_segment": None if segment is None else np.round(uv[-2:], 1).tolist(),
                        "distance": round(float(dist), 3), "angle_to_head_deg": round(float(g["angle"][i]), 1),
                        "elevation_deg": round(math.degrees(el), 1), "azimuth_deg": round(math.degrees(az), 1),
                        "tip_height": round(float(g["tip_z"][i] - TABLE_Z), 3),
                        "steps": plan["steps"], "mode": plan["mode"], "quality": round(qual, 3),
                        "score": round(qual - plan["steps"] / STEP_SCALE, 3), "joints": q_end.tolist(),
                        "path": plan["path"]})
        return len(pool)

    remaining = attempt(primary, reserve_fallback=min_angle > FALLBACK_ANGLE)
    if not out and min_angle > FALLBACK_ANGLE:
        fallback = candidate_pool(FALLBACK_ANGLE, min_angle)
        if fallback:
            attempt(fallback)
        else:
            attempt(primary, start=remaining)
    out.sort(key=lambda c: -c["score"])
    return out


def best_view(state, point_xyz=None, arm=None, distance=(0.18, 0.35), segment=None, min_angle=MIN_ANGLE):
    c = view_poses(state, point_xyz, arm, distance, segment, min_angle)
    return c[0] if c else None
