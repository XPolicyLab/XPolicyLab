import time

import numpy as np

ARMS = ("left", "right")

BASE_POS = {"left": np.array([-0.3, -0.45, 0.765]), "right": np.array([0.3, -0.45, 0.765])}
BASE_QUAT = np.array([0.70699996, 0.0, 0.0, 0.70721352])

JOINTS = [
    ("joint1", (0.0, 0.0, 0.0605), (0.0, 0.0, 0.0), 2),
    ("joint2", (0.02, 0.0, 0.04), (0.0, 0.0, 0.0), 1),
    ("joint3", (-0.264, 0.0, 0.0), (3.1416, 0.0, 0.0), 1),
    ("joint4", (0.245, 0.0, -0.056), (0.0, 0.0, 0.0), 1),
    ("joint5", (0.06775, 0.0005, -0.0865), (0.0, 0.0, 0.0), 2),
    ("joint6", (0.02895, 0.0, 0.0865), (-3.1416, 0.0, 0.0), 0),
]
LINKS = ("link1", "link2", "link3", "link4", "link5", "link6")
FIXED = {"camera_base": ("link6", (0.057, 0.0, 0.0), (0.0, 0.0, -3.1416)),
         "camera": ("camera_base", (-0.0275, 0.0, 0.05), (0.0, 0.3491, np.pi))}
FINGERS = {"link7": ((0.08657, 0.024896, -0.0002436), 1.0),
           "link8": ((0.08657, -0.0249, -0.00024366), -1.0)}
FINGER_MAX = 0.044

TCP_X = 0.150
TIP_X = 0.1576

LIMITS = np.array([[-2.6, 2.6], [-0.1, 3.1], [-0.1, 3.1], [-1.8, 1.8], [-1.65, 1.65], [-3.1, 3.1]])


def quat_to_mat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R):
    m = np.asarray(R, float)
    t = np.trace(m)
    if t > 0:
        s = 2 * np.sqrt(1 + t)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + m[i, i] - m[j, j] - m[k, k])
        q = [0.0] * 4
        q[0] = (m[k, j] - m[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (m[j, i] + m[i, j]) / s
        q[1 + k] = (m[k, i] + m[i, k]) / s
    q = np.array(q)
    return q if q[0] >= 0 else -q


def rot_axis(axis, angle):
    c, s = np.cos(angle), np.sin(angle)
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rpy_to_mat(rpy):
    r, p, y = rpy
    return rot_axis(2, y) @ rot_axis(1, p) @ rot_axis(0, r)


def rotvec(R):
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    angle = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if angle < 1e-6:
        return v / 2
    if angle > np.pi - 1e-4:
        B = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(B)))
        axis = B[:, i] / np.sqrt(max(B[i, i], 1e-12))
        if axis @ v < 0:
            axis = -axis
        return axis * angle
    return v * (angle / (2 * np.sin(angle)))


def rotvec_to_mat(v):
    angle = np.linalg.norm(v)
    if angle < 1e-12:
        return np.eye(3)
    k = v / angle
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def transform(xyz, R):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = xyz
    return T


BASE = {arm: transform(BASE_POS[arm], quat_to_mat(BASE_QUAT)) for arm in ARMS}
_ORIGINS = [transform(xyz, rpy_to_mat(rpy)) for _, xyz, rpy, _ in JOINTS]
_FIXED = {name: transform(xyz, rpy_to_mat(rpy)) for name, (_, xyz, rpy) in FIXED.items()}


def chain(arm, q):
    T = BASE[arm]
    frames = []
    for (_, _, _, axis), origin, angle in zip(JOINTS, _ORIGINS, q):
        R = np.eye(4)
        R[:3, :3] = rot_axis(axis, angle)
        T = T @ origin @ R
        frames.append(T)
    return frames


def fk(arm, q, finger=FINGER_MAX):
    frames = chain(arm, q)
    out = {"base_link": BASE[arm], **dict(zip(LINKS, frames))}
    T6 = frames[-1]
    out["camera_base"] = T6 @ _FIXED["camera_base"]
    out["camera"] = out["camera_base"] @ _FIXED["camera"]
    for name, (xyz, sign) in FINGERS.items():
        out[name] = T6 @ transform(np.array(xyz) + [0.0, sign * finger, 0.0], np.eye(3))
    out["tcp"] = T6 @ transform([TCP_X, 0.0, 0.0], np.eye(3))
    return out


def ee_pose(arm, q):
    T = chain(arm, q)[-1]
    return np.r_[T[:3, 3], mat_to_quat(T[:3, :3])]


def tcp_pose(arm, q):
    return chain(arm, q)[-1] @ transform([TCP_X, 0.0, 0.0], np.eye(3))


def link6_from_tcp(T_tcp):
    T = np.array(T_tcp, float)
    T[:3, 3] = T[:3, 3] - T[:3, 0] * TCP_X
    return T


def jacobian(arm, q, frames=None):
    frames = chain(arm, q) if frames is None else frames
    p = frames[-1][:3, 3]
    J = np.zeros((6, 6))
    for i, ((_, _, _, axis), T) in enumerate(zip(JOINTS, frames)):
        z = T[:3, axis]
        J[:3, i] = np.cross(z, p - T[:3, 3])
        J[3:, i] = z
    return J


def in_limits(q, limits=LIMITS):
    q = np.asarray(q)
    return bool(np.all(q >= limits[:, 0] - 1e-9) and np.all(q <= limits[:, 1] + 1e-9))


def ik_local(arm, pos, R, seed, limits=LIMITS, iters=60, tol_pos=5e-4, tol_rot=np.radians(0.3),
             damping=0.02, rot_weight=0.2, max_step=0.3):
    q = np.clip(np.asarray(seed, float), limits[:, 0], limits[:, 1])
    W = np.r_[np.ones(3), np.full(3, rot_weight)]
    lam2 = damping ** 2
    for _ in range(iters + 1):
        frames = chain(arm, q)
        T = frames[-1]
        ep = pos - T[:3, 3]
        er = rotvec(R @ T[:3, :3].T)
        dp, dr = np.linalg.norm(ep), np.linalg.norm(er)
        if (dp < tol_pos and dr < tol_rot) or _ == iters:
            return q, dp, dr
        J = jacobian(arm, q, frames) * W[:, None]
        e = np.r_[ep, er] * W
        dq = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(6), e)
        big = np.abs(dq).max()
        if big > max_step:
            dq *= max_step / big
        q = np.clip(q + dq, limits[:, 0], limits[:, 1])


class NumpyIK:

    def __init__(self, n_seeds=24, tol_pos=1e-3, tol_rot=np.radians(0.5), limits=LIMITS, rng_seed=0):
        self.n_seeds = n_seeds
        self.tol_pos = tol_pos
        self.tol_rot = tol_rot
        self.limits = limits
        self.rng = np.random.default_rng(rng_seed)
        self.last = None

    def seeds(self, seed):
        lo, hi = self.limits[:, 0], self.limits[:, 1]
        fixed = [np.array(s, float) for s in ([0, 1.2, 1.0, 0, 0, 0], [0, 1.8, 1.6, -0.4, 0, 0],
                                              [0, 0.6, 0.6, 0.6, 0, 0], [0, 2.2, 1.4, 0.8, 0, 0])]
        out = [] if seed is None else [np.asarray(seed, float)]
        out += fixed
        out += list(self.rng.uniform(lo, hi, size=(max(self.n_seeds - len(out), 0), 6)))
        return out

    def solve(self, arm, pos, quat, seed=None):
        sols = self.search(arm, pos, quat, seed, first=True)
        return sols[0] if sols else None

    def solutions(self, arm, pos, quat, seed=None):
        return self.search(arm, pos, quat, seed, first=False)

    def search(self, arm, pos, quat, seed, first):
        pos = np.asarray(pos, float)
        R = quat_to_mat(quat)
        found, best = [], (np.inf, np.inf)
        for i, s in enumerate(self.seeds(seed)):
            q, dp, dr = ik_local(arm, pos, R, s, self.limits, iters=40 if i == 0 else 80)
            if dp + 0.1 * dr < best[0] + 0.1 * best[1]:
                best = (dp, dr)
            if dp < self.tol_pos and dr < self.tol_rot and not any(np.abs(q - f).max() < 1e-2 for f in found):
                found.append(q)
                if first:
                    break
        self.last = best
        return found


def ik_stats(n=200, arm="left", seed=0):
    rng = np.random.default_rng(seed)
    ik = NumpyIK()
    ok, errs, times = 0, [], []
    for _ in range(n):
        q = rng.uniform(LIMITS[:, 0], LIMITS[:, 1])
        T = chain(arm, q)[-1]
        t0 = time.perf_counter()
        sol = ik.solve(arm, T[:3, 3], mat_to_quat(T[:3, :3]), seed=None)
        times.append(time.perf_counter() - t0)
        if sol is not None:
            ok += 1
            Ts = chain(arm, sol)[-1]
            errs.append((np.linalg.norm(Ts[:3, 3] - T[:3, 3]), np.linalg.norm(rotvec(Ts[:3, :3] @ T[:3, :3].T))))
    errs = np.array(errs) if errs else np.zeros((1, 2))
    return {"n": n, "success": ok / n, "max_pos_mm": errs[:, 0].max() * 1e3, "max_rot_deg": np.degrees(errs[:, 1].max()),
            "median_ms": np.median(times) * 1e3, "p95_ms": np.percentile(times, 95) * 1e3}
