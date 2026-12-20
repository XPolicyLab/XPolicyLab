"""Pure-NumPy analytical kinematics, multi-seed LM-IK, and pose helpers for RoboDojo ARX-X5A.

Self-contained dual-arm 6-DoF (+1 gripper) manipulator kinematics using verified
public ARX-X5A URDF link geometry and Isaac Sim joint limits. Zero GPU memory,
zero external solver dependencies, zero ground-truth state access.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

# Verified ARX-X5A kinematic & workspace constants (public URDF / RoboDojo arx_x5)
GRASP_OFFSET_M: float = 0.1501
TIP_OFFSET_M: float = 0.15757
TIP_HALF_WIDTH_M: float = 0.044
TABLE_SURFACE_Z: float = 0.765

# Straight-down flange orientation (pitch=0, roll=0, yaw=0 relative to top-down).
# Flange +X points along world -Z; flange +Y (jaw opening) points along world -X.
TOP_DOWN_QUAT_WXYZ: Tuple[float, float, float, float] = (0.5, -0.5, 0.5, 0.5)

ARM_BASE_ORIGIN: dict[str, Tuple[float, float, float]] = {
    "left": (-0.300, -0.450, 0.765),
    "right": (0.300, -0.450, 0.765),
}

X5A_JOINT_LIMITS: Tuple[Tuple[float, float], ...] = (
    (-3.1, 3.1),
    (-0.2, 3.1),
    (0.0, 3.1),
    (-1.75, 1.75),
    (-1.52, 1.52),
    (-3.1, 3.1),
)

NEUTRAL_TOP_DOWN_Q: np.ndarray = np.array([0.0, 1.0, 1.2, -1.2, 0.0, 0.0], dtype=np.float64)
TRAVEL_WEIGHTS: np.ndarray = np.array([2.0, 2.0, 1.5, 1.0, 1.0, 0.5], dtype=np.float64)
ROT_LENGTH_M: float = 0.12

CARTESIAN_STEP_M: float = 0.02
CARTESIAN_STEP_RAD: float = math.radians(8.0)
CARTESIAN_MAX_JUMP_RAD: float = 0.6
CARTESIAN_POS_TOL_M: float = 0.004
CARTESIAN_ROT_TOL_RAD: float = math.radians(3.0)

RADIAL_TILT_TOOL_Z_MAX: float = -0.92
RADIAL_TILT_MIN_R_HORIZ_M: float = 0.39

_DIAG6 = np.arange(6)
_ROT_STOP_RAD = math.radians(0.05)
_GIMBAL_EPS = 1e-7
_REF_QUAT = np.asarray(TOP_DOWN_QUAT_WXYZ, dtype=np.float64)


@dataclass(frozen=True)
class JointSpec:
    name: str
    parent: str
    child: str
    xyz: Tuple[float, float, float]
    rpy: Tuple[float, float, float]
    axis: Tuple[float, float, float]


X5A_URDF_JOINTS: Tuple[JointSpec, ...] = (
    JointSpec("joint1", "base_link", "link1", (0.0, 0.0, 0.0605), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    JointSpec("joint2", "link1", "link2", (0.02, 0.0, 0.04), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    JointSpec("joint3", "link2", "link3", (-0.264, 0.0, 0.0), (3.1416, 0.0, 0.0), (0.0, 1.0, 0.0)),
    JointSpec("joint4", "link3", "link4", (0.245, 0.0, -0.056), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    JointSpec("joint5", "link4", "link5", (0.06775, 0.0005, -0.0865), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    JointSpec("joint6", "link5", "link6", (0.02895, 0.0, 0.0865), (-3.1416, 0.0, 0.0), (1.0, 0.0, 0.0)),
)


@dataclass
class IKResult:
    ok: bool
    q: np.ndarray
    pos_err_mm: float
    rot_err_deg: float
    clearance_ok: bool
    auto_tilt_deg: float = 0.0


@dataclass
class PlanResult:
    ok: bool
    trajectory: np.ndarray
    mode: str
    pos_err_mm: float
    rot_err_deg: float
    auto_tilt_deg: float
    reason: str


# ---------------------------------------------------------------------------
# SO(3) / Quaternion & ARX-X5 Grasp-Point Pose Conversions
# ---------------------------------------------------------------------------


def rot_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def quat_normalize(q: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64).reshape(-1)
    if arr.size != 4 or not np.isfinite(arr).all():
        raise ValueError("quaternion must have 4 finite values [qw, qx, qy, qz]")
    n = float(np.linalg.norm(arr))
    if n <= 1e-8:
        raise ValueError("quaternion norm must be non-zero")
    return arr / n


def quat_multiply(left: Sequence[float] | np.ndarray, right: Sequence[float] | np.ndarray) -> np.ndarray:
    w0, x0, y0, z0 = (float(v) for v in left)
    w1, x1, y1, z1 = (float(v) for v in right)
    return np.array(
        [
            w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1,
            w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
            w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
            w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
        ],
        dtype=np.float64,
    )


def quat_conjugate(q: Sequence[float] | np.ndarray) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([w, -x, -y, -z], dtype=np.float64)


def quat_wxyz_to_matrix(quat_wxyz: Sequence[float] | np.ndarray) -> np.ndarray:
    w, x, y, z = quat_normalize(quat_wxyz)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def matrix_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(max(1e-12, tr + 1.0))
        qw = 0.25 * s
        qx = (float(R[2, 1]) - float(R[1, 2])) / s
        qy = (float(R[0, 2]) - float(R[2, 0])) / s
        qz = (float(R[1, 0]) - float(R[0, 1])) / s
    elif R[0, 0] >= R[1, 1] and R[0, 0] >= R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + float(R[0, 0]) - float(R[1, 1]) - float(R[2, 2])))
        qw = (float(R[2, 1]) - float(R[1, 2])) / s
        qx = 0.25 * s
        qy = (float(R[0, 1]) + float(R[1, 0])) / s
        qz = (float(R[0, 2]) + float(R[2, 0])) / s
    elif R[1, 1] >= R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + float(R[1, 1]) - float(R[0, 0]) - float(R[2, 2])))
        qw = (float(R[0, 2]) - float(R[2, 0])) / s
        qx = (float(R[0, 1]) + float(R[1, 0])) / s
        qy = 0.25 * s
        qz = (float(R[1, 2]) + float(R[2, 1])) / s
    else:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + float(R[2, 2]) - float(R[0, 0]) - float(R[1, 1])))
        qw = (float(R[1, 0]) - float(R[0, 1])) / s
        qx = (float(R[0, 2]) + float(R[2, 0])) / s
        qy = (float(R[1, 2]) + float(R[2, 1])) / s
        qz = 0.25 * s
    return quat_normalize([qw, qx, qy, qz])


def _axis_quat(axis: int, rad: float) -> np.ndarray:
    h = 0.5 * rad
    q = np.zeros(4, dtype=np.float64)
    q[0] = math.cos(h)
    q[axis + 1] = math.sin(h)
    return q


def angles_to_quat_wxyz(pitch_deg: float, roll_deg: float, yaw_deg: float) -> np.ndarray:
    """Build wxyz flange quaternion relative to straight-down reference."""
    rot = _axis_quat(0, math.radians(float(pitch_deg)))
    rot = quat_multiply(_axis_quat(1, math.radians(float(roll_deg))), rot)
    rot = quat_multiply(_axis_quat(2, math.radians(float(yaw_deg))), rot)
    return quat_normalize(quat_multiply(rot, _REF_QUAT))


def quat_wxyz_to_angles(quat_wxyz: Sequence[float] | np.ndarray) -> Tuple[float, float, float]:
    rel = quat_multiply(quat_normalize(quat_wxyz), quat_conjugate(_REF_QUAT))
    m = quat_wxyz_to_matrix(rel)
    roll = math.asin(float(np.clip(-m[2, 0], -1.0, 1.0)))
    if abs(math.cos(roll)) > _GIMBAL_EPS:
        pitch = math.atan2(float(m[2, 1]), float(m[2, 2]))
        yaw = math.atan2(float(m[1, 0]), float(m[0, 0]))
    else:
        yaw = 0.0
        sign = 1.0 if m[2, 0] < 0 else -1.0
        pitch = math.atan2(sign * float(m[0, 1]), float(m[1, 1]))
    return (math.degrees(pitch) + 0.0, math.degrees(roll) + 0.0, math.degrees(yaw) + 0.0)


def orientation_error_deg(q1_wxyz: Sequence[float] | np.ndarray, q2_wxyz: Sequence[float] | np.ndarray) -> float:
    dot = float(abs(np.dot(quat_normalize(q1_wxyz), quat_normalize(q2_wxyz))))
    return math.degrees(2.0 * math.acos(min(1.0, dot)))


def flange_pose_to_grasp_values(flange_pose: Sequence[float] | np.ndarray) -> dict[str, float]:
    """Convert 7D flange pose [x,y,z,qw,qx,qy,qz] to grasp-center pose values."""
    arr = np.asarray(flange_pose, dtype=np.float64).reshape(-1)
    if arr.size < 7 or not np.isfinite(arr[:7]).all():
        raise ValueError("flange_pose requires 7 finite floats")
    pitch, roll, yaw = quat_wxyz_to_angles(arr[3:7])
    tool_ax = quat_wxyz_to_matrix(arr[3:7])[:, 0]
    gp = arr[:3] + GRASP_OFFSET_M * tool_ax
    return {
        "x": float(gp[0]),
        "y": float(gp[1]),
        "z": float(gp[2]),
        "pitch_deg": float(pitch),
        "roll_deg": float(roll),
        "yaw_deg": float(yaw),
    }


def grasp_values_to_flange_pose(
    x: float,
    y: float,
    z: float,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    yaw_deg: float = 0.0,
) -> np.ndarray:
    """Convert grasp-center pose values to 7D flange pose [x,y,z,qw,qx,qy,qz]."""
    q = angles_to_quat_wxyz(pitch_deg, roll_deg, yaw_deg)
    tool_ax = quat_wxyz_to_matrix(q)[:, 0]
    flange = np.array([float(x), float(y), float(z)], dtype=np.float64) - GRASP_OFFSET_M * tool_ax
    return np.concatenate([flange, q])


def wrap_angle_90(deg: float) -> float:
    """Wrap an undirected parallel-jaw yaw angle into [-90, 90] deg."""
    a = ((float(deg) + 90.0) % 180.0) - 90.0
    if a == -90.0 and deg > 0:
        return 90.0
    return a


def panda_radial_yaw_to_x5_yaw(panda_yaw_deg: float) -> float:
    """Convert StreamRUA/Panda radial yaw (jaw=[-sin(y), cos(y)]) to ARX-X5 yaw (jaw=[cos(y), sin(y)])."""
    return round(wrap_angle_90(float(panda_yaw_deg) + 90.0), 1)


def exp_so3(w: np.ndarray) -> np.ndarray:
    wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
    theta = math.sqrt(wx * wx + wy * wy + wz * wz)
    if theta < 1e-12:
        return np.array([[1.0, -wz, wy], [wz, 1.0, -wx], [-wy, wx, 1.0]], dtype=np.float64)
    ax, ay, az = wx / theta, wy / theta, wz / theta
    c, s = math.cos(theta), math.sin(theta)
    t = 1.0 - c
    return np.array(
        [
            [c + ax * ax * t, ax * ay * t - az * s, ax * az * t + ay * s],
            [ay * ax * t + az * s, c + ay * ay * t, ay * az * t - ax * s],
            [az * ax * t - ay * s, az * ay * t + ax * s, c + az * az * t],
        ],
        dtype=np.float64,
    )


def _log_so3_scalars(
    r00: float, r01: float, r02: float,
    r10: float, r11: float, r12: float,
    r20: float, r21: float, r22: float,
) -> Tuple[float, float, float]:
    cos_t = max(-1.0, min(1.0, 0.5 * (r00 + r11 + r22 - 1.0)))
    theta = math.acos(cos_t)
    rx, ry, rz = r21 - r12, r02 - r20, r10 - r01
    if theta < 1e-9:
        return 0.5 * rx, 0.5 * ry, 0.5 * rz
    if math.pi - theta > 1e-4:
        scale = theta / (2.0 * math.sin(theta))
        return rx * scale, ry * scale, rz * scale
    d0, d1, d2 = 0.5 * (r00 + 1.0), 0.5 * (r11 + 1.0), 0.5 * (r22 + 1.0)
    if d0 >= d1 and d0 >= d2:
        ax, ay, az = d0, 0.25 * (r10 + r01), 0.25 * (r20 + r02)
    elif d1 >= d2:
        ax, ay, az = 0.25 * (r01 + r10), d1, 0.25 * (r21 + r12)
    else:
        ax, ay, az = 0.25 * (r02 + r20), 0.25 * (r12 + r21), d2
    n = math.sqrt(ax * ax + ay * ay + az * az)
    if n > 1e-12:
        ax, ay, az = ax / n, ay / n, az / n
    else:
        ax, ay, az = 1.0, 0.0, 0.0
    if rx * ax + ry * ay + rz * az < 0.0:
        ax, ay, az = -ax, -ay, -az
    return ax * theta, ay * theta, az * theta


def log_so3(R: np.ndarray) -> np.ndarray:
    return np.array(
        _log_so3_scalars(
            float(R[0, 0]), float(R[0, 1]), float(R[0, 2]),
            float(R[1, 0]), float(R[1, 1]), float(R[1, 2]),
            float(R[2, 0]), float(R[2, 1]), float(R[2, 2]),
        ),
        dtype=np.float64,
    )


def angle_between_rotations(R_a: np.ndarray, R_b: np.ndarray) -> float:
    tr = float(np.sum(R_a * R_b))
    return math.acos(max(-1.0, min(1.0, 0.5 * (tr - 1.0))))


def slerp_rotation(R_a: np.ndarray, R_b: np.ndarray, t: float) -> np.ndarray:
    return R_a @ exp_so3(float(t) * log_so3(R_a.T @ R_b))


def _cardinal_axis_code(axis: Tuple[float, float, float]) -> int:
    ax, ay, az = axis
    if abs(ax - 1.0) < 1e-12 and abs(ay) < 1e-12 and abs(az) < 1e-12:
        return 0
    if abs(ax) < 1e-12 and abs(ay - 1.0) < 1e-12 and abs(az) < 1e-12:
        return 1
    if abs(ax) < 1e-12 and abs(ay) < 1e-12 and abs(az - 1.0) < 1e-12:
        return 2
    return -1


def _sample_polyline_points(points: np.ndarray, spacing: float = 0.02) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    if pts.shape[0] == 1 or pts.shape[0] > 10:
        return pts
    out = [pts[0]]
    for i in range(pts.shape[0] - 1):
        a, b = pts[i], pts[i + 1]
        seg = b - a
        dist = float(np.linalg.norm(seg))
        n = max(1, int(math.ceil(dist / spacing)))
        for k in range(1, n + 1):
            out.append(a + seg * (k / n))
    return np.asarray(out, dtype=np.float64)


def resample_joint_polyline(waypoints: Sequence[np.ndarray], max_step_rad: float) -> np.ndarray:
    if len(waypoints) == 0:
        return np.zeros((0, 6), dtype=np.float64)
    step_lim = max(1e-6, float(max_step_rad))
    first = np.asarray(waypoints[0], dtype=np.float64).reshape(-1)
    if first.size != 6 or not np.isfinite(first).all():
        raise ValueError(f"Expected 6 finite joints in waypoint 0, got shape {first.shape}")
    out = [first.copy()]
    for nxt in waypoints[1:]:
        a = out[-1]
        b = np.asarray(nxt, dtype=np.float64).reshape(-1)
        if b.size != 6 or not np.isfinite(b).all():
            raise ValueError(f"Expected 6 finite joints in waypoint, got shape {b.shape}")
        diff = b - a
        max_dq = float(np.max(np.abs(diff)))
        if max_dq <= 1e-12:
            continue
        n_sub = max(1, int(math.ceil(max_dq / step_lim)))
        for k in range(1, n_sub):
            out.append(a + diff * (k / n_sub))
        out.append(b.copy())
    return np.asarray(out, dtype=np.float64)


def resample_path_fixed_steps(path: np.ndarray, n_steps: int) -> np.ndarray:
    """Resample joint path strictly over (0, 1] excluding start waypoint 0."""
    if n_steps <= 1 or len(path) <= 1:
        return np.repeat(path[-1:], max(1, n_steps), axis=0)
    idxs = np.linspace(0.0, float(len(path) - 1), n_steps + 1)[1:]
    out = np.empty((n_steps, path.shape[1]), dtype=np.float64)
    for k, ii in enumerate(idxs):
        lo = int(math.floor(ii))
        hi = min(lo + 1, len(path) - 1)
        w = ii - lo
        out[k] = (1.0 - w) * path[lo] + w * path[hi]
    return out


def trapezoidal_step_count(max_rad: float, end_rad: float, cruise_rad: float, *, ramp: int = 2) -> int:
    """Compute step count for a trapezoidal joint-space speed profile (gentle ends, faster middle)."""
    L = max(0.0, float(max_rad))
    e = max(1e-4, float(end_rad))
    c = max(e, float(cruise_rad))
    r = max(0, int(ramp))
    plain = max(1, int(math.ceil(L / e - 1e-9)))
    if r == 0 or c <= e + 1e-9 or L <= 2.0 * r * e + 1e-9:
        return plain
    n_mid = max(1, int(math.ceil((L - 2.0 * r * e) / c - 1e-9)))
    return min(plain, 2 * r + n_mid)


def resample_path_trapezoidal(
    path: np.ndarray,
    end_rad: float,
    cruise_rad: float,
    *,
    ramp: int = 2,
) -> np.ndarray:
    """Resample joint path over (0, 1] using gentle `end_rad` ramps at both ends and `cruise_rad` mid-path.

    Falls back to clean uniform `end_rad` spacing whenever the path is too short for two full ramps.
    """
    arr = np.asarray(path, dtype=np.float64)
    if arr.ndim == 1:
        return arr[None, :].copy()
    if len(arr) <= 1:
        return arr[-1:].copy()
    seg_linf = np.max(np.abs(np.diff(arr, axis=0)), axis=1)
    cum = np.concatenate(([0.0], np.cumsum(seg_linf)))
    total = float(cum[-1])
    e = max(1e-4, float(end_rad))
    c = max(e, float(cruise_rad))
    r = max(0, int(ramp))
    if total <= 1e-9:
        return arr[-1:].copy()
    plain = max(1, int(math.ceil(total / e - 1e-9)))
    if r == 0 or c <= e + 1e-9 or total <= 2.0 * r * e + 1e-9:
        targets = np.linspace(0.0, total, plain + 1)[1:]
    else:
        n_mid = max(1, int(math.ceil((total - 2.0 * r * e) / c - 1e-9)))
        if 2 * r + n_mid >= plain:
            targets = np.linspace(0.0, total, plain + 1)[1:]
        else:
            s_a = r * e
            s_b = total - r * e
            t_start = np.linspace(0.0, s_a, r + 1)[1:]
            t_mid = np.linspace(s_a, s_b, n_mid + 1)[1:]
            t_end = np.linspace(s_b, total, r + 1)[1:]
            targets = np.concatenate([t_start, t_mid, t_end])
            targets[-1] = total
    out = np.empty((len(targets), arr.shape[1]), dtype=np.float64)
    for j in range(arr.shape[1]):
        out[:, j] = np.interp(targets, cum, arr[:, j])
    out[-1] = arr[-1]
    return out


def _wrap_angle_pi(angle: float) -> float:
    w = (angle + math.pi) % (2.0 * math.pi) - math.pi
    return w + 2.0 * math.pi if w <= -math.pi else w


# ---------------------------------------------------------------------------
# Analytical 6-DoF ARX-X5A Kinematics & Planner
# ---------------------------------------------------------------------------


class X5ArmKinematics:
    """Analytical FK, 9-seed damped LM-IK, clearance checks, and Cartesian/swing planner."""

    def __init__(
        self,
        base_pos: Sequence[float],
        base_quat_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        *,
        joints: Optional[Sequence[JointSpec]] = None,
        joint_limits: Sequence[Tuple[float, float]] = X5A_JOINT_LIMITS,
        grasp_offset_m: float = GRASP_OFFSET_M,
        tip_offset_m: float = TIP_OFFSET_M,
        tip_half_width_m: float = TIP_HALF_WIDTH_M,
    ) -> None:
        self.base_pos = np.asarray(base_pos, dtype=np.float64).reshape(3).copy()
        self.base_quat_wxyz = quat_normalize(base_quat_wxyz)
        self.base_R = quat_wxyz_to_matrix(self.base_quat_wxyz)

        self.joints = tuple(joints) if joints is not None else X5A_URDF_JOINTS
        self.low = np.array([lo for lo, _ in joint_limits], dtype=np.float64)
        self.high = np.array([hi for _, hi in joint_limits], dtype=np.float64)
        self.grasp_offset_m = float(grasp_offset_m)
        self.tip_offset_m = float(tip_offset_m)
        self.tip_half_width_m = float(tip_half_width_m)

        self._bx, self._by, self._bz = float(self.base_pos[0]), float(self.base_pos[1]), float(self.base_pos[2])
        self._bR = tuple(float(v) for v in self.base_R.ravel())
        self._p_orig_t = tuple((float(j.xyz[0]), float(j.xyz[1]), float(j.xyz[2])) for j in self.joints)
        R_orig_mats = [rpy_to_matrix(*j.rpy) for j in self.joints]
        self._R_orig_t = tuple(tuple(float(v) for v in m.ravel()) for m in R_orig_mats)
        self._rot_flags = tuple(bool(np.max(np.abs(m - np.eye(3))) > 1e-12) for m in R_orig_mats)
        self._axis_codes = tuple(_cardinal_axis_code(j.axis) for j in self.joints)
        self._axes_t = tuple((float(j.axis[0]), float(j.axis[1]), float(j.axis[2])) for j in self.joints)

        rng = np.random.default_rng(7)
        self._seed_deltas_cur = rng.normal(0.0, 0.65, size=(3, 6))
        self._seed_deltas_neu = rng.normal(0.0, 0.55, size=(2, 6))

    def clip_q(self, q: Sequence[float]) -> np.ndarray:
        return np.clip(np.asarray(q, dtype=np.float64).reshape(6), self.low, self.high)

    def _fk_scalars(self, q: Sequence[float]):
        px, py, pz = self._bx, self._by, self._bz
        r00, r01, r02, r10, r11, r12, r20, r21, r22 = self._bR
        _cos, _sin = math.cos, math.sin
        origins = [(px, py, pz)]
        axes_w = []
        for i in range(6):
            po0, po1, po2 = self._p_orig_t[i]
            px += r00 * po0 + r01 * po1 + r02 * po2
            py += r10 * po0 + r11 * po1 + r12 * po2
            pz += r20 * po0 + r21 * po1 + r22 * po2
            origins.append((px, py, pz))
            if self._rot_flags[i]:
                m00, m01, m02, m10, m11, m12, m20, m21, m22 = self._R_orig_t[i]
                t00 = r00 * m00 + r01 * m10 + r02 * m20
                t01 = r00 * m01 + r01 * m11 + r02 * m21
                t02 = r00 * m02 + r01 * m12 + r02 * m22
                t10 = r10 * m00 + r11 * m10 + r12 * m20
                t11 = r10 * m01 + r11 * m11 + r12 * m21
                t12 = r10 * m02 + r11 * m12 + r12 * m22
                t20 = r20 * m00 + r21 * m10 + r22 * m20
                t21 = r20 * m01 + r21 * m11 + r22 * m21
                t22 = r20 * m02 + r21 * m12 + r22 * m22
                r00, r01, r02, r10, r11, r12, r20, r21, r22 = t00, t01, t02, t10, t11, t12, t20, t21, t22
            ang = float(q[i])
            c, s = _cos(ang), _sin(ang)
            code = self._axis_codes[i]
            if code == 2:
                axes_w.append((r02, r12, r22))
                r00, r01 = c * r00 + s * r01, -s * r00 + c * r01
                r10, r11 = c * r10 + s * r11, -s * r10 + c * r11
                r20, r21 = c * r20 + s * r21, -s * r20 + c * r21
            elif code == 1:
                axes_w.append((r01, r11, r21))
                r00, r02 = c * r00 - s * r02, s * r00 + c * r02
                r10, r12 = c * r10 - s * r12, s * r10 + c * r12
                r20, r22 = c * r20 - s * r22, s * r20 + c * r22
            else:
                axes_w.append((r00, r10, r20))
                r01, r02 = c * r01 + s * r02, -s * r01 + c * r02
                r11, r12 = c * r11 + s * r12, -s * r11 + c * r12
                r21, r22 = c * r21 + s * r22, -s * r21 + c * r22
        g = self.grasp_offset_m
        grasp = (px + g * r00, py + g * r10, pz + g * r20)
        return tuple(origins), tuple(axes_w), (r00, r01, r02, r10, r11, r12, r20, r21, r22), grasp

    def fk(self, q: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        origins_t, _, R6, grasp_t = self._fk_scalars(q)
        r00, r01, r02, r10, r11, r12, r20, r21, r22 = R6
        fx, fy, fz = origins_t[6]
        flange_pos = np.array([fx, fy, fz], dtype=np.float64)
        flange_R = np.array([[r00, r01, r02], [r10, r11, r12], [r20, r21, r22]], dtype=np.float64)
        grasp_pos = np.array(grasp_t, dtype=np.float64)
        link_origins = np.array(origins_t, dtype=np.float64)
        tx, ty = self.tip_offset_m, self.tip_half_width_m
        bx, by, bz = fx + tx * r00, fy + tx * r10, fz + tx * r20
        dx, dy, dz = ty * r01, ty * r11, ty * r21
        tips = np.array([[bx + dx, by + dy, bz + dz], [bx - dx, by - dy, bz - dz]], dtype=np.float64)
        return flange_pos, flange_R, grasp_pos, link_origins, tips

    def _fill_weighted_jac_and_err(
        self, q: Sequence[float],
        tpx: float, tpy: float, tpz: float,
        tr00: float, tr01: float, tr02: float,
        tr10: float, tr11: float, tr12: float,
        tr20: float, tr21: float, tr22: float,
        Jw: np.ndarray, ew: np.ndarray,
    ) -> Tuple[float, float, float]:
        origins_t, axes_w, R6, (gx, gy, gz) = self._fk_scalars(q)
        r00, r01, r02, r10, r11, r12, r20, r21, r22 = R6
        ex, ey, ez = tpx - gx, tpy - gy, tpz - gz
        wx, wy, wz = _log_so3_scalars(
            tr00 * r00 + tr01 * r01 + tr02 * r02,
            tr00 * r10 + tr01 * r11 + tr02 * r12,
            tr00 * r20 + tr01 * r21 + tr02 * r22,
            tr10 * r00 + tr11 * r01 + tr12 * r02,
            tr10 * r10 + tr11 * r11 + tr12 * r12,
            tr10 * r20 + tr11 * r21 + tr12 * r22,
            tr20 * r00 + tr21 * r01 + tr22 * r02,
            tr20 * r10 + tr21 * r11 + tr22 * r12,
            tr20 * r20 + tr21 * r21 + tr22 * r22,
        )
        rl = ROT_LENGTH_M
        ew[0], ew[1], ew[2] = ex, ey, ez
        ew[3], ew[4], ew[5] = rl * wx, rl * wy, rl * wz
        for i in range(6):
            ox, oy, oz = origins_t[i + 1]
            ax, ay, az = axes_w[i]
            dx, dy, dz = gx - ox, gy - oy, gz - oz
            Jw[0, i] = ay * dz - az * dy
            Jw[1, i] = az * dx - ax * dz
            Jw[2, i] = ax * dy - ay * dx
            Jw[3, i] = rl * ax
            Jw[4, i] = rl * ay
            Jw[5, i] = rl * az
        pos_sq = ex * ex + ey * ey + ez * ez
        rot_sq = wx * wx + wy * wy + wz * wz
        return pos_sq + rl * rl * rot_sq, math.sqrt(pos_sq), math.sqrt(rot_sq)

    def _eval_err_only(
        self, q: Sequence[float],
        tpx: float, tpy: float, tpz: float,
        tr00: float, tr01: float, tr02: float,
        tr10: float, tr11: float, tr12: float,
        tr20: float, tr21: float, tr22: float,
    ) -> Tuple[float, float, float]:
        _, _, R6, (gx, gy, gz) = self._fk_scalars(q)
        r00, r01, r02, r10, r11, r12, r20, r21, r22 = R6
        ex, ey, ez = tpx - gx, tpy - gy, tpz - gz
        wx, wy, wz = _log_so3_scalars(
            tr00 * r00 + tr01 * r01 + tr02 * r02,
            tr00 * r10 + tr01 * r11 + tr02 * r12,
            tr00 * r20 + tr01 * r21 + tr02 * r22,
            tr10 * r00 + tr11 * r01 + tr12 * r02,
            tr10 * r10 + tr11 * r11 + tr12 * r12,
            tr10 * r20 + tr11 * r21 + tr12 * r22,
            tr20 * r00 + tr21 * r01 + tr22 * r02,
            tr20 * r10 + tr21 * r11 + tr22 * r12,
            tr20 * r20 + tr21 * r21 + tr22 * r22,
        )
        pos_sq = ex * ex + ey * ey + ez * ez
        rot_sq = wx * wx + wy * wy + wz * wz
        return pos_sq + ROT_LENGTH_M * ROT_LENGTH_M * rot_sq, math.sqrt(pos_sq), math.sqrt(rot_sq)

    def check_table_clearance(
        self,
        q: Sequence[float],
        table_z: float = TABLE_SURFACE_Z,
        joint_clearance: float = 0.015,
        tip_clearance: float = 0.002,
    ) -> bool:
        origins_t, _, R6, _ = self._fk_scalars(q)
        min_link_z = float(table_z) + float(joint_clearance)
        for i in range(2, 7):
            if origins_t[i][2] < min_link_z:
                return False
        fz = origins_t[6][2]
        tip_z_mid = fz + self.tip_offset_m * R6[6]
        tip_z_half = abs(self.tip_half_width_m * R6[7])
        return (tip_z_mid - tip_z_half) >= (float(table_z) + float(tip_clearance))

    def centerline_points(self, q: Sequence[float], spacing: float = 0.02) -> np.ndarray:
        flange_pos, flange_R, _, origins, tips = self.fk(q)
        tip_mid = flange_pos + self.tip_offset_m * flange_R[:, 0]
        backbone = np.vstack([origins[1:], tip_mid[None, :]])
        return np.vstack([_sample_polyline_points(backbone, spacing=spacing), tips])

    def arm_gap_to_points(self, q: Sequence[float], other_points: np.ndarray) -> float:
        if other_points.shape[0] == 0:
            return float("inf")
        my_pts = self.centerline_points(q, spacing=0.02)
        diff = my_pts[:, None, :] - other_points[None, :, :]
        return float(math.sqrt(float(np.min(np.sum(diff * diff, axis=2)))))

    def _lm_refine(
        self,
        target_grasp_pos: np.ndarray,
        target_R_flange: np.ndarray,
        q0: np.ndarray,
        *,
        max_iters: int = 100,
        fast_bailout: bool = False,
    ) -> Tuple[np.ndarray, float, float]:
        tpx, tpy, tpz = float(target_grasp_pos[0]), float(target_grasp_pos[1]), float(target_grasp_pos[2])
        tr00, tr01, tr02 = float(target_R_flange[0, 0]), float(target_R_flange[0, 1]), float(target_R_flange[0, 2])
        tr10, tr11, tr12 = float(target_R_flange[1, 0]), float(target_R_flange[1, 1]), float(target_R_flange[1, 2])
        tr20, tr21, tr22 = float(target_R_flange[2, 0]), float(target_R_flange[2, 1]), float(target_R_flange[2, 2])
        q = self.clip_q(q0)
        Jw = np.empty((6, 6), dtype=np.float64)
        ew = np.empty(6, dtype=np.float64)
        cost, pos_err, rot_err = self._fill_weighted_jac_and_err(
            q, tpx, tpy, tpz, tr00, tr01, tr02, tr10, tr11, tr12, tr20, tr21, tr22, Jw, ew
        )
        damping = 1e-3
        H = Jw.T @ Jw
        g = Jw.T @ ew
        h_diag = H[_DIAG6, _DIAG6].copy()
        stagnant = 0

        for it in range(max_iters):
            if pos_err < 1e-4 and rot_err < _ROT_STOP_RAD:
                break
            if fast_bailout and it == 18 and cost > 0.02:
                break
            A = H.copy()
            A[_DIAG6, _DIAG6] += damping * (h_diag + 1e-9)
            try:
                step = np.linalg.solve(A, g)
            except np.linalg.LinAlgError:
                damping = min(damping * 10.0, 1e4)
                if damping >= 1e4:
                    break
                continue
            big = float(np.max(np.abs(step)))
            if big > 0.4:
                step *= 0.4 / big
            trial = np.clip(q + step, self.low, self.high)
            dq_max = float(np.max(np.abs(trial - q)))
            if dq_max < 1e-9:
                damping = min(damping * 6.0, 1e4)
                if damping >= 1e4:
                    break
                continue
            t_cost, t_pos, t_rot = self._eval_err_only(
                trial, tpx, tpy, tpz, tr00, tr01, tr02, tr10, tr11, tr12, tr20, tr21, tr22
            )
            if t_cost < cost:
                rel_impr = (cost - t_cost) / max(cost, 1e-18)
                q = trial
                cost, pos_err, rot_err = self._fill_weighted_jac_and_err(
                    q, tpx, tpy, tpz, tr00, tr01, tr02, tr10, tr11, tr12, tr20, tr21, tr22, Jw, ew
                )
                H = Jw.T @ Jw
                g = Jw.T @ ew
                h_diag = H[_DIAG6, _DIAG6].copy()
                damping = max(damping * 0.25, 1e-7)
                if rel_impr < 1e-4 and dq_max < 2e-3:
                    stagnant += 1
                    if stagnant >= 3:
                        break
                else:
                    stagnant = 0
            else:
                damping = min(damping * 6.0, 1e4)
                if damping >= 1e4:
                    break
        return q, pos_err, rot_err

    def _build_seeds(self, seed_q: np.ndarray, target_grasp_pos: np.ndarray) -> list[np.ndarray]:
        base_seed = self.clip_q(seed_q)
        p_local = self.base_R.T @ (target_grasp_pos - self.base_pos)
        aim_q0 = float(np.clip(math.atan2(float(p_local[1]), float(p_local[0])), self.low[0], self.high[0]))
        neutral_raw = self.clip_q(NEUTRAL_TOP_DOWN_Q)
        neutral_aimed = neutral_raw.copy()
        neutral_aimed[0] = aim_q0
        q5 = float(base_seed[5])
        if abs(q5) < 0.05:
            q5_plus, q5_minus = float(self.high[5]), float(self.low[5])
        else:
            q5_plus = float(np.clip(_wrap_angle_pi(q5 + math.pi), self.low[5], self.high[5]))
            q5_minus = float(np.clip(_wrap_angle_pi(q5 - math.pi), self.low[5], self.high[5]))
        seed_fp = base_seed.copy()
        seed_fp[5] = q5_plus
        seed_fm = base_seed.copy()
        seed_fm[5] = q5_minus
        third = neutral_aimed if abs(q5_minus - q5_plus) < 1e-3 else seed_fm
        seeds = [base_seed, seed_fp, third, neutral_raw]
        for delta in self._seed_deltas_cur:
            seeds.append(np.clip(base_seed + delta, self.low, self.high))
        for delta in self._seed_deltas_neu:
            seeds.append(np.clip(neutral_aimed + delta, self.low, self.high))
        return seeds

    def solve_ik(
        self,
        target_grasp_pos: Sequence[float],
        target_R_flange: np.ndarray,
        seed_q: Sequence[float],
        table_z: float = TABLE_SURFACE_Z,
        pos_tol: float = 0.002,
        rot_tol_rad: float = 0.03,
        check_clearance: bool = True,
    ) -> IKResult:
        t_pos = np.asarray(target_grasp_pos, dtype=np.float64).reshape(3)
        t_R = np.asarray(target_R_flange, dtype=np.float64).reshape(3, 3)
        ref_q = self.clip_q(seed_q)
        best_valid: Optional[Tuple[float, IKResult]] = None
        best_miss: Optional[Tuple[Tuple[bool, float], IKResult]] = None

        for idx, s_q in enumerate(self._build_seeds(ref_q, t_pos)):
            have_valid = best_valid is not None
            q_sol, pos_err, rot_err = self._lm_refine(
                t_pos, t_R, s_q, max_iters=35 if have_valid else 100, fast_bailout=have_valid
            )
            clear_ok = self.check_table_clearance(q_sol, table_z=table_z) if check_clearance else True
            ok = bool(pos_err <= pos_tol and rot_err <= rot_tol_rad and clear_ok)
            res = IKResult(
                ok=ok, q=q_sol, pos_err_mm=pos_err * 1000.0, rot_err_deg=math.degrees(rot_err),
                clearance_ok=clear_ok, auto_tilt_deg=0.0,
            )
            if ok:
                cost = float(np.sum(TRAVEL_WEIGHTS * np.abs(q_sol - ref_q)))
                if best_valid is None or cost < best_valid[0]:
                    best_valid = (cost, res)
                if idx == 0 and cost < 0.8:
                    return res
            else:
                miss_key = (not clear_ok, pos_err + ROT_LENGTH_M * rot_err)
                if best_miss is None or miss_key < best_miss[0]:
                    best_miss = (miss_key, res)
        if best_valid is not None:
            return best_valid[1]
        assert best_miss is not None
        return best_miss[1]

    def _radial_tilted_rotation(self, target_grasp_pos: np.ndarray, target_R_flange: np.ndarray, tilt_deg: float) -> np.ndarray:
        dx = float(target_grasp_pos[0] - self.base_pos[0])
        dy = float(target_grasp_pos[1] - self.base_pos[1])
        r = math.hypot(dx, dy)
        if r <= 1e-9 or abs(tilt_deg) <= 1e-12:
            return target_R_flange.copy()
        ux, uy = dx / r, dy / r
        k = np.array([uy, -ux, 0.0], dtype=np.float64)
        return exp_so3(math.radians(float(tilt_deg)) * k) @ target_R_flange

    def solve_ik_with_radial_tilt(
        self,
        target_grasp_pos: Sequence[float],
        target_R_flange: np.ndarray,
        seed_q: Sequence[float],
        table_z: float = TABLE_SURFACE_Z,
        tilt_angles_deg: Sequence[float] = (12.0, 22.0, 32.0),
        pos_tol: float = 0.002,
        rot_tol_rad: float = 0.03,
        check_clearance: bool = True,
    ) -> IKResult:
        t_pos = np.asarray(target_grasp_pos, dtype=np.float64).reshape(3)
        t_R = np.asarray(target_R_flange, dtype=np.float64).reshape(3, 3)
        exact = self.solve_ik(t_pos, t_R, seed_q, table_z=table_z, pos_tol=pos_tol, rot_tol_rad=rot_tol_rad, check_clearance=check_clearance)
        if exact.ok:
            return exact
        tool_axis_z = float(t_R[2, 0])
        r_horiz = math.hypot(float(t_pos[0] - self.base_pos[0]), float(t_pos[1] - self.base_pos[1]))
        if tool_axis_z >= RADIAL_TILT_TOOL_Z_MAX or r_horiz <= 0.05:
            return exact
        for deg in tilt_angles_deg:
            deg_f = float(deg)
            if deg_f <= 0.0:
                continue
            res = self.solve_ik(
                t_pos, self._radial_tilted_rotation(t_pos, t_R, deg_f), seed_q,
                table_z=table_z, pos_tol=pos_tol, rot_tol_rad=rot_tol_rad, check_clearance=check_clearance,
            )
            if res.ok:
                return IKResult(
                    ok=True, q=res.q, pos_err_mm=res.pos_err_mm, rot_err_deg=res.rot_err_deg,
                    clearance_ok=res.clearance_ok, auto_tilt_deg=deg_f,
                )
        return exact

    def _is_config_clear(
        self, q: np.ndarray, table_z: float, other_pts: Optional[np.ndarray], min_arm_gap_m: float
    ) -> Tuple[bool, str]:
        if not self.check_table_clearance(q, table_z=table_z):
            return False, "table_clearance_violation"
        if other_pts is not None and other_pts.shape[0] > 0:
            gap = self.arm_gap_to_points(q, other_pts)
            if gap < min_arm_gap_m:
                return False, f"inter_arm_collision(gap={gap:.3f}m<{min_arm_gap_m:.3f}m)"
        return True, ""

    def _plan_cartesian(
        self,
        start_q: np.ndarray,
        goal_q: np.ndarray,
        target_grasp_pos: np.ndarray,
        goal_R: np.ndarray,
        table_z: float,
        max_step_rad: float,
        other_pts: Optional[np.ndarray],
        min_arm_gap_m: float,
        *,
        end_pos_tol: float = 0.0025,
        end_rot_tol_rad: float = 0.044,
    ) -> Tuple[Optional[np.ndarray], float, float, str]:
        _, start_R, start_grasp, _, _ = self.fk(start_q)
        dist = float(np.linalg.norm(target_grasp_pos - start_grasp))
        turn = angle_between_rotations(start_R, goal_R)
        if dist < 1e-6 and turn < 1e-6:
            traj = resample_joint_polyline([start_q, goal_q], max_step_rad)
            for q_pt in traj[1:]:
                ok_c, why_c = self._is_config_clear(q_pt, table_z, other_pts, min_arm_gap_m)
                if not ok_c:
                    return None, 0.0, 0.0, why_c
            _, f_R, f_g, _, _ = self.fk(traj[-1])
            return traj, float(np.linalg.norm(target_grasp_pos - f_g)) * 1000.0, math.degrees(angle_between_rotations(f_R, goal_R)), "ok"

        n_wp = max(1, int(math.ceil(dist / CARTESIAN_STEP_M)), int(math.ceil(turn / CARTESIAN_STEP_RAD)))
        waypoints = [start_q.copy()]
        q_prev = start_q.copy()
        wp_pos_tol = max(CARTESIAN_POS_TOL_M, float(end_pos_tol))
        wp_rot_tol = max(CARTESIAN_ROT_TOL_RAD, float(end_rot_tol_rad))
        for i in range(1, n_wp + 1):
            t = i / n_wp
            p_t = (1.0 - t) * start_grasp + t * target_grasp_pos
            R_t = slerp_rotation(start_R, goal_R, t)
            q_sol, pos_err, rot_err = self._lm_refine(p_t, R_t, q_prev, max_iters=50)
            if i == n_wp and float(np.max(np.abs(q_sol - goal_q))) < 0.05:
                q_sol = goal_q.copy()
                _, f_R, f_g, _, _ = self.fk(q_sol)
                pos_err = float(np.linalg.norm(target_grasp_pos - f_g))
                rot_err = angle_between_rotations(f_R, goal_R)
            if pos_err > wp_pos_tol or rot_err > wp_rot_tol:
                return None, pos_err * 1000.0, math.degrees(rot_err), f"cartesian_ik_miss@{100*t:.0f}%"
            if float(np.max(np.abs(q_sol - q_prev))) > CARTESIAN_MAX_JUMP_RAD:
                return None, pos_err * 1000.0, math.degrees(rot_err), f"cartesian_singularity_jump@{100*t:.0f}%"
            ok_c, why_c = self._is_config_clear(q_sol, table_z, other_pts, min_arm_gap_m)
            if not ok_c:
                return None, pos_err * 1000.0, math.degrees(rot_err), f"cartesian_{why_c}@{100*t:.0f}%"
            waypoints.append(q_sol)
            q_prev = q_sol

        _, end_R, end_g, _, _ = self.fk(waypoints[-1])
        end_pos_err = float(np.linalg.norm(target_grasp_pos - end_g))
        end_rot_err = angle_between_rotations(end_R, goal_R)
        if end_pos_err > end_pos_tol or end_rot_err > end_rot_tol_rad:
            q_end, end_pos_err, end_rot_err = self._lm_refine(target_grasp_pos, goal_R, waypoints[-1], max_iters=60)
            ok_c, why_c = self._is_config_clear(q_end, table_z, other_pts, min_arm_gap_m)
            if end_pos_err <= end_pos_tol and end_rot_err <= end_rot_tol_rad and ok_c and float(np.max(np.abs(q_end - waypoints[-1]))) <= CARTESIAN_MAX_JUMP_RAD:
                waypoints[-1] = q_end
            else:
                return None, end_pos_err * 1000.0, math.degrees(end_rot_err), "cartesian_terminal_drift"

        traj = resample_joint_polyline(waypoints, max_step_rad)
        for q_pt in traj[1:]:
            ok_c, why_c = self._is_config_clear(q_pt, table_z, other_pts, min_arm_gap_m)
            if not ok_c:
                return None, end_pos_err * 1000.0, math.degrees(end_rot_err), f"cartesian_resampled_{why_c}"
        return traj, end_pos_err * 1000.0, math.degrees(end_rot_err), "ok"

    def _plan_swing(
        self,
        start_q: np.ndarray,
        goal_q: np.ndarray,
        table_z: float,
        max_step_rad: float,
        other_pts: Optional[np.ndarray],
        min_arm_gap_m: float,
    ) -> Tuple[Optional[np.ndarray], str]:
        q_mid_base = 0.5 * (start_q + goal_q)
        candidates: list[Tuple[str, list[np.ndarray]]] = [("direct", [start_q, goal_q])]
        for label, q1_t, q2_t, q3_t in (
            ("elbow_lift_1", min(float(q_mid_base[1]), 1.45), max(0.75, float(q_mid_base[2]) - 0.30), float(q_mid_base[3]) - 0.15),
            ("elbow_lift_2", 1.30, max(0.70, float(q_mid_base[2]) - 0.50), float(q_mid_base[3]) - 0.25),
            ("elbow_arch", 1.10, 0.85, -1.00),
        ):
            q_mid = q_mid_base.copy()
            q_mid[1], q_mid[2], q_mid[3] = q1_t, q2_t, q3_t
            candidates.append((label, [start_q, self.clip_q(q_mid), goal_q]))
        for label, q1_t, q2_t in (("lift_swing_lower_1", 1.20, 0.90), ("lift_swing_lower_2", 0.95, 0.70)):
            q_l1, q_l2 = start_q.copy(), goal_q.copy()
            q_l1[1], q_l1[2], q_l1[3] = min(float(start_q[1]), q1_t), min(float(start_q[2]), q2_t), min(float(start_q[3]), -1.05)
            q_l2[1], q_l2[2], q_l2[3] = min(float(goal_q[1]), q1_t), min(float(goal_q[2]), q2_t), min(float(goal_q[3]), -1.05)
            candidates.append((label, [start_q, self.clip_q(q_l1), self.clip_q(q_l2), goal_q]))

        last_reason = "swing_no_valid_candidate"
        for label, wps in candidates:
            traj = resample_joint_polyline(wps, max_step_rad)
            valid = True
            for q_pt in traj[1:]:
                ok_c, why_c = self._is_config_clear(q_pt, table_z, other_pts, min_arm_gap_m)
                if not ok_c:
                    valid = False
                    last_reason = f"{label}:{why_c}"
                    break
            if valid:
                return traj, label
        return None, last_reason

    def plan_cartesian_or_swing(
        self,
        start_q: Sequence[float],
        target_grasp_pos: Sequence[float],
        target_R_flange: np.ndarray,
        table_z: float = TABLE_SURFACE_Z,
        max_step_rad: float = 0.05,
        allow_radial_tilt: bool = True,
        allow_swing: bool = True,
        other_arm_links: Optional[np.ndarray] = None,
        min_arm_gap_m: float = 0.075,
        tilt_angles_deg: Sequence[float] = (12.0, 22.0, 32.0),
        pos_tol: Optional[float] = None,
        rot_tol_rad: Optional[float] = None,
    ) -> PlanResult:
        q_start = self.clip_q(start_q)
        t_pos = np.asarray(target_grasp_pos, dtype=np.float64).reshape(3)
        t_R = np.asarray(target_R_flange, dtype=np.float64).reshape(3, 3)
        # Consistent endpoint & Cartesian tolerances: strict contact stays tight (2.5mm / 2.5deg),
        # while free-space hover/swing allows 4.0mm / 4.0deg so clear=True 1.95mm/1.91deg poses never fail.
        eff_pos_tol = float(pos_tol) if pos_tol is not None else (0.004 if allow_swing else 0.0025)
        eff_rot_tol = float(rot_tol_rad) if rot_tol_rad is not None else (0.070 if allow_swing else 0.044)

        ik_res = (
            self.solve_ik_with_radial_tilt(
                t_pos, t_R, q_start, table_z=table_z, tilt_angles_deg=tilt_angles_deg,
                pos_tol=eff_pos_tol, rot_tol_rad=eff_rot_tol,
            )
            if allow_radial_tilt
            else self.solve_ik(
                t_pos, t_R, q_start, table_z=table_z, pos_tol=eff_pos_tol, rot_tol_rad=eff_rot_tol,
            )
        )
        if not ik_res.ok:
            return PlanResult(
                ok=False, trajectory=np.zeros((0, 6), dtype=np.float64), mode="",
                pos_err_mm=ik_res.pos_err_mm, rot_err_deg=ik_res.rot_err_deg, auto_tilt_deg=ik_res.auto_tilt_deg,
                reason=f"ik_failed(pos={ik_res.pos_err_mm:.2f}mm,rot={ik_res.rot_err_deg:.2f}deg,clear={ik_res.clearance_ok})",
            )

        other_pts: Optional[np.ndarray] = None
        if other_arm_links is not None:
            other_pts = _sample_polyline_points(np.asarray(other_arm_links, dtype=np.float64), spacing=0.02)
            ok_goal, why_goal = self._is_config_clear(ik_res.q, table_z, other_pts, min_arm_gap_m)
            if not ok_goal:
                return PlanResult(
                    ok=False, trajectory=np.zeros((0, 6), dtype=np.float64), mode="",
                    pos_err_mm=ik_res.pos_err_mm, rot_err_deg=ik_res.rot_err_deg, auto_tilt_deg=ik_res.auto_tilt_deg,
                    reason=f"goal_{why_goal}",
                )

        goal_R = self._radial_tilted_rotation(t_pos, t_R, ik_res.auto_tilt_deg) if ik_res.auto_tilt_deg > 0.0 else t_R
        cart_traj, cart_pos_mm, cart_rot_deg, cart_reason = self._plan_cartesian(
            q_start, ik_res.q, t_pos, goal_R, table_z, max_step_rad, other_pts, min_arm_gap_m,
            end_pos_tol=eff_pos_tol, end_rot_tol_rad=eff_rot_tol,
        )
        if cart_traj is not None:
            return PlanResult(
                ok=True, trajectory=cart_traj, mode="cartesian",
                pos_err_mm=cart_pos_mm, rot_err_deg=cart_rot_deg, auto_tilt_deg=ik_res.auto_tilt_deg, reason="ok",
            )

        if not allow_swing:
            return PlanResult(
                ok=False, trajectory=np.zeros((0, 6), dtype=np.float64), mode="",
                pos_err_mm=cart_pos_mm, rot_err_deg=cart_rot_deg, auto_tilt_deg=ik_res.auto_tilt_deg,
                reason=f"strict_cartesian_failed({cart_reason})",
            )

        swing_traj, swing_note = self._plan_swing(q_start, ik_res.q, table_z, max_step_rad, other_pts, min_arm_gap_m)
        if swing_traj is not None:
            return PlanResult(
                ok=True, trajectory=swing_traj, mode="swing",
                pos_err_mm=ik_res.pos_err_mm, rot_err_deg=ik_res.rot_err_deg, auto_tilt_deg=ik_res.auto_tilt_deg,
                reason=f"swing_fallback({cart_reason};{swing_note})",
            )
        return PlanResult(
            ok=False, trajectory=np.zeros((0, 6), dtype=np.float64), mode="",
            pos_err_mm=ik_res.pos_err_mm, rot_err_deg=ik_res.rot_err_deg, auto_tilt_deg=ik_res.auto_tilt_deg,
            reason=f"plan_failed(cartesian:{cart_reason};swing:{swing_note})",
        )


def preflight_arm_chain(
    arm_kin: Optional[X5ArmKinematics],
    start_q: Sequence[float] | np.ndarray,
    waypoints: Sequence[Tuple[dict[str, float], bool]],
    other_pts: Optional[np.ndarray],
    *,
    table_z: float = TABLE_SURFACE_Z,
    max_step_rad: float = 0.05,
    min_arm_gap_m: float = 0.075,
) -> Tuple[bool, float, str]:
    """Verify full-chain LM-IK reachability & travel cost across ``[(pose_vals, strict_contact), ...]``."""
    arr_q = np.asarray(start_q, dtype=np.float64).reshape(-1)
    if arm_kin is None or arr_q.size < 6:
        return False, float("inf"), "no_kin"
    q_cur = arr_q[:6].copy()
    total_cost = 0.0
    for idx, (vals, is_strict) in enumerate(waypoints):
        tp = grasp_values_to_flange_pose(
            float(vals["x"]),
            float(vals["y"]),
            float(vals["z"]),
            pitch_deg=float(vals.get("pitch_deg", 0.0)),
            roll_deg=float(vals.get("roll_deg", 0.0)),
            yaw_deg=float(vals.get("yaw_deg", 0.0)),
        )
        t_pos = np.array([float(vals["x"]), float(vals["y"]), float(vals["z"])], dtype=np.float64)
        t_R = quat_wxyz_to_matrix(tp[3:7])
        plan = arm_kin.plan_cartesian_or_swing(
            start_q=q_cur,
            target_grasp_pos=t_pos,
            target_R_flange=t_R,
            table_z=table_z,
            max_step_rad=max_step_rad,
            allow_radial_tilt=False,
            allow_swing=not bool(is_strict),
            other_arm_links=other_pts,
            min_arm_gap_m=min_arm_gap_m,
        )
        if not plan.ok or plan.trajectory is None or len(plan.trajectory) < 1:
            return False, float("inf"), f"wp{idx}:{plan.reason}"
        if len(plan.trajectory) >= 2:
            total_cost += float(np.sum(np.abs(np.diff(plan.trajectory, axis=0))))
        q_cur = np.asarray(plan.trajectory[-1], dtype=np.float64)
    return True, total_cost, "ok"


def preflight_arm_chain_cone(
    arm_kin: Optional[X5ArmKinematics],
    start_q: Sequence[float] | np.ndarray,
    waypoints: Sequence[Tuple[dict[str, float], bool]],
    other_pts: Optional[np.ndarray],
    *,
    contact_idx: int = 1,
    tilt_angles_deg: Sequence[float] = (0.0, 6.0, 10.0, 14.0, 18.0),
    table_z: float = TABLE_SURFACE_Z,
    max_step_rad: float = 0.05,
    min_arm_gap_m: float = 0.075,
) -> Tuple[bool, float, list[dict[str, float]], float, str]:
    """Unified bounded-cone full-chain preflight around a single world-frame rotation derived at contact.

    Computes ``R_theta = exp(theta * [k_hat]_x) @ R_0`` ONCE at ``waypoints[contact_idx]`` so the
    radial tilt axis never drifts between hover, contact, and retreat. Validates the ENTIRE chain
    (IK + strict Cartesian contact + table/tip clearance + inter-arm gap) at that single achieved
    orientation, returning the smallest feasible tilt angle (tie-broken by joint travel cost).
    """
    arr_q = np.asarray(start_q, dtype=np.float64).reshape(-1)
    if arm_kin is None or arr_q.size < 6 or not waypoints:
        return False, float("inf"), [], 0.0, "no_kin"
    c_idx = max(0, min(len(waypoints) - 1, int(contact_idx)))
    base_c = waypoints[c_idx][0]
    t_contact = np.array([float(base_c["x"]), float(base_c["y"]), float(base_c["z"])], dtype=np.float64)
    fp0 = grasp_values_to_flange_pose(
        float(base_c["x"]),
        float(base_c["y"]),
        float(base_c["z"]),
        pitch_deg=float(base_c.get("pitch_deg", 0.0)),
        roll_deg=float(base_c.get("roll_deg", 0.0)),
        yaw_deg=float(base_c.get("yaw_deg", 0.0)),
    )
    R0 = quat_wxyz_to_matrix(fp0[3:7])
    last_reason = "no_tilt_candidate"
    for theta in tilt_angles_deg:
        th = float(theta)
        if th <= 1e-6:
            cand_wps = [(dict(w), s) for w, s in waypoints]
        else:
            R_th = arm_kin._radial_tilted_rotation(t_contact, R0, th)
            # Extract exact (pitch, roll, yaw) representation of R_th once and apply to ALL waypoints
            gv_th = flange_pose_to_grasp_values(np.concatenate([t_contact, matrix_to_quat_wxyz(R_th)]))
            pt, rt, yt = float(gv_th["pitch_deg"]), float(gv_th["roll_deg"]), float(gv_th["yaw_deg"])
            cand_wps = [
                ({**w, "pitch_deg": pt, "roll_deg": rt, "yaw_deg": yt}, s)
                for w, s in waypoints
            ]
        ok_c, cost_c, why_c = preflight_arm_chain(
            arm_kin,
            arr_q,
            cand_wps,
            other_pts,
            table_z=table_z,
            max_step_rad=max_step_rad,
            min_arm_gap_m=min_arm_gap_m,
        )
        if ok_c:
            return True, cost_c, [w for w, _ in cand_wps], th, "ok"
        last_reason = why_c
    return False, float("inf"), [], 0.0, last_reason


def j6_pour_spout_dir(pitch_deg: float, j6_delta_rad: float, yaw_deg: float = 0.0) -> np.ndarray:
    """Exact world-frame container mouth unit vector after rotating J6 by ``j6_delta_rad``.

    When a container is side-grasped upright at ``(pitch_deg, roll=0, yaw=yaw_deg)``, its mouth
    starts along world ``+Z``. Rolling joint 6 rotates rigidly about the flange ``+X`` axis
    ``tool_ax = R(pitch_deg, 0, yaw_deg)[:, 0]`` with zero grasp-center translation.
    """
    tool_ax = quat_wxyz_to_matrix(angles_to_quat_wxyz(float(pitch_deg), 0.0, float(yaw_deg)))[:, 0]
    nrm = float(np.linalg.norm(tool_ax))
    if nrm <= 1e-9:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    k = tool_ax / nrm
    v = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    c = math.cos(float(j6_delta_rad))
    s = math.sin(float(j6_delta_rad))
    return v * c + np.cross(k, v) * s + k * float(np.dot(k, v)) * (1.0 - c)
