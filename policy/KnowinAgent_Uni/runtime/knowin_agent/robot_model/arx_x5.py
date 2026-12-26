"""Analytical forward kinematics, damped-least-squares inverse kinematics, online base
calibration, and capsule collision geometry for the public dual ARX-X5 embodiment.

Derived strictly from the public embodiment specification (``X5A.urdf`` and
``env_cfg/arx_x5.yml``). Arm base transforms are calibrated online at ``t=0`` from the
initial proprioception ``T_world_base = T_world_ee @ inv(FK_base(q))``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Optional, Sequence

import numpy as np

from knowin_agent.core.se3 import (
    Pose,
    axis_angle_to_rot,
    finite_vector,
    rot_x,
    rot_y,
    rot_z,
    so3_log,
)

ARMS: tuple[str, str] = ("left", "right")


@dataclass(frozen=True)
class RevoluteJoint:
    """One revolute joint of ``X5A.urdf``: origin ``(xyz, rpy_rad)`` and local axis."""

    xyz: tuple[float, float, float]
    rpy_rad: tuple[float, float, float]
    axis: tuple[float, float, float]


# Exact public X5A.urdf chain (joint1 .. joint6 -> link6 flange).
URDF_JOINTS: tuple[RevoluteJoint, ...] = (
    RevoluteJoint((0.0, 0.0, 0.0605), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    RevoluteJoint((0.02, 0.0, 0.04), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    RevoluteJoint((-0.264, 0.0, 0.0), (3.1416, 0.0, 0.0), (0.0, 1.0, 0.0)),
    RevoluteJoint((0.245, 0.0, -0.056), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    RevoluteJoint((0.06775, 0.0005, -0.0865), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    RevoluteJoint((0.02895, 0.0, 0.0865), (-3.1416, 0.0, 0.0), (1.0, 0.0, 0.0)),
)

CHAIN_REACH_M: float = float(sum(math.hypot(*j.xyz) for j in URDF_JOINTS))

JOINT_LIMITS: tuple[tuple[float, float], ...] = (
    (-3.1, 3.1),
    (-0.2, 3.1),
    (0.0, 3.1),
    (-1.75, 1.75),
    (-1.52, 1.52),
    (-3.1, 3.1),
)
LOWER_LIMITS = np.array([lo for lo, _ in JOINT_LIMITS], dtype=np.float64)
UPPER_LIMITS = np.array([hi for _, hi in JOINT_LIMITS], dtype=np.float64)

TCP_OFFSET_M: float = 0.145
TIP_OFFSET_M: float = 0.158
JOINT_SURFACE_MARGIN_M: float = 0.015
# Allow fingertips flush surface contact with 3 mm compliance for thin/flat objects while keeping joints/flange >= 15 mm clear.
TIP_SURFACE_MARGIN_M: float = -0.003

# Nominal public ARX-X5 dual-arm base mounts (replaced at t=0 by online proprioceptive calibration).
NOMINAL_BASE_MOUNTS: dict[str, tuple[tuple[float, float, float], float]] = {
    "left": ((-0.3, -0.45, 0.765), math.pi / 2.0),
    "right": ((0.3, -0.45, 0.765), math.pi / 2.0),
}


def _fixed_transform(xyz: Sequence[float], rpy_rad: Sequence[float]) -> np.ndarray:
    roll, pitch, yaw = (float(v) for v in rpy_rad)
    r = rot_z(math.degrees(yaw)) @ rot_y(math.degrees(pitch)) @ rot_x(math.degrees(roll))
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = r
    t[:3, 3] = xyz
    return t


_JOINT_ORIGINS: tuple[np.ndarray, ...] = tuple(
    _fixed_transform(j.xyz, j.rpy_rad) for j in URDF_JOINTS
)
_JOINT_AXES: tuple[np.ndarray, ...] = tuple(
    np.asarray(j.axis, dtype=np.float64) for j in URDF_JOINTS
)


def base_matrix(xyz: Sequence[float], yaw_rad: float) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = rot_z(math.degrees(float(yaw_rad)))
    t[:3, 3] = finite_vector(xyz, 3, "base_xyz")
    return t


def gripper_orientation(yaw_deg: float, pitch_deg: float = 90.0, roll_deg: float = 0.0) -> np.ndarray:
    """Public ARX-X5 flange orientation convention: ``Rz(90 + yaw) @ Ry(pitch) @ Rx(roll)``."""
    return rot_z(90.0 + float(yaw_deg)) @ rot_y(float(pitch_deg)) @ rot_x(float(roll_deg))


def fk_in_base(joints: Sequence[float] | np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Return ``(T_base_flange, joint_origins_in_base, joint_axes_in_base)``."""
    q = finite_vector(joints, 6, "joints")
    t = np.eye(4, dtype=np.float64)
    origins: list[np.ndarray] = []
    axes: list[np.ndarray] = []
    for i in range(6):
        t = t @ _JOINT_ORIGINS[i]
        origins.append(t[:3, 3].copy())
        axes.append((t[:3, :3] @ _JOINT_AXES[i]).copy())
        r_joint = np.eye(4, dtype=np.float64)
        r_joint[:3, :3] = axis_angle_to_rot(_JOINT_AXES[i], float(q[i]))
        t = t @ r_joint
    return t, origins, axes


def segment_distance(
    p1: np.ndarray,
    q1: np.ndarray,
    p2: np.ndarray,
    q2: np.ndarray,
) -> float:
    """Exact Euclidean distance between closed 3D line segments ``[p1, q1]`` and ``[p2, q2]``."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = float(np.dot(d1, d1))
    e = float(np.dot(d2, d2))
    f = float(np.dot(d2, r))
    eps = 1e-12
    if a <= eps and e <= eps:
        return float(np.linalg.norm(r))
    if a <= eps:
        s = 0.0
        t = float(np.clip(f / e, 0.0, 1.0))
    else:
        c = float(np.dot(d1, r))
        if e <= eps:
            t = 0.0
            s = float(np.clip(-c / a, 0.0, 1.0))
        else:
            b = float(np.dot(d1, d2))
            denom = a * e - b * b
            if denom > eps:
                s = float(np.clip((b * f - c * e) / denom, 0.0, 1.0))
            else:
                s = 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = float(np.clip(-c / a, 0.0, 1.0))
            elif t > 1.0:
                t = 1.0
                s = float(np.clip((b - c) / a, 0.0, 1.0))
    c1 = p1 + s * d1
    c2 = p2 + t * d2
    return float(np.linalg.norm(c1 - c2))


class ArxModel:
    """Instance-scoped kinematic model with online ``t=0`` base calibration and support plane."""

    def __init__(
        self,
        base_transforms: Optional[Mapping[str, np.ndarray]] = None,
        support_z: Optional[float] = None,
    ) -> None:
        if base_transforms is None:
            self.base_transforms: dict[str, np.ndarray] = {
                arm: base_matrix(xyz, yaw) for arm, (xyz, yaw) in NOMINAL_BASE_MOUNTS.items()
            }
        else:
            self.base_transforms = {
                arm: np.asarray(mat, dtype=np.float64).copy() for arm, mat in base_transforms.items()
            }
        self.support_z: float = (
            float(support_z)
            if support_z is not None
            else float(min(m[2, 3] for m in self.base_transforms.values()))
        )
        self.calibrated_from_proprioception: bool = False
        self.initial_joints: dict[str, np.ndarray] = {
            arm: np.clip(np.zeros(6, dtype=np.float64), LOWER_LIMITS, UPPER_LIMITS) for arm in ARMS
        }
        self.workspace_xy: tuple[tuple[float, float], tuple[float, float]] = self._derive_workspace_xy()

    def _derive_workspace_xy(self) -> tuple[tuple[float, float], tuple[float, float]]:
        xs = [float(m[0, 3]) for m in self.base_transforms.values()]
        ys = [float(m[1, 3]) for m in self.base_transforms.values()]
        span_x = max(abs(x) for x in xs) + 0.40
        min_y = min(ys) - 0.15
        max_y = max(ys) + 0.95
        return ((-span_x, span_x), (min_y, max_y))

    def calibrate_from_proprioception(self, arms_state: Mapping[str, tuple[np.ndarray, Pose]]) -> dict[str, dict]:
        """Calibrate each arm's world base transform ``T_world_base = T_world_ee @ inv(FK_base(q))``."""
        report: dict[str, dict] = {}
        zs: list[float] = []
        for arm, (joints, ee_pose) in arms_state.items():
            q_init = np.clip(finite_vector(joints, 6, "joints"), LOWER_LIMITS, UPPER_LIMITS)
            self.initial_joints[arm] = q_init
            t_local, _, _ = fk_in_base(joints)
            t_base = ee_pose.matrix() @ np.linalg.inv(t_local)
            # Project rotation cleanly onto SO(3) via SVD to eliminate floating-point drift.
            u, _, vt = np.linalg.svd(t_base[:3, :3])
            r = u @ vt
            if np.linalg.det(r) < 0:
                u[:, -1] *= -1.0
                r = u @ vt
            t_clean = np.eye(4, dtype=np.float64)
            t_clean[:3, :3] = r
            t_clean[:3, 3] = t_base[:3, 3]
            self.base_transforms[arm] = t_clean
            zs.append(float(t_clean[2, 3]))
            dp, da = self.fk_residual(arm, joints, ee_pose)
            report[arm] = {
                "base_xyz": [round(float(v), 4) for v in t_clean[:3, 3]],
                "fk_pos_err_mm": round(dp * 1000.0, 3),
                "fk_rot_err_deg": round(math.degrees(da), 3),
            }
        if zs:
            self.support_z = float(np.median(zs))
        self.workspace_xy = self._derive_workspace_xy()
        self.calibrated_from_proprioception = True
        return report

    def set_support_z(self, z: float) -> None:
        if math.isfinite(float(z)):
            self.support_z = float(z)

    def safe_retract_joints(self, arm: str, q_raw: Sequence[float] | np.ndarray) -> tuple[float, np.ndarray]:
        """Derive an above-surface joint configuration from ``t=0`` proprioceptive initial joints."""
        q_vec = finite_vector(q_raw, 6, "q_raw")
        sgn0 = 1.0 if float(q_vec[0]) >= 0.0 else -1.0
        half_span0 = 0.5 * min(abs(float(LOWER_LIMITS[0])), abs(float(UPPER_LIMITS[0])))
        j0_clear = float(np.clip(sgn0 * max(abs(float(q_vec[0])), half_span0), LOWER_LIMITS[0], UPPER_LIMITS[0]))
        q_ref = self.initial_joints.get(arm, np.clip(np.zeros(6, dtype=np.float64), LOWER_LIMITS, UPPER_LIMITS)).copy()
        q_ref[0] = j0_clear
        return j0_clear, np.clip(q_ref, LOWER_LIMITS, UPPER_LIMITS)

    def fk_frames(self, arm: str, joints: Sequence[float] | np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        if arm not in self.base_transforms:
            raise ValueError(f"unknown arm {arm!r}")
        t_base = self.base_transforms[arm]
        t_local, o_local, a_local = fk_in_base(joints)
        t_world = t_base @ t_local
        r_base = t_base[:3, :3]
        p_base = t_base[:3, 3]
        origins = [p_base + r_base @ o for o in o_local]
        axes = [r_base @ a for a in a_local]
        return t_world, origins, axes

    def fk(self, arm: str, joints: Sequence[float] | np.ndarray) -> Pose:
        t_world, _, _ = self.fk_frames(arm, joints)
        return Pose.from_matrix(t_world)

    def fk_residual(self, arm: str, joints: Sequence[float] | np.ndarray, ee_pose: Pose) -> tuple[float, float]:
        return self.fk(arm, joints).errors_to(ee_pose)

    def grasp_pose_from_flange(self, flange_pose: Pose) -> Pose:
        pos = flange_pose.position + flange_pose.rotation()[:, 0] * TCP_OFFSET_M
        return Pose(pos, flange_pose.quaternion)

    def flange_pose_from_grasp(self, grasp_pose: Pose) -> Pose:
        pos = grasp_pose.position - grasp_pose.rotation()[:, 0] * TCP_OFFSET_M
        return Pose(pos, grasp_pose.quaternion)

    def tip_position(self, flange_pose: Pose) -> np.ndarray:
        return flange_pose.position + flange_pose.rotation()[:, 0] * TIP_OFFSET_M

    def link_capsules(self, arm: str, joints: Sequence[float] | np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray, float]]:
        """6-DoF arm link capsules in world coordinates: ``(name, p0, p1, radius_m)``."""
        t_flange, origins, _ = self.fk_frames(arm, joints)
        flange_p = t_flange[:3, 3]
        fx = t_flange[:3, 0]
        palm_end = flange_p + fx * 0.075
        tip_p = flange_p + fx * TIP_OFFSET_M
        return [
            ("upper_arm", origins[1], origins[2], 0.038),
            ("forearm", origins[2], origins[3], 0.034),
            ("wrist", origins[3], flange_p, 0.034),
            ("palm", flange_p, palm_end, 0.033),
            ("fingers", palm_end, tip_p, 0.019),
        ]

    def jaw_link_capsules(
        self,
        arm: str,
        joints: Sequence[float] | np.ndarray,
        *,
        gripper_opening: float = 0.55,
    ) -> list[tuple[str, np.ndarray, np.ndarray, float]]:
        """6-DoF arm capsules splitting the parallel jaws into two physical finger bars along ``±fy``."""
        t_flange, origins, _ = self.fk_frames(arm, joints)
        flange_p = t_flange[:3, 3]
        fx = t_flange[:3, 0]
        fy = t_flange[:3, 1]
        palm_end = flange_p + fx * 0.075
        tip_p = flange_p + fx * TIP_OFFSET_M
        op = float(np.clip(float(gripper_opening), 0.0, 1.0))
        base_gap = 0.020 + 0.032 * op
        tip_gap = 0.0045 + 0.0395 * op
        finger_rad = 0.0045
        return [
            ("upper_arm", origins[1], origins[2], 0.038),
            ("forearm", origins[2], origins[3], 0.034),
            ("wrist", origins[3], flange_p, 0.034),
            ("palm", flange_p, palm_end, 0.033),
            ("finger_pos", palm_end + fy * base_gap, tip_p + fy * tip_gap, finger_rad),
            ("finger_neg", palm_end - fy * base_gap, tip_p - fy * tip_gap, finger_rad),
        ]

    def surface_clearance_ok(
        self,
        arm: str,
        joints: Sequence[float] | np.ndarray,
        *,
        support_z: Optional[float] = None,
    ) -> tuple[bool, float]:
        """Verify all arm joints and fingertips stay above the calibrated support plane."""
        z_surf = self.support_z if support_z is None else float(support_z)
        t_flange, origins, _ = self.fk_frames(arm, joints)
        tip_z = float((t_flange[:3, 3] + t_flange[:3, 0] * TIP_OFFSET_M)[2])
        min_joint_margin = min(float(o[2]) - (z_surf + JOINT_SURFACE_MARGIN_M) for o in origins[1:])
        flange_margin = float(t_flange[2, 3]) - (z_surf + JOINT_SURFACE_MARGIN_M)
        tip_margin = tip_z - (z_surf + TIP_SURFACE_MARGIN_M)
        margin = min(min_joint_margin, flange_margin, tip_margin)
        return margin >= -1e-4, margin

    def ik(
        self,
        arm: str,
        target_flange: Pose,
        seed: Optional[Sequence[float] | np.ndarray] = None,
        *,
        pos_tol_m: float = 5e-4,
        rot_tol_rad: float = 3e-3,
        max_iters: int = 120,
        check_surface: bool = True,
    ) -> tuple[Optional[np.ndarray], float, float]:
        """Analytical-Jacobian Damped Least-Squares IK with deterministic multi-start.

        Returns ``(best_joints_or_None, best_pos_err_m, best_rot_err_rad)``.
        """
        t_base = self.base_transforms[arm]
        # Quick radial sphere rejection against chain reach.
        if float(np.linalg.norm(target_flange.position - t_base[:3, 3])) > CHAIN_REACH_M + 0.04:
            return None, float("inf"), float("inf")

        p_goal = target_flange.position
        r_goal = target_flange.rotation()

        seeds: list[np.ndarray] = []
        if seed is not None:
            q_seed = np.clip(finite_vector(seed, 6, "seed"), LOWER_LIMITS, UPPER_LIMITS)
            seeds.append(q_seed)
        else:
            q_seed = np.array([0.0, 0.8, 1.0, -0.5, 0.0, 0.0], dtype=np.float64)
            seeds.append(q_seed)

        # Deterministic elbow/wrist configuration restarts.
        mid = 0.5 * (LOWER_LIMITS + UPPER_LIMITS)
        rel_base = p_goal - t_base[:3, 3]
        # Base yaw pointing roughly toward target in arm base frame.
        rel_local = t_base[:3, :3].T @ rel_base
        q0_aim = float(np.clip(math.atan2(rel_local[1], rel_local[0]), LOWER_LIMITS[0], UPPER_LIMITS[0]))
        restarts = [
            np.array([q0_aim, 0.9, 1.2, -0.6, 0.0, 0.0]),
            np.array([q0_aim, 1.4, 1.6, -0.9, 0.0, 0.0]),
            np.array([q0_aim, 0.5, 0.8, 0.5, 0.0, 0.0]),
            np.array([q0_aim, 1.1, 1.3, -0.8, 0.8, 0.0]),
            np.array([q0_aim, 1.1, 1.3, -0.8, -0.8, 0.0]),
            np.array([q0_aim, 0.7, 1.5, -1.1, 0.0, 1.57]),
            np.array([q0_aim, 0.7, 1.5, -1.1, 0.0, -1.57]),
            mid,
        ]
        for r_q in restarts:
            seeds.append(np.clip(r_q, LOWER_LIMITS, UPPER_LIMITS))

        valid_solutions: list[tuple[float, np.ndarray, float, float]] = []
        near_solutions: list[tuple[float, np.ndarray, float, float]] = []
        near_pos_tol = max(pos_tol_m, 9.0e-4)
        near_rot_tol = max(rot_tol_rad, 8.5e-3)
        best_pos = float("inf")
        best_rot = float("inf")
        best_score = float("inf")
        weights = np.array([1.2, 1.1, 1.0, 0.7, 0.5, 0.4], dtype=np.float64)

        for idx, start_q in enumerate(seeds):
            q = start_q.copy()
            lam = 0.02
            converged = False
            dp = float("inf")
            da = float("inf")
            for _ in range(max_iters):
                t_cur, origins, axes = self.fk_frames(arm, q)
                p_cur = t_cur[:3, 3]
                r_cur = t_cur[:3, :3]
                e_p = p_goal - p_cur
                e_r = r_cur @ so3_log(r_cur.T @ r_goal)
                dp = float(np.linalg.norm(e_p))
                da = float(np.linalg.norm(e_r))
                if dp <= pos_tol_m and da <= rot_tol_rad:
                    converged = True
                    break
                # 6x6 geometric Jacobian in world frame.
                jac = np.empty((6, 6), dtype=np.float64)
                for j in range(6):
                    ax = axes[j]
                    jac[:3, j] = np.cross(ax, p_cur - origins[j])
                    jac[3:, j] = ax
                rot_gain = 0.85 if dp < 0.025 else 0.45
                err = np.concatenate([e_p, rot_gain * e_r])
                jjt = jac @ jac.T + (lam * lam) * np.eye(6)
                dq = jac.T @ np.linalg.solve(jjt, err)
                step_norm = float(np.max(np.abs(dq)))
                if step_norm > 0.45:
                    dq *= 0.45 / step_norm
                q_next = np.clip(q + dq, LOWER_LIMITS, UPPER_LIMITS)
                if float(np.linalg.norm(q_next - q)) < 1e-8:
                    break
                q = q_next
                lam = max(0.0015, min(0.08, 0.002 + 0.12 * dp + 0.015 * da))
            cand_score = dp + 0.15 * da
            if cand_score < best_score:
                best_score = cand_score
                best_pos, best_rot = dp, da
            if converged:
                if check_surface and not self.surface_clearance_ok(arm, q)[0]:
                    continue
                travel = float(np.linalg.norm((q - q_seed) * weights))
                valid_solutions.append((travel, q.copy(), dp, da))
                # If the user's direct seed converged cleanly with small travel, return immediately.
                if idx == 0 and travel < 1.5:
                    return q.copy(), dp, da
            elif dp <= near_pos_tol and da <= near_rot_tol:
                if not check_surface or self.surface_clearance_ok(arm, q)[0]:
                    travel = float(np.linalg.norm((q - q_seed) * weights))
                    near_solutions.append((travel, q.copy(), dp, da))

        if not valid_solutions and near_solutions:
            valid_solutions = near_solutions

        if not valid_solutions:
            return None, best_pos, best_rot
        valid_solutions.sort(key=lambda item: item[0])
        _, q_best, dp_best, da_best = valid_solutions[0]
        return q_best, dp_best, da_best


def _min_capsule_clearance(
    left_caps: Sequence[tuple[str, np.ndarray, np.ndarray, float]],
    right_caps: Sequence[tuple[str, np.ndarray, np.ndarray, float]],
) -> tuple[float, float, tuple[str, str], float]:
    min_clear = float("inf")
    min_center = float("inf")
    body_clear = float("inf")
    closest_pair = ("", "")
    finger_tags = {"fingers", "finger_pos", "finger_neg"}
    for l_name, lp0, lp1, lr in left_caps:
        for r_name, rp0, rp1, rr in right_caps:
            dist = segment_distance(lp0, lp1, rp0, rp1)
            clear = dist - (lr + rr)
            if not (l_name in finger_tags and r_name in finger_tags) and clear < body_clear:
                body_clear = clear
            if clear < min_clear:
                min_clear = clear
                min_center = dist
                closest_pair = (l_name, r_name)
    return min_clear, min_center, closest_pair, body_clear


def bimanual_clearance(
    model: ArxModel,
    q_left: Sequence[float] | np.ndarray,
    q_right: Sequence[float] | np.ndarray,
    *,
    split_jaws: bool = False,
    left_opening: float = 0.55,
    right_opening: float = 0.55,
) -> dict[str, object]:
    """Exact minimum signed capsule clearance between left and right arms.

    When ``split_jaws=True`` (used for intentional close-quarters handovers and slow contact moves),
    each gripper's parallel jaws are modeled as two physical finger bars along ``±fy`` separated by
    ``gripper_opening`` instead of a single center-filled cylinder blocking the grasp point.
    """
    coarse_l = model.link_capsules("left", q_left)
    coarse_r = model.link_capsules("right", q_right)
    c_clear, c_center, c_pair, c_body = _min_capsule_clearance(coarse_l, coarse_r)

    jaw_l = model.jaw_link_capsules("left", q_left, gripper_opening=left_opening)
    jaw_r = model.jaw_link_capsules("right", q_right, gripper_opening=right_opening)
    j_clear, j_center, j_pair, j_body = _min_capsule_clearance(jaw_l, jaw_r)

    eff_clear = j_clear if split_jaws else c_clear
    eff_center = j_center if split_jaws else c_center
    eff_pair = j_pair if split_jaws else c_pair
    eff_body = j_body if split_jaws else c_body
    return {
        "clearance_m": round(float(eff_clear), 5),
        "centerline_distance_m": round(float(eff_center), 5),
        "colliding": bool(eff_clear < 0.0),
        "closest_links": [eff_pair[0], eff_pair[1]],
        "jaw_clearance_m": round(float(j_clear), 5),
        "body_clearance_m": round(float(eff_body), 5),
    }
