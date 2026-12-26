"""Kinematics, capsule distance evaluation, and motion planning for dual ARX-X5 arms.

Link geometry and joint limits originate from X5A.urdf and arx_x5.yml.
Base frame mounts are refined online from initial proprioceptive measurements.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses as dc
import math

import numpy as np

from .transforms import Pose, axis_angle_to_rot, finite_vector, rot_x, rot_y, rot_z, so3_log

Vec3 = tuple[float, float, float]
JointInput = Sequence[float] | np.ndarray
JointBounds = tuple[tuple[float, float], ...]
MountTable = dict[str, tuple[Vec3, float]]
CapsuleSpec = tuple[str, np.ndarray, np.ndarray, float]
FkFrames = tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]

ARMS: tuple[str, str] = ("left", "right")
TCP_OFFSET_M = 0.145
TIP_OFFSET_M = 0.158
JOINT_SURFACE_MARGIN_M = 0.015
TIP_SURFACE_MARGIN_M = -0.003
MAX_STEP_M = 0.028
MAX_STEP_RAD = 0.18
MAX_JOINT_STEP_RAD = 0.24
DEFAULT_BIMANUAL_CLEARANCE_M = 0.008

_PALM_LEN_M = 0.075
_REACH_SLACK_M = 0.04
_ROT_ERR_SCALE = 0.45
_MAX_JOINT_DELTA = 0.45
_STOP_DELTA = 1e-8
_FLIP_LIMIT_RAD = 0.85
_LIMIT_SNAP_TOL = 0.06
_SURFACE_EPS_M = -1e-4
_ZERO_EPS = 1e-12
_TRAVEL_WEIGHTS = np.asarray((1.2, 1.1, 1.0, 0.7, 0.5, 0.4), dtype=np.float64)
_DEFAULT_SEED_Q = np.asarray((0.0, 0.8, 1.0, -0.5, 0.0, 0.0), dtype=np.float64)
_LIFT_TRIALS_M = (0.04, 0.08, 0.13)
_AIR_DIP_M = 0.030
_AIR_FLOOR_CLEAR_M = 0.130
_AIR_END_CLEAR_M = 0.160
_CAPSULE_RADII = (
    ("upper_arm", 0.038),
    ("forearm", 0.034),
    ("wrist", 0.034),
    ("palm", 0.033),
    ("fingers", 0.019),
)
_ERR_DIP = "a joint-space move would take the fingertips below both ends"
_ERR_SURFACE = "joint trajectory clips the calibrated support surface"
_ERR_BOUNDS = "joint trajectory exceeds joint limits"


@dc.dataclass(frozen=True)
class JointAxisSpec:
    """Fixed joint transform (xyz meters, rpy radians) and unit rotation axis."""

    xyz: Vec3
    rpy_rad: Vec3
    axis: Vec3


@dc.dataclass(frozen=True)
class MotionPlan:
    """Planned joint waypoints alongside reachability and clearance metadata."""

    ok: bool
    path_kind: str
    waypoints: tuple[np.ndarray, ...] = ()
    reason: str | None = None
    min_clearance_m: float | None = None
    reachable: bool = True


URDF_JOINTS: tuple[JointAxisSpec, ...] = (
    JointAxisSpec(xyz=(0.0, 0.0, 0.0605), rpy_rad=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0)),
    JointAxisSpec(xyz=(0.02, 0.0, 0.04), rpy_rad=(0.0, 0.0, 0.0), axis=(0.0, 1.0, 0.0)),
    JointAxisSpec(xyz=(-0.264, 0.0, 0.0), rpy_rad=(3.1416, 0.0, 0.0), axis=(0.0, 1.0, 0.0)),
    JointAxisSpec(xyz=(0.245, 0.0, -0.056), rpy_rad=(0.0, 0.0, 0.0), axis=(0.0, 1.0, 0.0)),
    JointAxisSpec(xyz=(0.06775, 0.0005, -0.0865), rpy_rad=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0)),
    JointAxisSpec(xyz=(0.02895, 0.0, 0.0865), rpy_rad=(-3.1416, 0.0, 0.0), axis=(1.0, 0.0, 0.0)),
)

CHAIN_REACH_M: float = float(np.sum([math.hypot(*item.xyz) for item in URDF_JOINTS]))

JOINT_LIMITS: JointBounds = (
    (-3.1, 3.1),
    (-0.2, 3.1),
    (0.0, 3.1),
    (-1.75, 1.75),
    (-1.52, 1.52),
    (-3.1, 3.1),
)
LOWER_LIMITS = np.asarray([lo for lo, _ in JOINT_LIMITS], dtype=np.float64)
UPPER_LIMITS = np.asarray([hi for _, hi in JOINT_LIMITS], dtype=np.float64)
_MID_LIMITS = 0.5 * (LOWER_LIMITS + UPPER_LIMITS)

NOMINAL_BASE_MOUNTS: MountTable = {
    "left": ((-0.3, -0.45, 0.765), 0.5 * math.pi),
    "right": ((0.3, -0.45, 0.765), 0.5 * math.pi),
}


def _build_fixed_link(xyz: Sequence[float], rpy_rad: Sequence[float]) -> np.ndarray:
    roll_d = math.degrees(float(rpy_rad[0]))
    pitch_d = math.degrees(float(rpy_rad[1]))
    yaw_d = math.degrees(float(rpy_rad[2]))
    frame = np.identity(4, dtype=np.float64)
    frame[0:3, 0:3] = rot_z(yaw_d) @ rot_y(pitch_d) @ rot_x(roll_d)
    frame[0:3, 3] = np.asarray(xyz, dtype=np.float64)
    return frame


_LINK_TFS: tuple[np.ndarray, ...] = tuple(
    _build_fixed_link(item.xyz, item.rpy_rad) for item in URDF_JOINTS
)
_LINK_AXES: tuple[np.ndarray, ...] = tuple(
    np.asarray(item.axis, dtype=np.float64) for item in URDF_JOINTS
)


class DualArxKinematics:
    """Dual-arm kinematic solver with startup base fitting and plane checks."""

    def __init__(
        self,
        base_transforms: Mapping[str, np.ndarray] | None = None,
        support_z: float | None = None,
    ) -> None:
        if base_transforms is not None:
            mounts = {side: np.array(tf, dtype=np.float64, copy=True) for side, tf in base_transforms.items()}
        else:
            mounts = {side: base_matrix(pos, yaw) for side, (pos, yaw) in NOMINAL_BASE_MOUNTS.items()}
        self.base_transforms: dict[str, np.ndarray] = mounts
        min_mount_z = min(float(tf[2, 3]) for tf in mounts.values())
        self.support_z: float = min_mount_z if support_z is None else float(support_z)
        self.calibrated_from_proprioception = False
        self.workspace_xy: tuple[tuple[float, float], tuple[float, float]] = _derive_xy_envelope(mounts)

    def calibrate_from_proprioception(
        self,
        arms_state: Mapping[str, tuple[np.ndarray, Pose]],
    ) -> dict[str, dict]:
        """Fit world-to-base mount frames from joint angles and measured flange poses."""
        diagnostics: dict[str, dict] = {}
        heights: list[float] = []
        for side, (q_vec, measured) in arms_state.items():
            local_tf, _, _ = fk_in_base(q_vec)
            raw_mount = measured.matrix() @ np.linalg.inv(local_tf)
            clean_mount = _project_se3(raw_mount)
            self.base_transforms[side] = clean_mount
            heights.append(float(clean_mount[2, 3]))
            pos_err, rot_err = self.fk_residual(side, q_vec, measured)
            diagnostics[side] = {
                "base_xyz": [round(float(val), 4) for val in clean_mount[0:3, 3].tolist()],
                "fk_pos_err_mm": round(pos_err * 1000.0, 3),
                "fk_rot_err_deg": round(math.degrees(rot_err), 3),
            }
        if heights:
            self.support_z = float(np.median(np.asarray(heights, dtype=np.float64)))
        self.workspace_xy = _derive_xy_envelope(self.base_transforms)
        self.calibrated_from_proprioception = True
        return diagnostics

    def set_support_z(self, z: float) -> None:
        val = float(z)
        if math.isfinite(val):
            self.support_z = val

    def fk_frames(self, arm: str, joints: JointInput) -> FkFrames:
        mount = self.base_transforms.get(arm)
        if mount is None:
            raise ValueError(f"Unrecognized manipulator arm: {arm!r}")
        local_tf, local_pts, local_dirs = fk_in_base(joints)
        rot_m = mount[0:3, 0:3]
        pos_m = mount[0:3, 3]
        world_pts = [pos_m + rot_m @ pt for pt in local_pts]
        world_dirs = [rot_m @ ax for ax in local_dirs]
        return (mount @ local_tf, world_pts, world_dirs)

    def fk(self, arm: str, joints: JointInput) -> Pose:
        world_tf, _, _ = self.fk_frames(arm, joints)
        return Pose.from_matrix(world_tf)

    def fk_residual(self, arm: str, joints: JointInput, ee_pose: Pose) -> tuple[float, float]:
        return self.fk(arm, joints).errors_to(ee_pose)

    def grasp_pose_from_flange(self, flange_pose: Pose) -> Pose:
        offset_vec = TCP_OFFSET_M * flange_pose.rotation()[:, 0]
        return Pose(position=flange_pose.position + offset_vec, quaternion=flange_pose.quaternion)

    def flange_pose_from_grasp(self, grasp_pose: Pose) -> Pose:
        offset_vec = TCP_OFFSET_M * grasp_pose.rotation()[:, 0]
        return Pose(position=grasp_pose.position - offset_vec, quaternion=grasp_pose.quaternion)

    def tip_position(self, flange_pose: Pose) -> np.ndarray:
        return flange_pose.position + TIP_OFFSET_M * flange_pose.rotation()[:, 0]

    def pose_in_frame(self, flange_pose: Pose, frame: str = "flange") -> Pose:
        """Convert a flange Pose into the requested target frame (``grasp``, ``flange``, ``ee``, or ``tip``)."""
        if frame == "grasp":
            return self.grasp_pose_from_flange(flange_pose)
        if frame in ("flange", "ee"):
            return flange_pose
        if frame == "tip":
            return Pose(position=self.tip_position(flange_pose), quaternion=flange_pose.quaternion)
        raise ValueError(f"unsupported reference frame {frame!r}; expected grasp, flange, ee, or tip")

    def flange_from_frame(self, frame_pose: Pose, frame: str = "grasp") -> Pose:
        """Convert a pose expressed in ``frame`` back into the mounting flange frame."""
        if frame == "grasp":
            return self.flange_pose_from_grasp(frame_pose)
        if frame in ("flange", "ee"):
            return frame_pose
        if frame == "tip":
            return Pose(position=frame_pose.position - TIP_OFFSET_M * frame_pose.rotation()[:, 0], quaternion=frame_pose.quaternion)
        raise ValueError(f"unsupported reference frame {frame!r}; expected grasp, flange, ee, or tip")

    def link_capsules(self, arm: str, joints: JointInput) -> list[CapsuleSpec]:
        """Generate world-space bounding capsules spanning upper arm to fingertips."""
        flange_tf, pts, _ = self.fk_frames(arm, joints)
        origin = flange_tf[0:3, 3]
        fwd = flange_tf[0:3, 0]
        palm_end = origin + _PALM_LEN_M * fwd
        tip_end = origin + TIP_OFFSET_M * fwd
        spans = ((pts[1], pts[2]), (pts[2], pts[3]), (pts[3], origin), (origin, palm_end), (palm_end, tip_end))
        return [(tag, p0, p1, rad) for (tag, rad), (p0, p1) in zip(_CAPSULE_RADII, spans)]

    def surface_clearance_ok(
        self,
        arm: str,
        joints: JointInput,
        *,
        support_z: float | None = None,
    ) -> tuple[bool, float]:
        """Check whether joints, flange, and fingertips stay clear of the support plane."""
        plane_z = self.support_z if support_z is None else float(support_z)
        flange_tf, pts, _ = self.fk_frames(arm, joints)
        body_min_z = plane_z + JOINT_SURFACE_MARGIN_M
        tip_min_z = plane_z + TIP_SURFACE_MARGIN_M
        tip_pt = flange_tf[0:3, 3] + TIP_OFFSET_M * flange_tf[0:3, 0]
        gaps = [float(pt[2]) - body_min_z for pt in pts[1:]]
        gaps.append(float(flange_tf[2, 3]) - body_min_z)
        gaps.append(float(tip_pt[2]) - tip_min_z)
        worst_gap = min(gaps)
        return (worst_gap >= _SURFACE_EPS_M, worst_gap)

    def ik(
        self,
        arm: str,
        target_flange: Pose,
        seed: JointInput | None = None,
        *,
        pos_tol_m: float = 5e-4,
        rot_tol_rad: float = 3e-3,
        max_iters: int = 100,
        check_surface: bool = True,
    ) -> tuple[np.ndarray | None, float, float]:
        """Solve inverse kinematics via multi-start damped least squares."""
        mount = self.base_transforms[arm]
        goal_xyz = target_flange.position
        if float(np.linalg.norm(goal_xyz - mount[0:3, 3])) > CHAIN_REACH_M + _REACH_SLACK_M:
            return (None, math.inf, math.inf)
        goal_rot = target_flange.rotation()
        starts = _compose_ik_seeds(goal_xyz, mount, seed)
        ref_q = starts[0]
        candidates: list[tuple[float, np.ndarray, float, float]] = []
        best_pos = math.inf
        best_rot = math.inf
        for idx, start_q in enumerate(starts):
            sol_q, converged, err_p, err_r = _run_dls_trial(
                self, arm, start_q, goal_xyz, goal_rot, pos_tol_m, rot_tol_rad, max_iters,
            )
            if err_p < best_pos or (err_p == best_pos and err_r < best_rot):
                best_pos, best_rot = err_p, err_r
            if not converged:
                continue
            if check_surface and not self.surface_clearance_ok(arm, sol_q)[0]:
                continue
            cost = float(np.linalg.norm((sol_q - ref_q) * _TRAVEL_WEIGHTS))
            if idx == 0 and cost < 1.5:
                return (sol_q.copy(), err_p, err_r)
            candidates.append((cost, sol_q.copy(), err_p, err_r))
        if not candidates:
            return (None, best_pos, best_rot)
        _, opt_q, opt_p, opt_r = min(candidates, key=lambda rec: rec[0])
        return (opt_q, opt_p, opt_r)


class DualArxPlanner:
    """Planner supporting straight task-space, joint-arc, and dual-arm motions."""

    def __init__(self, model: DualArxKinematics | None = None) -> None:
        self.model = DualArxKinematics() if model is None else model

    @property
    def chain_length_m(self) -> float:
        return float(CHAIN_REACH_M)

    def fk(self, arm: str, joints: JointInput) -> Pose:
        return self.model.fk(arm, joints)

    def model_residual(self, arm: str, joints: JointInput, ee_pose: Pose) -> tuple[float, float]:
        return self.model.fk_residual(arm, joints, ee_pose)

    def solve_ik(
        self,
        arm: str,
        target_flange: Pose,
        seed: JointInput | None = None,
        *,
        check_surface: bool = True,
    ) -> tuple[np.ndarray | None, float, float]:
        return self.model.ik(arm, target_flange, seed=seed, check_surface=check_surface)

    def inter_arm_clearance(self, q_left: JointInput, q_right: JointInput) -> dict:
        return bimanual_clearance(self.model, q_left, q_right)

    def diagnose_ik_failure(
        self,
        arm: str,
        target_flange: Pose,
        seed: JointInput | None,
        dp: float,
        da: float,
    ) -> tuple[str, float | None]:
        """Differentiate plane clearance failures from pure geometric unreachability."""
        if dp <= 0.001 and da <= 0.006:
            unconstrained, _, _ = self.solve_ik(arm, target_flange, seed=seed, check_surface=False)
            if unconstrained is not None:
                clear_ok, gap_m = self.model.surface_clearance_ok(arm, unconstrained)
                if not clear_ok:
                    raise_mm = max(0.5, -gap_m * 1000.0)
                    msg = (
                        f"IK converged but clips support plane "
                        f"(margin {gap_m * 1000.0:.1f} mm vs support_z={self.model.support_z:.4f}); "
                        f"raise Z by >= {raise_mm:.1f} mm or reduce pitch"
                    )
                    return (msg, gap_m)
        miss_msg = f"IK did not converge (closest miss {dp * 1000.0:.1f} mm, {math.degrees(da):.1f} deg)"
        return (miss_msg, None)

    def check_reach(
        self,
        arm: str,
        target_flange: Pose,
        seed: JointInput | None = None,
        *,
        grasp_xyz: np.ndarray | None = None,
        yaw: float | None = None,
        pitch: float = 90.0,
        roll: float = 0.0,
        frame: str = "flange",
    ) -> dict:
        found, err_p, err_r = self.solve_ik(arm, target_flange, seed=seed)
        if found is not None:
            travel = None if seed is None else round(float(math.degrees(np.linalg.norm(found - np.asarray(seed, dtype=np.float64)))), 1)
            return {
                "reachable": True, "joint_travel_deg": travel,
                "reason": "full-pose IK solution (collisions excluded)",
                "variants": [], "joints": found.tolist(),
            }
        reason_str, surf_gap = self.diagnose_ik_failure(arm, target_flange, seed, err_p, err_r)
        alts = self._probe_alternate_angles(arm, seed, grasp_xyz, yaw, pitch, roll, frame)
        report: dict = {
            "reachable": False if surf_gap is not None else "unknown",
            "joint_travel_deg": None, "reason": reason_str, "variants": alts,
        }
        if surf_gap is not None:
            report["surface_margin_mm"] = round(surf_gap * 1000.0, 1)
        return report

    def plan_bimanual(
        self,
        q_starts: Mapping[str, np.ndarray],
        targets: Mapping[str, Pose],
        *,
        paths: Mapping[str, str] | None = None,
        step_m: Mapping[str, float] | None = None,
        min_clearance_m: float = DEFAULT_BIMANUAL_CLEARANCE_M,
    ) -> tuple[bool, dict[str, tuple[np.ndarray, ...]], str | None, float]:
        """Plan per-arm trajectories and verify capsule clearance at each synced tick."""
        modes = paths or {}
        limits = step_m or {}
        planned: dict[str, MotionPlan] = {}
        for side in ARMS:
            if side not in targets:
                continue
            arm_step_m = float(limits.get(side, MAX_STEP_M))
            res = self.plan(side, q_starts[side], targets[side], path=modes.get(side, "auto"), other_joints=None, min_clearance_m=min_clearance_m, step_m=arm_step_m)
            if not res.ok:
                return (False, {}, f"{side}: {res.reason}", math.nan)
            planned[side] = res
        horizon = max((len(item.waypoints) for item in planned.values()), default=0)
        if horizon == 0:
            return (True, {side: () for side in ARMS}, None, math.inf)
        tracks = _pad_tracks(planned, q_starts, horizon)
        ok_sync, worst_gap, bad_idx = _audit_bimanual_tracks(self.model, tracks, min_clearance_m)
        if not ok_sync:
            msg = f"time-synchronized bimanual clearance violated at step {bad_idx}/{horizon} ({worst_gap * 1000.0:.1f} mm)"
            return (False, {}, msg, worst_gap)
        return (True, tracks, None, worst_gap)

    def plan(
        self,
        arm: str,
        q_start: np.ndarray,
        target_flange: Pose,
        *,
        path: str = "auto",
        other_joints: np.ndarray | None = None,
        min_clearance_m: float = DEFAULT_BIMANUAL_CLEARANCE_M,
        step_m: float = MAX_STEP_M,
    ) -> MotionPlan:
        kind = str(path).lower()
        if kind in ("line", "linear"):
            return self.plan_line(arm, q_start, target_flange, other_joints=other_joints, step_m=step_m, min_clearance_m=min_clearance_m)
        if kind == "joint":
            return self.plan_joint(arm, q_start, target_flange, other_joints=other_joints, min_clearance_m=min_clearance_m)
        line_res = self.plan_line(arm, q_start, target_flange, other_joints=other_joints, step_m=step_m, min_clearance_m=min_clearance_m)
        if line_res.ok:
            return line_res
        joint_res = self.plan_joint(arm, q_start, target_flange, other_joints=other_joints, min_clearance_m=min_clearance_m)
        if joint_res.ok:
            return joint_res
        return line_res if not joint_res.reachable else joint_res

    def plan_line(
        self,
        arm: str,
        q_start: np.ndarray,
        target_flange: Pose,
        *,
        other_joints: np.ndarray | None = None,
        step_m: float = MAX_STEP_M,
        step_rad: float = MAX_STEP_RAD,
        min_clearance_m: float = DEFAULT_BIMANUAL_CLEARANCE_M,
    ) -> MotionPlan:
        """Sample a straight Cartesian arc with geodesic orientation blending."""
        start_q = np.asarray(q_start, dtype=np.float64)
        start_pose = self.model.fk(arm, start_q)
        dist_m, ang_rad = start_pose.errors_to(target_flange)
        lin_step = max(1e-3, float(step_m))
        rot_step = min(0.55, max(1e-3, float(step_rad)) * max(1.0, lin_step / MAX_STEP_M))
        count = max(1, int(math.ceil(max(dist_m / lin_step, ang_rad / rot_step))))
        seq, abort_plan = self._march_line(arm, start_q, start_pose, target_flange, dist_m, count)
        if abort_plan is not None:
            return abort_plan
        ok_clr, worst_clr = self._scan_other_arm(arm, seq, other_joints, min_clearance_m)
        if not ok_clr:
            msg = f"bimanual clearance violated ({worst_clr * 1000.0:.1f} mm < {min_clearance_m * 1000.0:.1f} mm)"
            return MotionPlan(ok=False, path_kind="line", reason=msg, min_clearance_m=worst_clr, reachable=True)
        return MotionPlan(ok=True, path_kind="line", waypoints=tuple(seq), min_clearance_m=worst_clr)

    def plan_joint(
        self,
        arm: str,
        q_start: np.ndarray,
        target_flange: Pose,
        *,
        other_joints: np.ndarray | None = None,
        max_joint_step_rad: float = MAX_JOINT_STEP_RAD,
        min_clearance_m: float = DEFAULT_BIMANUAL_CLEARANCE_M,
        dip_margin_m: float = 0.015,
        auto_elevate: bool = True,
    ) -> MotionPlan:
        """Plan a bounded joint-space move, retrying over raised midpoints on low dips."""
        start_q = _snap_small_overshoot(np.asarray(q_start, dtype=np.float64))
        goal_q, err_p, err_r = self.model.ik(arm, target_flange, seed=start_q)
        if goal_q is None:
            diag, gap = self.diagnose_ik_failure(arm, target_flange, start_q, err_p, err_r)
            why = diag if gap is not None else f"target flange pose unreachable ({err_p * 1000.0:.1f} mm, {math.degrees(err_r):.1f} deg)"
            return MotionPlan(ok=False, path_kind="joint", reason=why, reachable=False)
        p_start = self.model.fk(arm, start_q)
        p_goal = self.model.fk(arm, goal_q)
        low_z = min(float(self.model.tip_position(p_start)[2]), float(self.model.tip_position(p_goal)[2]))
        z_floor = low_z - float(dip_margin_m)
        direct = _linspace_joints(start_q, goal_q, max_joint_step_rad)
        ok_direct, fail_msg, worst_gap = self._audit_joint_arc(arm, direct, z_floor, other_joints, min_clearance_m)
        if ok_direct:
            return MotionPlan(ok=True, path_kind="joint", waypoints=tuple(direct), min_clearance_m=worst_gap)
        if auto_elevate and fail_msg in (_ERR_DIP, _ERR_SURFACE):
            lifted = self._attempt_lift_arc(arm, start_q, goal_q, p_start, target_flange, z_floor, max_joint_step_rad, other_joints, min_clearance_m)
            if lifted is not None:
                return lifted
            relaxed = self._attempt_air_relax(arm, direct, fail_msg, low_z, z_floor, other_joints, min_clearance_m)
            if relaxed is not None:
                return relaxed
        return MotionPlan(
            ok=False, path_kind="joint", reason=fail_msg or "joint trajectory blocked",
            min_clearance_m=worst_gap if math.isfinite(worst_gap) else None, reachable=True,
        )

    def _probe_alternate_angles(
        self,
        arm: str,
        seed: JointInput | None,
        grasp_xyz: np.ndarray | None,
        yaw: float | None,
        pitch: float,
        roll: float,
        frame: str,
    ) -> list[dict]:
        if grasp_xyz is None or yaw is None:
            return []
        hits: list[dict] = []
        for alt_p in (75.0, 60.0, 45.0):
            if abs(alt_p - pitch) < 5.0:
                continue
            for alt_y in (yaw, yaw + 180.0):
                pose = Pose.from_rot_pos(gripper_orientation(alt_y, alt_p, roll), grasp_xyz)
                flange = self.model.flange_from_frame(pose, frame)
                sol, _, _ = self.solve_ik(arm, flange, seed=seed)
                if sol is not None:
                    hits.append({"pitch": round(alt_p, 1), "yaw": round(alt_y, 1), "roll": round(roll, 1)})
                    if len(hits) >= 4:
                        return hits
        return hits

    def _march_line(
        self,
        arm: str,
        start_q: np.ndarray,
        start_pose: Pose,
        goal_pose: Pose,
        dist_m: float,
        steps: int,
    ) -> tuple[list[np.ndarray], MotionPlan | None]:
        path: list[np.ndarray] = []
        prev_q = start_q.copy()
        for step_k in range(1, steps + 1):
            alpha = step_k / steps
            pose_k = start_pose.interpolate(goal_pose, alpha)
            next_q, err_p, err_r = self.model.ik(arm, pose_k, seed=prev_q, max_iters=60)
            if next_q is None:
                diag, gap = self.diagnose_ik_failure(arm, pose_k, prev_q, err_p, err_r)
                why = f"the line clips calibrated support surface {alpha * dist_m:.3f} m along it ({diag})" if gap is not None else f"the line leaves the arm's reach {alpha * dist_m:.3f} m along it"
                return ([], MotionPlan(ok=False, path_kind="line", reason=why, reachable=(step_k < steps)))
            delta_inf = float(np.max(np.abs(next_q - prev_q)))
            if delta_inf > _FLIP_LIMIT_RAD:
                return ([], MotionPlan(ok=False, path_kind="line", reason="singular wrist flip encountered along line", reachable=True))
            if delta_inf > MAX_JOINT_STEP_RAD:
                path.extend(_linspace_joints(prev_q, next_q, MAX_JOINT_STEP_RAD))
            else:
                path.append(next_q)
            prev_q = next_q
        return (path, None)

    def _scan_other_arm(
        self,
        arm: str,
        seq: Sequence[np.ndarray],
        other_joints: np.ndarray | None,
        min_clr_m: float,
    ) -> tuple[bool, float]:
        if other_joints is not None:
            fixed = np.asarray(other_joints, dtype=np.float64)
            worst = math.inf
            for q_pt in seq:
                ql, qr = (q_pt, fixed) if arm == "left" else (fixed, q_pt)
                gap = float(bimanual_clearance(self.model, ql, qr)["clearance_m"])
                worst = min(worst, gap)
                if gap < min_clr_m:
                    return (False, worst)
            return (True, worst)
        return (True, math.inf)

    def _audit_joint_arc(
        self,
        arm: str,
        seq: Sequence[np.ndarray],
        z_floor: float,
        other_joints: np.ndarray | None,
        min_clr_m: float,
    ) -> tuple[bool, str | None, float]:
        fixed = None if other_joints is None else np.asarray(other_joints, dtype=np.float64)
        worst = math.inf
        for q_pt in seq:
            if bool(np.any(q_pt < LOWER_LIMITS - 1e-4)) or bool(np.any(q_pt > UPPER_LIMITS + 1e-4)):
                return (False, _ERR_BOUNDS, worst)
            if not self.model.surface_clearance_ok(arm, q_pt)[0]:
                return (False, _ERR_SURFACE, worst)
            if float(self.model.tip_position(self.model.fk(arm, q_pt))[2]) < z_floor:
                return (False, _ERR_DIP, worst)
            if fixed is not None:
                ql, qr = (q_pt, fixed) if arm == "left" else (fixed, q_pt)
                gap = float(bimanual_clearance(self.model, ql, qr)["clearance_m"])
                worst = min(worst, gap)
                if gap < min_clr_m:
                    return (False, f"bimanual clearance violated ({gap * 1000.0:.1f} mm)", worst)
        return (True, None, worst)

    def _attempt_lift_arc(
        self,
        arm: str,
        q_a: np.ndarray,
        q_b: np.ndarray,
        pose_a: Pose,
        pose_b: Pose,
        z_floor: float,
        max_step: float,
        other_joints: np.ndarray | None,
        min_clr_m: float,
    ) -> MotionPlan | None:
        mid = pose_a.interpolate(pose_b, 0.5)
        crest_z = max(float(pose_a.position[2]), float(pose_b.position[2]))
        seed_mid = 0.5 * (q_a + q_b)
        for lift in _LIFT_TRIALS_M:
            via_xyz = mid.position.copy()
            via_xyz[2] = crest_z + lift
            via_q, _, _ = self.model.ik(arm, Pose(position=via_xyz, quaternion=mid.quaternion), seed=seed_mid)
            if via_q is None:
                continue
            combined = _linspace_joints(q_a, via_q, max_step) + _linspace_joints(via_q, q_b, max_step)
            ok_arc, _, clr_arc = self._audit_joint_arc(arm, combined, z_floor, other_joints, min_clr_m)
            if ok_arc:
                return MotionPlan(ok=True, path_kind="joint_arc", waypoints=tuple(combined), min_clearance_m=clr_arc)
        return None

    def _attempt_air_relax(
        self,
        arm: str,
        direct: Sequence[np.ndarray],
        reason: str | None,
        low_z: float,
        z_floor: float,
        other_joints: np.ndarray | None,
        min_clr_m: float,
    ) -> MotionPlan | None:
        if reason != _ERR_DIP:
            return None
        plane_z = float(self.model.support_z)
        if low_z < plane_z + _AIR_END_CLEAR_M:
            return None
        air_floor = max(low_z - _AIR_DIP_M, plane_z + _AIR_FLOOR_CLEAR_M)
        if air_floor >= z_floor:
            return None
        ok_air, _, clr_air = self._audit_joint_arc(arm, direct, air_floor, other_joints, min_clr_m)
        if not ok_air:
            return None
        return MotionPlan(ok=True, path_kind="joint", waypoints=tuple(direct), min_clearance_m=clr_air)


def bimanual_clearance(model: DualArxKinematics, q_left: JointInput, q_right: JointInput) -> dict[str, object]:
    """Evaluate signed minimum capsule separation between the left and right arms."""
    left_caps = model.link_capsules("left", q_left)
    right_caps = model.link_capsules("right", q_right)
    gap, axis_dist, pair_l, pair_r = _closest_capsules(left_caps, right_caps)
    return {
        "clearance_m": round(float(gap), 5),
        "centerline_distance_m": round(float(axis_dist), 5),
        "colliding": bool(gap < 0.0),
        "closest_links": [pair_l, pair_r],
    }


def segment_distance(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> float:
    """Compute exact minimum distance between finite 3D line segments."""
    dir_u, dir_v, delta = q1 - p1, q2 - p2, p1 - p2
    uu, vv = float(np.dot(dir_u, dir_u)), float(np.dot(dir_v, dir_v))
    if uu <= _ZERO_EPS and vv <= _ZERO_EPS:
        return float(np.linalg.norm(delta))
    if uu <= _ZERO_EPS:
        return _point_segment_dist(p1, p2, dir_v, vv)
    if vv <= _ZERO_EPS:
        return _point_segment_dist(p2, p1, dir_u, uu)
    uv, uw, vw = float(np.dot(dir_u, dir_v)), float(np.dot(dir_u, delta)), float(np.dot(dir_v, delta))
    det = uu * vv - uv * uv
    s_val = float(np.clip((uv * vw - uw * vv) / det, 0.0, 1.0)) if det > _ZERO_EPS else 0.0
    t_raw = (uv * s_val + vw) / vv
    if t_raw < 0.0:
        t_val, s_val = 0.0, float(np.clip(-uw / uu, 0.0, 1.0))
    elif t_raw > 1.0:
        t_val, s_val = 1.0, float(np.clip((uv - uw) / uu, 0.0, 1.0))
    else:
        t_val = t_raw
    return float(np.linalg.norm(delta + s_val * dir_u - t_val * dir_v))


def fk_in_base(joints: JointInput) -> FkFrames:
    """Evaluate flange matrix, joint origins, and rotation axes in arm base frame."""
    angles = finite_vector(joints, 6, "joints")
    cur_tf = np.identity(4, dtype=np.float64)
    origins: list[np.ndarray] = []
    axes: list[np.ndarray] = []
    for link_tf, local_ax, angle in zip(_LINK_TFS, _LINK_AXES, angles):
        cur_tf = cur_tf @ link_tf
        origins.append(cur_tf[0:3, 3].copy())
        axes.append((cur_tf[0:3, 0:3] @ local_ax).copy())
        cur_tf[0:3, 0:3] = cur_tf[0:3, 0:3] @ axis_angle_to_rot(local_ax, float(angle))
    return (cur_tf, origins, axes)


def gripper_orientation(yaw_deg: float, pitch_deg: float = 90.0, roll_deg: float = 0.0) -> np.ndarray:
    """Compose tool flange rotation Rz(90 + yaw) @ Ry(pitch) @ Rx(roll) in degrees."""
    return rot_z(90.0 + float(yaw_deg)) @ rot_y(float(pitch_deg)) @ rot_x(float(roll_deg))


def base_matrix(xyz: Sequence[float], yaw_rad: float) -> np.ndarray:
    """Build a 4x4 homogeneous base mount transform from translation and yaw radians."""
    mount = np.identity(4, dtype=np.float64)
    mount[0:3, 0:3] = rot_z(math.degrees(float(yaw_rad)))
    mount[0:3, 3] = finite_vector(xyz, 3, "base_xyz")
    return mount


def _point_segment_dist(pt: np.ndarray, start: np.ndarray, vec: np.ndarray, len_sq: float) -> float:
    proj = float(np.clip(np.dot(pt - start, vec) / len_sq, 0.0, 1.0))
    return float(np.linalg.norm(pt - (start + proj * vec)))


def _derive_xy_envelope(mounts: Mapping[str, np.ndarray]) -> tuple[tuple[float, float], tuple[float, float]]:
    xs = [float(tf[0, 3]) for tf in mounts.values()]
    ys = [float(tf[1, 3]) for tf in mounts.values()]
    span_x = max(abs(val) for val in xs) + 0.40
    return ((-span_x, span_x), (min(ys) - 0.15, max(ys) + 0.95))


def _project_se3(raw_tf: np.ndarray) -> np.ndarray:
    left_u, _, right_vt = np.linalg.svd(raw_tf[0:3, 0:3])
    rot = left_u @ right_vt
    if float(np.linalg.det(rot)) < 0.0:
        left_u[:, -1] = -left_u[:, -1]
        rot = left_u @ right_vt
    clean = np.identity(4, dtype=np.float64)
    clean[0:3, 0:3] = rot
    clean[0:3, 3] = raw_tf[0:3, 3]
    return clean


def _compose_ik_seeds(goal_xyz: np.ndarray, mount: np.ndarray, initial: JointInput | None) -> list[np.ndarray]:
    base_seed = _DEFAULT_SEED_Q.copy() if initial is None else np.clip(finite_vector(initial, 6, "seed"), LOWER_LIMITS, UPPER_LIMITS)
    rel_local = mount[0:3, 0:3].T @ (goal_xyz - mount[0:3, 3])
    q0 = float(np.clip(math.atan2(float(rel_local[1]), float(rel_local[0])), LOWER_LIMITS[0], UPPER_LIMITS[0]))
    branches = (
        (q0, 0.9, 1.2, -0.6, 0.0, 0.0), (q0, 1.4, 1.6, -0.9, 0.0, 0.0),
        (q0, 0.5, 0.8, 0.5, 0.0, 0.0), (q0, 1.1, 1.3, -0.8, 0.8, 0.0),
        (q0, 1.1, 1.3, -0.8, -0.8, 0.0), (q0, 0.7, 1.5, -1.1, 0.0, 1.57),
        (q0, 0.7, 1.5, -1.1, 0.0, -1.57),
    )
    pool = [base_seed]
    pool.extend(np.clip(np.asarray(cfg, dtype=np.float64), LOWER_LIMITS, UPPER_LIMITS) for cfg in branches)
    pool.append(_MID_LIMITS.copy())
    return pool


def _build_jacobian(pts: Sequence[np.ndarray], dirs: Sequence[np.ndarray], ee_xyz: np.ndarray) -> np.ndarray:
    jac = np.zeros((6, 6), dtype=np.float64)
    for col, (pt, ax) in enumerate(zip(pts, dirs)):
        jac[0:3, col] = np.cross(ax, ee_xyz - pt)
        jac[3:6, col] = ax
    return jac


def _run_dls_trial(
    model: DualArxKinematics,
    arm: str,
    seed_q: np.ndarray,
    goal_xyz: np.ndarray,
    goal_rot: np.ndarray,
    pos_tol: float,
    rot_tol: float,
    max_iters: int,
) -> tuple[np.ndarray, bool, float, float]:
    cur_q = seed_q.copy()
    damp = 0.02
    err_p, err_r = math.inf, math.inf
    eye6 = np.identity(6, dtype=np.float64)
    for _step in range(max_iters):
        cur_tf, pts, dirs = model.fk_frames(arm, cur_q)
        cur_xyz, cur_rot = cur_tf[0:3, 3], cur_tf[0:3, 0:3]
        res_p = goal_xyz - cur_xyz
        res_r = cur_rot @ so3_log(cur_rot.T @ goal_rot)
        err_p, err_r = float(np.linalg.norm(res_p)), float(np.linalg.norm(res_r))
        if err_p <= pos_tol and err_r <= rot_tol:
            return (cur_q, True, err_p, err_r)
        jac = _build_jacobian(pts, dirs, cur_xyz)
        err_vec = np.hstack((res_p, _ROT_ERR_SCALE * res_r))
        lhs = jac @ jac.T + (damp * damp) * eye6
        delta_q = jac.T @ np.linalg.solve(lhs, err_vec)
        peak = float(np.max(np.abs(delta_q)))
        if peak > _MAX_JOINT_DELTA:
            delta_q = delta_q * (_MAX_JOINT_DELTA / peak)
        next_q = np.clip(cur_q + delta_q, LOWER_LIMITS, UPPER_LIMITS)
        if float(np.linalg.norm(next_q - cur_q)) < _STOP_DELTA:
            break
        cur_q = next_q
        damp = min(0.08, max(0.005, 0.015 + 0.1 * err_p))
    return (cur_q, False, err_p, err_r)


def _closest_capsules(caps_l: Sequence[CapsuleSpec], caps_r: Sequence[CapsuleSpec]) -> tuple[float, float, str, str]:
    min_gap, min_dist = math.inf, math.inf
    hit_l, hit_r = "", ""
    for tag_l, l0, l1, rad_l in caps_l:
        for tag_r, r0, r1, rad_r in caps_r:
            dist = segment_distance(l0, l1, r0, r1)
            gap = dist - (rad_l + rad_r)
            if gap < min_gap:
                min_gap, min_dist, hit_l, hit_r = gap, dist, tag_l, tag_r
    return (min_gap, min_dist, hit_l, hit_r)


def _linspace_joints(q_from: np.ndarray, q_to: np.ndarray, max_step: float) -> list[np.ndarray]:
    diff = q_to - q_from
    step = max(1e-3, float(max_step))
    n_seg = max(1, int(math.ceil(float(np.max(np.abs(diff))) / step)))
    return [q_from + (idx / n_seg) * diff for idx in range(1, n_seg + 1)]


def _snap_small_overshoot(raw_q: np.ndarray) -> np.ndarray:
    clipped = np.clip(raw_q, LOWER_LIMITS, UPPER_LIMITS)
    return clipped if float(np.max(np.abs(raw_q - clipped))) <= _LIMIT_SNAP_TOL else raw_q


def _pad_tracks(
    plans: Mapping[str, MotionPlan],
    q_starts: Mapping[str, np.ndarray],
    horizon: int,
) -> dict[str, tuple[np.ndarray, ...]]:
    out: dict[str, tuple[np.ndarray, ...]] = {}
    for side in ARMS:
        if side in plans:
            seq = list(plans[side].waypoints)
            if len(seq) < horizon:
                seq.extend([seq[-1]] * (horizon - len(seq)))
            out[side] = tuple(seq)
        else:
            hold = np.asarray(q_starts[side], dtype=np.float64)
            out[side] = tuple(hold for _ in range(horizon))
    return out


def _audit_bimanual_tracks(
    model: DualArxKinematics,
    tracks: Mapping[str, tuple[np.ndarray, ...]],
    min_clr_m: float,
) -> tuple[bool, float, int]:
    worst = math.inf
    for step_idx, (ql, qr) in enumerate(zip(tracks["left"], tracks["right"]), start=1):
        gap = float(bimanual_clearance(model, ql, qr)["clearance_m"])
        worst = min(worst, gap)
        if gap < min_clr_m:
            return (False, worst, step_idx)
    return (True, worst, -1)
