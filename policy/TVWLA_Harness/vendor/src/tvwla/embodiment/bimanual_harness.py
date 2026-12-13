"""BimanualHarness: dual-arm kinematics, Diff-IK QP, and cross-arm collision CBF."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import yaml

from tvwla.config import TVWLAConfig, load_config
from tvwla.control.diff_ik import DiffIKQPSolver, ExternalCBFConstraint
from tvwla.embodiment.harness_base import HarnessBase
from tvwla.math_utils.geometry import segment_segment_distance
from tvwla.math_utils.lie import pose_error_6d
from tvwla.schemas.robot import ControlOutput, RobotFeedback, TactileFrame

ArmSide = Literal["left", "right"]


@dataclass(frozen=True)
class IKSolution:
    arm: ArmSide
    q: np.ndarray
    pos_err_m: float
    rot_err_rad: float
    converged: bool
    iterations: int
    # v6.5 diagnostics: every solution is re-verified by FK and scored for smoothness / safety
    seed: str = "current"
    joint_displacement_rad: float = 0.0
    limit_margin_rad: float = 0.0
    collision_free: bool = True
    rotation_index: int = 0
    n_candidates: int = 1
    cross_arm_clearance_m: float = float("inf")
    qp_ok: bool = True

    @property
    def is_valid(self) -> bool:
        return bool(self.converged and self.collision_free and self.qp_ok)


def equivalent_parallel_grip_rotations(R: np.ndarray) -> List[np.ndarray]:
    """A symmetric parallel-jaw grasp is identical after a 180 deg turn about the approach axis.

    Returns [R, R @ Rz(pi)] so IK can pick whichever needs the smaller wrist motion.
    """
    Rz_pi = np.diag([-1.0, -1.0, 1.0])
    return [np.asarray(R, dtype=np.float64), np.asarray(R, dtype=np.float64) @ Rz_pi]


class BimanualHarness:
    """Dual-arm embodiment coordinator (e.g., OpenArm bimanual v1.0, 2x7 DoF).

    Wraps two independent `HarnessBase` + `DiffIKQPSolver` instances sharing a common
    world/body base frame (`openarm_body_link0`), and synthesizes real-time cross-arm
    Control Barrier Function (CBF) constraints to prevent arm-to-arm collisions.
    """

    def __init__(
        self,
        left_cfg: TVWLAConfig,
        right_cfg: TVWLAConfig,
        cross_arm_min_clearance_m: float = 0.035,
        cross_arm_activation_margin_m: float = 0.10,
    ) -> None:
        self.left_cfg = left_cfg
        self.right_cfg = right_cfg
        self.ik_cfg = right_cfg.ik
        self.robust_ik_enabled = bool(right_cfg.ablation.robust_ik)
        self.last_ik_candidates: List[IKSolution] = []
        self.cross_arm_min_clearance_m = cross_arm_min_clearance_m
        self.cross_arm_activation_margin_m = cross_arm_activation_margin_m
        self.cbf_alpha_cross = 10.0

        self.arms: Dict[ArmSide, HarnessBase] = {
            "left": HarnessBase.from_config(left_cfg.embodiment, left_cfg.project_root, hand_index=0),
            "right": HarnessBase.from_config(
                right_cfg.embodiment,
                right_cfg.project_root,
                hand_index=(1 if len(right_cfg.embodiment.tcp_frame_names) > 1 and right_cfg.embodiment.active_hands == left_cfg.embodiment.active_hands and sum(1 for f in right_cfg.embodiment.active_hands if f) >= 2 else None),
            ),
        }
        self.solvers: Dict[ArmSide, DiffIKQPSolver] = {
            "left": DiffIKQPSolver(
                self.arms["left"], left_cfg.fast_loop.safety, left_cfg.embodiment.workspace_bounds
            ),
            "right": DiffIKQPSolver(
                self.arms["right"], right_cfg.fast_loop.safety, right_cfg.embodiment.workspace_bounds
            ),
        }
        # Light null-space regularization prevents steady-state tracking bias across wide workspace
        for solver in self.solvers.values():
            solver.W_n = np.eye(solver.dof, dtype=np.float64) * 0.02
            solver.damping_lam = 0.02
        # Only non-base arm links participate in cross-arm collision checking
        self._moving_links: Dict[ArmSide, List[str]] = {
            side: [
                j.child
                for j in self.arms[side].chain.joints
                if j.child in self.arms[side].chain.link_capsules
                and not j.child.endswith("_link0")
                and not j.child.endswith("base_link")
            ]
            for side in ("left", "right")
        }
        # Cache world-frame arm mount origins (first actuated joint origin) for embodiment-agnostic arm selection
        self._arm_mount_pos: Dict[ArmSide, np.ndarray] = {}
        for side in ("left", "right"):
            h_s = self.arms[side]
            _, jkin = h_s.forward_kinematics_all(h_s.home_q)
            self._arm_mount_pos[side] = jkin[0][0].copy() if jkin else np.zeros(3, dtype=np.float64)

    @classmethod
    def from_dual_arm_config(
        cls,
        cfg: TVWLAConfig,
        cross_arm_min_clearance_m: float = 0.035,
        cross_arm_activation_margin_m: float = 0.10,
    ) -> "BimanualHarness":
        """Build a BimanualHarness from a single dual-arm TVWLAConfig (left=tcp[0], right=tcp[1])."""
        return cls(
            left_cfg=cfg,
            right_cfg=cfg,
            cross_arm_min_clearance_m=cross_arm_min_clearance_m,
            cross_arm_activation_margin_m=cross_arm_activation_margin_m,
        )

    @classmethod
    def from_bimanual_yaml(cls, yaml_path: str | Path) -> "BimanualHarness":
        path = Path(yaml_path).resolve()
        project_root = path.parent.parent if path.parent.name == "configs" else Path.cwd()
        with path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        left_cfg = load_config(project_root / raw["left_config"])
        right_cfg = load_config(project_root / raw["right_config"])
        return cls(
            left_cfg=left_cfg,
            right_cfg=right_cfg,
            cross_arm_min_clearance_m=float(raw.get("cross_arm_min_clearance_m", 0.035)),
            cross_arm_activation_margin_m=float(raw.get("cross_arm_activation_margin_m", 0.10)),
        )

    def harness(self, arm: ArmSide) -> HarnessBase:
        return self.arms[arm]

    def solver(self, arm: ArmSide) -> DiffIKQPSolver:
        return self.solvers[arm]

    def fk(self, arm: ArmSide, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self.arms[arm].fk(q)

    def select_arm(self, target_pos_world: np.ndarray, preference: str = "auto") -> ArmSide:
        """Select optimal arm based on nearest world-frame shoulder mount (works for ±y and ±x layouts)."""
        if preference in ("left", "right"):
            return preference  # type: ignore[return-value]
        p = np.asarray(target_pos_world, dtype=np.float64).reshape(3)
        pl = self._arm_mount_pos["left"]
        pr = self._arm_mount_pos["right"]
        if float(np.linalg.norm(pl - pr)) > 1e-3:
            dl = float(np.linalg.norm(p[:2] - pl[:2]))
            dr = float(np.linalg.norm(p[:2] - pr[:2]))
            return "left" if dl <= dr else "right"
        return "left" if float(p[1]) >= 0.0 else "right"

    def min_cross_arm_clearance(
        self, q_left: np.ndarray, q_right: np.ndarray
    ) -> Tuple[float, str]:
        """Exact minimum capsule-to-capsule clearance (m) across all moving link pairs between arms."""
        h_l = self.arms["left"]
        h_r = self.arms["right"]
        link_T_l, _ = h_l.forward_kinematics_all(np.asarray(q_left, dtype=np.float64))
        link_T_r, _ = h_r.forward_kinematics_all(np.asarray(q_right, dtype=np.float64))
        min_clear = float("inf")
        min_pair = ""
        for la in self._moving_links["left"]:
            ca = h_l.chain.link_capsules[la]
            Ta = link_T_l[la]
            pa0 = Ta[:3, :3] @ ca.p0_local + Ta[:3, 3]
            pa1 = Ta[:3, :3] @ ca.p1_local + Ta[:3, 3]
            for lb in self._moving_links["right"]:
                cb = h_r.chain.link_capsules[lb]
                Tb = link_T_r[lb]
                pb0 = Tb[:3, :3] @ cb.p0_local + Tb[:3, 3]
                pb1 = Tb[:3, :3] @ cb.p1_local + Tb[:3, 3]
                seg_dist, _, _ = segment_segment_distance(pa0, pa1, pb0, pb1)
                clearance = float(seg_dist - (ca.radius + cb.radius))
                if clearance < min_clear:
                    min_clear = clearance
                    min_pair = f"{la}<->{lb}"
        return min_clear, min_pair

    def path_cross_arm_clearance(
        self,
        arm: ArmSide,
        q_start: np.ndarray,
        q_end: np.ndarray,
        q_other: np.ndarray,
        n_samples: int = 5,
    ) -> Tuple[float, str]:
        """Minimum cross-arm capsule clearance along linear joint-space motion from q_start to q_end."""
        min_clear = float("inf")
        min_pair = ""
        for k in range(1, max(1, n_samples) + 1):
            alpha = k / float(max(1, n_samples))
            q_i = (1.0 - alpha) * q_start + alpha * q_end
            ql = q_i if arm == "left" else q_other
            qr = q_i if arm == "right" else q_other
            c, pair = self.min_cross_arm_clearance(ql, qr)
            if c < min_clear:
                min_clear, min_pair = c, pair
        return min_clear, min_pair

    def cross_arm_cbf_constraints(
        self,
        active_arm: ArmSide,
        q_left: np.ndarray,
        q_right: np.ndarray,
    ) -> List[ExternalCBFConstraint]:
        """Compute linear velocity CBFs keeping `active_arm` clear of the other arm."""
        other_arm: ArmSide = "right" if active_arm == "left" else "left"
        h_act = self.arms[active_arm]
        h_oth = self.arms[other_arm]
        q_act = q_left if active_arm == "left" else q_right
        q_oth = q_right if active_arm == "left" else q_left

        link_T_act, jkin_act = h_act.forward_kinematics_all(q_act)
        link_T_oth, _ = h_oth.forward_kinematics_all(q_oth)

        cbfs: List[ExternalCBFConstraint] = []
        for la in self._moving_links[active_arm]:
            ca = h_act.chain.link_capsules[la]
            Ta = link_T_act[la]
            pa0 = Ta[:3, :3] @ ca.p0_local + Ta[:3, 3]
            pa1 = Ta[:3, :3] @ ca.p1_local + Ta[:3, 3]
            na = h_act._link_to_act_count[la]

            for lb in self._moving_links[other_arm]:
                cb = h_oth.chain.link_capsules[lb]
                Tb = link_T_oth[lb]
                if float(np.dot(Tb[:3, 3] - Ta[:3, 3], Tb[:3, 3] - Ta[:3, 3])) > 0.36:
                    continue
                pb0 = Tb[:3, :3] @ cb.p0_local + Tb[:3, 3]
                pb1 = Tb[:3, :3] @ cb.p1_local + Tb[:3, 3]

                seg_dist, wa, wb = segment_segment_distance(pa0, pa1, pb0, pb1)
                clearance = seg_dist - (ca.radius + cb.radius)
                if clearance > self.cross_arm_activation_margin_m:
                    continue

                diff = wa - wb  # Points from obstacle (other arm) toward active arm
                norm = float(np.linalg.norm(diff))
                normal = diff / norm if norm > 1e-8 else np.array([0.0, 1.0, 0.0])

                grad = np.zeros(h_act.dof, dtype=np.float64)
                for idx in range(na):
                    p_j, axis_j, jtype = jkin_act[idx]
                    v_j = np.cross(axis_j, wa - p_j) if jtype == "revolute" else axis_j
                    grad[idx] = float(np.dot(normal, v_j))
                if float(np.linalg.norm(grad)) < 1e-6:
                    continue

                cbfs.append(
                    ExternalCBFConstraint(
                        name=f"cross:{la}<->{lb}",
                        grad_dq=grad,
                        rhs=-self.cbf_alpha_cross * (clearance - self.cross_arm_min_clearance_m),
                    )
                )
        return cbfs

    def step_diff_ik(
        self,
        arm: ArmSide,
        p_des: np.ndarray,
        R_des: np.ndarray,
        grip_des: float,
        q_left: np.ndarray,
        q_right: np.ndarray,
        dt_rt: float = 0.02,
        tau: Optional[np.ndarray] = None,
        normal_force_n: float = 0.0,
    ) -> ControlOutput:
        """Single-tick Diff-IK QP solve with both self-collision and cross-arm CBFs."""
        h = self.arms[arm]
        q_cur = q_left if arm == "left" else q_right
        dummy_tactile = TactileFrame(
            timestamp_s=0.0,
            pads=np.zeros((2, 1, 3), dtype=np.float64),
            pad_coords=np.zeros((1, 2), dtype=np.float64),
        )
        fb = RobotFeedback(
            timestamp_s=0.0,
            q=np.asarray(q_cur, dtype=np.float64),
            dq=np.zeros(h.dof, dtype=np.float64),
            tau=np.zeros(h.dof, dtype=np.float64) if tau is None else np.asarray(tau, dtype=np.float64),
            grip_pos=grip_des,
            grip_vel=0.0,
            tactile=dummy_tactile,
        )
        cross_cbfs = self.cross_arm_cbf_constraints(arm, q_left, q_right)
        return self.solvers[arm].solve(
            p_des=p_des,
            R_des=R_des,
            grip_des=grip_des,
            force_des=0.5,
            fb=fb,
            dt_rt=dt_rt,
            normal_force_n=normal_force_n,
            external_cbfs=cross_cbfs,
        )

    def solve_ik_pose(
        self,
        arm: ArmSide,
        p_des: np.ndarray,
        R_des: np.ndarray,
        q_left_init: np.ndarray,
        q_right_init: np.ndarray,
        max_iters: int = 120,
        pos_tol_m: float = 0.004,
        rot_tol_rad: float = 0.04,
        dt_step: float = 0.03,
        R_alternatives: Optional[List[np.ndarray]] = None,
        allow_fallback: bool = True,
    ) -> IKSolution:
        """Robust pose IK (v6.5).

        Stage A: path-continuous CBF Diff-IK QP iteration from the CURRENT joint angles up to `max_iters`
                 (the v6.0 28-step DLS toward the joint mid-range + 16-iteration QP cap jumped to other IK
                 branches: 12/39 vs 33/39 in the paired MuJoCo replay).
        Stage B: only if Stage A fails -> multi-seed DLS restarts (home, mid-range, perturbed current); a
                 restart is accepted only if it is path-consistent or Stage A is genuinely off-target.
        Every candidate is re-verified by FK and scored: converged > collision-free > small joint motion >
        joint-limit margin. `R_alternatives` (e.g. the 180 deg-equivalent parallel grip) are scored jointly.
        """
        if not self.robust_ik_enabled:
            return self._solve_ik_legacy(arm, p_des, R_des, q_left_init, q_right_init, max_iters, pos_tol_m, rot_tol_rad, dt_step)

        cfg = self.ik_cfg
        h_arm = self.arms[arm]
        q_l0 = np.asarray(q_left_init, dtype=np.float64).copy()
        q_r0 = np.asarray(q_right_init, dtype=np.float64).copy()
        q_start = q_l0 if arm == "left" else q_r0
        q_lo = h_arm.q_lower + 0.01
        q_hi = h_arm.q_upper - 0.01
        rotations = [np.asarray(R_des, dtype=np.float64)] + [np.asarray(R, dtype=np.float64) for R in (R_alternatives or [])]

        candidates: List[IKSolution] = []
        for ri, R in enumerate(rotations):
            candidates.append(
                self._solve_from_seed(
                    arm, "current", q_start, q_start, q_l0, q_r0, p_des, R, ri,
                    0, max_iters, pos_tol_m, rot_tol_rad, dt_step, q_lo, q_hi,
                )
            )
        best = self._select_best(candidates, pos_tol_m)
        if best.converged and best.collision_free and best.qp_ok:
            self.last_ik_candidates = candidates
            return self._with_count(best, len(candidates))
        if not allow_fallback:
            self.last_ik_candidates = candidates
            return self._with_count(best, len(candidates))
        stage_a = best

        # Stage B: deterministic multi-seed restarts (seeded from the target for reproducibility)
        key = int(abs(hash((round(float(p_des[0]), 4), round(float(p_des[1]), 4), round(float(p_des[2]), 4)))) % (2**31))
        rng = np.random.default_rng(key)
        seeds: List[Tuple[str, np.ndarray]] = [
            ("home", np.clip(h_arm.home_q, q_lo, q_hi)),
            ("mid", 0.5 * (q_lo + q_hi)),
        ]
        for k in range(max(0, int(cfg.n_random_seeds))):
            seeds.append((f"perturb{k}", np.clip(q_start + rng.normal(0.0, cfg.seed_perturb_std_rad, h_arm.dof), q_lo, q_hi)))
        for name, q_seed in seeds:
            for ri, R in enumerate(rotations):
                candidates.append(
                    self._solve_from_seed(
                        arm, name, q_seed, q_start, q_l0, q_r0, p_des, R, ri,
                        cfg.dls_iters, cfg.fallback_qp_iters, pos_tol_m, rot_tol_rad, dt_step, q_lo, q_hi,
                    )
                )
        self.last_ik_candidates = candidates
        fallback = [c for c in candidates[len(rotations):] if c.converged and c.collision_free and c.qp_ok]
        if not fallback:
            # Prefer a collision-free candidate even if unconverged over a colliding one
            safe_all = [c for c in candidates if c.collision_free]
            if not stage_a.collision_free and safe_all:
                return self._with_count(self._select_best(safe_all, pos_tol_m), len(candidates))
            return self._with_count(stage_a, len(candidates))
        alt = self._select_best(fallback, pos_tol_m)
        # Path consistency: a far-away IK branch makes the joint-space transfer sweep a different volume
        # (knocked-over objects in the paired replay). Only accept it when the continuous solution is
        # genuinely off-target, collides, or when the restart lands on a comparably close posture.
        if (
            not stage_a.collision_free
            or stage_a.pos_err_m > cfg.accept_unconverged_pos_m
            or alt.joint_displacement_rad <= stage_a.joint_displacement_rad + cfg.max_branch_jump_rad
        ):
            return self._with_count(alt, len(candidates))
        return self._with_count(stage_a, len(candidates))

    def solve_ik_pose_multi(
        self,
        arm: ArmSide,
        p_des: np.ndarray,
        R_candidates: List[np.ndarray],
        q_left_init: np.ndarray,
        q_right_init: np.ndarray,
        **kwargs,
    ) -> IKSolution:
        """Solve one target position for several feasible tool orientations and keep the smoothest valid one."""
        if not R_candidates:
            raise ValueError("R_candidates must not be empty")
        alts: List[np.ndarray] = []
        for R in R_candidates:
            alts.extend(equivalent_parallel_grip_rotations(R) if self.ik_cfg.try_equivalent_rotations else [R])
        return self.solve_ik_pose(arm, p_des, alts[0], q_left_init, q_right_init, R_alternatives=alts[1:], **kwargs)

    # ------------------------------------------------------------------ internals
    @staticmethod
    def _with_count(sol: IKSolution, n: int) -> IKSolution:
        return IKSolution(
            arm=sol.arm, q=sol.q, pos_err_m=sol.pos_err_m, rot_err_rad=sol.rot_err_rad, converged=sol.converged,
            iterations=sol.iterations, seed=sol.seed, joint_displacement_rad=sol.joint_displacement_rad,
            limit_margin_rad=sol.limit_margin_rad, collision_free=sol.collision_free,
            rotation_index=sol.rotation_index, n_candidates=n,
            cross_arm_clearance_m=sol.cross_arm_clearance_m, qp_ok=sol.qp_ok,
        )

    def _select_best(self, candidates: List[IKSolution], pos_tol_m: float) -> IKSolution:
        cfg = self.ik_cfg

        def cost(s: IKSolution) -> float:
            c = cfg.displacement_weight * s.joint_displacement_rad
            if not s.collision_free:
                c += 1.0e4 + 1.0e5 * max(0.0, -s.cross_arm_clearance_m)
            if not s.qp_ok:
                c += 500.0
            if not s.converged:
                c += 100.0 + 1000.0 * s.pos_err_m + 10.0 * s.rot_err_rad
            if s.limit_margin_rad < cfg.limit_margin_rad:
                c += 10.0 * (cfg.limit_margin_rad - s.limit_margin_rad)
            return c + 1e-3 * s.rotation_index

        return min(candidates, key=cost)

    def _dls_warm_start(
        self, arm: ArmSide, q0: np.ndarray, q_ref: np.ndarray, p_des: np.ndarray, R_des: np.ndarray,
        iters: int, tol_p: float, tol_r: float, q_lo: np.ndarray, q_hi: np.ndarray,
    ) -> np.ndarray:
        h_arm = self.arms[arm]
        I6 = np.eye(6, dtype=np.float64) * (0.045 ** 2)
        q_w = np.clip(np.asarray(q0, dtype=np.float64).copy(), q_lo, q_hi)
        for _ in range(max(0, iters)):
            p_c, R_c, J = h_arm.fk_and_jacobian(q_w)
            dp, domega = pose_error_6d(p_des, R_des, p_c, R_c)
            if float(np.linalg.norm(dp)) <= tol_p and float(np.linalg.norm(domega)) <= tol_r:
                break
            err6 = np.concatenate([dp, 0.65 * domega])
            JJT = J @ J.T + I6
            dq = J.T @ np.linalg.solve(JJT, err6)
            # Null-space posture regularisation toward the reference (current) posture -> minimal joint motion
            dq_null = -0.05 * (q_w - q_ref)
            dq = dq + (dq_null - J.T @ np.linalg.solve(JJT, J @ dq_null))
            nrm = float(np.max(np.abs(dq)))
            if nrm > 0.2:
                dq *= 0.2 / nrm
            q_w = np.clip(q_w + dq, q_lo, q_hi)
        return q_w

    def _solve_from_seed(
        self, arm: ArmSide, seed_name: str, q_seed: np.ndarray, q_start: np.ndarray,
        q_l0: np.ndarray, q_r0: np.ndarray, p_des: np.ndarray, R_des: np.ndarray, rot_idx: int,
        dls_iters: int, qp_iters: int, pos_tol_m: float, rot_tol_rad: float, dt_step: float,
        q_lo: np.ndarray, q_hi: np.ndarray,
    ) -> IKSolution:
        h_arm = self.arms[arm]
        if dls_iters > 0:
            q_w = self._dls_warm_start(arm, q_seed, q_start, p_des, R_des, dls_iters, pos_tol_m * 0.7, rot_tol_rad * 0.7, q_lo, q_hi)
        else:
            q_w = np.asarray(q_seed, dtype=np.float64).copy()  # exact measured posture (no clipping jump)
        min_it = 2 if dls_iters > 0 else 1
        q_l = q_w if arm == "left" else q_l0.copy()
        q_r = q_w if arm == "right" else q_r0.copy()

        # Full CBF-QP polish (self-collision, cross-arm CBF, workspace & joint bounds) until converged or budget
        self.solvers[arm].reset()
        iters = 0
        qp_ok = True
        for it in range(1, max(1, qp_iters) + 1):
            iters = it
            q_cur = q_l if arm == "left" else q_r
            p_cur, R_cur = h_arm.fk(q_cur)
            dp, domega = pose_error_6d(p_des, R_des, p_cur, R_cur)
            if it >= min_it and float(np.linalg.norm(dp)) <= pos_tol_m and float(np.linalg.norm(domega)) <= rot_tol_rad:
                break
            out = self.step_diff_ik(arm, p_des, R_des, 0.5, q_l, q_r, dt_rt=dt_step)
            if not out.ok:
                qp_ok = False
                break
            if arm == "left":
                q_l = out.q_des
            else:
                q_r = out.q_des

        q_final = (q_l if arm == "left" else q_r).copy()
        q_other = q_r0 if arm == "left" else q_l0
        # Independent FK re-verification of the achieved end-effector pose
        p_f, R_f = h_arm.fk(q_final)
        dp, domega = pose_error_6d(p_des, R_des, p_f, R_f)
        pos_err = float(np.linalg.norm(dp))
        rot_err = float(np.linalg.norm(domega))
        margin = float(np.min(np.minimum(q_final - h_arm.q_lower, h_arm.q_upper - q_final)))
        safety = (self.left_cfg if arm == "left" else self.right_cfg).fast_loop.safety
        self_coll_free = all(
            cc.distance_m >= -0.002
            for cc in h_arm.self_collision_constraints(q_final, min_clearance_m=safety.min_self_collision_m)
        )
        cross_clear, _ = self.min_cross_arm_clearance(q_l, q_r)
        path_clear, _ = self.path_cross_arm_clearance(arm, q_start, q_final, q_other, n_samples=5)
        min_cross = min(cross_clear, path_clear)
        # Never certify a colliding pose or an unverified DLS seed that failed QP as collision-free
        coll_free = self_coll_free and (cross_clear >= 0.0) and (path_clear >= -0.002)
        if dls_iters > 0 and not qp_ok and cross_clear < self.cross_arm_min_clearance_m:
            coll_free = False
        pose_ok = pos_err <= pos_tol_m * 1.5 and rot_err <= rot_tol_rad * 1.5
        return IKSolution(
            arm=arm,
            q=q_final,
            pos_err_m=pos_err,
            rot_err_rad=rot_err,
            converged=bool(pose_ok and coll_free and (qp_ok or dls_iters == 0)),
            iterations=iters,
            seed=seed_name,
            joint_displacement_rad=float(np.linalg.norm(q_final - q_start)),
            limit_margin_rad=margin,
            collision_free=coll_free,
            rotation_index=rot_idx,
            cross_arm_clearance_m=float(min_cross),
            qp_ok=qp_ok,
        )

    def _solve_ik_legacy(
        self,
        arm: ArmSide,
        p_des: np.ndarray,
        R_des: np.ndarray,
        q_left_init: np.ndarray,
        q_right_init: np.ndarray,
        max_iters: int = 120,
        pos_tol_m: float = 0.004,
        rot_tol_rad: float = 0.04,
        dt_step: float = 0.03,
    ) -> IKSolution:
        """v6.0 solver kept only for the A0 ablation (28 DLS toward mid-range + max 16 QP iterations)."""
        q_l = np.asarray(q_left_init, dtype=np.float64).copy()
        q_r = np.asarray(q_right_init, dtype=np.float64).copy()
        h_arm = self.arms[arm]
        q_lo = h_arm.q_lower + 0.01
        q_hi = h_arm.q_upper - 0.01
        q_mid = 0.5 * (q_lo + q_hi)
        I6 = np.eye(6, dtype=np.float64) * (0.045 ** 2)

        # Stage 1: Fast closed-form damped least-squares warm-start (~2ms total vs ~400ms SLSQP)
        q_w = np.clip(q_l if arm == "left" else q_r, q_lo, q_hi)
        for _ in range(28):
            p_c, R_c, J = h_arm.fk_and_jacobian(q_w)
            dp, domega = pose_error_6d(p_des, R_des, p_c, R_c)
            if float(np.linalg.norm(dp)) <= pos_tol_m * 0.8 and float(np.linalg.norm(domega)) <= rot_tol_rad * 0.8:
                break
            err6 = np.concatenate([dp, 0.65 * domega])
            JJT = J @ J.T + I6
            dq = J.T @ np.linalg.solve(JJT, err6)
            # Null-space joint centering
            dq_null = -0.04 * (q_w - q_mid)
            dq = dq + (dq_null - J.T @ np.linalg.solve(JJT, J @ dq_null))
            nrm = float(np.max(np.abs(dq)))
            if nrm > 0.18:
                dq *= 0.18 / nrm
            q_w = np.clip(q_w + dq, q_lo, q_hi)

        if arm == "left":
            q_l = q_w
        else:
            q_r = q_w

        # Stage 2: Full CBF-QP polish (enforces self-collision, cross-arm CBF, workspace & joint bounds)
        self.solvers[arm].reset()
        qp_iters = min(max_iters, 16)

        pos_err = 1e9
        rot_err = 1e9
        iters = 0
        for it in range(1, qp_iters + 1):
            iters = it
            q_cur = q_l if arm == "left" else q_r
            p_cur, R_cur = self.arms[arm].fk(q_cur)
            dp, domega = pose_error_6d(p_des, R_des, p_cur, R_cur)
            pos_err = float(np.linalg.norm(dp))
            rot_err = float(np.linalg.norm(domega))
            if it >= 2 and pos_err <= pos_tol_m and rot_err <= rot_tol_rad:
                return IKSolution(arm, q_cur.copy(), pos_err, rot_err, True, it)

            out = self.step_diff_ik(arm, p_des, R_des, 0.5, q_l, q_r, dt_rt=dt_step)
            if not out.ok:
                break
            if arm == "left":
                q_l = out.q_des
            else:
                q_r = out.q_des

        q_final = q_l if arm == "left" else q_r
        p_f, R_f = self.arms[arm].fk(q_final)
        dp, domega = pose_error_6d(p_des, R_des, p_f, R_f)
        pos_err = float(np.linalg.norm(dp))
        rot_err = float(np.linalg.norm(domega))
        return IKSolution(
            arm=arm,
            q=q_final.copy(),
            pos_err_m=pos_err,
            rot_err_rad=rot_err,
            converged=(pos_err <= pos_tol_m * 1.5 and rot_err <= rot_tol_rad * 1.5),
            iterations=iters,
        )
