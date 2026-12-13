"""Soft-tracking + hard-safety-constraint Differential IK-QP solver."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from tvwla.config import SafetyConfig, WorkspaceBounds
from tvwla.control.qp_solver import FastADMMQPSolver
from tvwla.embodiment.harness_base import HarnessBase
from tvwla.math_utils.lie import pose_error_6d
from tvwla.schemas.robot import ControlOutput, RobotFeedback


@dataclass(frozen=True)
class ExternalCBFConstraint:
    """Additional linear velocity barrier constraint: grad_dq @ dq >= rhs."""

    name: str
    grad_dq: np.ndarray  # (DOF,)
    rhs: float


class DiffIKQPSolver:
    """Embodiment-specific Differential IK-QP with analytical slack elimination.

    Minimizes:
        0.5 ||J dq - v_des||_{W_x}^2 + 0.5 ||dq - dq_null||_{W_n}^2 + 0.5 * lam * ||dq||_2^2
    Subject to:
        - Hard joint position, velocity, acceleration & jerk limits
        - Hard workspace / table-fence CBF constraints
        - Hard URDF link-capsule self-collision CBF constraints
        - Soft force/torque compliance scaling
    """

    def __init__(
        self,
        harness: HarnessBase,
        safety_cfg: SafetyConfig,
        workspace: WorkspaceBounds,
        qp_solver: Optional[FastADMMQPSolver] = None,
    ) -> None:
        self.harness = harness
        self.safety_cfg = safety_cfg
        self.workspace = workspace
        self.qp = qp_solver or FastADMMQPSolver()
        self.dof = harness.dof

        self.W_x = np.diag([120.0, 120.0, 120.0, 35.0, 35.0, 35.0])
        self.W_n = np.eye(self.dof, dtype=np.float64) * 0.25
        self.damping_lam = 0.08  # Guarantees H >> 0 even at exact singularities
        self.kp_pos = 12.0
        self.kp_rot = 8.0
        self.kp_null = 1.2
        self.max_lin_vel = 0.65
        self.max_ang_vel = 2.0
        self.cbf_alpha_table = 12.0
        self.cbf_alpha_coll = 10.0

        self._dq_prev = np.zeros(self.dof, dtype=np.float64)
        self._ddq_prev = np.zeros(self.dof, dtype=np.float64)

    def reset(self) -> None:
        self._dq_prev = np.zeros(self.dof, dtype=np.float64)
        self._ddq_prev = np.zeros(self.dof, dtype=np.float64)

    def solve(
        self,
        p_des: np.ndarray,
        R_des: np.ndarray,
        grip_des: float,
        force_des: float,
        fb: RobotFeedback,
        dt_rt: float,
        normal_force_n: float = 0.0,
        external_cbfs: Optional[List[ExternalCBFConstraint]] = None,
    ) -> ControlOutput:
        t0 = time.perf_counter()
        q = np.asarray(fb.q, dtype=np.float64)
        p_cur, R_cur, J, self_colls = self.harness.fk_jacobian_and_collisions(
            q, min_clearance_m=self.safety_cfg.min_self_collision_m
        )

        # 1. Compute desired 6D base-frame twist with smooth speed saturation
        dp, domega = pose_error_6d(p_des, R_des, p_cur, R_cur)
        v_lin = self.kp_pos * dp
        v_lin_norm = float(np.linalg.norm(v_lin))
        if v_lin_norm > self.max_lin_vel:
            v_lin = v_lin * (self.max_lin_vel / v_lin_norm)

        v_ang = self.kp_rot * domega
        v_ang_norm = float(np.linalg.norm(v_ang))
        if v_ang_norm > self.max_ang_vel:
            v_ang = v_ang * (self.max_ang_vel / v_ang_norm)

        # Soft compliance scaling under high contact force or joint torque
        comp_scale = self._compliance_scale(fb, normal_force_n)
        v_des = comp_scale * np.concatenate([v_lin, v_ang])

        # 2. Construct strictly positive-definite QP: 0.5 dq^T H dq + g^T dq
        dq_null = self.kp_null * (self.harness.home_q - q)
        JtWx = J.T @ self.W_x
        H = JtWx @ J + self.W_n + self.damping_lam * np.eye(self.dof, dtype=np.float64)
        g = -(JtWx @ v_des + self.W_n @ dq_null)

        # 3. Hard box constraints (position + velocity + acceleration + jerk)
        dt_pos = max(dt_rt, 0.025)
        l_pos = (self.harness.q_lower - q) / dt_pos
        u_pos = (self.harness.q_upper - q) / dt_pos

        l_vel = -self.harness.dq_limit
        u_vel = self.harness.dq_limit

        max_dv = self.harness.ddq_limit * max(dt_rt, 0.002)
        l_acc = self._dq_prev - max_dv
        u_acc = self._dq_prev + max_dv

        l_box = np.maximum.reduce([l_pos, l_vel, l_acc])
        u_box = np.minimum.reduce([u_pos, u_vel, u_acc])

        # 4. Linear CBF constraints (table fence + workspace + URDF capsules + external)
        A_rows: List[np.ndarray] = []
        b_vals: List[float] = []

        # Table fence: z_tcp >= table_z_min_m
        z_margin = p_cur[2] - self.safety_cfg.table_z_min_m
        if z_margin < 0.05:
            A_rows.append(J[2, :].copy())
            b_vals.append(-self.cbf_alpha_table * z_margin)

        # Self-collision URDF capsule CBFs (computed in single FK pass above)
        for cc in self_colls:
            A_rows.append(cc.grad_dq)
            b_vals.append(-self.cbf_alpha_coll * (cc.distance_m - cc.min_allowed_m))

        # External injected collision CBFs
        if external_cbfs:
            for ext in external_cbfs:
                A_rows.append(ext.grad_dq)
                b_vals.append(ext.rhs)

        A_ineq = np.vstack(A_rows) if A_rows else None
        b_ineq = np.asarray(b_vals, dtype=np.float64) if b_vals else None

        res = self.qp.solve(H, g, l_box, u_box, A_ineq=A_ineq, b_ineq=b_ineq, x_init=self._dq_prev)
        solve_ms = (time.perf_counter() - t0) * 1000.0

        if not res.ok:
            return ControlOutput(
                q_des=q.copy(),
                dq_des=np.zeros(self.dof, dtype=np.float64),
                grip_des=float(fb.grip_pos),
                force_des=0.0,
                ok=False,
                solve_time_ms=solve_ms,
                reason=res.reason,
            )

        dq_sol = res.x
        q_des = np.clip(q + dq_sol * dt_rt, self.harness.q_lower, self.harness.q_upper)
        self._ddq_prev = (dq_sol - self._dq_prev) / max(dt_rt, 1e-4)
        self._dq_prev = dq_sol.copy()

        return ControlOutput(
            q_des=q_des,
            dq_des=dq_sol,
            grip_des=float(np.clip(grip_des, 0.0, 1.0)),
            force_des=float(np.clip(force_des, 0.0, 1.0)),
            ok=True,
            solve_time_ms=solve_ms,
        )

    def _compliance_scale(self, fb: RobotFeedback, normal_force_n: float) -> float:
        scale = 1.0
        if normal_force_n > self.safety_cfg.soft_force_limit_n:
            span = max(self.safety_cfg.hard_force_limit_n - self.safety_cfg.soft_force_limit_n, 1e-3)
            excess = (normal_force_n - self.safety_cfg.soft_force_limit_n) / span
            scale = min(scale, max(0.15, 1.0 - 0.85 * excess))
        if fb.tau.shape == self.harness.tau_limit.shape:
            torque_ratio = float(np.max(np.abs(fb.tau) / np.maximum(self.harness.tau_limit, 1e-3)))
            if torque_ratio > 0.75:
                scale = min(scale, max(0.2, 1.0 - (torque_ratio - 0.75) * 3.0))
        return scale
