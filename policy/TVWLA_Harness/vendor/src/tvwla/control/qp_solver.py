"""Ultra-fast strictly convex SPD QP solver (ADMM / OSQP splitting) for real-time Diff-IK."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class QPResult:
    x: np.ndarray
    ok: bool
    iterations: int
    max_violation: float
    reason: str = ""


class FastADMMQPSolver:
    """Solves min 0.5 x^T H x + g^T x  s.t.  l_box <= x <= u_box, A_ineq x >= b_ineq.

    Designed for 6-14 DOF real-time robotics control loops (p99 < 0.3 ms):
    - O(n^3) fast path checks unconstrained Cholesky optimum first (~0.02 ms).
    - Pre-factored over-relaxed ADMM handles active box + linear CBF inequalities.
    - Strictly detects infeasible hard constraints (e.g. colliding CBF vs joint limits).
    """

    def __init__(
        self,
        rho: float = 20.0,
        alpha: float = 1.6,
        max_iter: int = 80,
        primal_tol: float = 1e-4,
        feasibility_tol: float = 5e-3,
    ) -> None:
        self.rho = float(rho)
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.primal_tol = float(primal_tol)
        self.feasibility_tol = float(feasibility_tol)

    def solve(
        self,
        H: np.ndarray,
        g: np.ndarray,
        l_box: np.ndarray,
        u_box: np.ndarray,
        A_ineq: Optional[np.ndarray] = None,
        b_ineq: Optional[np.ndarray] = None,
        x_init: Optional[np.ndarray] = None,
    ) -> QPResult:
        n = g.shape[0]
        if np.any(l_box > u_box + 1e-9):
            return QPResult(
                x=np.zeros(n, dtype=np.float64),
                ok=False,
                iterations=0,
                max_violation=float(np.max(l_box - u_box)),
                reason="BOX_BOUNDS_INFEASIBLE",
            )

        # 1. Fast unconstrained path via direct SPD linear solve
        x_unc = np.linalg.solve(H, -g)

        has_ineq = A_ineq is not None and b_ineq is not None and A_ineq.shape[0] > 0
        box_viol = max(
            float(np.max(l_box - x_unc)),
            float(np.max(x_unc - u_box)),
            0.0,
        )
        ineq_viol = float(np.max(b_ineq - A_ineq @ x_unc)) if has_ineq else 0.0  # type: ignore[operator]
        if box_viol <= 1e-7 and ineq_viol <= 1e-7:
            return QPResult(x=x_unc, ok=True, iterations=0, max_violation=0.0)

        # 2. Pure box-only ADMM fast path with precomputed inverse (O(n^2) per iter)
        if not has_ineq:
            return self._solve_box_only(H, g, l_box, u_box, x_unc if x_init is None else x_init)

        # 3. Full box + linear inequality ADMM (l <= C x <= u) with precomputed M_inv
        m_ineq = A_ineq.shape[0]  # type: ignore[union-attr]
        C = np.vstack([np.eye(n, dtype=np.float64), A_ineq])  # type: ignore[arg-type]
        l_all = np.concatenate([l_box, b_ineq])  # type: ignore[arg-type]
        u_all = np.concatenate([u_box, np.full(m_ineq, np.inf, dtype=np.float64)])

        rho = self.rho
        M_inv = np.linalg.inv(H + rho * (C.T @ C) + 1e-7 * np.eye(n, dtype=np.float64))
        M_inv_g = -(M_inv @ g)
        M_inv_rho_Ct = (rho * M_inv) @ C.T

        x = np.clip(x_unc if x_init is None else x_init, l_box, u_box).copy()
        z = np.clip(C @ x, l_all, u_all)
        u_dual = np.zeros_like(z)

        alpha = self.alpha
        one_minus_alpha = 1.0 - alpha
        iters = 0
        for iters in range(1, self.max_iter + 1):
            x = M_inv_g + M_inv_rho_Ct @ (z - u_dual)
            Cx = C @ x
            Cx_hat = alpha * Cx + one_minus_alpha * z
            z_prev = z
            z = np.clip(Cx_hat + u_dual, l_all, u_all)
            u_dual += Cx_hat - z

            if iters % 4 == 0:
                if float(np.max(np.abs(Cx - z))) < self.primal_tol and float(rho * np.max(np.abs(z - z_prev))) < self.primal_tol:
                    break

        x_proj = np.clip(x, l_box, u_box)
        final_box_viol = max(float(np.max(l_box - x_proj)), float(np.max(x_proj - u_box)), 0.0)
        final_ineq_viol = max(float(np.max(b_ineq - A_ineq @ x_proj)), 0.0)  # type: ignore[operator]
        max_viol = max(final_box_viol, final_ineq_viol)
        if max_viol > self.feasibility_tol:
            return QPResult(
                x=np.zeros(n, dtype=np.float64),
                ok=False,
                iterations=iters,
                max_violation=max_viol,
                reason="CBF_OR_LIMIT_INFEASIBLE",
            )
        return QPResult(x=x_proj, ok=True, iterations=iters, max_violation=max_viol)

    def _solve_box_only(
        self, H: np.ndarray, g: np.ndarray, l_box: np.ndarray, u_box: np.ndarray, x_init: np.ndarray
    ) -> QPResult:
        n = g.shape[0]
        rho = self.rho
        M_inv = np.linalg.inv(H + (rho + 1e-7) * np.eye(n, dtype=np.float64))
        M_inv_g = -(M_inv @ g)
        M_inv_rho = rho * M_inv

        x = np.clip(x_init, l_box, u_box)
        z = x.copy()
        u_dual = np.zeros(n, dtype=np.float64)
        alpha = self.alpha
        one_minus_alpha = 1.0 - alpha
        for iters in range(1, 36):
            x = M_inv_g + M_inv_rho @ (z - u_dual)
            x_hat = alpha * x + one_minus_alpha * z
            z_prev = z
            z = np.clip(x_hat + u_dual, l_box, u_box)
            u_dual += x_hat - z
            if iters % 4 == 0 and np.max(np.abs(x - z)) < self.primal_tol and rho * np.max(np.abs(z - z_prev)) < self.primal_tol:
                return QPResult(x=z, ok=True, iterations=iters, max_violation=0.0)
        return QPResult(x=z, ok=True, iterations=36, max_violation=0.0)
