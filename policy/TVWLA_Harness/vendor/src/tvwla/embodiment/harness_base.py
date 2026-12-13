"""HarnessBase: pure runtime configuration URDF kinematics, Jacobian, and capsule CBF."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from tvwla.config import EmbodimentConfig
from tvwla.embodiment.urdf_parser import KinematicChain, parse_urdf_chain
from tvwla.math_utils.geometry import segment_segment_distance
from tvwla.math_utils.lie import exp_so3, make_se3


@dataclass(frozen=True)
class CollisionConstraint:
    """Linearized Control Barrier Function (CBF) constraint: grad @ dq >= rhs."""

    pair_name: str
    distance_m: float
    grad_dq: np.ndarray  # (DOF,)
    min_allowed_m: float


class HarnessBase:
    """Zero-training embodiment kinematics engine driven purely by URDF configuration."""

    def __init__(self, urdf_path: str | Path, tcp_link: str, home_q: Optional[List[float]] = None) -> None:
        self.urdf_path = Path(urdf_path).resolve()
        self.chain: KinematicChain = parse_urdf_chain(self.urdf_path, tcp_link)
        self.dof: int = self.chain.dof
        self.actuated_joints = [self.chain.joints[i] for i in self.chain.actuated_indices]

        self.q_lower = np.array([j.lower for j in self.actuated_joints], dtype=np.float64)
        self.q_upper = np.array([j.upper for j in self.actuated_joints], dtype=np.float64)
        self.dq_limit = np.array([j.velocity_limit for j in self.actuated_joints], dtype=np.float64)
        self.tau_limit = np.array([j.effort_limit for j in self.actuated_joints], dtype=np.float64)
        self.ddq_limit = 4.0 * self.dq_limit  # Conservative joint acceleration bound

        if home_q is not None and len(home_q) == self.dof:
            self.home_q = np.clip(np.asarray(home_q, dtype=np.float64), self.q_lower, self.q_upper)
        else:
            self.home_q = self._default_home_q()

        # Precompute link ordering and SRDF-equivalent active self-collision pairs:
        # Exclude adjacent pairs (k < i + 2) and structurally overlapping pairs at home_q.
        self._link_order: List[str] = [self.chain.base_link] + [j.child for j in self.chain.joints]
        self._collision_pairs: List[Tuple[str, str]] = []
        raw_pairs: List[Tuple[str, str]] = []
        for i in range(len(self._link_order)):
            for k in range(i + 2, len(self._link_order)):
                la, lb = self._link_order[i], self._link_order[k]
                if la in self.chain.link_capsules and lb in self.chain.link_capsules:
                    raw_pairs.append((la, lb))
        self._collision_pairs = self._filter_structural_pairs(raw_pairs)
        self._link_to_act_count: Dict[str, int] = {self.chain.base_link: 0}
        _cnt = 0
        for _j in self.chain.joints:
            if _j.joint_type in ("revolute", "continuous", "prismatic"):
                _cnt += 1
            self._link_to_act_count[_j.child] = _cnt

    def _filter_structural_pairs(
        self, pairs: List[Tuple[str, str]], neutral_min_clearance_m: float = 0.03
    ) -> List[Tuple[str, str]]:
        """Auto-disable pairs that are structurally touching at neutral home_q (MoveIt SRDF style)."""
        link_T, _ = self.forward_kinematics_all(self.home_q)
        active: List[Tuple[str, str]] = []
        for la, lb in pairs:
            ca = self.chain.link_capsules[la]
            cb = self.chain.link_capsules[lb]
            Ta, Tb = link_T[la], link_T[lb]
            pa0 = Ta[:3, :3] @ ca.p0_local + Ta[:3, 3]
            pa1 = Ta[:3, :3] @ ca.p1_local + Ta[:3, 3]
            pb0 = Tb[:3, :3] @ cb.p0_local + Tb[:3, 3]
            pb1 = Tb[:3, :3] @ cb.p1_local + Tb[:3, 3]
            seg_dist, _, _ = segment_segment_distance(pa0, pa1, pb0, pb1)
            if (seg_dist - (ca.radius + cb.radius)) >= neutral_min_clearance_m:
                active.append((la, lb))
        return active

    @classmethod
    def from_config(
        cls,
        emb_cfg: EmbodimentConfig,
        project_root: Path,
        hand_index: Optional[int] = None,
        tcp_link: Optional[str] = None,
    ) -> "HarnessBase":
        urdf = Path(emb_cfg.urdf_path)
        if not urdf.is_absolute():
            urdf = (project_root / urdf).resolve()
        if tcp_link is not None:
            tcp_name = tcp_link
        elif hand_index is not None:
            tcp_name = emb_cfg.tcp_frame_names[hand_index]
        else:
            active_idx = next((i for i, flag in enumerate(emb_cfg.active_hands) if flag), 0)
            tcp_name = emb_cfg.tcp_frame_names[active_idx]
        return cls(urdf_path=urdf, tcp_link=tcp_name, home_q=emb_cfg.home_q)

    def _default_home_q(self) -> np.ndarray:
        """Compute a well-conditioned neutral configuration for arbitrary DOF."""
        q = np.zeros(self.dof, dtype=np.float64)
        if self.dof >= 6:
            q[1] = 0.25
            q[-4] = 0.45
            q[-2] = -0.70
        return np.clip(q, self.q_lower + 0.05, self.q_upper - 0.05)

    def forward_kinematics_all(
        self, q: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], List[Tuple[np.ndarray, np.ndarray, str]]]:
        """Compute all link transforms in base frame and actuated joint axes/origins."""
        q = np.asarray(q, dtype=np.float64)
        if q.shape != (self.dof,):
            raise ValueError(f"Expected q shape ({self.dof},), got {q.shape}")

        R_cur = np.eye(3, dtype=np.float64)
        p_cur = np.zeros(3, dtype=np.float64)
        T_base = np.eye(4, dtype=np.float64)
        link_T: Dict[str, np.ndarray] = {self.chain.base_link: T_base}
        joint_kin: List[Tuple[np.ndarray, np.ndarray, str]] = []

        act_cursor = 0
        for joint in self.chain.joints:
            R_orig = joint.origin_T[:3, :3]
            p_orig = joint.origin_T[:3, 3]
            p_j = R_cur @ p_orig + p_cur
            R_j = R_cur @ R_orig

            if joint.joint_type in ("revolute", "continuous"):
                angle = float(q[act_cursor])
                act_cursor += 1
                axis = joint.axis
                axis_base = R_j @ axis
                joint_kin.append((p_j, axis_base, "revolute"))
                c, s = float(np.cos(angle)), float(np.sin(angle))
                # Fast cardinal-axis rotation fast path (±x, ±y, ±z); Rodrigues fallback otherwise
                if axis[1] == 0.0 and axis[0] == 0.0 and (axis[2] == 1.0 or axis[2] == -1.0):
                    sz = s if axis[2] == 1.0 else -s
                    R_m = np.array([[c, -sz, 0.0], [sz, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                elif axis[0] == 0.0 and axis[2] == 0.0 and (axis[1] == 1.0 or axis[1] == -1.0):
                    sy = s if axis[1] == 1.0 else -s
                    R_m = np.array([[c, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, c]], dtype=np.float64)
                elif axis[1] == 0.0 and axis[2] == 0.0 and (axis[0] == 1.0 or axis[0] == -1.0):
                    sx = s if axis[0] == 1.0 else -s
                    R_m = np.array([[1.0, 0.0, 0.0], [0.0, c, -sx], [0.0, sx, c]], dtype=np.float64)
                else:
                    R_m = exp_so3(axis * angle)
                R_cur = R_j @ R_m
                p_cur = p_j
            elif joint.joint_type == "prismatic":
                disp = float(q[act_cursor])
                act_cursor += 1
                axis_base = R_j @ joint.axis
                joint_kin.append((p_j, axis_base, "prismatic"))
                R_cur = R_j
                p_cur = p_j + axis_base * disp
            else:
                R_cur = R_j
                p_cur = p_j

            T_child = np.empty((4, 4), dtype=np.float64)
            T_child[:3, :3] = R_cur
            T_child[:3, 3] = p_cur
            T_child[3, 0] = T_child[3, 1] = T_child[3, 2] = 0.0
            T_child[3, 3] = 1.0
            link_T[joint.child] = T_child

        return link_T, joint_kin

    def fk(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return TCP (position (3,), rotation (3, 3)) in robot base frame."""
        link_T, _ = self.forward_kinematics_all(q)
        T_tcp = link_T[self.chain.tcp_link]
        return T_tcp[:3, 3].copy(), T_tcp[:3, :3].copy()

    def fk_and_jacobian(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute TCP pose (p, R) and 6 x DOF base-frame geometric Jacobian J(q)."""
        link_T, joint_kin = self.forward_kinematics_all(q)
        T_tcp = link_T[self.chain.tcp_link]
        p_tcp = T_tcp[:3, 3].copy()
        R_tcp = T_tcp[:3, :3].copy()

        J = np.zeros((6, self.dof), dtype=np.float64)
        for idx, (p_j, axis_j, jtype) in enumerate(joint_kin):
            if jtype == "revolute":
                J[:3, idx] = np.cross(axis_j, p_tcp - p_j)
                J[3:, idx] = axis_j
            else:
                J[:3, idx] = axis_j
        return p_tcp, R_tcp, J

    def fk_jacobian_and_collisions(
        self,
        q: np.ndarray,
        min_clearance_m: float = 0.015,
        activation_margin_m: float = 0.08,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[CollisionConstraint]]:
        """Single-pass FK, geometric Jacobian J(q), and active self-collision CBFs."""
        link_T, joint_kin = self.forward_kinematics_all(q)
        T_tcp = link_T[self.chain.tcp_link]
        p_tcp = T_tcp[:3, 3].copy()
        R_tcp = T_tcp[:3, :3].copy()

        J = np.zeros((6, self.dof), dtype=np.float64)
        for idx, (p_j, axis_j, jtype) in enumerate(joint_kin):
            if jtype == "revolute":
                J[:3, idx] = np.cross(axis_j, p_tcp - p_j)
                J[3:, idx] = axis_j
            else:
                J[:3, idx] = axis_j

        constraints = self._compute_collisions_from_fk(
            link_T, joint_kin, min_clearance_m, activation_margin_m
        )
        return p_tcp, R_tcp, J, constraints

    def self_collision_constraints(
        self, q: np.ndarray, min_clearance_m: float = 0.015, activation_margin_m: float = 0.08
    ) -> List[CollisionConstraint]:
        """Evaluate non-adjacent URDF link capsules and return active linear CBF constraints."""
        link_T, joint_kin = self.forward_kinematics_all(q)
        return self._compute_collisions_from_fk(
            link_T, joint_kin, min_clearance_m, activation_margin_m
        )

    def _compute_collisions_from_fk(
        self,
        link_T: Dict[str, np.ndarray],
        joint_kin: List[Tuple[np.ndarray, np.ndarray, str]],
        min_clearance_m: float,
        activation_margin_m: float,
    ) -> List[CollisionConstraint]:
        constraints: List[CollisionConstraint] = []
        capsules = self.chain.link_capsules
        act_counts = self._link_to_act_count
        for la, lb in self._collision_pairs:
            ca = capsules[la]
            cb = capsules[lb]
            Ta, Tb = link_T[la], link_T[lb]

            # Quick broad-phase center-to-center filter before exact segment distance
            pa_mid = Ta[:3, 3]
            pb_mid = Tb[:3, 3]
            if float(np.dot(pb_mid - pa_mid, pb_mid - pa_mid)) > 0.36:
                continue

            pa0 = Ta[:3, :3] @ ca.p0_local + Ta[:3, 3]
            pa1 = Ta[:3, :3] @ ca.p1_local + Ta[:3, 3]
            pb0 = Tb[:3, :3] @ cb.p0_local + Tb[:3, 3]
            pb1 = Tb[:3, :3] @ cb.p1_local + Tb[:3, 3]

            seg_dist, wa, wb = segment_segment_distance(pa0, pa1, pb0, pb1)
            clearance = seg_dist - (ca.radius + cb.radius)
            if clearance > activation_margin_m:
                continue

            diff = wb - wa
            norm = float(np.linalg.norm(diff))
            normal = diff / norm if norm > 1e-8 else np.array([0.0, 0.0, 1.0])

            na = act_counts[la]
            nb = act_counts[lb]
            grad = np.zeros(self.dof, dtype=np.float64)
            for idx in range(na, nb):
                p_j, axis_j, jtype = joint_kin[idx]
                v_j = np.cross(axis_j, wb - p_j) if jtype == "revolute" else axis_j
                grad[idx] = float(np.dot(normal, v_j))

            if float(np.linalg.norm(grad)) < 1e-6:
                continue

            constraints.append(
                CollisionConstraint(
                    pair_name=f"{la}<->{lb}",
                    distance_m=clearance,
                    grad_dq=grad,
                    min_allowed_m=min_clearance_m,
                )
            )
        return constraints
