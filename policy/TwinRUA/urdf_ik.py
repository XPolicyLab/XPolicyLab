"""Robot-only URDF IK & cuRobo-sphere self-collision solver for WebSocket serving.

Implements the exact solver protocol consumed by twin_rua's Recovery and
goal_region.search without importing Isaac Sim or accessing any simulator handle.
Uses the official RoboDojo X5 `curobo.yml` multi-sphere collision geometry,
`self_collision_buffer`, and `self_collision_ignore` matrix so feasibility
agrees with native cuRobo across home, transit, and tabletop grasp postures.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import yaml

from twin_rua.integrations.robodojo.environment.ik.curobo import Candidate
from twin_rua.integrations.robodojo.environment.interarm import ArmCollisionModel
from twin_rua.integrations.robodojo.environment.kinematics import ArmFK, transform


@dataclass
class StaticRobotSpec:
    arm_name: str
    robot_name: str
    urdf_path: str
    base_link: str
    ee_link_name: str
    arm_joints_name: list[str]
    gripper_name: str
    gripper_scale: list[float]
    gripper_move: dict
    entity_origin_pose: list[float]
    type: str = "target"


class _CuroboSphereChecker:
    """Vectorized NumPy evaluator for official `curobo.yml` self-collision spheres."""

    def __init__(self, curobo_yml: Path, collision_model: ArmCollisionModel) -> None:
        kin = yaml.safe_load(curobo_yml.read_text(encoding="utf-8"))["robot_cfg"]["kinematics"]
        spheres_cfg: dict[str, list[dict]] = kin["collision_spheres"]
        global_buf = float(kin.get("collision_sphere_buffer") or 0.0)
        per_link_buf: dict[str, float] = {
            k: float(v) for k, v in (kin.get("self_collision_buffer") or {}).items()
        }
        ignore_cfg: dict[str, list[str]] = kin.get("self_collision_ignore") or {}

        link_to_idx = {name: i for i, name in enumerate(collision_model.links)}
        centers: list[list[float]] = []
        eff_radii: list[float] = []
        sphere_link_idx: list[int] = []
        sphere_link_name: list[str] = []

        for link_name in kin["collision_link_names"]:
            if link_name not in link_to_idx:
                continue
            lidx = link_to_idx[link_name]
            buf = global_buf + per_link_buf.get(link_name, 0.0)
            for sp in spheres_cfg.get(link_name, ()):
                r_eff = float(sp["radius"]) + buf
                if r_eff <= 0.0:
                    continue
                centers.append(list(map(float, sp["center"])))
                eff_radii.append(r_eff)
                sphere_link_idx.append(lidx)
                sphere_link_name.append(link_name)

        self.local_centers = np.asarray(centers, dtype=np.float64)  # (S, 3)
        self.eff_radii = np.asarray(eff_radii, dtype=np.float64)  # (S,)
        self.sphere_link_idx = np.asarray(sphere_link_idx, dtype=np.int32)  # (S,)

        ignored_pairs: set[tuple[str, str]] = set()
        for src, dst_list in ignore_cfg.items():
            ignored_pairs.add((src, src))
            for dst in dst_list:
                ignored_pairs.add((src, dst))
                ignored_pairs.add((dst, src))

        pair_i: list[int] = []
        pair_j: list[int] = []
        pair_rsum: list[float] = []
        n_s = len(sphere_link_name)
        for i in range(n_s):
            li = sphere_link_name[i]
            for j in range(i + 1, n_s):
                lj = sphere_link_name[j]
                if li == lj or (li, lj) in ignored_pairs:
                    continue
                pair_i.append(i)
                pair_j.append(j)
                pair_rsum.append(self.eff_radii[i] + self.eff_radii[j])

        self.pair_i = np.asarray(pair_i, dtype=np.int32)
        self.pair_j = np.asarray(pair_j, dtype=np.int32)
        self.pair_rsum = np.asarray(pair_rsum, dtype=np.float64)
        if len(self.pair_i) == 0:
            raise ValueError(
                f"curobo.yml produced zero active self-collision sphere pairs: {curobo_yml}"
            )

    def penetration_cost(self, link_frames: np.ndarray) -> np.ndarray:
        """link_frames: (B, L, 4, 4) -> (B,) non-negative sphere penetration sum."""
        if len(self.pair_i) == 0:
            return np.zeros(len(link_frames), dtype=np.float64)
        sf = link_frames[:, self.sphere_link_idx]  # (B, S, 4, 4)
        world_c = np.einsum("bsij,sj->bsi", sf[:, :, :3, :3], self.local_centers) + sf[:, :, :3, 3]
        diff = world_c[:, self.pair_i] - world_c[:, self.pair_j]  # (B, P, 3)
        dist = np.linalg.norm(diff, axis=-1)
        pen = np.maximum(0.0, self.pair_rsum[None, :] - dist)
        return pen.sum(axis=1)


class UrdfIkSolver:
    """Fast multi-seed SciPy TRF + cuRobo-sphere self-collision solver matching Curobo protocol."""

    def __init__(
        self,
        native_fk: ArmFK,
        root: np.ndarray,
        limits: np.ndarray,
        collision_model: ArmCollisionModel,
        urdf_path: Path | None = None,
    ) -> None:
        self.native_fk = native_fk
        self.root = np.asarray(root, dtype=np.float64)
        self.limits = np.asarray(limits, dtype=np.float64)
        self.collision_model = collision_model
        self.lock = RLock()
        if urdf_path is None:
            raise FileNotFoundError("X5 URDF path required to locate curobo.yml")
        logical_urdf = Path(urdf_path)
        curobo_yml = logical_urdf.with_name("curobo.yml")
        if not curobo_yml.is_file():
            curobo_yml = logical_urdf.resolve().with_name("curobo.yml")
        self._sphere_checker = _CuroboSphereChecker(curobo_yml, collision_model)

    @contextmanager
    def session(self):
        with self.lock:
            yield self

    def release(self) -> None:
        return None

    def _select_seeds(
        self,
        current: np.ndarray,
        goal_pos: np.ndarray,
        goal_rot_T: np.ndarray,
        seeds: int,
    ) -> list[np.ndarray]:
        """Pre-screen full `seeds` random/anchor pool via batched FK and optimize top diverse seeds."""
        low, high = self.limits[:, 0], self.limits[:, 1]
        cur = np.clip(np.asarray(current, dtype=np.float64), low, high)
        rng = np.random.default_rng(seed=20261218 + int(seeds))

        anchors = np.array(
            [
                cur,
                [cur[0], 0.9, 1.2, -0.4, 0.0, cur[5]],
                [0.0, 1.1, 1.4, -0.6, 0.0, 0.0],
                [0.45, 1.0, 1.3, -0.5, 0.35, 0.0],
                [-0.45, 1.0, 1.3, -0.5, -0.35, 0.0],
                [cur[0], 1.4, 1.8, -0.8, 0.0, cur[5]],
            ],
            dtype=np.float64,
        )
        anchors = np.clip(anchors, low, high)

        n_pool = max(int(seeds), 32)
        half = n_pool // 2
        local_samples = cur + rng.normal(0.0, 0.30, size=(half, 6))
        global_samples = cur + rng.normal(0.0, 0.95, size=(n_pool - half, 6))
        global_samples[:, 1] = np.clip(global_samples[:, 1], 0.0, min(high[1], 2.9))
        global_samples[:, 2] = np.clip(global_samples[:, 2], 0.0, min(high[2], 3.0))
        pool = np.clip(np.vstack((anchors, local_samples, global_samples)), low, high)

        mats = self.root @ self.native_fk.matrices(pool)
        pos_d = np.linalg.norm(mats[:, :3, 3] - goal_pos[None, :], axis=1)
        rel_r = mats[:, :3, :3] @ goal_rot_T
        tr = np.clip((np.trace(rel_r, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0)
        rot_d = np.arccos(tr)
        score = pos_d * 10.0 + rot_d * 0.6 + 0.08 * np.linalg.norm(pool - cur[None, :], axis=1)

        order = np.argsort(score)
        n_opt = 8 if seeds <= 32 else 18
        chosen = [cur]
        for idx in order:
            cand = pool[int(idx)]
            if all(float(np.linalg.norm(cand - prev)) > 0.08 for prev in chosen):
                chosen.append(cand)
                if len(chosen) >= n_opt:
                    break
        return chosen

    def solve(self, native_pose, current, robot_origin, *, seeds: int = 32) -> list[Candidate]:
        del robot_origin  # native_pose is already in room coordinates matching self.root
        current_arr = np.asarray(current, dtype=np.float64)
        goal = transform(native_pose[:3], native_pose[3:])
        goal_pos = goal[:3, 3]
        goal_rot_T = goal[:3, :3].T
        low, high = self.limits[:, 0], self.limits[:, 1]
        eps = 1e-5

        def eval_res(qs: np.ndarray) -> np.ndarray:
            actual = self.root @ self.native_fk.matrices(qs)
            pos_err = (actual[:, :3, 3] - goal_pos[None, :]) * 25.0
            rot_err = Rotation.from_matrix(actual[:, :3, :3] @ goal_rot_T).as_rotvec() * 2.5
            reg = (qs - current_arr[None, :]) * 0.025
            return np.concatenate((pos_err, rot_err, reg), axis=1)

        def residual(q: np.ndarray) -> np.ndarray:
            return eval_res(q[None, :])[0]

        def jacobian(q: np.ndarray) -> np.ndarray:
            probes = np.repeat(q[None, :], 7, axis=0)
            steps = np.where(q + eps <= high, eps, -eps)
            for i in range(6):
                probes[i + 1, i] += steps[i]
            vals = eval_res(probes)
            return ((vals[1:] - vals[0]) / steps[:, None]).T

        seed_list = self._select_seeds(current_arr, goal_pos, goal_rot_T, seeds)
        candidates: list[Candidate] = []
        for idx, q0 in enumerate(seed_list):
            fit = least_squares(
                residual,
                q0,
                jac=jacobian,
                bounds=(low, high),
                method="trf",
                max_nfev=35 if seeds <= 32 else 55,
                ftol=1e-8,
                xtol=1e-8,
                gtol=1e-8,
            )
            q_sol = np.asarray(fit.x, dtype=np.float64)
            actual = self.root @ self.native_fk.matrix(q_sol)
            pe = float(np.linalg.norm(actual[:3, 3] - goal_pos))
            re = float(Rotation.from_matrix(actual[:3, :3] @ goal_rot_T).magnitude())
            feas_arr, _ = self.constraints(q_sol[None, :])
            feasible = bool(feas_arr[0])
            converged = bool(pe < 0.001 and re < 0.02)
            ok = bool(feasible and converged)
            source = f"{seeds}/{'top1:0' if idx == 0 else f'rank:{idx - 1}'}"
            candidates.append(
                Candidate(
                    joints=q_sol.copy(),
                    success=ok,
                    feasible=feasible,
                    source=source,
                    seed_index=idx,
                    position_error_m=pe,
                    orientation_error_rad=re,
                    converged=converged,
                )
            )
            if ok and idx >= 1 and float(np.max(np.abs(q_sol - current_arr))) < 0.15:
                break

        candidates.sort(
            key=lambda c: (
                0 if (c.feasible and c.converged) else 1,
                c.position_error_m + 0.05 * c.orientation_error_rad,
            )
        )
        return candidates

    def constraint_costs(self, joints) -> np.ndarray:
        rows = np.atleast_2d(np.asarray(joints, dtype=np.float64))
        if len(rows) == 0:
            return np.zeros((0, 1), dtype=np.float64)
        low, high = self.limits[:, 0], self.limits[:, 1]
        limit_violation = (
            np.maximum(0.0, low - rows).sum(axis=1)
            + np.maximum(0.0, rows - high).sum(axis=1)
        )
        frames = self.collision_model.transforms(
            self.root, rows, np.ones(len(rows), dtype=np.float64)
        )
        self_cost = self._sphere_checker.penetration_cost(frames)
        total = limit_violation + self_cost
        return total[:, None]

    def constraints(self, joints) -> tuple[np.ndarray, np.ndarray]:
        costs = self.constraint_costs(joints)
        feasible = costs[:, 0] <= 1e-6
        return feasible, costs

    def connection_feasibility(self, connections: list[np.ndarray]) -> list[bool]:
        if not connections:
            return []
        lengths = [len(path) for path in connections]
        stacked = np.concatenate(connections, axis=0)
        feasible, _ = self.constraints(stacked)
        return [bool(chunk.all()) for chunk in np.split(feasible, np.cumsum(lengths)[:-1])]
