"""Standalone X5 cuRobo v2 IK and fixed-joint constraints."""
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from threading import RLock

import numpy as np
import yaml

from ..kinematics import pose_vector, transform
from .recovery import X5_JOINT_NAMES


_CONSTRAINT_BATCH = 32


@dataclass
class Candidate:
    joints: np.ndarray
    success: bool
    feasible: bool
    source: str
    seed_index: int
    position_error_m: float
    orientation_error_rad: float
    converged: bool


def _array(value):
    return value.detach().cpu().numpy()


@lru_cache(maxsize=32)
def _joint_indices(native_names, active_names):
    return tuple(native_names.index(name) for name in active_names)


def calculate_target_pose(real_pose, set_pose, native_pose):
    real = transform(real_pose[:3], real_pose[3:])
    inverse = np.eye(4)
    inverse[:3, :3] = real[:3, :3].T
    inverse[:3, 3] = -real[:3, :3].T @ real[:3, 3]
    relative = inverse @ transform(native_pose[:3], native_pose[3:])
    return pose_vector(transform(set_pose[:3], set_pose[3:]) @ relative)


class X5CuroboPlanner:
    def __init__(self, assets):
        from curobo.types import DeviceCfg, GoalToolPose, JointState

        self.device_cfg = DeviceCfg()
        self.use_cuda_graph = True
        self.robot_origin_pose = [0., 0., 0., 1., 0., 0., 0.]
        self.active_joints_name = list(X5_JOINT_NAMES)
        data = yaml.safe_load((assets / "curobo.yml").read_text())
        self.frame_bias = data["planner"]["frame_bias"]
        kin = data["robot_cfg"]["kinematics"]
        kin.update(format_version=2.0, asset_root_path=str(assets), urdf_path=str(assets / "X5A.urdf"))
        if kin.get("tool_frames") is None:
            kin["tool_frames"] = [kin["ee_link"]]
        space = kin.setdefault("cspace", {})
        space.setdefault("joint_names", self.active_joints_name)
        space.setdefault("default_joint_position", space.get("retract_config", [0.] * len(space["joint_names"])))
        space_keys = {
            "joint_names", "default_joint_position", "cspace_distance_weight", "null_space_weight",
            "null_space_maximum_distance", "max_acceleration", "max_jerk", "velocity_scale",
            "acceleration_scale", "jerk_scale", "position_limit_clip",
        }
        kin["cspace"] = {k: v for k, v in space.items() if k in space_keys}
        keys = {
            "format_version", "base_link", "tool_frames", "collision_link_names", "collision_spheres",
            "collision_sphere_buffer", "extra_collision_spheres", "self_collision_ignore", "self_collision_buffer",
            "asset_root_path", "mesh_link_names", "lock_joints", "extra_links", "cspace", "urdf_path",
            "use_global_cumul", "grasp_contact_link_names",
        }
        self.robot_cfg = {"robot_cfg": {"kinematics": {k: v for k, v in kin.items() if k in keys}},
                          "load_dynamics": bool(data.get("load_dynamics", False))}
        self.scene_model = {"cuboid": {"table": {"dims": [3., 3., .05],
                                                 "pose": [0., 0., -.05, 1., 0., 0., 0.]}}}
        self.ik_solver = self.build_solver(32)
        self.tool_frames = list(self.ik_solver.tool_frames)
        self.ee_link = self.tool_frames[0]
        self.cspace_joint_names = list(self.ik_solver.joint_names)
        retract = dict(zip(space["joint_names"], space["default_joint_position"], strict=True))
        self.cspace_retract_config = np.array([retract.get(n, 0.) for n in self.cspace_joint_names], np.float32)
        self._active_to_cspace_idx = [self.cspace_joint_names.index(n) for n in self.active_joints_name]

        default = self.ik_solver.default_joint_state.clone().unsqueeze(0)
        state = JointState.from_position(default.position, joint_names=self.cspace_joint_names)
        poses = self.ik_solver.compute_kinematics(state).tool_poses
        goal = GoalToolPose.from_poses(poses.to_dict(), ordered_tool_frames=self.tool_frames, num_goalset=1)
        self.ik_solver.solve_pose(goal_tool_poses=goal, current_state=state, return_seeds=1)

    def build_solver(self, seeds):
        from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
        return InverseKinematics(InverseKinematicsCfg.create(
            robot=self.robot_cfg, scene_model=self.scene_model, device_cfg=self.device_cfg,
            num_seeds=seeds, seed_solver_num_seeds=seeds,
            position_tolerance=.001, orientation_tolerance=.02, self_collision_check=True,
            use_cuda_graph=self.use_cuda_graph, max_batch_size=1, multi_env=False, max_goalset=1,
        ))

    def _build_cspace_joint_values(self, current):
        result = self.cspace_retract_config.copy()
        result[self._active_to_cspace_idx] = np.asarray(current, np.float32).reshape(-1)
        return result

    @staticmethod
    def _trans_from_world_to_base(base, target):
        from transforms3d.quaternions import mat2quat, quat2mat
        rotation = quat2mat(base[3:]).T
        return rotation @ (target[:3] - base[:3]), mat2quat(rotation @ quat2mat(target[3:]))


class Curobo:
    def __init__(self, planner):
        self.planner = planner
        self.lock = RLock()
        self.extra = None
        self._probe_costs = None

    def _activate_device(self):
        import torch
        torch.cuda.set_device(self.planner.device_cfg.device)

    @contextmanager
    def session(self):
        with self.lock:
            self._activate_device()
            previous, self._probe_costs = self._probe_costs, {}
            try:
                yield self
            finally:
                self._probe_costs = previous
                if previous is not None:
                    previous.clear()

    def _solver(self, seeds):
        if seeds == 32:
            return self.planner.ik_solver
        if seeds != 128:
            raise ValueError("Only the native 32 and fallback 128 seed budgets are supported")
        if self.extra is None:
            self.extra = self.planner.build_solver(128)
        return self.extra

    def _solve_inputs(self, native_pose, current, robot_origin):
        import torch
        from curobo.types import GoalToolPose, JointState, Pose

        p = self.planner
        target = calculate_target_pose(robot_origin, p.robot_origin_pose, list(native_pose))
        position, orientation = p._trans_from_world_to_base(
            np.asarray(p.robot_origin_pose, np.float32), np.asarray(target, np.float32),
        )
        # All three native inputs are float32 on the same device.
        values = np.concatenate((position + p.frame_bias, orientation, p._build_cspace_joint_values(current)))
        values = torch.as_tensor(values, dtype=torch.float32, device=p.device_cfg.device)[None, :]
        goal = GoalToolPose.from_poses(
            {p.ee_link: Pose(position=values[:, :3], quaternion=values[:, 3:7])},
            ordered_tool_frames=p.tool_frames, num_goalset=1,
        )
        return goal, JointState.from_position(values[:, 7:], joint_names=p.cspace_joint_names)

    def _candidates(self, top1, ranked, budget, solver):
        import torch

        js = ranked.js_solution
        names = tuple(js.joint_names)
        indices = _joint_indices(names, tuple(self.planner.active_joints_name))

        # Seed indices (at most 127) and flags are exactly representable alongside
        # the floating-point joints and errors. Copy both rankings at once.
        blocks = []
        for result in (top1, ranked):
            blocks.append(torch.cat((
                result.js_solution.position.reshape(-1, len(names)),
                result.success.reshape(-1, 1),
                result.feasible.reshape(-1, 1),
                result.debug_info["seed_idx"].reshape(-1, 1),
                result.position_error.reshape(-1, 1),
                result.rotation_error.reshape(-1, 1),
            ), dim=1))
        rows = _array(torch.cat(blocks, dim=0))
        joints = rows[:, indices]
        unique = {}
        for i, (q, (ok, valid, seed, pe, re)) in enumerate(zip(joints, rows[:, len(names):])):
            seed = int(seed)
            if seed not in unique:
                source = "top1:0" if i == 0 else f"rank:{i - 1}"
                unique[seed] = Candidate(
                    q.copy(), bool(ok), bool(valid), f"{budget}/{source}", seed, float(pe), float(re),
                    bool(pe < solver.config.position_tolerance and re < solver.config.orientation_tolerance),
                )
        return list(unique.values())

    def solve(self, native_pose, current, robot_origin, *, seeds=32):
        """Capture top1 and all candidates from the same optimizer invocation."""
        if self._probe_costs is not None:
            self._probe_costs.clear()
        solver = self._solver(seeds)
        original = solver._get_result
        previous_override = solver.__dict__.get("_get_result")
        top1 = None

        def capture(opt, metrics, num_seeds, return_seeds):
            # top-k ties need not preserve the native k=1 winner when k grows.
            nonlocal top1
            top1 = original(opt, metrics, num_seeds, 1)
            return original(opt, metrics, num_seeds, return_seeds)

        solver._get_result = capture
        try:
            goal, state = self._solve_inputs(native_pose, current, robot_origin)
            result = solver.solve_pose(
                goal_tool_poses=goal, current_state=state, return_seeds=seeds,
            )
        finally:
            # Restore even on CUDA/solver exceptions; never leave a room's hook installed.
            if previous_override is None:
                del solver._get_result
            else:
                solver._get_result = previous_override
        return self._candidates(top1, result, seeds, solver)

    def _constraint_chunks(self, joints):
        import torch
        rows = np.atleast_2d(np.asarray(joints, np.float32))
        p = self.planner
        count = len(rows)
        if not count:
            return
        padding = (-count) % _CONSTRAINT_BATCH
        if count == 1:
            full = np.repeat(np.asarray(p._build_cspace_joint_values(rows[0]))[None, :], _CONSTRAINT_BATCH, axis=0)
        elif hasattr(p, "_active_to_cspace_idx") and rows.shape[1] == len(p.active_joints_name):
            full = np.tile(p.cspace_retract_config, (count + padding, 1))
            full[:count, p._active_to_cspace_idx] = rows
        else:
            full = np.stack([p._build_cspace_joint_values(q) for q in rows])
            full = np.concatenate([full, np.repeat(full[-1:], padding, axis=0)])
        full[count:] = full[count - 1]
        actions = torch.as_tensor(full, device=p.device_cfg.device, dtype=torch.float32)[:, None, :]
        rollout = p.ik_solver.metrics_rollout
        for offset in range(0, count, _CONSTRAINT_BATCH):
            metrics = rollout.compute_metrics_from_action(actions[offset:offset + _CONSTRAINT_BATCH])
            yield min(count - offset, _CONSTRAINT_BATCH), metrics.costs_and_constraints

    def connection_feasibility(self, connections):
        """Check several fixed-q paths in one upload and one feasibility readback."""
        import torch

        lengths = [len(path) for path in connections]
        rows = np.concatenate(connections)
        masks = []
        for count, native in self._constraint_chunks(rows):
            ok = native.get_feasible(include_all_hybrid=False, sum_horizon=True)
            if isinstance(ok, bool):
                mask = torch.full((count,), ok, dtype=torch.bool, device=self.planner.device_cfg.device)
            else:
                # all() materializes the mask before another replay can reuse the rollout buffers.
                mask = ok.reshape(_CONSTRAINT_BATCH, -1).all(dim=1)[:count]
            masks.append(mask)
        valid = _array(torch.cat(masks) if len(masks) > 1 else masks[0])
        return [bool(path.all()) for path in np.split(valid, np.cumsum(lengths)[:-1])]

    def constraints(self, joints):
        """Check exact fixed q, without IK optimization, using native constraints.

        Call after solve(32) in the same session. Pad chunks to the existing
        32-seed rollout shape so validation neither grows CUDA graphs nor builds
        a second collision model. Tool convergence is deliberately not used.
        """
        feasible, costs = [], []
        for count, native in self._constraint_chunks(joints):
            ok = native.get_feasible(include_all_hybrid=False, sum_horizon=True)
            valid = (np.full(_CONSTRAINT_BATCH, ok, dtype=bool) if isinstance(ok, bool)
                     else _array(ok).reshape(_CONSTRAINT_BATCH, -1).all(axis=1))
            feasible.extend(valid[:count].tolist())
            values = [_array(v).reshape(_CONSTRAINT_BATCH, -1).sum(axis=1) for v in native.constraints.values]
            cost = np.stack(values, axis=1) if values else np.zeros((_CONSTRAINT_BATCH, 1))
            costs.extend(cost[:count].tolist())
        return np.asarray(feasible, bool), np.asarray(costs, float)

    def constraint_costs(self, joints):
        """Memoize optimizer probes at native precision, never final feasibility checks."""
        rows = np.atleast_2d(np.asarray(joints, np.float32))
        cache = self._probe_costs
        if cache is None:
            return self._read_constraint_costs(rows)
        if len(rows) == 1:
            key = rows[0].tobytes()
            cost = cache.get(key)
            if cost is None:
                cost = self._read_constraint_costs(rows)[0].copy()
                if len(cache) >= 1024:
                    cache.clear()
                cache[key] = cost
            return cost[None, :].copy()
        keys = [row.tobytes() for row in rows]
        missing = {key: row for key, row in zip(keys, rows) if key not in cache}
        if missing:
            values = self._read_constraint_costs(np.asarray(list(missing.values())))
            cache.update(zip(missing, values))
        result = np.stack([cache[key] for key in keys])
        if len(cache) > 1024:
            cache.clear()
        return result

    def _read_constraint_costs(self, joints):
        import torch

        chunks = []
        for count, native in self._constraint_chunks(joints):
            values = [v.reshape(_CONSTRAINT_BATCH, -1) for v in native.constraints.values]
            if not values:
                chunks.append(np.zeros((count, 1)))
                continue
            first = values[0]
            # Flattening a strided row could change NumPy's reduction order.
            if all(hasattr(v, "is_contiguous") and v.is_contiguous() and v.dtype == first.dtype and v.device == first.device
                   for v in values):
                packed = _array(torch.cat([v.flatten() for v in values]))
                offset = 0
                sums = []
                for value in values:
                    end = offset + value.numel()
                    sums.append(packed[offset:end].reshape(value.shape).sum(axis=1))
                    offset = end
            else:
                sums = [_array(v).sum(axis=1) for v in values]
            chunks.append(np.stack(sums, axis=1)[:count])
        return np.concatenate(chunks).astype(float, copy=False)


def gpu_solver(assets):
    import torch
    import curobo.runtime

    if not torch.cuda.is_available():
        raise RuntimeError("TwinRUA simulation requires CUDA for cuRobo v2 IK")
    curobo.runtime.cuda_graph_reset = True
    return Curobo(X5CuroboPlanner(assets))
