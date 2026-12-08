"""Compile episode-generated world-space waypoints into joint controls for Isaac."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from XPolicyLab.policy.Opencc_Agent.controller.collision import RobotGeometry
from XPolicyLab.policy.Opencc_Agent.controller.joint_limits import JointLimits
from XPolicyLab.policy.Opencc_Agent.controller.robot_geometry import GRASP_POINT_OFFSET_M

from .frame_action import PICK_LIMIT, SEGMENT_LIMIT, validate_nodes

# Residual weight on orientation error, in "metres of equivalent position error"
# per radian. 0.09 (the original) left ~1.6e-3 rad of wrist error after
# convergence; 0.3 cuts that to ~1.5e-4 rad with identical iteration counts and
# no loss of position accuracy (measured over 100 random poses at 5/15/25 cm
# displacement). Orientation matters for blade-like inserts, so take the
# accuracy that costs nothing.
ROTATION_WEIGHT = 0.3
POSITION_TOL_M = 0.002
CONTACT_ANGLE_TOL_RAD = np.deg2rad(0.6)
TRANSIT_ANGLE_TOL_RAD = np.deg2rad(2.0)


class _SelfCollision:
    """Check the link pairs and sphere margins from the public X5 motion configuration."""

    def __init__(self, geometry):
        self.geometry = geometry
        config_path = Path(__file__).resolve().parents[1] / "Opencc_Agent/controller/calibration/curobo.yml"
        cfg = yaml.safe_load(config_path.read_text())["robot_cfg"]["kinematics"]
        ignored = cfg["self_collision_ignore"]
        self.groups = []
        names, radii = [], []
        for name in cfg["collision_link_names"]:
            spheres = geometry.spheres[name]
            points = np.array([s["center"] for s in spheres])
            self.groups.append((name, points))
            names.extend([name] * len(points))
            radii.extend(s["radius"] + cfg["self_collision_buffer"][name] for s in spheres)
        i, j = np.triu_indices(len(names), 1)
        pairs = [(a, b) for a, b in zip(i, j) if
                 names[a] != names[b] and names[a] not in ignored.get(names[b], [])
                 and names[b] not in ignored.get(names[a], [])]
        self.first, self.second = np.asarray(pairs).T
        self.names = names
        radii = np.asarray(radii)
        self.contact = radii[self.first] + radii[self.second]

    def clearance(self, q):
        frames = self.geometry.frames(q)
        centers = np.concatenate([points @ frames[name][:3, :3].T + frames[name][:3, 3]
                                  for name, points in self.groups])
        distances = np.linalg.norm(centers[self.first] - centers[self.second], axis=1) - self.contact
        nearest = distances.argmin()
        return distances[nearest], (self.names[self.first[nearest]], self.names[self.second[nearest]])

    def blocking_pair(self, start, end):
        # A measured start can touch a sphere envelope. Allow moves that back out
        # of that contact, without accepting a deeper sweep or a colliding goal.
        distance, _ = self.clearance(start)
        floor = min(0., distance) - 1e-5
        segments = max(1, int(np.ceil(np.max(np.abs(end - start)) / 0.12)))
        for f in np.linspace(0., 1., segments + 1)[1:]:
            distance, links = self.clearance(start + f * (end - start))
            if distance < floor or (f == 1. and distance < -1e-5):
                return links
        return None


@lru_cache(maxsize=1)
def _robot():
    geometry = RobotGeometry()
    limits = JointLimits.from_urdf([f"joint{i}" for i in range(1, 7)])
    return geometry, limits, _SelfCollision(geometry)


class _PoseResidual:
    """X5 tool-point residual and geometric Jacobian in the observed base frame."""

    def __init__(self, geometry, base, desired, xyz, q0, rotation_weight=None):
        self.geometry, self.base = geometry, base
        self.desired, self.xyz, self.q0 = desired, xyz, q0
        self.w_rot = ROTATION_WEIGHT if rotation_weight is None else float(rotation_weight)
        self.axes = [(child, axis) for _, kind, _, child, _, axis in geometry.joints
                     if kind == "revolute"]
        self.last_q = None

    def __call__(self, q):
        if self.last_q is None or not np.array_equal(q, self.last_q):
            self.frames = self.geometry.frames(q)
            frame = self.base @ self.frames["link6"]
            self.tip = frame[:3, 3] + GRASP_POINT_OFFSET_M * frame[:3, 0]
            self.angle = Rotation.from_matrix(self.desired.T @ frame[:3, :3]).as_rotvec()
            self.last_q = q.copy()
        return np.r_[self.tip - self.xyz, self.w_rot * self.angle, .002 * (q - self.q0)]

    def jacobian(self, q):
        self(q)
        frames = [self.base @ self.frames[link] for link, _ in self.axes]
        axes = np.array([frame[:3, :3] @ axis for frame, (_, axis) in zip(frames, self.axes)])
        positions = np.array([frame[:3, 3] for frame in frames])
        linear = np.cross(axes, self.tip - positions).T
        # Differential of log(R_desired.T @ R) for a spatial angular velocity.
        # This is J_l^{-1}(phi) (the left Jacobian inverse of SO(3)); verified
        # against central finite differences of the residual to ~1e-11 on the
        # real X5. The right-Jacobian formulation is equally exact but gave no
        # measurable convergence change, so the seed/branch sweep is untouched.
        x, y, z = self.angle
        skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
        theta = np.linalg.norm(self.angle)
        coeff = (1. / 12. if theta < 1e-4 else
                 (1. - .5 * theta / np.tan(.5 * theta)) / theta**2)
        inverse_left = np.eye(3) - .5 * skew + coeff * skew @ skew
        angular = inverse_left @ self.desired.T @ axes.T
        return np.vstack([linear, self.w_rot * angular, .002 * np.eye(len(q))])


def _solve_pose(objective, q0, limits, collision):
    lower, upper = limits.bounds.T
    # Try the measured configuration first, then unfolded elbow/wrist branches.
    # A folded wrist can meet the Cartesian equations while intersecting link3.
    neutral = np.array([q0[0], 1.5, 1.5, -1.0, 0.0, q0[-1]])
    seeds = [q0, neutral, np.array([*neutral[:5], 0.0]),
             np.array([*neutral[:5], np.pi / 2]), np.array([*neutral[:5], -np.pi / 2]),
             neutral * [1, 1, -1, -1, 1, 1], np.zeros(6)]
    best, best_cost, blocking = None, np.inf, None
    seen = set()
    for guess in seeds:
        seed = np.clip(guess, lower, upper)
        key = tuple(np.round(seed, 6))
        if key in seen:
            continue
        seen.add(key)
        # Tiny reported angles near home must not collapse TRF's trust radius.
        sol = least_squares(lambda delta: objective(seed + delta), np.zeros_like(seed),
                            jac=(lambda delta: objective.jacobian(seed + delta))
                            if hasattr(objective, "jacobian") else "2-point",
                            bounds=(lower - seed, upper - seed), max_nfev=70)
        q = limits.nearest(seed + sol.x, q0)
        err = objective(q)
        blocking = collision.blocking_pair(q0, q)
        if blocking:
            continue
        cost = np.linalg.norm(err)
        if cost < best_cost:
            best, best_cost = q, cost
        if np.linalg.norm(err[:3]) < .002 and np.linalg.norm(err[3:6]) < .002:
            break
    if best is None:
        raise ValueError(f"IK sweep intersects {blocking}; try the opposite jaw yaw (yaw + pi) "
                         "or add a clear intermediate waypoint")
    return best


def _solve_waypoint(geometry, base, desired, xyz, q0, limits, collision, *, transit=False):
    """Keep the strict wrist solution unless an explicit transit needs position recovery."""
    strict = _PoseResidual(geometry, base, desired, xyz, q0)
    target = _solve_pose(strict, q0, limits, collision)
    position_error = float(np.linalg.norm(strict(target)[:3]))
    angle_error = float(np.linalg.norm(strict.angle))
    angle_limit = TRANSIT_ANGLE_TOL_RAD if transit else CONTACT_ANGLE_TOL_RAD

    if transit and position_error > POSITION_TOL_M:
        # Re-solve only the free-space waypoint. Contact always uses the
        # original wrist weighting and its own angular bound.
        relaxed = _PoseResidual(geometry, base, desired, xyz, q0, rotation_weight=0.09)
        target = _solve_pose(relaxed, q0, limits, collision)
        position_error = float(np.linalg.norm(relaxed(target)[:3]))
        angle_error = float(np.linalg.norm(relaxed.angle))

    if position_error > POSITION_TOL_M or angle_error > angle_limit:
        raise ValueError(
            f"IK limits exceeded: position {position_error * 1000:.2f} mm "
            f"(limit {POSITION_TOL_M * 1000:.1f} mm), wrist {np.rad2deg(angle_error):.2f} deg "
            f"(limit {np.rad2deg(angle_limit):.1f} deg). Replan the waypoint."
        )
    return target


def tool_rotation(yaw=0.0, tilt=0.0):
    """World orientation with a downward tool and a horizontal closing axis at yaw."""
    desired = np.column_stack(([0, 0, -1], [np.cos(yaw), np.sin(yaw), 0], [np.sin(yaw), -np.cos(yaw), 0]))
    if tilt:
        desired = Rotation.from_rotvec(tilt * desired[:, 1]).as_matrix() @ desired
    return desired


def _compile_line_node(geometry, limits, collision, base, state, arm, target_node, steps):
    """Cartesian straight-line segment for one node, ending at ``target_node['xyz']``.

    Starts from the *current* joint state (``state``), so consecutive line nodes
    chain naturally: the caller's ``state`` is updated in place. Orientation
    defaults to the tool-down pose and can be set with yaw and tilt.
    """
    from .vauto_cartesian import compile_cartesian

    joints, jaw = arm + "_arm_joint_state", arm + "_ee_joint_state"
    q0 = state[joints]
    # Current tip pose in the observed base frame.
    frame = base @ geometry.frames(q0)["link6"]
    start_xyz = frame[:3, 3] + GRASP_POINT_OFFSET_M * frame[:3, 0]
    start_rot = frame[:3, :3].copy()

    target_rot = tool_rotation(target_node.get("yaw", 0), target_node.get("tilt", 0))
    target_xyz = np.asarray(target_node["xyz"], dtype=float)

    jaw0 = float(state[jaw][0]) if jaw in state else 0.0
    jaw_target = float(np.clip(target_node.get("grip", jaw0), 0.0, 1.0))

    setpoints = compile_cartesian((start_xyz, start_rot), (target_xyz, target_rot),
                                 steps, vmax=0.03)
    out, q = [], q0
    for i, (xyz, rot) in enumerate(setpoints):
        q = _solve_waypoint(geometry, base, rot, xyz, q, limits, collision)
        f = (i + 1) / len(setpoints)
        state[joints] = q
        state[jaw] = np.array([jaw0 + (jaw_target - jaw0) * f])
        out.append({k: v.tolist() for k, v in state.items()})
    return out


def compile_graph(graph, obs):
    if graph["step"] != obs["step"]:
        raise ValueError("Stale motion graph")
    validate_nodes(graph["nodes"], PICK_LIMIT if graph.get("operation") == "pick" else SEGMENT_LIMIT)
    geometry, limits, collision = _robot()
    state = {k: np.asarray(v, dtype=float) for k, v in obs["state"].items()}
    bases = {}
    for arm in ("left", "right"):
        pose = obs["observed_ee_poses_xyz_wxyz"][arm + "_ee_pose"]
        world = np.eye(4)
        world[:3, 3] = pose[:3]
        world[:3, :3] = Rotation.from_quat(pose[3:], scalar_first=True).as_matrix()
        bases[arm] = world @ np.linalg.inv(geometry.frames(state[arm + "_arm_joint_state"])["link6"])
    steps = []
    for node in graph["nodes"]:
        arm = node["arm"]
        if node.get("mode") == "line":
            steps.extend(_compile_line_node(geometry, limits, collision, bases[arm], state, arm, node, node["steps"]))
            continue

        joints, jaw = arm + "_arm_joint_state", arm + "_ee_joint_state"
        q0, grip0 = state[joints], state[jaw]
        target = q0
        if "xyz" in node:
            xyz = np.asarray(node["xyz"], dtype=float)
            desired = tool_rotation(node.get("yaw", 0), node.get("tilt", 0))
            transit = node.get("mode") == "transit"
            if transit and "grip" in node and not np.isclose(node["grip"], grip0[0], atol=1e-6):
                raise ValueError("A transit waypoint must preserve the current gripper command")
            target = _solve_waypoint(geometry, bases[arm], desired, xyz, q0, limits, collision, transit=transit)
        elif "q" in node:
            target = limits.validate(node["q"])
            blocking = collision.blocking_pair(q0, target)
            if blocking:
                raise ValueError(f"Joint sweep intersects {blocking}")
        grip = np.array([node.get("grip", grip0[0])])
        count = node["steps"]
        for index in range(1, count + 1):
            fraction = index / count
            blend = fraction * fraction * (3 - 2 * fraction)
            state[joints] = q0 + (target - q0) * blend
            state[jaw] = grip0 + (grip - grip0) * blend
            steps.append({key: value.tolist() for key, value in state.items()})
    return {"steps": steps}
