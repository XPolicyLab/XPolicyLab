"""Run cuRobo against named robot joints and explicit observed geometry."""

from collections import defaultdict
from copy import deepcopy
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import traceback
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation
import torch
from curobo.collision_checking import RobotCollisionChecker, RobotCollisionCheckerCfg
from curobo.kinematics import KinematicsCfg
from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo.robot_builder import RobotBuilder
from curobo.scene import Scene
from curobo.types import DeviceCfg, GoalToolPose, JointState, Pose
from adapter.common.curobo_geometry import (
    MAX_OBSTACLES, PAYLOAD_SPHERES, inside, observed_boxes, occupancy_report, outside_contact, payload_geometry,
    region_pose, solid_box,
)


DUMMY_CUBOID = {'dims': [0.01, 0.01, 0.01], 'pose': [10., 10., 10., 1., 0., 0., 0.]}


def scene_model(boxes: list[dict]) -> dict:
    return {'cuboid': {f'occupied_{index}': box for index, box in enumerate(boxes)} or {'unused': DUMMY_CUBOID}}


def _hardware(description, device):
    path = Path(description['path'])
    urdf = ET.parse(path).getroot()
    bindings = description.get('tcp_bindings') or {'arm': description}
    links = {node.attrib['name']: node for node in urdf.findall('link')}
    parents = {}
    for joint in urdf.findall('joint'):
        parent, child = joint.find('parent'), joint.find('child')
        if parent is None or child is None:
            raise ValueError(f"cuRobo model joint {joint.get('name')} must name a parent and a child link")
        parents[child.attrib['link']] = parent.attrib['link'], joint
    (base,) = set(links) - parents.keys()
    spheres = deepcopy(description.get('collision_spheres', {}))
    missing = {name for name, link in links.items() if link.find('collision') is not None} - spheres.keys()
    if missing:
        # The builder enumerates visual links even when asked to fit collision
        # meshes. Present only the robot's authored colliders to the builder.
        fit_tree = deepcopy(urdf)
        for link in fit_tree.findall('link'):
            for visual in link.findall('visual'):
                link.remove(visual)
            if link.attrib['name'] in missing:
                for collider in link.findall('collision'):
                    visual = deepcopy(collider)
                    visual.tag = 'visual'
                    link.append(visual)
        fit_path = path.with_name(f'{path.stem}_collision_fit.urdf')
        ET.ElementTree(fit_tree).write(fit_path)
        builder = RobotBuilder(str(fit_path), str(path.parent), device_cfg=device,
                               tool_frames=[binding['tcp_body'] for binding in bindings.values()])
        generated = builder.fit_collision_spheres(use_collision_mesh=True, iterations=60)
        spheres.update({name: values for name, values in generated.items() if name in missing and values})
        if missing - spheres.keys():
            raise ValueError(f'cuRobo is missing robot collision geometry for {sorted(missing - spheres.keys())}')
    if not spheres:
        raise ValueError('cuRobo robot description has no collision shapes')
    absent = set(spheres) - links.keys()
    if absent:
        raise ValueError(f'cuRobo sphere calibration names missing links {sorted(absent)}')

    arm_names = set().union(*(set(binding['arm_joints']) for binding in bindings.values()))
    moving = set()
    fingers = {}
    for name in links:
        joints = set()
        child = name
        while child in parents:
            child, joint = parents[child]
            joints.add(joint.attrib['name'])
        if joints & arm_names:
            moving.add(name)
        for hand, binding in bindings.items():
            if joints.intersection(binding.get('finger_joints', ())):
                fingers[name] = hand

    ignores = defaultdict(set)
    for left, right in description.get('disabled_collision_pairs', []):
        ignores[left].add(right)
    for left, right in description.get('self_collision_ignore', {}).items():
        ignores[left].update(right)
    # Direct neighbors or links fixed rigidly together cannot be separated as
    # independent mechanisms. Never exempt a pair across the two moving arms.
    cluster = {name: name for name in links}
    for name in links:
        node = name
        while node in parents and parents[node][1].attrib['type'] == 'fixed':
            node = parents[node][0]
        cluster[name] = node
        if name in parents:
            ignores[name].add(parents[name][0])
    for name in spheres:
        parent = parents.get(cluster[name])
        adjacent = cluster[parent[0]] if parent is not None else None
        for other in spheres:
            if (cluster[name] == cluster[other]
                    or adjacent == cluster[other]
                    or (name not in moving and other not in moving)):
                ignores[name].add(other)
            if name in fingers and fingers.get(other) == fingers[name]:
                ignores[name].add(other)

    extra = {}
    payload_links = {hand: f'disproof_rua_load_{hand}' for hand in bindings}
    for hand, payload in payload_links.items():
        binding = bindings[hand]
        extra[payload] = {'parent_link_name': binding['tcp_body'], 'link_name': payload,
                          'fixed_transform': [*binding['tcp_position'],
                                              *np.roll(binding['tcp_quaternion'], 1)],
                          'joint_type': 'FIXED', 'joint_name': f'{payload}_fixed'}
        spheres[payload] = [{'center': [0., 0., 0.], 'radius': -10.}] * PAYLOAD_SPHERES
        # A modeled load is attached to the fingers that hold it. No palm,
        # opposing-hand or forearm contact is exempted.
        ignores[payload].update(name for name, owner in fingers.items() if owner == hand)
        moving.add(payload)
        fingers[payload] = hand
    # Several public simulation URDFs use placeholder velocities such as
    # 1000 rad/s. Limit only those values when timing a native joint path.
    planning_model = path.with_name(f'{path.stem}_curobo.urdf')
    for joint in urdf.findall('joint'):
        limit = joint.find('limit')
        if joint.attrib['name'] in arm_names and limit is not None:
            velocity = float(limit.get('velocity', '1000'))
            if velocity > 10.:
                limit.set('velocity', '2.5' if joint.get('type') != 'prismatic' else '0.25')
    ET.ElementTree(urdf).write(planning_model)
    config = {'format_version': 2.0, 'base_link': base, 'tool_frames': [*links, *payload_links.values()],
              'urdf_path': str(planning_model), 'asset_root_path': str(path.parent),
              'collision_link_names': list(spheres), 'collision_spheres': spheres,
              'self_collision_ignore': {key: sorted(values) for key, values in ignores.items()},
              'self_collision_buffer': description.get('self_collision_buffer', {}),
              'extra_links': extra}
    return config, moving, fingers, payload_links


class CuRobo:
    def __init__(self, description: dict, device: str, frequency: float):
        if not torch.cuda.is_available():
            raise RuntimeError('cuRobo motion requires an available NVIDIA GPU')
        if not (frequency > 0 and np.isfinite(frequency)):
            raise ValueError('cuRobo control frequency must be positive')
        torch.cuda.set_device(torch.device(device))
        torch.manual_seed(23)
        np.random.seed(23)
        self.device = DeviceCfg(device=torch.device(device), dtype=torch.float32)
        self.dt = 1. / frequency
        self.bindings = description.get('tcp_bindings') or {'arm': description}
        self.selected = next((name for name, binding in self.bindings.items()
                              if binding['tcp_body'] == description['tcp_body']), next(iter(self.bindings)))
        self.config, self.moving, self.contact_links, self.payload_links = _hardware(description, self.device)
        self.checker = RobotCollisionChecker(RobotCollisionCheckerCfg.load_from_config(
            {'kinematics': self.config}, scene_model=scene_model([]),
            n_cuboids=MAX_OBSTACLES + 128, device_cfg=self.device, collision_activation_distance=0.))
        kinematics = self.checker.kinematics
        self.joint_names = list(kinematics.joint_names)
        limits = kinematics.get_joint_limits()
        self.lower, self.upper = limits.position.detach().cpu().numpy()
        slow, fast = limits.velocity.detach().cpu().numpy()
        self.joint_speed = np.minimum(-slow, fast)
        params = kinematics.config.kinematics_config
        self.sphere_indices = {name: params.get_sphere_index_from_link_name(name).long()
                               for name in self.config['collision_link_names']}
        self.planners = {}

    def tensor(self, value):
        return torch.as_tensor(value, device=self.device.device, dtype=self.device.dtype)

    def values(self, state: dict) -> np.ndarray:
        names = set(self.joint_names)
        if missing := names - state.keys():
            raise ValueError(f'Robot state is missing calibrated joint values: {sorted(missing)}')
        positions = np.asarray([state[name] for name in self.joint_names], float)
        if not np.isfinite(positions).all():
            raise ValueError('Robot state has nonfinite joint positions')
        # Servo overshoot at a mechanical stop is common. Treat a larger
        # mismatch as a bad calibration rather than planning from a false start.
        if np.any(positions < self.lower - .01) or np.any(positions > self.upper + .01):
            raise ValueError('Measured joints are outside the cuRobo model limits')
        return np.clip(positions, self.lower, self.upper)

    def fk(self, values: np.ndarray, links: list[str]) -> dict:
        return self.fk_samples(values[None], links)[0]

    def fk_samples(self, values: np.ndarray, links: list[str]) -> list[dict]:
        kinematics = self.checker.kinematics
        unknown = set(links) - set(kinematics.tool_frames)
        if unknown:
            raise ValueError(f'Uncalibrated cuRobo links: {sorted(unknown)}')
        result = kinematics.get_link_poses(self.tensor(values), links)
        positions = result.position.detach().cpu().numpy()
        quaternions = np.roll(result.quaternion.detach().cpu().numpy(), -1, axis=-1)
        return [{name: {'position': position.tolist(), 'quaternion': quat.tolist()}
                 for name, position, quat in zip(links, sample_positions, sample_quaternions, strict=True)}
                for sample_positions, sample_quaternions in zip(positions, quaternions, strict=True)]

    def tcp(self, values: np.ndarray, hand: str) -> tuple[np.ndarray, Rotation]:
        binding = self.bindings[hand]
        name = binding['tcp_body']
        position, rotation = region_pose(self.fk(values, [name])[name])
        return position + rotation.apply(binding['tcp_position']), rotation * Rotation.from_quat(binding['tcp_quaternion'])

    def robot_spheres(self, start: np.ndarray) -> np.ndarray:
        state = self.checker.get_kinematics(self.tensor(start)[None, None])
        return state.robot_spheres[0, 0].cpu().numpy()

    def points(self, spheres: np.ndarray, request: dict) -> np.ndarray:
        if isinstance(request.get('observed_points'), np.ndarray):
            return request['observed_points']
        points = np.asarray(request.get('points', ()), float).reshape(-1, 3)
        if not np.isfinite(points).all():
            raise ValueError('Observed obstacles must use finite world coordinates')
        if not len(points):
            return points
        # Camera geometry can see the robot. Remove only the area supported by
        # its current collision spheres and report that clearance as unobserved.
        tree = KDTree(points)
        keep = np.ones(len(points), bool)
        for x, y, z, radius in spheres:
            if radius > 0:
                keep[tree.query_ball_point([x, y, z], radius + .003)] = False
        for scene in request.get('execution_scenes', {}).values():
            if scene.get('carried') is not None:
                keep &= ~inside(points, scene['carried'])
        return points[keep]

    @contextmanager
    def attach_loads(self, start, scenes, kinematics):
        params = kinematics.config.kinematics_config
        saved = []
        try:
            for hand, scene in scenes.items():
                if hand not in self.bindings:
                    raise ValueError(f'No collision binding for {hand!r}')
                if (load := scene.get('carried')) is None:
                    continue
                name = self.payload_links[hand]
                pose = self.fk(start, [name])[name]
                position, rotation = region_pose(pose)
                centres, radius = payload_geometry(load)
                local = rotation.inv().apply(centres - position)
                indices = params.get_sphere_index_from_link_name(name)
                saved.append((indices, params.link_spheres[0, indices].clone()))
                params.link_spheres[0, indices] = self.tensor(np.column_stack((local, np.full(len(local), radius))))
            yield
        finally:
            for indices, spheres in saved:
                params.link_spheres[0, indices] = spheres

    def _trajectory(self, path: list[dict], start: np.ndarray) -> np.ndarray:
        if not path or len(path) > 3000:
            raise ValueError('Supply 1..3000 native joint samples')
        names = set(path[0])
        if not names or names - set(self.joint_names) or any(set(sample) != names for sample in path):
            raise ValueError('Native joint samples must cover the same named joints')
        trajectory = np.broadcast_to(start, (len(path), len(start))).copy()
        for joint in names:
            trajectory[:, self.joint_names.index(joint)] = [sample[joint] for sample in path]
        if not np.isfinite(trajectory).all():
            raise ValueError('Joint trajectory contains nonfinite values')
        return trajectory

    def check(self, request, start):
        path = request['joint_path']
        trajectory = self._trajectory(path, start)
        invalid = np.flatnonzero(np.any((trajectory < self.lower - 1e-6) | (trajectory > self.upper + 1e-6), axis=1))
        if invalid.size:
            return {'status': 'collision', 'sample_index': int(invalid[0]), 'collision': {'kind': 'joint_limit'}}
        scenes = request.get('execution_scenes', {})
        unbound = request.get('unbound_effectors', ())
        if set(unbound) - self.bindings.keys():
            raise ValueError('Unknown effector in unbound execution geometry')
        start_spheres = self.robot_spheres(start)
        points = self.points(start_spheres, request)
        static = [solid_box(region) for region in request.get('obstacles', ())]
        voxels, cell = observed_boxes(points, near_robot=start_spheres)
        groups = defaultdict(list)
        for link in self.moving & self.sphere_indices.keys():
            hand = self.contact_links.get(link)
            contact = scenes.get(hand, {}).get('contact')
            groups[hand if contact is not None else None].append(self.sphere_indices[link])
        scope = {'native_joint_samples_checked': True, 'continuous_path_certified': False,
                 'moving_robot_pairs_checked': True, 'hidden_surfaces': False,
                 'environment_checked': bool(len(points) or static),
                 'unbound_effectors': list(unbound),
                 **occupancy_report(voxels, cell),
                 'static_obstacles': len(static), 'body_representation': 'cuRobo link spheres'}
        with self.attach_loads(start, scenes, self.checker.kinematics):
            state = self.checker.get_kinematics(self.tensor(trajectory)[None])
            spheres = state.robot_spheres
            mask = self.checker.get_self_collision_distance(spheres) > 1e-5
            hit = self._first(mask)
            if hit is not None:
                return {'status': 'collision', 'sample_index': hit, 'collision': {'kind': 'self'}, 'scope': scope}
            for hand, indices in groups.items():
                owned = scenes.get(hand, {}).get('contact')
                # Filter raw observations so a permitted point cannot erase
                # another point that shares its cell but is outside the patch.
                boxes = static + (observed_boxes(outside_contact(points, owned), near_robot=start_spheres)[0]
                                  if owned else voxels)
                if not boxes:
                    continue
                self.checker.clear_scene_cache()
                self.checker.update_world(Scene.create(scene_model(boxes)))
                group_spheres = spheres.index_select(-2, torch.cat(indices))
                hit = self._first(self.checker.get_collision_constraint(group_spheres) > 1e-5)
                if hit is not None:
                    return {'status': 'collision', 'sample_index': hit,
                            'collision': {'kind': 'observed_environment', 'effector': hand}, 'scope': scope}
        return {'status': 'unknown' if unbound or not scope['environment_checked'] else 'clear',
                'samples': len(path), 'scope': scope}

    @staticmethod
    def _first(mask) -> int | None:
        samples = mask.reshape(1, mask.shape[1], -1).any(-1)[0].nonzero()
        return int(samples[0, 0].item()) if samples.numel() else None

    def _planner(self, hands, start) -> MotionPlanner:
        selected = {joint for hand in hands for joint in self.bindings[hand]['arm_joints']}
        locked = {name: float(value) for name, value in zip(self.joint_names, start) if name not in selected}
        config = deepcopy(self.config)
        config['tool_frames'] = list(dict.fromkeys(self.bindings[hand]['tcp_body'] for hand in hands))
        config['lock_joints'] = locked
        # Static mounting links can overlap their own supports. The final
        # check still includes them in robot-vs-robot checks.
        config['collision_link_names'] = [name for name in config['collision_link_names'] if name in self.moving]
        if hands in self.planners:
            planner, previous = self.planners[hands]
            if locked != previous:
                updated = KinematicsCfg.from_robot_yaml_file({'robot_cfg': {'kinematics': config}},
                                                              device_cfg=self.device)
                planner.kinematics.update_kinematics_config(updated.kinematics_config)
                self.planners[hands] = planner, locked
            return planner
        planner_config = MotionPlannerCfg.create(robot={'robot_cfg': {'kinematics': config}},
            scene_model=scene_model([]), collision_cache={'primitive': MAX_OBSTACLES + 128},
            num_ik_seeds=24, num_trajopt_seeds=4, device_cfg=self.device, use_cuda_graph=False,
            position_tolerance=.003, orientation_tolerance=.055, self_collision_check=True)
        planner_config.trajopt_solver_config.interpolation_dt = self.dt
        planner = MotionPlanner(planner_config)
        self.planners[hands] = planner, locked
        return planner

    def _direct_path(self, planner, goal, joint, start: np.ndarray, active: list[str]) -> dict:
        result = planner.ik_solver.solve_pose(goal, current_state=joint, return_seeds=4)
        success = result.success
        if success is None or not bool(success.any().item()):
            return {'status': 'not_found', 'stage': 'ik', 'reason': 'curobo_ik_not_found'}
        solutions = result.js_solution
        order = list(solutions.joint_names or active)
        positions = solutions.position.detach().cpu().numpy()
        if len(order) != positions.shape[-1] or set(active) - set(order):
            raise ValueError('cuRobo returned IK solutions with unrecognized joint columns')
        candidates = positions.reshape(-1, len(order))[success.detach().cpu().numpy().reshape(-1)]
        candidates = candidates[:, [order.index(name) for name in active]]
        indices = [self.joint_names.index(name) for name in active]
        first = start[indices]
        speeds = self.joint_speed[indices]
        if np.any(~np.isfinite(speeds)) or np.any(speeds <= 0.):
            return {'status': 'unknown', 'stage': 'trajectory', 'reason': 'curobo_speed_limits_unavailable'}
        in_bounds = np.isfinite(candidates).all(axis=1) & (candidates >= self.lower[indices]).all(axis=1)
        in_bounds &= (candidates <= self.upper[indices]).all(axis=1)
        if not in_bounds.any():
            return {'status': 'not_found', 'stage': 'ik', 'reason': 'curobo_ik_outside_joint_limits'}
        deltas = candidates[in_bounds] - first
        times = np.max(np.abs(deltas) / speeds, axis=1)
        best = int(np.argmin(times))
        steps = max(1, int(np.ceil(times[best] / self.dt)))
        path = [dict(zip(active, (first + delta * deltas[best]).tolist()))
                for delta in np.linspace(0., 1., steps + 1)[1:]]
        return {'status': 'found', 'trajectory': path}

    def plan(self, targets, request, start) -> dict:
        hands = tuple(sorted(targets))
        if not hands or set(hands) - self.bindings.keys():
            raise ValueError('Select existing cuRobo effectors')
        start_spheres = self.robot_spheres(start)
        points = self.points(start_spheres, request)
        # The optimizer may approach the named contact patch. The exact final
        # check still uses per-link permissions rather than dropping it globally.
        for hand in hands:
            contact = request.get('execution_scenes', {}).get(hand, {}).get('contact')
            if contact is not None:
                points = outside_contact(points, contact)
        voxels, cell = observed_boxes(points, near_robot=start_spheres)
        occupancy = occupancy_report(voxels, cell)
        static = [solid_box(region) for region in request.get('obstacles', ())]
        planner = self._planner(hands, start)
        planner.clear_scene_cache()
        planner.update_world(Scene.create(scene_model(voxels + static)))
        active = list(planner.joint_names)
        q_start = {joint: start[self.joint_names.index(joint)] for joint in active}
        joint = JointState.from_position(self.tensor(list(q_start.values()))[None], joint_names=active)
        tool_poses = {}
        for hand, desired in targets.items():
            binding = self.bindings[hand]
            tip, rotation = region_pose(desired)
            link_rotation = rotation * Rotation.from_quat(binding['tcp_quaternion']).inv()
            position = tip - link_rotation.apply(binding['tcp_position'])
            tool_poses[binding['tcp_body']] = Pose(position=self.tensor(position)[None],
                quaternion=self.tensor(np.roll(link_rotation.as_quat(), 1))[None])
        goal = GoalToolPose.from_poses(tool_poses, ordered_tool_frames=planner.tool_frames, num_goalset=1)
        with self.attach_loads(start, request.get('execution_scenes', {}), planner.kinematics):
            if request.get('direct', False):
                return {**self._direct_path(planner, goal, joint, start, active), 'dt': self.dt, **occupancy}
            response = planner.plan_pose(goal, joint, max_attempts=4, enable_graph_attempt=2)
        if response is None:
            # An empty result does not distinguish failed IK from absent graph seeds.
            return {'status': 'not_found', 'stage': 'planning', 'reason': 'curobo_no_trajectory_result',
                    'dt': self.dt, **occupancy}
        if not bool(response.success.any().item()):
            return {'status': 'not_found', 'stage': 'planning', 'reason': 'curobo_trajectory_optimization_failed',
                    'dt': self.dt, **occupancy}
        interpolation = response.get_interpolated_plan()
        samples = interpolation.position.detach().cpu().numpy()
        samples = samples.reshape(-1, samples.shape[-1])
        # Some cuRobo results restore locked joints. Use output names to
        # project onto the arm joints that the native controller will send.
        order = list(interpolation.joint_names or active)
        if len(order) != samples.shape[1] or set(active) - set(order):
            raise ValueError('cuRobo returned a trajectory with unrecognized joint columns')
        indices = [order.index(name) for name in active]
        path = [dict(zip(active, row)) for row in samples[:, indices].tolist()]
        return {'status': 'found', 'trajectory': path, 'dt': self.dt, **occupancy}

    def analyze(self, request: dict, start: np.ndarray) -> dict:
        hand = request.get('effector') or self.selected
        if hand not in self.bindings and len(self.bindings) == 1:
            hand = self.selected
        observed_start = start.copy()
        active = request.get('gripper_joints') or {}
        for name, position in active.items():
            start[self.joint_names.index(name)] = float(position)
        observed_tcp = request.get('tcp_by_effector', {}).get(hand, request.get('tcp'))
        if observed_tcp is not None:
            location, orientation = self.tcp(start, hand)
            measured, rotation = region_pose(observed_tcp)
            position_error = float(np.linalg.norm(measured - location))
            rotation_error = float((rotation.inv() * orientation).magnitude())
            if position_error > .012 or rotation_error > .12:
                return {'status': 'unknown', 'stage': 'state_validation', 'reason': 'curobo_calibration_mismatch',
                        'position_error_m': position_error, 'rotation_error_rad': rotation_error}
        scenes = {hand: {key: request.get(key) for key in ('carried', 'contact')}}
        request = {**request, 'execution_scenes': scenes}
        request['observed_points'] = self.points(self.robot_spheres(observed_start), request)
        stages = []
        for waypoint_index, target in enumerate(request['targets']):
            plan = self.plan({hand: target}, request, start)
            if plan['status'] != 'found':
                return {'status': plan['status'], 'stage': plan['stage'], 'reason': plan['reason'],
                        'waypoint_index': waypoint_index, 'stages': stages}
            path = plan['trajectory']
            checked = self.check({**request, 'joint_path': path}, start)
            stages.append(checked)
            if checked['status'] == 'collision' or (request.get('direct') and checked['status'] != 'clear'):
                status = 'not_found' if checked['status'] == 'collision' else 'unknown'
                return {'status': status, 'stage': 'path_validation', 'reason': 'final_samples_rejected',
                        'waypoint_index': waypoint_index, 'stages': stages}
            next_start = self._trajectory(path, start)[-1]
            if (carried := scenes[hand]['carried']) is not None:
                previous, previous_rotation = self.tcp(start, hand)
                successor, successor_rotation = self.tcp(next_start, hand)
                change = successor_rotation * previous_rotation.inv()
                center, orientation = region_pose(carried['pose'])
                scenes[hand]['carried'] = {**carried, 'pose': {
                    'position': (successor + change.apply(center - previous)).tolist(),
                    'quaternion': (change * orientation).as_quat().tolist()}}
            start = next_start
        return {'status': 'found', 'stages': stages, 'sample_period_s': self.dt, 'libraries': {'curobo': True},
                'scope': 'CuRobo checked these candidate samples only. Actual commands need their own check.'}

    def run(self, request: dict) -> dict:
        if 'fk_samples' in request:
            values = np.stack([self.values(joints) for joints in request['fk_samples']])
            return {'poses': self.fk_samples(values, request['links'])}
        start = self.values(request['joints'])
        if 'fk' in request:
            return self.fk(start, request['fk'])
        if 'joint_path' in request:
            return self.check(request, start)
        if 'plan' in request:
            return self.plan(request['plan'], request, start)
        return self.analyze(request, start)


def main() -> None:
    # Both Warp and native CUDA extensions can emit stdout. Reserve an owned
    # copy of the pipe for structured replies only.
    with os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1) as reply:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        model = None
        for line in sys.stdin:
            try:
                request = json.loads(line)
                if model is None:
                    model = CuRobo(request['initialize'], request['device'], request['frequency'])
                    result = {'ready': True}
                else:
                    result = model.run(request)
                reply.write(json.dumps(result, allow_nan=False) + '\n')
            except Exception as exc:
                traceback.print_exc()
                reply.write(json.dumps({'error': f'{type(exc).__name__}: {exc}'}) + '\n')


if __name__ == '__main__':
    main()
