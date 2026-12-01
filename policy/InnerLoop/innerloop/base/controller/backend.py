# Copyright 2026 Qoo Tech (Q0-Preview) and RPent-RSI contributors.
# Licensed under the Apache License, Version 2.0; see third_party/LICENSE.Q0-Preview.Apache-2.0.
# Derived from Q0-Preview XPolicyLab/policy/Q0_Preview/controller/backend.py.
# Changes: package paths; control-step limit from the evaluator; timed next_action and hold action;
# calibration fields and each arm's base position in the observation; IK rejections name target and base;
# the finger gap and possession measured from each wrist image (innerloop.base.gripper_gap); the table, the gap
# table and the platform block of the observation come from the robot body (innerloop.base.body); so do the arm model
# (description, joint names, reported link, finger links, grasp offset, fingertip reach) and the arms present: a
# one-arm body has no inter-arm clearance, shows its other arm as absent and refuses targets and gripper commands for
# it, and a binary gripper refuses a commanded width (refuse_unsupported); the scene the planner registered is kept
# (set_scene), and validate_scene refuses a configuration in which a moving arm or the thing it holds comes too
# close to a registered thing; arms that already stand inside the inter-arm margin may part
# (collision.required_clearance); a measured joint may sit up to STOP_SLACK_RAD past a bound.
"""Remote policy backend: standard observations and static robot geometry only."""
from __future__ import annotations
import copy
import threading
from pathlib import Path
from types import SimpleNamespace
from functools import lru_cache
from .collision import PAIR_CLEARANCE_M, RobotGeometry, pair_clearance, required_clearance
from . import scene_model
import numpy as np
from scipy.spatial.transform import Rotation
from ..protocol import ARMS
from .robot_geometry import (grasp_frame, flange_pose, matrix_to_quat_wxyz, jaw_gap_mm, POSE_FINGER_LINKS,
    TABLE_SURFACE_Z, TOOL_TABLE_GUARD_Z)
from .executor import Replan, Ended, StepBudgetExhausted, angle, execution_limits
from .. import gripper_gap
from .. import body as robot_body
from .joint_limits import STOP_SLACK_RAD, JointLimits


def array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


class Backend:
    def __init__(self, observation, max_control_steps, body=None):
        if type(max_control_steps) is not int or max_control_steps <= 0:
            raise ValueError('An explicit positive task control-step limit is required')
        #: The platform's constants (table, cameras, gripper scale, gap table): innerloop.base.body.
        self.body = body or robot_body.active()
        #: The arms present on this platform (both on RoboDojo and RoboTwin) and the arm model they share.
        self.arms = tuple(getattr(self.body, 'arms', ARMS))
        self.arm_model = self.body.arm
        #: How far the platform's joint position control trails a commanded motion (s); 0 on the ARX X5.
        self.tracking_lag_s = float(getattr(self.body, 'tracking_lag_s', 0.0) or 0.0)
        #: How far from its target an arm may end before its group counts as not arrived (5 mm on the ARX X5).
        self.arrival_tolerance_m = float(getattr(self.body, 'arrival_tolerance_m', 0.005) or 0.005)
        #: The gripper's own finger readings of the last few observations, per arm (platforms that send them).
        self.reading_source = getattr(self.body, 'gripper_reading', None)
        self._readings = {a: [] for a in self.arms}
        self._record_readings(observation)
        self.raw = observation
        self.observation_index = 0
        model = self.arm_model
        self.geometry = RobotGeometry(model.urdf, model.collision_spheres, model.joint_names, model.finger_joints)
        self.control_dt = 1./float(observation['additional_info']['frequency'])
        self.max_control_steps, self.steps = max_control_steps, 0
        self.actions_sent = 0
        self.step_phase = 'initial'
        self.on_step_acknowledged = lambda: None
        self.cmd_g = self.grippers()
        self.held_width_mm = {a: None for a in self.arms}
        #: Per arm, the finger gap measured when the hand closed on what it holds (None: nothing held since).
        self.grasp_gap_mm = {a: None for a in self.arms}
        self._gap_cache = None
        self._collision_ranges = None
        #: What the planner registered from its own measurements: obstacles on the table and the things in the hands.
        self.scene = scene_model.validate_scene(None)
        self._scene_start_cache = None
        self.collision_context = {}
        self.last_collision = None
        self.origin_poses = {a:self.pose(a) for a in self.arms}
        self.origin_ee_positions = {a:array(self.raw['state'][f'{a}_ee_pose'])[:3].copy() for a in self.arms}
        names = list(model.joint_names)
        for a, q in self.joints().items():
            if len(q) != len(names):
                raise ValueError(f'{a} arm reports {len(q)} joints; the arm model {model.name} has {len(names)}')
        self.joint_limits = {a:JointLimits.from_urdf(names, urdf=model.urdf) for a in self.arms}
        self.robots = {}
        # Infer base transforms from permitted joint/EEF observations and static FK.
        for a,q in self.joints().items():
            self.joint_limits[a].validate(q, STOP_SLACK_RAD)
            local = self.geometry.frames(q)[model.flange_link]
            measured = array(self.raw['state'][f'{a}_ee_pose'])
            world_r = Rotation.from_quat(measured[3:], scalar_first=True).as_matrix()
            base_r = world_r @ local[:3,:3].T
            base_p = measured[:3] - base_r @ local[:3,3]
            self.robots[a] = SimpleNamespace(entity_origin_pose=np.r_[base_p, matrix_to_quat_wxyz(base_r)])
        self.planners = {a:LazyPlanner(self,a) for a in self.arms}
        self.path_diagnostics = {}
        self._condition = threading.Condition()
        self._pending = None
        self._delivered = self._acknowledged = self._cancelled = False
        self._error = None

    def _record_readings(self, observation):
        if self.reading_source is None:
            return
        for a in self.arms:
            value = (observation.get('state') or {}).get(f'{a}_gripper_reading')
            if value is None:
                continue
            history = self._readings[a]
            history.append(float(array(value).reshape(-1)[0]))
            del history[:-max(1, int(self.reading_source.window))]

    def reading_gap_mm(self, arm):
        """The gap between the pads (mm) from the median of the last finger readings, or None without readings."""
        history = self._readings.get(arm) or []
        if self.reading_source is None or not history:
            return None
        return float(self.reading_source.to_gap_mm(float(np.median(history))))

    def joints(self):
        return {a:array(self.raw['state'][f'{a}_arm_joint_state']).astype(float).copy() for a in self.arms}

    def grippers(self):
        """RoboDojo's ee_joint_state is a command echo, never a measured opening (see measured_grippers)."""
        return {a:float(array(self.raw['state'][f'{a}_ee_joint_state']).reshape(-1)[0]) for a in self.arms}

    def gripper_commands(self):
        return dict(self.cmd_g)

    def pose(self, arm):
        return grasp_frame(array(self.raw['state'][f'{arm}_ee_pose']).astype(float))

    def sim_time(self):
        return self.steps*self.control_dt

    def remaining_steps(self):
        return max(0,self.max_control_steps-self.steps)

    def budget_state(self):
        return {'control_steps_used': self.steps,
                'control_steps_sent': self.actions_sent,
                'unacknowledged_actions': self.actions_sent-self.steps,
                'control_step_limit': self.max_control_steps,
                'control_steps_remaining': self.remaining_steps(),
                'control_time_remaining_s': self.remaining_steps()*self.control_dt,
                'control_step_limit_source': 'evaluator step limit (deploy.py)',
                'sim_time_s': self.sim_time(), 'control_dt_s': self.control_dt}

    def ended(self):
        return self._cancelled

    def step(self, q, g):
        with self._condition:
            if self._cancelled: raise Ended()
            if self.remaining_steps() == 0:
                raise StepBudgetExhausted('task_control_step_limit')
            if any(not np.isfinite(g[a]) or not 0 <= g[a] <= 1 for a in self.arms):
                raise ValueError('Invalid normalized gripper command')
            action = {}
            for a in self.arms:
                # A command may hold, or leave, a position the arm was carried to past a bound.
                self.joint_limits[a].validate(q[a], STOP_SLACK_RAD)
                action[f'{a}_arm_joint_state'] = np.asarray(q[a],dtype=np.float32).copy()
                action[f'{a}_ee_joint_state'] = np.array([g[a]],dtype=np.float32)
            self.cmd_g = dict(g)
            self._pending, self._delivered, self._acknowledged = action,False,False
            self._condition.notify_all()
            self._condition.wait_for(lambda:self._acknowledged or self._cancelled)
            if self._cancelled: raise Ended()

    def hold_current(self):
        pass  # No hidden action or physics step.

    def refuse_unsupported(self, group):
        """Refuse what this platform's body cannot do (nothing on RoboDojo and RoboTwin): a target or gripper
        command for an absent arm, and a commanded width on a gripper that only opens and closes."""
        for a in ARMS:
            if a in self.arms:
                continue
            command = (group.get('grippers') or {}).get(a) or {}
            if group.get('active_arms') in (a, 'both') or group.get(a) is not None or command.get('command', 'keep') != 'keep':
                present = ' and '.join(self.arms)
                raise Replan(f'this platform has no {a} arm (one arm: {present}): set active_arms to {present} or none, '
                             f'{a} to null and its gripper command to keep')
        if getattr(self.body, 'gripper_binary', False):
            for a in self.arms:
                command = (group.get('grippers') or {}).get(a) or {}
                if command.get('command') == 'width':
                    raise Replan(f'{a} gripper only opens and closes on this platform: use open or close, not width')

    @property
    def table_guard_z(self):
        """The tool's geometric lower bound: the platform's table top, with RoboDojo's guard margin (none)."""
        return float(self.body.table_surface_z) + (TOOL_TABLE_GUARD_Z - TABLE_SURFACE_Z)

    def planner_target_pose(self, a, seed, p, r):
        # Anchor both pose planning and IK to the actual joint seed, not the previous
        # requested target (which might have been rejected or only partially reached).
        reference = matrix_to_quat_wxyz(self.fk(a, seed)[1])
        return flange_pose(p, r, reference_quaternion=reference)

    def ik(self, a, seed, p, r):
        return self.ik_candidates(a, seed, p, r)[0]

    def ik_candidates(self, a, seed, p, r):
        result = self.planners[a].solve_ik_to_joint(seed, self.planner_target_pose(a, seed, p, r),
                    copy.deepcopy(self.robots[a].entity_origin_pose))
        if result.get('status') != 'Success':
            base = np.asarray(self.robots[a].entity_origin_pose[:3], float)
            raise Replan(f'{a} target {np.round(np.asarray(p, float), 3).tolist()} is not reachable with the requested '
                         f'orientation: no IK solution ({float(np.linalg.norm(np.asarray(p, float) - base)):.2f} m from the '
                         f'{a} arm base at {np.round(base, 3).tolist()}); change the pose, the approach or the arm')
        candidates = []
        for raw in result.get('joint_candidates', [result.get('joint_value')]):
            try:
                q = self.nearest_joint_equivalent(a, raw, seed)
            except Replan:
                continue
            if not any(np.max(abs(q-other)) < 1e-3 for other in candidates):
                candidates.append(q)
        if not candidates:
            raise Replan(f'{a} has no IK candidate within configured joint limits')
        return sorted(candidates, key=lambda q:float(np.linalg.norm(q-seed)))

    def nearest_joint_equivalent(self, arm, q, seed):
        return self.joint_limits[arm].nearest(q, seed)

    def plan_free(self, a, start, p, r):
        from .motion import plan_path
        return plan_path(self, a, self.joint_limits[a].inside(start), p, r)

    def alternative_paths(self, a, start, p, r, check_deadline):
        from .motion import path_alternatives
        return path_alternatives(self, a, self.joint_limits[a].inside(start), p, r, check_deadline)

    def reference_fk(self, a, q):
        planner = self.planners[a]
        kin = planner.motion_planner.compute_kinematics(planner._build_joint_state(q))
        tool = kin.tool_poses.to_dict()[planner.ee_link]
        p = array(tool.position).reshape(-1)[:3] - np.asarray(planner.frame_bias)
        quat = array(tool.quaternion).reshape(-1)[:4]
        local_r = Rotation.from_quat(quat, scalar_first=True).as_matrix()
        origin = array(self.robots[a].entity_origin_pose).reshape(7)
        base_r = Rotation.from_quat(origin[3:], scalar_first=True).as_matrix()
        world_r = base_r @ local_r
        flange_p = origin[:3] + base_r @ p
        return flange_p + self.arm_model.grasp_offset_m*world_r[:, 0], world_r

    @lru_cache(maxsize=4096)
    def _robot_geometry(self, a, joints, finger):
        origin = array(self.robots[a].entity_origin_pose).reshape(7)
        bias = np.zeros(3)  # bundled X5 configuration has zero frame_bias
        T = self.geometry.frames(joints, finger)[self.arm_model.flange_link]
        base = Rotation.from_quat(origin[3:], scalar_first=True).as_matrix()
        rotation = base @ T[:3,:3]
        position = origin[:3] + base @ (T[:3,3]-bias)
        spheres = self.geometry.world_spheres(joints, origin, finger, bias)
        return (position+self.arm_model.grasp_offset_m*rotation[:,0], rotation), spheres

    def fk(self, a, q):
        return self._robot_geometry(a, tuple(np.asarray(q,dtype=float)), self.arm_model.finger_open_m)[0]

    def gripper_estimates(self, group, when, previous=None):
        widths = dict(self.held_width_mm if previous is None else previous)
        for a in self.arms:
            command = group['grippers'][a]
            if command['when'] == when:
                if command['command'] == 'open':
                    widths[a] = None
                elif command.get('held_width_mm') is not None:
                    widths[a] = float(command['held_width_mm'])
        return widths

    @staticmethod
    def collision_gap_range(command, held_width):
        gap = jaw_gap_mm(command)
        if held_width is None and gap < .8:
            # A close command alone cannot establish the width of a held object.
            return (.8, jaw_gap_mm(1.))
        gap = max(.8, gap, held_width or 0.)
        return (gap, gap)

    def set_collision_grippers(self, before, after, held_before=None, held_after=None):
        held_before = self.held_width_mm if held_before is None else held_before
        held_after = held_before if held_after is None else held_after
        self._collision_ranges = {}
        for a in self.arms:
            lo = self.collision_gap_range(before[a], held_before[a])
            hi = self.collision_gap_range(after[a], held_after[a])
            self._collision_ranges[a] = (min(lo[0], hi[0]), max(lo[1], hi[1]))

    def _pair_distance(self, q, ranges):
        """Clearance between the two arms' collision spheres at joints q, with the given finger gap ranges."""
        spheres = {}
        for a in self.arms:
            gaps = (ranges or {}).get(a, self.collision_gap_range(self.cmd_g[a], self.held_width_mm[a]))
            fingers = [max(0., gap/2000.-.0004) for gap in gaps]
            lo = self._robot_geometry(a,tuple(np.asarray(q[a],float)),fingers[0])[1]
            hi = self._robot_geometry(a,tuple(np.asarray(q[a],float)),fingers[1])[1]
            spheres[a] = ((lo[0]+hi[0])/2, np.maximum(lo[1],hi[1])+np.linalg.norm(hi[0]-lo[0],axis=1)/2,lo[2])
        return pair_clearance(spheres['left'],spheres['right'], details=True)

    def _start_clearance(self):
        """Clearance of the arms as they stand now (measured joints, current finger commands), per observation."""
        if len(self.arms) < 2:
            return float('inf')  # one arm: no other arm to keep clear of
        key = (self.observation_index, tuple(round(float(self.cmd_g[a]), 6) for a in self.arms),
               tuple(self.held_width_mm[a] for a in self.arms))
        cache = getattr(self, '_start_clearance_cache', None)
        if cache is None or cache[0] != key:
            cache = (key, self._pair_distance(self.joints(), None)[0])
            self._start_clearance_cache = cache
        return cache[1]

    def validate_pair(self, q):
        for a in self.arms:
            self.joint_limits[a].validate(q[a], STOP_SLACK_RAD)
            p,r = self.fk(a,q[a])
            if min(p[2],(p+self.arm_model.fingertip_reach_m*r[:,0])[2]) < self.table_guard_z:
                raise Replan(f'{a} tool would penetrate the table')
        if len(self.arms) < 2:
            return  # one arm: no inter-arm clearance
        distance,links,points = self._pair_distance(q, self._collision_ranges)
        # Arms that already stand inside the margin may still part: see required_clearance.
        required = required_clearance(self._start_clearance())
        if distance < required:
            self.last_collision = {'clearance_mm': distance*1000, 'required_mm': required*1000,
                'links': list(links), **points, **self.collision_context,
                'gap_ranges_mm': copy.deepcopy(self._collision_ranges),
                'geometry_source': 'command and held-width estimate; not measured opening'}
            note = ('' if required >= PAIR_CLEARANCE_M else
                    f' (the arms already stand closer than {PAIR_CLEARANCE_M*1000:.1f} mm: a move must not bring them closer)')
            error = Replan(f'inter-arm clearance {distance*1000:.1f} mm at {links}; required {required*1000:.1f} mm{note}; '
                           'see collision feedback')
            error.collision = copy.deepcopy(self.last_collision)
            raise error

    # -- the scene the planner registered ---------------------------------------------------------------------
    def set_scene(self, scene):
        """Take the obstacles and held things that come with a plan (None: nothing registered)."""
        self.scene = scene_model.validate_scene(scene)
        self._scene_start_cache = None

    def _scene_bodies(self, a, q):
        """What of arm ``a`` at joints ``q`` must keep clear of obstacles: its collision spheres with the fingers
        at their widest for this plan, and points over the thing it holds."""
        gaps = (self._collision_ranges or {}).get(a, self.collision_gap_range(self.cmd_g[a], self.held_width_mm[a]))
        pose, (centers, radii, names) = self._robot_geometry(a, tuple(np.asarray(q, float)), max(0., max(gaps)/2000.-.0004))
        centers, radii, names = np.asarray(centers, float), np.asarray(radii, float), list(names)
        item = self.scene['held'].get(a)
        if item is not None:
            points = scene_model.held_points(pose, item)
            centers = np.vstack([centers, points])
            radii = np.r_[radii, np.zeros(len(points))]
            names += [f'held {item["name"] or "thing"}'] * len(points)
        return centers, radii, names

    def _scene_start(self, a):
        """Clearance of arm ``a`` from each obstacle as it stands now, per observation and scene."""
        key = (self.observation_index, id(self.scene),
               tuple(round(float(self.cmd_g[x]), 6) for x in getattr(self, 'arms', ARMS)))
        if self._scene_start_cache is None or self._scene_start_cache[0] != key:
            self._scene_start_cache = (key, {})
        cache = self._scene_start_cache[1]
        if a not in cache:
            bodies = self._scene_bodies(a, self.joints()[a])
            cache[a] = {item['name']: scene_model.nearest(*bodies, item)[0] for item in self.scene['obstacles']}
        return cache[a]

    def validate_scene(self, q, moving, touch=()):
        """Refuse a configuration in which a moving arm, or the thing it holds, comes within the margin of a
        registered obstacle. A thing the move names in ``touch`` may be touched and entered by the fingers and the
        held thing; the rest of the arm may be above it or inside its outline, not against its side."""
        if not self.scene['obstacles']:
            return
        for a in moving:
            own = (self.scene['held'].get(a) or {}).get('name')
            bodies = None
            for item in self.scene['obstacles']:
                if item['name'] == own:
                    continue
                if bodies is None:
                    bodies = self._scene_bodies(a, q[a])
                centers, radii, names = bodies
                touched = item['name'] in touch
                if touched:
                    fingers = getattr(getattr(self, 'arm_model', None), 'finger_links', POSE_FINGER_LINKS)
                    keep = np.array([name not in fingers and not name.startswith('held ') for name in names])
                    keep &= ~scene_model.inside_outline(centers, item)
                    if not keep.any():
                        continue
                    centers, radii, names = centers[keep], radii[keep], [n for n, k in zip(names, keep) if k]
                distance, part, point = scene_model.nearest(centers, radii, names, item)
                # No margin against a thing the hand is working at: only running into its side counts.
                required = 0. if touched else scene_model.required_clearance(self._scene_start(a).get(item['name'], 1.))
                if distance < required:
                    self.last_collision = {'obstacle': item['name'], 'arm': a, 'part': part,
                                           'clearance_mm': distance*1000, 'required_mm': required*1000,
                                           'point_m': np.asarray(point, float).tolist(), **self.collision_context,
                                           'geometry_source': 'the obstacle as registered by the planner'}
                    if touched:
                        error = Replan(f'{a} {part} would run into the side of {item["name"]!r}: naming it in touch lets the '
                                       'fingers and the held thing touch or enter it, and the rest of the arm be above it '
                                       'or inside its outline, not come at it from the side; change the approach, or '
                                       'correct its registered size; see collision feedback')
                    else:
                        error = Replan(f'{a} {part} would come within {distance*1000:.0f} mm of {item["name"]!r} (a registered '
                                       f'thing; required {required*1000:.0f} mm): go around or above it with an intermediate '
                                       'pose, name it in touch if this move is meant to touch it, or correct the scene if it '
                                       'is not there; see collision feedback')
                    error.collision = copy.deepcopy(self.last_collision)
                    raise error

    def measured_grippers(self):
        """Per arm, the finger gap and possession measured from that arm's wrist image in the current frame."""
        key = (self.observation_index, tuple(round(float(self.cmd_g[a]), 6) for a in self.arms),
               tuple(self.grasp_gap_mm[a] for a in self.arms))
        if self._gap_cache is not None and self._gap_cache[0] == key:
            return self._gap_cache[1]
        vision = self.raw.get('vision') or {}
        out = {}
        source = getattr(self, 'reading_source', None)
        for a in self.arms:
            if source is not None:
                out[a] = gripper_gap.reading_state(self.reading_gap_mm(a), jaw_gap_mm(self.cmd_g[a]), self.grasp_gap_mm[a],
                                                   empty_mm=source.empty_mm, holding_mm=source.holding_mm,
                                                   slip_mm=source.slip_mm, source=source.source)
                continue
            if not self.body.measures_gap:
                out[a] = gripper_gap.not_measured(f'the finger gap is not measured on this platform (no finger silhouette '
                                                  f'table for the wrist cameras of {self.body.name}): judge a grasp from '
                                                  'the wrist image')
                continue
            camera = vision.get(f'cam_{a}_wrist') or {}
            image = array(camera['color']) if 'color' in camera else None
            out[a] = gripper_gap.arm_state(image, jaw_gap_mm(self.cmd_g[a]), self.grasp_gap_mm[a])
        self._gap_cache = (key, out)
        return out

    def observation(self):
        # The step limit is the evaluator's own (reported by the bridge with every observation); nothing here is
        # stored per task.
        calibration = {name: {'K':cam['intrinsic_matrix'].tolist(),
            'camera_to_world':cam['extrinsic_matrix'].tolist(),
            'convention':'USD/OpenGL: +X right, +Y up, -Z forward'}
            for name,cam in self.raw['vision'].items()}
        states = {}
        measured = self.measured_grippers()
        model = self.arm_model
        tip, pad = np.asarray(model.fingertip_center_local, float), np.asarray(model.distal_pad_center_local, float)
        for a in ARMS:
            if a not in self.arms:
                states[a] = {'absent': True, 'note': f'this platform has no {a} arm: leave it out of every group '
                                                     f'(target null, gripper keep)'}
                continue
            p, r = self.pose(a)
            home_delta = array(self.raw['state'][f'{a}_ee_pose']).reshape(-1)[:3] - self.origin_ee_positions[a]
            home_angle = float(np.degrees(angle(r, self.origin_poses[a][1])))
            states[a] = {'grasp_point': p.tolist(), 'tool_axis': r[:, 0].tolist(),
                         'jaw_axis': r[:, 1].tolist(),
                         'gripper_pose_points': [(p-.02*r[:,1]).tolist(), (p+.02*r[:,1]).tolist()],
                         'gripper_pose_finger_links': list(model.finger_links),
                         'commanded_gripper': self.cmd_g[a],
                         'flange_point': (p-model.grasp_offset_m*r[:,0]).tolist(),
                         'fingertip_center': (p+r@tip).tolist(),
                         'distal_pad_bbox_center': (p+r@pad).tolist(),
                         'commanded_gap_mm': jaw_gap_mm(self.cmd_g[a]),
                         'collision_gap_range_mm': list(self.collision_gap_range(self.cmd_g[a], self.held_width_mm[a])),
                         'held_width_estimate_mm': self.held_width_mm[a],
                         **measured[a],
                         'collision_geometry_source': 'command and held-width estimate; not measured opening',
                         'gripper_state_semantics': self._gap_semantics(),
                         'home_position_error_m': float(np.linalg.norm(home_delta)),
                         'home_orientation_error_deg': home_angle,
                         'home_grasp_point': self.origin_poses[a][0].tolist(),
                         'home_tool_axis': self.origin_poses[a][1][:, 0].tolist(),
                         'home_jaw_axis': self.origin_poses[a][1][:, 1].tolist(),
                         'base_position': np.asarray(self.robots[a].entity_origin_pose[:3], float).tolist()}
        return {'source_observation_index':self.observation_index, 'instruction': str(self.raw.get('instruction', self.raw.get('instructions', ''))),
                'state': states, 'calibration': calibration,
                'calibration_source': self.raw.get('calibration_source', {}),
                'calibration_check_px': self.raw.get('calibration_check_px', {}),
                **self.budget_state(), 'execution_limits': execution_limits(self.arrival_tolerance_m),
                'sim_time_source': 'relative time from acknowledged action steps and supplied control frequency',
                **({'platform': copy.deepcopy(self.body.platform)} if self.body.platform else {})}, self.raw['vision']

    def _gap_semantics(self):
        source = getattr(self, 'reading_source', None)
        if source is None:
            return gripper_gap.GAP_SEMANTICS
        return gripper_gap.READING_SEMANTICS.format(holding=source.holding_mm, empty=source.empty_mm)

    def update(self, observation):
        with self._condition:
            if abs(1./observation['additional_info']['frequency']-self.control_dt)>1e-9:
                raise ValueError('Control frequency changed during episode')
            if self._pending is not None and not self._delivered:
                raise RuntimeError('Observation arrived before pending action delivery')
            self.raw = observation
            self.observation_index += 1
            self._record_readings(observation)
            if self._pending is not None and self._delivered:
                self.steps += 1
                self._pending = None
                self._delivered = False
                self._acknowledged = True
                self.on_step_acknowledged()
            self._condition.notify_all()

    def next_action(self, timeout=None):
        """The pending action, or None when none is ready within ``timeout`` seconds (the caller answers "wait")."""
        with self._condition:
            ready = self._condition.wait_for(lambda:(self._pending is not None and not self._delivered) or self._cancelled
                                             or self._error is not None or self.remaining_steps() == 0, timeout=timeout)
            if self._error is not None: raise RuntimeError('Policy worker failed') from self._error
            if self._cancelled: raise RuntimeError('Episode ended; reset before inference')
            if not ready:
                return None
            if self.remaining_steps() == 0 and self._pending is None:
                # The evaluator ends the episode at its own limit; answer a hold rather than fail.
                return self.hold_action()
            if self._delivered: raise RuntimeError('A fresh update_obs is required after each action')
            self._delivered = True
            self.actions_sent += 1
            return {k:v.copy() for k,v in self._pending.items()}

    def hold_action(self):
        q, g = self.joints(), self.gripper_commands()
        action = {}
        for a in self.arms:
            action[f'{a}_arm_joint_state'] = np.asarray(q[a], dtype=np.float32).copy()
            action[f'{a}_ee_joint_state'] = np.array([g[a]], dtype=np.float32)
        return action

    def cancel(self):
        with self._condition:
            self._cancelled = True
            self._condition.notify_all()

    def close(self):
        self.cancel()
        self._robot_geometry.cache_clear()
        # Break LazyPlanner -> Backend cycles so GPU planners are released on reset.
        for planner in self.planners.values():
            planner.backend = None
            planner.instance = None
        self.planners.clear()

    def fail(self, error):
        with self._condition:
            self._error = error
            self._condition.notify_all()


class LazyPlanner:
    def __init__(self, backend, arm):
        self.backend, self.arm, self.instance = backend,arm,None
        self.frame_bias = np.zeros(3)

    def __getattr__(self, name):
        if self.instance is None:
            from .curobo_planner import CuroboPlanner
            b = self.backend
            model = getattr(b, 'arm_model', None)
            self.instance = CuroboPlanner(robot_origin_pose=[0,0,0,1,0,0,0],
                active_joints_name=list(b.joint_limits[self.arm].names),
                all_joints=list(b.joint_limits[self.arm].names), dt=b.control_dt,
                yml_path=str(model.curobo_yml if model is not None else Path(__file__).with_name('calibration')/'curobo.yml'),
                # CuRobo expects the top surface in the arm's base frame.
                table_height=b.body.table_surface_z-b.robots[self.arm].entity_origin_pose[2],
                urdf_path=str(model.urdf) if model is not None else None)
            p,r = b.fk(self.arm,b.joints()[self.arm])
            reference = b.reference_fk(self.arm,b.joints()[self.arm])
            if np.linalg.norm(p-reference[0])>.0005 or angle(r,reference[1])>.002:
                raise RuntimeError('Bundled URDF/CuRobo FK mismatch')
        return getattr(self.instance,name)
