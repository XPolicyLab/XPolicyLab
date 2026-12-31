"""RoboDojo Agent Track devices over the official observation and action interfaces.

The policy-side bridge provides one public snapshot per executed native action.
This adapter never owns a simulator or reads evaluator state.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager, ExitStack
from copy import deepcopy
from dataclasses import dataclass
import json
from math import ceil, inf, isfinite
from multiprocessing.connection import Client
from numbers import Real
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from adapter.common.grasp_model import geometry_at_opening, infer_grasps, with_grasp_model
from adapter.common.motion_analysis import CuroboPlanner
from adapter.common.perception import with_segmentation
from adapter.robodojo.geometry import grasp_point_geometry
from disproof_rua.camera import Camera, Observation, RegionMeasurement
from disproof_rua.camera.actions import CameraCapture
from disproof_rua.robot import (
    CoordinatedLifting, Feasibility, Grasping, GripperMotion, Motion, MotionPreview, MotionScene, Placing, Robot,
)
from disproof_rua.robot.actions import (
    CartesianMotion, CoordinatedMotion, ExecutionScene, GraspInference, GripperControl, HoldControl,
    JointFeedback, MotionAnalysis, MotionPreviewControl,
)
from disproof_rua.robot.library import motion_stalled, rebase_pose
from disproof_rua.types import (
    AdapterSetup, CameraFrame, CameraSpec, EpisodeEnded, GripperState, OperationStopped,
    Pose, Region, Result, RobotSpec,
)
from disproof_rua.utils import public_value


HANDS = ("left", "right")
CAMERA_NAMES = {"cam_head": "scene", "cam_left_wrist": "left_wrist", "cam_right_wrist": "right_wrist"}
LINK_FROM_TCP = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
GL_FROM_OPTICAL = np.diag([1., -1., -1., 1.])
DEPTH_CHANNELS = ("depth", "approximate_depth", "distance_to_image_plane", "distance_to_camera")


def detailed_instruction(obs: Mapping) -> str:
    extra = obs.get("extra_info")
    instruction = extra.get("detailed_instruction") if isinstance(extra, Mapping) else None
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Official RoboDojo observation is missing extra_info.detailed_instruction")
    return instruction


def _vector(value, size: int, key: str) -> np.ndarray:
    vector = np.asarray(value, dtype=float)
    if vector.shape != (size,) or not np.isfinite(vector).all():
        raise ValueError(f"Invalid official RoboDojo field {key}")
    return vector


def public_snapshot(obs: Mapping) -> dict:
    """Decode only the documented current-episode fields used by the SDK."""
    if obs.get("env_idx", 0) != 0:
        raise ValueError("Disproof RUA official entry uses one RoboDojo environment per policy server")
    info = obs["additional_info"]
    frequency = float(info["frequency"])
    if not isfinite(frequency) or frequency <= 0:
        raise ValueError("Official RoboDojo frequency must be finite and positive")

    state = obs["state"]
    effectors = {}
    for hand in HANDS:
        pose_key, joint_key = f"{hand}_ee_pose", f"{hand}_arm_joint_state"
        flange = _vector(state.get(pose_key), 7, pose_key)
        # RoboDojo publishes the flange in the episode frame and uses wxyz.
        pose = Pose(tuple(flange[:3]), tuple(flange[[4, 5, 6, 3]]))
        joints = _vector(state.get(joint_key), 6, joint_key)
        echo_key = f"{hand}_ee_joint_state"
        # Both action and state use prev_control for this channel, not finger positions.
        echo = obs.get("action", {}).get(echo_key, state.get(echo_key))
        opening = None if echo is None else float(_vector(echo, 1, echo_key)[0])
        effectors[hand] = (pose, tuple(float(joint) for joint in joints),
                           GripperState(commanded_opening=opening))

    cameras = {}
    for native_name, fields in obs["vision"].items():
        if any(fields.get(channel) is not None for channel in DEPTH_CHANNELS):
            raise ValueError(f"Official RGB-only RoboDojo received depth for {native_name}")
        name = CAMERA_NAMES.get(native_name, native_name)
        if name in cameras:
            raise ValueError(f"Duplicate official RoboDojo camera {name}")
        intrinsics = np.asarray(fields.get("intrinsic_matrix"), dtype=float)
        extrinsics = np.asarray(fields.get("extrinsic_matrix"), dtype=float)
        if (intrinsics.shape != (3, 3) or min(intrinsics[0, 0], intrinsics[1, 1]) <= 1.
                or not np.allclose(intrinsics[2], [0., 0., 1.])
                or extrinsics.shape != (4, 4) or not np.allclose(extrinsics[3], [0., 0., 0., 1.])):
            raise ValueError(f"Invalid official RoboDojo calibration for {native_name}")
        cameras[name] = CameraFrame(np.asarray(fields.get("color")), None, intrinsics,
                                    extrinsics @ GL_FROM_OPTICAL)
    if not cameras:
        raise ValueError("Official RoboDojo observation has no calibrated RGB cameras")

    # The evaluator-side deploy hook attaches the native counters. An upstream
    # observation without that extension has no known budget.
    budget = info.get("budget")
    if budget is not None:
        if not isinstance(budget, Mapping):
            raise ValueError("Official RoboDojo control-step budget is invalid")
        used, limit = budget.get("used"), budget.get("limit")
        if type(used) is not int or type(limit) is not int or not 0 <= used <= limit or limit <= 0:
            raise ValueError("Official RoboDojo control-step budget is invalid")
        budget = {"used": used, "limit": limit}
    return {"cameras": cameras, "effectors": effectors, "frequency": frequency, "budget": budget}


class OfficialRoboDojoRobot(Motion, GripperMotion, Grasping, Placing, CoordinatedLifting, Robot):
    required_actions = (HoldControl, JointFeedback)


class OfficialRoboDojoCamera(Observation, RegionMeasurement, Camera):
    pass


class OfficialEpisode:
    """Receive the initial public snapshot, then exchange one action for feedback."""

    def __init__(self, peer, first: dict, trace: Path | None = None) -> None:
        self.peer = peer
        self.snapshot = first
        self.termination_reason: str | None = None
        self.trace = trace

    def record(self, kind: str, **fields) -> None:
        if self.trace is not None:
            with self.trace.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(public_value({'kind': kind, 'step': self.steps, **fields}),
                                        allow_nan=False, separators=(',', ':')) + '\n')

    @property
    def step_limit(self) -> int | None:
        budget = self.snapshot["budget"]
        return None if budget is None or self.termination_reason else budget["limit"]

    @property
    def steps(self) -> int | None:
        budget = self.snapshot["budget"]
        return None if budget is None else budget["used"]

    def evaluate(self) -> None:
        # The official end signal is not a success or scoring observation.
        return None

    def step(self, action: dict[str, list[float]]) -> None:
        if self.termination_reason:
            raise EpisodeEnded(self.termination_reason)
        self.record('joint_command' if 'left_arm_joint_state' in action else 'ee_command', action=action,
                    observed={hand: self.snapshot['effectors'][hand][1] for hand in HANDS})
        try:
            self.peer.send(action)
            snapshot = self.peer.recv()
        except (EOFError, OSError) as exc:
            self.termination_reason = "official_evaluator_disconnected"
            raise EpisodeEnded(self.termination_reason) from exc
        if snapshot is None:
            self.termination_reason = "official_episode_ended"
            raise EpisodeEnded(self.termination_reason)
        if set(snapshot["cameras"]) != set(self.snapshot["cameras"]):
            raise ValueError("Official RoboDojo changed the set of cameras mid-episode")
        previous = self.snapshot["budget"]
        budget = snapshot["budget"]
        if previous is not None and (budget is None or budget["limit"] != previous["limit"]
                                     or budget["used"] != previous["used"] + 1):
            raise ValueError("Official RoboDojo budget did not advance by one native step")
        self.snapshot = snapshot

    def capture(self, *, camera: str) -> CameraFrame:
        return self.snapshot["cameras"][camera]


class OfficialRobotActions(CartesianMotion, CoordinatedMotion, GripperControl, JointFeedback, HoldControl):
    def __init__(self, episode: OfficialEpisode, urdf: Path, gripper_scale, gripper_sign: int) -> None:
        self.episode = episode
        geometry = grasp_point_geometry(urdf)
        self.offset_m = float(geometry["offset_m"])
        self.rest_gap_m = float(geometry["closed_pad_gap_m"])
        tree = ET.parse(urdf)
        limits = [tree.find(f"joint[@name='{name}']/limit") for name in ("joint7", "joint8")]
        if any(limit is None for limit in limits):
            raise ValueError("Public X5 URDF is missing its jaw travel limits")
        ranges = [(float(limit.attrib["lower"]), float(limit.attrib["upper"]))
                  for limit in limits if limit is not None]
        self.travel_m = sum(high - low for low, high in ranges)
        if not isfinite(self.travel_m) or self.travel_m <= 0:
            raise ValueError("Public X5 URDF has invalid jaw travel")
        native_low, native_high = _vector(gripper_scale, 2, "ARX-X5 gripper_scale")
        jaw_low, jaw_high = ranges[0]
        if gripper_sign not in (-1, 1) or not native_low <= jaw_low < jaw_high <= native_high:
            raise ValueError("Public X5 native command range does not cover the jaw travel")
        self.native_gripper_range = (float(native_low), float(native_high))
        self.mechanical_range = (jaw_low, jaw_high) if gripper_sign == 1 else (jaw_high, jaw_low)
        self.gripper_sign = gripper_sign
        self.commanded_openings = {hand: self.read_gripper(effector=hand).commanded_opening for hand in HANDS}

    @property
    def frequency(self) -> float:
        return self.episode.snapshot["frequency"]

    def _flange(self, effector: str) -> Pose:
        return self.episode.snapshot["effectors"][effector][0]

    def read_tcp(self, *, effector: str) -> Pose:
        return self._tcp_from_flange(self._flange(effector))

    def _tcp_from_flange(self, flange: Pose) -> Pose:
        rotation = Rotation.from_quat(flange.quaternion).as_matrix()
        position = np.asarray(flange.position) + rotation @ [self.offset_m, 0., 0.]
        return Pose(tuple(position), tuple(Rotation.from_matrix(rotation @ LINK_FROM_TCP).as_quat()))

    def read_joints(self, *, effector: str) -> tuple:
        return self.episode.snapshot["effectors"][effector][1]

    def read_gripper(self, *, effector: str) -> GripperState:
        return self.episode.snapshot["effectors"][effector][2]

    def read_gripper_width(self, *, effector: str, opening: float = 1.) -> float:
        if effector not in HANDS or not 0 <= opening <= 1:
            raise ValueError("Select an X5 arm and use an opening in [0, 1]")
        return self.rest_gap_m + self.travel_m * opening

    def _action(self, targets: Mapping[str, Pose], openings: Mapping[str, float | None]) -> dict[str, list[float]]:
        action = {}
        for hand in HANDS:
            opening = openings[hand]
            if opening is None:
                raise OperationStopped("unknown", f"Official {hand} gripper command is unavailable")
            target = targets.get(hand)
            if target is None:
                flange = self._flange(hand)
            else:
                rotation = Rotation.from_quat(target.quaternion).as_matrix() @ LINK_FROM_TCP.T
                position = np.asarray(target.position) - rotation @ [self.offset_m, 0., 0.]
                flange = Pose(tuple(position), tuple(Rotation.from_matrix(rotation).as_quat()))
            action[f"{hand}_ee_pose"] = [*flange.position, flange.quaternion[3], *flange.quaternion[:3]]
            action[f"{hand}_ee_joint_state"] = [opening]
        return action

    def _move(self, targets: dict[str, Pose], *, timeout_s: float, position_tolerance_m: float,
              rotation_tolerance_rad: float, stop_on_stall: bool = False) -> Result:
        if not all(isfinite(value) and value > 0 for value in (
                timeout_s, position_tolerance_m, rotation_tolerance_rad)):
            return Result("failure", "Use positive finite motion limits", {})
        if not targets or any(hand not in HANDS or not isinstance(pose, Pose) for hand, pose in targets.items()):
            return Result("failure", "Provide valid X5 TCP targets", {})
        measured = {hand: self.read_tcp(effector=hand) for hand in targets}
        samples = []
        limit = ceil(min(timeout_s, 10.) * self.frequency)
        for tick in range(limit + 1):
            distance = max(float(np.linalg.norm(np.asarray(pose.position) - measured[hand].position))
                           for hand, pose in targets.items())
            angle = max(float((Rotation.from_quat(pose.quaternion)
                              * Rotation.from_quat(measured[hand].quaternion).inv()).magnitude())
                        for hand, pose in targets.items())
            if distance <= position_tolerance_m and angle <= rotation_tolerance_rad:
                return Result("success", value=measured)
            samples.append((tick / self.frequency, distance, angle))
            if stop_on_stall and motion_stalled(samples, position_tolerance_m=position_tolerance_m,
                                                rotation_tolerance_rad=rotation_tolerance_rad, window_s=.24):
                return Result("failure", "Official EEF motion stalled before measured arrival", measured)
            if tick == limit:
                break
            self.episode.step(self._action(targets, self.commanded_openings))
            measured = {hand: self.read_tcp(effector=hand) for hand in targets}
        return Result("failure", "Official EEF motion did not reach the requested tolerance", measured)

    def move_tcp(self, target: Pose, *, effector: str, timeout_s: float = 8.,
                 position_tolerance_m: float = .01, rotation_tolerance_rad: float = .12,
                 stop_on_stall: bool = False) -> Result:
        result = self._move({effector: target}, timeout_s=timeout_s,
                            position_tolerance_m=position_tolerance_m,
                            rotation_tolerance_rad=rotation_tolerance_rad, stop_on_stall=stop_on_stall)
        return Result(result.status, result.message, result.value.get(effector))

    def move_tcps(self, targets: dict[str, Pose], *, timeout_s: float = 8.,
                  position_tolerance_m: float = .01, rotation_tolerance_rad: float = .12) -> Result:
        if set(targets) != set(HANDS):
            return Result("failure", "Provide both X5 TCP targets")
        return self._move(targets, timeout_s=timeout_s,
                          position_tolerance_m=position_tolerance_m, rotation_tolerance_rad=rotation_tolerance_rad)

    def set_gripper(self, opening: float, *, effector: str, duration_s: float = .8,
                    tolerance: float = .05) -> Result:
        if (effector not in HANDS or not 0 <= opening <= 1 or not 0 < tolerance <= 1
                or not isfinite(duration_s) or duration_s <= 0):
            return Result("failure", "Use an X5 arm, normalized opening and positive duration/tolerance")
        native_command = 0.  # Preserve the native closing preload.
        if opening > 0:
            low, high = self.native_gripper_range
            closed, opened = self.mechanical_range
            normalized = (closed + opening * (opened - closed) - low) / (high - low)
            native_command = normalized if self.gripper_sign == 1 else 1. - normalized
        commands = {**self.commanded_openings, effector: native_command}
        action = self._action({}, commands)
        for _ in range(ceil(duration_s * self.frequency)):
            self.episode.step(action)
            self.commanded_openings[effector] = native_command
        measured = self.read_gripper(effector=effector)
        echoed = measured.commanded_opening
        accepted = echoed is not None and abs(echoed - native_command) <= 1e-5
        return Result("unknown", "Official feedback does not measure jaw opening or holding. Inspect RGB.",
                      measured, command_accepted=accepted)

    def hold(self, duration_s: float = .5) -> Result:
        if not isfinite(duration_s) or duration_s <= 0:
            return Result("failure", "Use a positive finite hold duration")
        action = self._action({}, self.commanded_openings)
        for _ in range(ceil(duration_s * self.frequency)):
            self.episode.step(action)
        return Result("success", value={hand: self.read_tcp(effector=hand) for hand in HANDS})


class OfficialCameraActions(CameraCapture):
    def __init__(self, episode: OfficialEpisode) -> None:
        self.episode = episode

    def capture(self, *, camera: str) -> CameraFrame:
        return self.episode.capture(camera=camera)


class PlannedOfficialRoboDojoRobot(MotionPreview, Feasibility, MotionScene, OfficialRoboDojoRobot):
    pass


def motion_error(targets: Mapping[str, Pose], measured: Mapping[str, Pose]) -> tuple[float, float]:
    distance = max(float(np.linalg.norm(np.asarray(target.position) - measured[hand].position))
                   for hand, target in targets.items())
    angle = max(float((Rotation.from_quat(target.quaternion)
                       * Rotation.from_quat(measured[hand].quaternion).inv()).magnitude())
                for hand, target in targets.items())
    return distance, angle


@dataclass(frozen=True)
class _PreparedMove:
    plan_id: str
    snapshot: dict
    scenes: dict[str, dict[str, Region | None]]
    openings: dict[str, float | None]
    effector: str
    target: Pose
    trajectory: list[dict[str, float]]
    count_limit: int
    position_tolerance_m: float
    rotation_tolerance_rad: float
    stop_on_stall: bool


class PlannedOfficialActions(OfficialRobotActions, MotionAnalysis, MotionPreviewControl, ExecutionScene, GraspInference):
    """Plan and validate joint commands using only public feedback and geometry."""

    def __init__(self, episode, urdf, gripper_scale, gripper_sign, robot_config, obstacles):
        super().__init__(episode, urdf, gripper_scale, gripper_sign)
        self.arm_names = {hand: [f'{hand}_{name}' for name in robot_config['arm_joints_name']] for hand in HANDS}
        self.finger_names = {hand: [f'{hand}_{name}' for name in robot_config['gripper_joints_name']] for hand in HANDS}
        self.finger_mimic = robot_config['gripper_move']['mimic'][1:]
        self.obstacles = obstacles
        self.motion_scenes: dict[str, dict[str, Region | None]] = {
            hand: {'carried': None, 'contact': None} for hand in HANDS}
        self.planner: CuroboPlanner | None = None
        self.grasp_geometry: dict | None = None
        self.grasp_model_endpoint: str | None = None
        self._prepared_move: _PreparedMove | None = None

    def read_planning_state(self) -> dict:
        joints = {}
        for hand in HANDS:
            joints.update(zip(self.arm_names[hand], self.read_joints(effector=hand)))
            command = self.commanded_openings[hand]
            if command is None:
                raise OperationStopped('unknown', f'No official gripper command for {hand}')
            low, high = self.native_gripper_range
            physical = low + (high - low) * (command if self.gripper_sign == 1 else 1 - command)
            minimum, maximum = sorted(self.mechanical_range)
            finger = min(maximum, max(minimum, physical))
            ratio, offset = self.finger_mimic
            joints.update(zip(self.finger_names[hand], (finger, finger * ratio + offset)))
        return {'joints': joints}

    def verify_planner_frame(self, description: dict) -> None:
        """Check the public robot model against both measured benchmark flanges."""
        assert self.planner is not None
        links = {hand: description['tcp_bindings'][hand]['tcp_body'] for hand in HANDS}
        predicted = self.planner.fk(self.read_planning_state()['joints'], links.values())
        errors = {}
        for hand, link in links.items():
            model, observed = predicted[link], self._flange(hand)
            distance = float(np.linalg.norm(np.subtract(model.position, observed.position)))
            angle = float((Rotation.from_quat(model.quaternion).inv()
                           * Rotation.from_quat(observed.quaternion)).magnitude())
            errors[hand] = {'position_m': distance, 'rotation_rad': angle}
        self.episode.record('planner_calibration', errors=errors)
        if any(error['position_m'] > .012 or error['rotation_rad'] > .12 for error in errors.values()):
            raise ValueError(f'Public X5 robot model does not match measured flange frames: {errors}')

    def _action(self, targets, openings) -> dict:
        if targets:
            raise ValueError('The planned controller accepts final joint commands only')
        return self._joint_action({hand: self.read_joints(effector=hand) for hand in HANDS}, openings)

    def _joint_action(self, targets, openings) -> dict:
        action = {}
        for hand in HANDS:
            opening = openings[hand]
            if opening is None:
                raise OperationStopped('unknown', f'No official gripper command for {hand}')
            action[f'{hand}_arm_joint_state'] = list(targets[hand])
            action[f'{hand}_ee_joint_state'] = [opening]
        return action

    def _move(self, targets, *, timeout_s, position_tolerance_m, rotation_tolerance_rad,
              stop_on_stall=False) -> Result:
        if not targets or not set(targets) <= set(HANDS) or not all(isinstance(pose, Pose) for pose in targets.values()):
            return Result('failure', 'Provide valid X5 TCP targets', {})
        if not all(isfinite(value) and value > 0 for value in
                   (timeout_s, position_tolerance_m, rotation_tolerance_rad)):
            return Result('failure', 'Use positive finite motion limits', {})
        measured = {hand: self.read_tcp(effector=hand) for hand in targets}

        distance, angle = motion_error(targets, measured)
        if distance <= position_tolerance_m and angle <= rotation_tolerance_rad:
            return Result('success', value=measured)
        if self.planner is None:
            return Result('unknown', 'cuRobo is not configured', measured)
        scenes = {hand: self.read_motion_scene(effector=hand) for hand in HANDS}
        count_limit = self._motion_count_limit(timeout_s)
        choice = self._checked_direct_path(targets, np.empty((0, 3)), scenes, count_limit, record=True)
        if choice['status'] != 'found':
            status = 'unknown' if choice['status'] == 'unknown' else 'failure'
            return Result(status, choice['message'], measured)

        return self._play_path(targets, choice['trajectory'], count_limit, measured,
                               position_tolerance_m, rotation_tolerance_rad, stop_on_stall)

    def _play_path(self, targets, trajectory, count_limit, measured,
                   position_tolerance_m, rotation_tolerance_rad, stop_on_stall):
        samples = []
        # Play the validated samples exactly, including synchronized hold joints.
        # A stationary final target can settle for a few additional native ticks.
        for tick in range(min(count_limit, len(trajectory) + ceil(.4 * self.frequency))):
            sample = trajectory[min(tick, len(trajectory) - 1)]
            joints = {hand: [sample[name] for name in self.arm_names[hand]] for hand in HANDS}
            self.episode.step(self._joint_action(joints, self.commanded_openings))
            measured = {hand: self.read_tcp(effector=hand) for hand in targets}
            distance, angle = motion_error(targets, measured)
            if tick >= len(trajectory) - 1 and distance <= position_tolerance_m and angle <= rotation_tolerance_rad:
                self.episode.record('motion_execution', strategy='direct', commands=tick + 1, status='success')
                return Result('success', value=measured)
            samples.append((tick / self.frequency, distance, angle))
            if stop_on_stall and tick >= len(trajectory) - 1 and motion_stalled(
                    samples, position_tolerance_m=position_tolerance_m,
                    rotation_tolerance_rad=rotation_tolerance_rad, window_s=.24):
                break
        self.episode.record('motion_execution', strategy='direct', commands=tick + 1, status='failure')
        return Result('failure', f'Motion was sent but did not reach the target tolerance '
                      f'(position error {distance:.3f} m, rotation error {angle:.3f} rad).', measured)

    def plan_move(self, target: Pose, *, effector: str, timeout_s: float = 8.,
                  position_tolerance_m: float = .01, rotation_tolerance_rad: float = .12,
                  stop_on_stall: bool = False, sample_count: int | None = 8) -> dict:
        if sample_count is not None and (type(sample_count) is not int or sample_count < 2):
            return {'status': 'not_found', 'message': 'Use a sample_count of at least 2, or None for every point.'}
        if effector not in HANDS or not isinstance(target, Pose):
            return {'status': 'not_found', 'message': 'Provide a valid X5 TCP target and effector.'}
        if not all(isinstance(value, Real) and not isinstance(value, bool) and 0 < value < inf for value in
                   (timeout_s, position_tolerance_m, rotation_tolerance_rad)):
            return {'status': 'not_found', 'message': 'Use positive finite motion limits.'}
        if self.planner is None:
            return {'status': 'unknown', 'message': 'cuRobo is not configured.'}
        targets = {effector: target}
        distance, angle = motion_error(targets, {effector: self.read_tcp(effector=effector)})
        if distance <= position_tolerance_m and angle <= rotation_tolerance_rad:
            return {'status': 'already_at_target'}

        scenes = {hand: self.read_motion_scene(effector=hand) for hand in HANDS}
        count_limit = self._motion_count_limit(timeout_s)
        choice = self._checked_direct_path(targets, np.empty((0, 3)), scenes, count_limit)
        if choice['status'] != 'found':
            self.episode.record('motion_preview', status=choice['status'], effector=effector, target=target,
                                requested_sample_count=sample_count, reason=choice.get('reason'))
            return choice

        trajectory = choice.pop('trajectory')
        start = self.read_planning_state()['joints']
        link = self.planner.description['tcp_bindings'][effector]['tcp_body']
        closed, opened = self.mechanical_range
        opening = (start[self.finger_names[effector][0]] - closed) / (opened - closed)
        width = self.read_gripper_width(effector=effector, opening=opening)
        total = len(trajectory) + 1
        count = total if sample_count is None else min(total, sample_count)
        steps = np.linspace(0, len(trajectory), num=count, dtype=int).tolist()
        joints = [start if step == 0 else {**start, **trajectory[step - 1]} for step in steps]
        link_poses = self.planner.fk_samples(joints, [link])
        samples = []
        for step, links in zip(steps, link_poses, strict=True):
            tcp = self._tcp_from_flange(links[link])
            half_gap = Rotation.from_quat(tcp.quaternion).apply([width / 2, 0., 0.])
            samples.append({'step': step, 'tcp': public_value(tcp),
                            'gripper_pad_positions_m': [(tcp.position - half_gap).tolist(),
                                                         (tcp.position + half_gap).tolist()]})

        plan_id = uuid4().hex
        self._prepared_move = _PreparedMove(plan_id, self.episode.snapshot,
            {hand: scene.copy() for hand, scene in self.motion_scenes.items()}, self.commanded_openings.copy(),
            effector, target, trajectory, count_limit, position_tolerance_m, rotation_tolerance_rad, stop_on_stall)
        self.episode.record('motion_preview', status='found', plan_id=plan_id, effector=effector, target=target,
                            requested_sample_count=sample_count, sample_count=len(samples), commands=len(trajectory))
        return {**choice, 'plan_id': plan_id, 'effector': effector, 'native_steps': len(trajectory),
                'model_jaw_width_m': width, 'commanded_opening': self.commanded_openings[effector],
                'samples': samples,
                'scope': 'Sampled world poses and nominal inner pad points from the robot model. '
                         'Use RGB to judge clearance for the full arm, gripper and held object.'}

    def execute_move(self, plan_id: str) -> Result:
        plan = self._prepared_move
        if plan is None or plan.plan_id != plan_id:
            return Result('failure', 'This move plan is unavailable. Preview the move again.')
        self._prepared_move = None
        measured = {plan.effector: self.read_tcp(effector=plan.effector)}
        if (plan.snapshot is not self.episode.snapshot or plan.scenes != self.motion_scenes
                or plan.openings != self.commanded_openings):
            return Result('failure', 'The robot or declared scene changed. Preview the move again.',
                          measured[plan.effector])
        remaining = self._remaining_steps()
        limit = plan.count_limit if remaining is None else min(plan.count_limit, remaining)
        if len(plan.trajectory) > limit:
            return Result('failure', 'The previewed move exceeds the available control steps.', measured[plan.effector])
        self.episode.record('motion_preview_execution', plan_id=plan_id, effector=plan.effector,
                            target=plan.target, commands=len(plan.trajectory))
        result = self._play_path({plan.effector: plan.target}, plan.trajectory, limit, measured,
                                 plan.position_tolerance_m, plan.rotation_tolerance_rad, plan.stop_on_stall)
        return Result(result.status, result.message, result.value[plan.effector])

    def _motion_count_limit(self, timeout_s: float) -> int:
        count = ceil(min(timeout_s, 10.) * self.frequency)
        remaining = self._remaining_steps()
        return count if remaining is None else min(count, remaining)

    def _remaining_steps(self) -> int | None:
        if self.episode.step_limit is None or self.episode.steps is None:
            return None
        return self.episode.step_limit - self.episode.steps

    def _checked_direct_path(self, targets, points, scenes, count_limit, *, record=False):
        """Prepare and check native samples for the requested target only."""
        assert self.planner is not None
        plan = self.planner.plan(targets, points, execution_scenes=scenes, obstacles=self.obstacles, direct=True)
        if record:
            self.episode.record('motion_plan', report={key: value for key, value in plan.items()
                                                      if key != 'trajectory'}, target=targets, points=len(points),
                                strategy='direct')
        if plan['status'] != 'found':
            reason = plan['reason']
            detail = {'curobo_ik_not_found': 'cuRobo found no inverse kinematics solution for this target',
                      'curobo_ik_outside_joint_limits': 'cuRobo found no joint solution inside the joint limits',
                      'curobo_speed_limits_unavailable': 'The robot has no usable joint speed limits'}.get(reason, reason)
            return {'status': plan['status'], 'stage': plan.get('stage', 'planning'), 'reason': reason,
                    'strategy': 'direct', 'message': f'No motion was sent. {detail}.'}
        hold = {name: state for hand in HANDS
                for name, state in zip(self.arm_names[hand], self.read_joints(effector=hand))}
        trajectory = [{name: sample.get(name, state) for name, state in hold.items()}
                      for sample in plan['trajectory']]
        if not trajectory:
            return {'status': 'not_found', 'stage': 'trajectory', 'strategy': 'direct', 'reason': 'empty_trajectory',
                    'message': 'No motion was sent. cuRobo returned an empty trajectory.'}
        if count_limit is not None and len(trajectory) > count_limit:
            return {'status': 'not_found', 'stage': 'budget', 'strategy': 'direct', 'reason': 'trajectory_over_budget',
                    'message': f'No motion was sent. The path needs {len(trajectory)} native steps but only '
                               f'{count_limit} fit the remaining budget and move timeout.'}
        report = self.planner.check_joint_path(trajectory, points, execution_scenes=scenes, obstacles=self.obstacles)
        if record:
            self.episode.record('motion_check', report=report, commands=len(trajectory), strategy='direct')
        common = {'strategy': 'direct', 'stages': [report], 'sample_period_s': 1. / self.frequency}
        if report['status'] == 'clear':
            return {**common, 'status': 'found', 'trajectory': trajectory}
        if report['status'] == 'collision':
            collision = report.get('collision') or {}
            kind = collision.get('kind', 'collision')
            index = report.get('sample_index')
            location = f' at joint sample {index}' if index is not None else ''
            message = f'No motion was sent. The planned path failed collision validation ({kind}{location}).'
        else:
            detail = report.get('message') or report['status']
            message = f'No motion was sent. Path validation did not clear the planned samples ({detail}).'
        return {**common, 'stage': 'path_validation', 'reason': 'final_samples_rejected',
                'status': 'unknown' if report['status'] == 'unknown' else 'not_found', 'message': message}

    def analyze_motion(self, targets, points, *, effector, carried=None, contact=None, opening=None):
        if self.planner is None:
            raise OperationStopped('unknown', 'cuRobo is not configured')
        if len(targets) == 1 and carried is None and contact is None and opening is None:
            measured = {effector: self.read_tcp(effector=effector)}
            if measured[effector] == targets[0]:
                return {'status': 'found', 'strategy': 'already_at_target', 'stages': [],
                        'sample_period_s': 1. / self.frequency}
            scenes = {hand: self.read_motion_scene(effector=hand) for hand in HANDS}
            result = self._checked_direct_path({effector: targets[0]}, points, scenes, self._remaining_steps())
            return {key: value for key, value in result.items() if key != 'trajectory'}
        return self.planner.analyze(targets, points, carried=carried, contact=contact, opening=opening,
                                    effector=effector, obstacles=self.obstacles, direct=True)

    def read_grasp_geometry(self, *, effector, opening=1.):
        if self.grasp_geometry is None:
            raise OperationStopped('unknown', 'X5 grasp geometry is not configured')
        return geometry_at_opening(self.grasp_geometry['effectors'][effector], opening)

    def infer_grasps(self, points, *, effector, opening=1.):
        return infer_grasps(self.grasp_model_endpoint, self.read_grasp_geometry(effector=effector, opening=opening), points)

    def set_motion_scene(self, *, effector, carried=None, contact=None):
        if carried is not None:
            local = rebase_pose(carried.pose, self.read_tcp(effector=effector), Pose((0., 0., 0.), (0., 0., 0., 1.)))
            carried = Region(carried.sequence, local, carried.extent)
        self.motion_scenes[effector] = {'carried': carried, 'contact': contact}
        return {'status': 'configured', **self.read_motion_scene(effector=effector)}

    def read_motion_scene(self, *, effector):
        scene = self.motion_scenes[effector]
        carried = scene['carried']
        if carried is not None:
            world = rebase_pose(carried.pose, Pose((0., 0., 0.), (0., 0., 0., 1.)), self.read_tcp(effector=effector))
            carried = Region(carried.sequence, world, carried.extent)
        return {'carried': carried, 'contact': scene['contact']}

    def set_gripper(self, opening, *, effector, duration_s=.8, tolerance=.05):
        result = super().set_gripper(opening, effector=effector, duration_s=duration_s, tolerance=tolerance)
        if opening > .95 and (result.success or result.command_accepted):
            self.motion_scenes[effector]['carried'] = None
        return result


def _x5_planner_description(urdf: Path, mounts: list, robot_config: Mapping,
                            directory: Path, tcp_offset_m: float) -> dict:
    """Build the cuRobo model from public X5 assets, without a task scene."""
    if len(mounts) != len(HANDS):
        raise ValueError('The public X5 installation must provide both arm mounts')

    source = ET.parse(urdf).getroot()
    for mesh in source.iter('mesh'):
        mesh.set('filename', _x5_mesh_path(mesh.attrib['filename'], urdf))

    arm_joints = robot_config['arm_joints_name']
    finger_joints = robot_config['gripper_joints_name']
    controlled_joints = set(arm_joints) | set(finger_joints)
    source_limits, adjacent_links, children = {}, [], set()
    for joint in source.findall('joint'):
        name = joint.attrib['name']
        parent, child = joint.find('parent'), joint.find('child')
        if child is None or 'link' not in child.attrib:
            raise ValueError('Native ARX-X5 URDF joint is missing its child link')
        child_link = child.attrib['link']
        children.add(child_link)
        if parent is not None:
            adjacent_links.append((parent.attrib['link'], child_link))
        if name in controlled_joints:
            limit = joint.find('limit')
            if limit is None:
                raise ValueError(f'Public X5 model has no joint limits for {name}')
            source_limits[name] = float(limit.attrib['lower']), float(limit.attrib['upper'])
    roots = {link.attrib['name'] for link in source.findall('link')} - children
    if len(roots) != 1:
        raise ValueError('Native ARX-X5 URDF must have exactly one root link')
    root = roots.pop()

    calibration = urdf.with_name('curobo_tmp.yml')
    collision = yaml.safe_load(calibration.read_text())['robot_cfg']['kinematics'] if calibration.is_file() else {}
    ignored_links = collision.get('self_collision_ignore', {})
    source_spheres = collision.get('collision_spheres', {})

    merged = ET.Element('robot', {'name': 'disproof_rua_official_x5'})
    ET.SubElement(merged, 'link', {'name': 'disproof_rua_world'})
    joint_limits, tcp_bindings = {}, {}
    collision_spheres, disabled_pairs = {}, []
    tcp_quaternion = Rotation.from_matrix(LINK_FROM_TCP).as_quat().tolist()
    for hand, mount in zip(HANDS, mounts):
        prefix = f'{hand}_'
        _append_x5_arm(merged, source, root, mount, prefix)

        joint_limits.update({prefix + name: list(limit) for name, limit in source_limits.items()})
        tcp_bindings[hand] = {'arm_joints': [prefix + name for name in arm_joints],
                              'finger_joints': [prefix + name for name in finger_joints],
                              'tcp_body': prefix + robot_config['ee_link'],
                              'tcp_position': [tcp_offset_m, 0., 0.], 'tcp_quaternion': tcp_quaternion}
        collision_spheres.update({prefix + link: spheres for link, spheres in source_spheres.items()})
        disabled_pairs.extend((prefix + parent, prefix + child) for parent, child in adjacent_links)
        disabled_pairs.extend((prefix + first, prefix + second)
                              for first, others in ignored_links.items() for second in others)

    joint_groups = [[name] for binding in tcp_bindings.values()
                    for name in (*binding['arm_joints'], *binding['finger_joints'])]
    finger_groups = [binding['finger_joints'] for binding in tcp_bindings.values()]
    finger_positions = {name: joint_limits[name] for fingers in finger_groups for name in fingers}
    path = directory / 'dual_x5.urdf'
    ET.ElementTree(merged).write(path)
    return {'format': 'urdf', 'path': str(path), 'joint_groups': joint_groups,
            'joint_limits': joint_limits, 'disabled_collision_pairs': disabled_pairs,
            'collision_spheres': collision_spheres,
            **tcp_bindings[HANDS[0]], 'tcp_bindings': tcp_bindings,
            'finger_groups': finger_groups, 'finger_positions': finger_positions}


def _x5_mesh_path(filename: str, urdf: Path) -> str:
    # The merged URDF lives outside the RoboDojo asset tree.
    path = Path(filename.removeprefix('file://').removeprefix('package://'))
    candidates = []
    for root in urdf.parents:
        candidates.append(root / path)
        if len(path.parts) > 1:
            candidates.append(root.joinpath(*path.parts[1:]))
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate.resolve())
    raise ValueError(f'Native ARX-X5 mesh is missing: {filename}')


def _append_x5_arm(merged: ET.Element, source: ET.Element, root: str, mount: Mapping, prefix: str) -> None:
    arm = deepcopy(source)
    for element in arm.iter():
        if element.tag in {'link', 'joint', 'material'} and (name := element.get('name')):
            element.set('name', prefix + name)
        if element.tag in {'parent', 'child', 'mimic'} and (link := element.get('link')):
            element.set('link', prefix + link)
        if element.tag == 'mimic' and (joint := element.get('joint')):
            element.set('joint', prefix + joint)

    w, x, y, z = mount['default_root_rot']
    rpy = Rotation.from_quat([x, y, z, w]).as_euler('xyz')
    fixed = ET.SubElement(merged, 'joint', {'name': prefix + 'world', 'type': 'fixed'})
    ET.SubElement(fixed, 'parent', {'link': 'disproof_rua_world'})
    ET.SubElement(fixed, 'child', {'link': prefix + root})
    ET.SubElement(fixed, 'origin', {'xyz': ' '.join(map(str, mount['default_root_pos'])),
                                    'rpy': ' '.join(map(str, rpy))})
    merged.extend(item for item in arm if item.tag in {'link', 'joint', 'material'})


@contextmanager
def open_adapter(config: Mapping):
    """Attach to the XPolicyLab policy process without loading Isaac Sim."""
    urdf = Path(config["x5_urdf"]).resolve(strict=True)
    with ExitStack() as stack:
        peer = stack.enter_context(Client(config["episode_socket"], family="AF_UNIX"))
        first = peer.recv()
        if first["instruction"] != config["case"].get("instruction"):
            raise ValueError("Session task text does not match the official RoboDojo observation")
        episode = OfficialEpisode(peer, first["snapshot"],
                                  Path(config["native_trace"]) if config.get("native_trace") else None)
        robot_type = OfficialRoboDojoRobot
        planner_dir = None
        if config.get("action_type") == "joint":
            planner_dir = Path(stack.enter_context(TemporaryDirectory(prefix='disproof-rua-x5-')))
            obstacles = tuple(Region(0, Pose(tuple(item['position']), tuple(item['quaternion'])),
                                     tuple(item['extent'])) for item in config.get('fixed_obstacles', ()))
            actions = PlannedOfficialActions(episode, urdf, config["gripper_scale"], config["gripper_sign"],
                                             config['x5_robot_config'], obstacles)
            description = _x5_planner_description(urdf, config['x5_mounts'], config['x5_robot_config'],
                                                  planner_dir, actions.offset_m)
            actions.planner = CuroboPlanner(config['curobo_python'], planner_dir, description,
                                            actions.read_planning_state, device=config.get('curobo_device', 'cuda:0'),
                                            frequency=actions.frequency)
            stack.callback(actions.planner.close)
            actions.verify_planner_frame(description)
            robot_type = PlannedOfficialRoboDojoRobot
        else:
            actions = OfficialRobotActions(episode, urdf, config["gripper_scale"], config["gripper_sign"])
        camera_actions = OfficialCameraActions(episode)
        setup = AdapterSetup(
            RobotSpec(robot_type, actions, {"effectors": {
                hand: actions.read_gripper_width(effector=hand) for hand in HANDS},
                "base_pose": Pose((0., 0., 0.), (0., 0., 0., 1.))}),
            {name: CameraSpec(OfficialRoboDojoCamera, camera_actions) for name in episode.snapshot["cameras"]},
            evaluator=episode, private_paths=(Path(config["episode_socket"]).parent,
                                               *((planner_dir,) if planner_dir else ())),
        )
        if config.get('segmentation_endpoint'):
            setup = with_segmentation(setup, config['segmentation_endpoint'],
                                      reconstruction_endpoint=config.get('reconstruction_endpoint'),
                                      capture_views=lambda: episode.snapshot['cameras'])
        if isinstance(actions, PlannedOfficialActions) and config.get('grasp_model_endpoint'):
            setup = with_grasp_model(setup, config['grasp_model_endpoint'], config['grasp_geometry_path'])
        yield setup
