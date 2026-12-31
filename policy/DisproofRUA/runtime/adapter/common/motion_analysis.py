"""Bind device actions to the shared cuRobo process."""
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
import select
import subprocess
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

from adapter.common.mujoco_model import export_robot
from disproof_rua.client import device_capabilities
from disproof_rua.robot import Feasibility, Robot
from disproof_rua.types import AdapterSetup, OperationStopped, Pose, Region


def pose_dict(pose: Pose) -> dict:
    return {'position': list(pose.position), 'quaternion': list(pose.quaternion)}


def _named_poses(poses: dict) -> dict[str, Pose]:
    return {name: Pose(tuple(pose['position']), tuple(pose['quaternion'])) for name, pose in poses.items()}


def region_dict(region: Region | None) -> dict | None:
    if region is None:
        return None
    return {'pose': pose_dict(region.pose), 'extent': list(region.extent)}


class CuroboPlanner:
    """Own one model and subprocess for the lifetime of an adapter connection."""
    def __init__(self, python: str, directory: Path, description: dict, read_state, *,
                 device: str = "cuda:0", frequency: float = 25.):
        self.read_state = read_state
        self.description = description
        self.finger_positions = description.get('finger_positions', {})
        root = Path(__file__).resolve().parents[2]
        self.log = (directory / 'worker.log').open('w+')
        try:
            self.process = subprocess.Popen([python, '-u', '-B', '-m', 'adapter.common.curobo_worker'],
                cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)
        except BaseException:
            self.log.close()
            raise
        try:
            self.request({'initialize': description, 'device': device, 'frequency': frequency}, timeout=180.)
        except BaseException:
            self.close()
            raise

    def request(self, payload: dict, *, timeout: float = 90.) -> dict:
        process = self.process
        if process.poll() is not None or process.stdin is None or process.stdout is None:
            raise OperationStopped('unknown', 'cuRobo worker is not running')
        try:
            process.stdin.write(json.dumps(payload, allow_nan=False) + '\n')
            process.stdin.flush()
            if not select.select([process.stdout], [], [], timeout)[0]:
                raise TimeoutError('cuRobo exceeded its calculation deadline')
            line = process.stdout.readline()
            if not line:
                raise RuntimeError('cuRobo worker closed its output')
            reply = json.loads(line)
        except (OSError, ValueError, TimeoutError, RuntimeError) as exc:
            self.close()  # A late reply must never become the next query's result.
            detail = Path(self.log.name).read_text(errors='replace')[-1500:].strip()
            message = f'cuRobo unavailable: {exc}'
            if detail:
                message += ' | Worker diagnostics: ' + detail
            raise OperationStopped('unknown', message) from exc
        if 'error' in reply:
            raise OperationStopped('unknown', f"cuRobo could not evaluate the request: {reply['error']}")
        return reply

    def analyze(self, targets: list[Pose], points: np.ndarray, *, carried: Region | None,
                contact: Region | None, opening: float | None = None,
                gripper_joints: dict[str, float] | None = None, effector: str | None = None,
                obstacles: Iterable[Region] = (), direct: bool = False) -> dict:
        if opening is not None:
            if not np.isfinite(opening) or not 0 <= opening <= 1:
                raise ValueError('Use a normalized gripper opening in [0, 1]')
            if gripper_joints is None:
                positions = self.finger_positions
                if effector is not None:
                    binding = self.description.get('tcp_bindings', {}).get(effector)
                    if binding is not None:
                        positions = {name: positions[name] for name in binding['finger_joints'] if name in positions}
                if not positions:
                    raise ValueError('Intended opening needs a calibrated native hand binding')
                gripper_joints = {name: closed + opening * (opened - closed)
                                  for name, (closed, opened) in positions.items()}
        elif gripper_joints is not None:
            raise ValueError('Explicit intended finger positions require an opening')
        return self.request({**self.read_state(), 'targets': [pose_dict(pose) for pose in targets],
                             'direct': direct, 'points': np.asarray(points).tolist(), 'carried': region_dict(carried),
                             'contact': region_dict(contact), 'opening': opening,
                             'gripper_joints': gripper_joints, 'effector': effector,
                             'obstacles': [region_dict(region) for region in obstacles]})

    def close(self):
        process = self.process
        if process.stdin is not None and not process.stdin.closed:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if process.stdout is not None:
            process.stdout.close()
        self.log.close()

    def plan(self, targets: Mapping[str, Pose], points: np.ndarray, *, execution_scenes: dict | None = None,
             obstacles: Iterable[Region] = (), direct: bool = False) -> dict:
        """Prepare native joint samples, using only IK and interpolation when direct."""
        return self.request({**self.read_state(), 'plan': {name: pose_dict(pose) for name, pose in targets.items()},
                             'direct': direct,
                             'points': np.asarray(points).tolist(),
                             'execution_scenes': scene_dict(execution_scenes),
                             'obstacles': [region_dict(region) for region in obstacles]})

    def check_joint_path(self, trajectory: list[dict[str, float]], points: np.ndarray, *,
                         execution_scenes: dict | None = None, unbound_effectors=(),
                         obstacles: Iterable[Region] = ()) -> dict:
        """Inspect these exact native joint samples, without solving a second path."""
        return self.request({**self.read_state(), 'joint_path': trajectory,
                             'points': np.asarray(points).tolist(),
                             'execution_scenes': scene_dict(execution_scenes),
                             'unbound_effectors': list(unbound_effectors),
                             'obstacles': [region_dict(region) for region in obstacles]})

    def fk(self, joints: Mapping[str, float], links: Iterable[str]) -> dict[str, Pose]:
        """Compute world poses by link name without changing simulator state."""
        result = self.request({'fk': list(links), 'joints': dict(joints)})
        return _named_poses(result)

    def fk_samples(self, joint_samples: list[dict[str, float]], links: Iterable[str]) -> list[dict[str, Pose]]:
        """Compute world poses for a batch of joint samples in one worker request."""
        result = self.request({'fk_samples': joint_samples, 'links': list(links)})
        poses = result.get('poses')
        if not isinstance(poses, list) or len(poses) != len(joint_samples):
            raise OperationStopped('unknown', 'cuRobo did not return the requested pose samples.')
        return [_named_poses(sample) for sample in poses]


def scene_dict(scenes: dict | None) -> dict:
    return {name: {key: region_dict(scene.get(key)) for key in ('carried', 'contact')}
            for name, scene in (scenes or {}).items()}


def mujoco_description(actions, directory: Path, site: int, arm_joints: list[str],
                       finger_joints: list[str]) -> dict:
    """Describe the compiled robot, excluding native task objects."""
    model = actions.native_env.sim.model
    path, joints = export_robot(model, actions.native_robot.robot_model.get_xml(), directory)
    ranges = {name: model.jnt_range[model.joint_name2id(name)].tolist()
              for name in joints if model.jnt_limited[model.joint_name2id(name)]}
    parent = int(model.site_bodyid[site])
    return {'path': str(path), 'joint_groups': [[name] for name in joints],
            'arm_joints': arm_joints, 'finger_joints': finger_joints,
            'finger_positions': {name: [0., float(max(ranges[name], key=abs))]
                                 for name in finger_joints if name in ranges
                                 and model.jnt_type[model.joint_name2id(name)] == 2
                                 and ranges[name][0] <= 0 <= ranges[name][1]},
            'joint_limits': ranges, 'tcp_body': model.body_id2name(parent),
            'tcp_position': model.site_pos[site].tolist(),
            'tcp_quaternion': np.roll(model.site_quat[site], -1).tolist()}


@contextmanager
def with_motion_analysis(setup: AdapterSetup, python: str | None, *, site: int,
                         arm_joints: list[str], finger_joints: list[str],
                         frequency: float, device: str = "cuda:0"):
    """Opt in at hardware assembly; native simulator dependencies stay untouched."""
    if python is None:
        yield setup
        return
    with tempfile.TemporaryDirectory(prefix='disproof-rua-motion-') as directory:
        actions = setup.robot.actions
        description = mujoco_description(actions, Path(directory), site, arm_joints, finger_joints)

        def read_state():
            data = actions.native_env.sim.data
            joints = {name: float(data.get_joint_qpos(name))
                      for group in description['joint_groups'] for name in group}
            tcp = Pose(tuple(data.site_xpos[site]), tuple(Rotation.from_matrix(
                data.site_xmat[site].reshape(3, 3)).as_quat()))
            return {'joints': joints, 'tcp': pose_dict(tcp)}

        worker = CuroboPlanner(python, Path(directory), description, read_state, device=device,
                               frequency=frequency)
        try:
            setup.robot.actions.motion_analysis = worker
            capabilities = device_capabilities(setup.robot.device_type)
            robot = type('Analyzed' + setup.robot.device_type.__name__, (Feasibility, *capabilities, Robot), {})
            yield replace(setup, robot=replace(setup.robot, device_type=robot),
                          private_paths=(*setup.private_paths, Path(directory)))
        finally:
            setup.robot.actions.motion_analysis = None
            worker.close()
