"""Bind optional external grasp inference to explicitly calibrated gripper hardware."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import httpx
import numpy as np

from disproof_rua.client import decode, device_capabilities, encode
from disproof_rua.robot import Robot
from disproof_rua.robot.skills.grasp_proposals import GraspProposals
from disproof_rua.types import AdapterSetup, OperationStopped, action_interfaces


def geometry_at_opening(geometry: dict, opening: float = 1.) -> dict:
    """Evaluate calibrated linear jaw travel, without changing the simulator.

    Bodies are calibrated fully open. Each finger's closing_translation_m is
    its measured displacement from open to closed in the gripper-base frame.
    Missing travel calibration permits the original fully open geometry only.
    """
    if not np.isfinite(opening) or not 0 <= opening <= 1:
        raise ValueError('Gripper geometry opening must be in [0, 1]')
    bodies = []
    for body in geometry['collision_bodies']:
        if body['role'] != 'finger' or opening == 1:
            bodies.append(body)
            continue
        if 'closing_translation_m' not in body:
            raise OperationStopped('unknown', 'Narrow entry needs calibrated finger travel')
        shift = (1 - opening) * np.asarray(body['closing_translation_m'], dtype=float)
        planes = np.asarray(body['planes'], dtype=float).copy()
        planes[:, 3] -= planes[:, :3] @ shift
        bodies.append({**body, 'bounds': (np.asarray(body['bounds']) + shift).tolist(),
                       'planes': planes.tolist()})
    sweep = dict(geometry['sweep_volume_params'])
    if opening != 1:
        # The model conditions on both entry and halfway-closed volumes. Move
        # both through calibrated linear travel, including their centres.
        for field in ('extents', 'offset'):
            opened = np.asarray(sweep[field + '_open'], dtype=float)
            mid = np.asarray(sweep[field + '_mid'], dtype=float)
            entry = mid + (2 * opening - 1) * (opened - mid)
            halfway = mid + (opening - 1) * (opened - mid)
            if field == 'extents':
                entry[0], halfway[0] = max(.0001, entry[0]), max(.0001, halfway[0])
            sweep[field + '_open'] = entry.tolist()
            sweep[field + '_mid'] = halfway.tolist()
    return {**geometry, 'collision_bodies': bodies, 'sweep_volume_params': sweep,
            'entry_opening': opening,
            'opening_calibrated': all('closing_translation_m' in body
                for body in geometry['collision_bodies'] if body['role'] == 'finger')}


def infer_grasps(endpoint: str | None, geometry: dict | None, points: np.ndarray) -> dict:
    """Run official inference; leave candidate choice and geometry checks to Skills."""
    if endpoint is None or geometry is None:
        raise OperationStopped('unknown', 'Grasp inference is not configured for this device')
    try:
        reply = httpx.post(endpoint.rstrip('/') + '/grasps', json=encode({
            'points': points, 'sweep_volume_params': geometry['sweep_volume_params']}),
            timeout=50, trust_env=False)
        data = decode(reply.json())
        if reply.is_error or 'error' in data:
            raise OperationStopped('unknown', str(data.get('error', reply.status_code)))
        prediction = data['value']
        expected = hashlib.sha256(np.asarray(points, dtype=np.float32).tobytes()).hexdigest()
        if prediction['provenance']['points_sha256'] != expected:
            raise ValueError('Grasp prediction belongs to a different observed cloud')
        poses, scores = prediction['grasps'], prediction['scores']
        if poses.shape != (len(scores), 4, 4) or not np.isfinite(poses).all() or not np.isfinite(scores).all():
            raise ValueError('Invalid grasp model output')
        return prediction
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        raise OperationStopped('unknown', f'Grasp inference unavailable: {exc}') from exc


def with_grasp_model(setup: AdapterSetup, endpoint: str | None,
                     geometry_path: str | None) -> AdapterSetup:
    """Expose the parallel Skill only for configured, calibrated native hardware."""
    if endpoint is None and geometry_path is None:
        return setup
    if geometry_path is None:
        raise ValueError('Grasp inference requires a hardware geometry calibration file')
    path = Path(geometry_path).expanduser().resolve()
    geometry = json.loads(path.read_text())
    if len(setup.robot.parameters.get('effectors', {})) > 1 and 'effectors' not in geometry:
        raise ValueError('Multi-effector hardware needs an explicitly named calibration for each hand')
    bindings = geometry.get('effectors', {'arm': geometry})
    if not isinstance(bindings, dict) or not bindings:
        raise ValueError('Gripper calibration needs at least one effector')
    if 'effectors' in geometry and set(bindings) != set(setup.robot.parameters['effectors']):
        raise ValueError('Gripper calibration must cover the assembled effectors exactly')
    for binding in bindings.values():
        for key in ('sweep_volume_params', 'model_base_to_native_tcp_m',
                    'collision_bodies', 'collision_radius_m'):
            if key not in binding:
                raise ValueError(f'Gripper calibration is missing {key}')
        if any(body.get('role') not in ('palm', 'finger') for body in binding['collision_bodies']):
            raise ValueError('Declare each collision body role as palm or finger in hardware calibration')
        if not isinstance(binding.get('symmetric_jaws', False), bool):
            raise ValueError('symmetric_jaws must be an explicit hardware boolean')
    actions = setup.robot.actions
    actions.grasp_model_endpoint = endpoint
    actions.grasp_geometry = geometry
    capabilities = device_capabilities(setup.robot.device_type)
    robot = type('GraspEnabled' + setup.robot.device_type.__name__,
                 (GraspProposals, *capabilities, Robot),
                 {'required_actions': action_interfaces(setup.robot.device_type)})
    return replace(setup, robot=replace(setup.robot, device_type=robot),
                   private_paths=(*setup.private_paths, path))
