"""Calibrate X5 grasp geometry from native robot CAD; no task scene is loaded.

Run in an isolated Python with numpy, scipy and PyYAML. The source URDF,
its meshes and robot_config.yml must come from the frozen native asset revision.
"""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import yaml

from adapter.robodojo.geometry import grasp_point_geometry, stl_vertices


LINK_FROM_PUBLIC = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])


def transform(element):
    value = np.eye(4)
    if element is not None:
        value[:3, 3] = np.fromstring(element.get('xyz', '0 0 0'), sep=' ')
        value[:3, :3] = Rotation.from_euler('xyz', np.fromstring(element.get('rpy', '0 0 0'), sep=' ')).as_matrix()
    return value


def calibrate(root: Path) -> dict:
    config = yaml.safe_load((root / 'robot_config.yml').read_text())
    urdf = root / config['urdf_path']
    tree = ET.parse(urdf)
    joints = [tree.find(f"joint[@name='{name}']") for name in config['gripper_joints_name']]
    if len(joints) != 2 or any(joint is None for joint in joints):
        raise ValueError('Expected two named X5 finger joints')
    palm = config['ee_link']
    tcp = grasp_point_geometry(urdf, tuple(config['gripper_joints_name']))
    links: list[tuple[str, np.ndarray, tuple[int, np.ndarray] | None]] = [(palm, np.eye(4), None)]
    closed, opened = [], []
    for side, joint in enumerate(joints):
        assert joint is not None
        parent, child = joint.find('parent'), joint.find('child')
        limits, axis_element = joint.find('limit'), joint.find('axis')
        if parent is None or child is None or limits is None or axis_element is None:
            raise ValueError('Incomplete native X5 finger joint')
        if parent.attrib['link'] != palm or joint.get('type') != 'prismatic':
            raise ValueError('X5 calibration requires parallel prismatic fingers attached to the palm')
        closed.append(float(limits.attrib['lower']))
        opened.append(float(limits.attrib['upper']))
        axis = np.fromstring(axis_element.attrib['xyz'], sep=' ')
        pose = transform(joint.find('origin'))
        displacement = pose[:3, :3] @ axis
        pose[:3, 3] += opened[-1] * displacement
        links.append((child.attrib['link'], pose, (side, displacement)))
    bodies, sides, fingerprints = [], {}, {}
    for name, pose, finger in links:
        link = tree.find(f"link[@name='{name}']")
        if link is None:
            raise ValueError(f'Missing native collision link: {name}')
        for index, collision in enumerate(link.findall('collision')):
            mesh = collision.find('geometry/mesh')
            if mesh is None:
                raise ValueError('X5 calibration requires its native collision CAD meshes')
            path = root / mesh.attrib['filename']
            vertices = np.asarray(stl_vertices(path), dtype=float)
            vertices *= np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
            matrix = pose @ transform(collision.find('origin'))
            vertices = (vertices @ matrix[:3, :3].T + matrix[:3, 3]) @ LINK_FROM_PUBLIC
            hull = ConvexHull(vertices)
            body = {'name': f'{name}_{index}', 'role': 'palm' if finger is None else 'finger',
                    'bounds': [vertices.min(0).tolist(), vertices.max(0).tolist()],
                    'planes': hull.equations.tolist()}
            if finger is not None:
                side, displacement = finger
                body['closing_translation_m'] = ((closed[side] - opened[side]) * displacement @ LINK_FROM_PUBLIC).tolist()
                sides.setdefault(side, []).append(vertices)
            bodies.append(body)
            fingerprints[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    if set(sides) != {0, 1} or not bodies:
        raise ValueError('Missing native palm or finger collision geometry')
    fingers = [np.concatenate(sides[side]) for side in (0, 1)]
    fingers.sort(key=lambda points: float(np.median(points[:, 0])))
    start, tip = tcp['pad_x_bounds_m']
    tips = [points[points[:, 2] >= start - 1e-6] for points in fingers]
    low = np.array([tips[0][:, 0].max(), max(p[:, 1].min() for p in tips), start])
    high = np.array([tips[1][:, 0].min(), min(p[:, 1].max() for p in tips), tip])
    extent = high - low
    if (extent <= 0).any():
        raise ValueError('Native fingers do not establish a shared distal contact volume')
    midway = extent.copy()
    midway[0] -= sum(opened[i] - closed[i] for i in range(2)) / 2
    if midway[0] <= 0:
        raise ValueError('Native half-open finger volume is inconsistent')
    fingerprints[urdf.name] = hashlib.sha256(urdf.read_bytes()).hexdigest()
    fingerprints['robot_config.yml'] = hashlib.sha256((root / 'robot_config.yml').read_bytes()).hexdigest()
    return {'source': 'Frozen native X5 robot-only URDF collision meshes; no scene object geometry',
            'files_sha256': fingerprints, 'symmetric_jaws': False,
            'model_base_to_native_tcp_m': [0., 0., float(tcp['offset_m'])],
            'public_tcp_measurement': tcp,
            'native_legacy_gripper_bias_m': float(config['gripper_bias']),
            'sweep_volume_params': {'extents_open': extent.tolist(), 'offset_open': ((high + low) / 2).tolist(),
                                    'extents_mid': midway.tolist(), 'offset_mid': ((high + low) / 2).tolist(),
                                    'fingertip_depth': float(tip)},
            'collision_bodies': bodies,
            'collision_radius_m': max(float(np.linalg.norm(body['bounds'], axis=1).max()) for body in bodies)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--robot-assets', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    binding = calibrate(args.robot_assets.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'effectors': {'left': binding, 'right': binding}}, indent=2) + '\n')


if __name__ == '__main__':
    main()
