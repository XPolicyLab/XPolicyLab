"""Export a compiled MuJoCo robot's scalar joints and colliders to URDF."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def _vector(value) -> str:
    return ' '.join(str(float(x)) for x in value)


def _origin(element, xyz, orientation=None):
    attributes = {'xyz': _vector(xyz)}
    if orientation is not None:
        attributes['rpy'] = _vector(orientation.as_euler('xyz'))
    ET.SubElement(element, 'origin', attributes)


def _joint(robot, name, kind, parent, child, xyz, orientation=None, *, axis=None, limits=None):
    joint = ET.SubElement(robot, 'joint', name=name, type=kind)
    ET.SubElement(joint, 'parent', link=parent)
    ET.SubElement(joint, 'child', link=child)
    _origin(joint, xyz, orientation)
    if axis is not None:
        ET.SubElement(joint, 'axis', xyz=_vector(axis))
    if limits is not None:
        low, high = limits
        ET.SubElement(joint, 'limit', lower=str(float(low)), upper=str(float(high)), effort='100',
                      velocity='2' if kind == 'revolute' else '0.25')


def _mesh(model, geom, directory: Path) -> Path:
    mesh = int(model.geom_dataid[geom])
    if mesh < 0:
        raise ValueError('Compiled robot mesh has no vertices')
    start = model.mesh_vertadr[mesh]
    vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
    start = model.mesh_faceadr[mesh]
    faces = model.mesh_face[start:start + model.mesh_facenum[mesh]]
    path = directory / f'robot_geom_{geom}.obj'
    with path.open('w') as stream:
        for point in vertices:
            stream.write(f'v {_vector(point)}\n')
        for face in faces:
            stream.write('f ' + ' '.join(str(int(index) + 1) for index in face) + '\n')
    return path


def _colliders(model, body_id, link, directory):
    start = int(model.body_geomadr[body_id])
    for geom in range(start, start + int(model.body_geomnum[body_id])):
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        size = model.geom_size[geom]
        centre = model.geom_pos[geom]
        rotation = Rotation.from_quat(np.roll(model.geom_quat[geom], -1))
        kind = int(model.geom_type[geom])
        if kind == 2:
            primitives = [('sphere', {'radius': str(float(size[0]))}, centre)]
        elif kind in (3, 5):
            primitives = [('cylinder', {'radius': str(float(size[0])), 'length': str(float(2 * size[1]))}, centre)]
            if kind == 3:
                for end in (-1, 1):
                    point = centre + rotation.apply([0., 0., end * size[1]])
                    primitives.append(('sphere', {'radius': str(float(size[0]))}, point))
        elif kind in (4, 6):
            primitives = [('box', {'size': _vector(2 * size)}, centre)]
        elif kind == 7:
            primitives = [('mesh', {'filename': str(_mesh(model, geom, directory))}, centre)]
        else:
            raise ValueError(f'Unsupported compiled robot collider type {kind}')
        for i, (shape, attributes, position) in enumerate(primitives):
            collider = ET.SubElement(link, 'collision', name=f'geom_{geom}_{i}')
            _origin(collider, position, rotation)
            ET.SubElement(ET.SubElement(collider, 'geometry'), shape, attributes)


def export_robot(model, robot_mjcf: str, directory: Path) -> tuple[Path, list[str]]:
    """Preserve compiled body frames and the zero reference of every retained joint.

    The MJCF subtree selects robot bodies. The compiled model supplies actual
    axes, local transforms and collision geometry, not scene bodies.
    """
    world = ET.fromstring(robot_mjcf).find('worldbody')
    if world is None:
        raise ValueError('Hardware MJCF has no worldbody')
    robot = ET.Element('robot', name='disproof_rua_robot')
    root = 'disproof_rua_hardware_world'
    ET.SubElement(robot, 'link', name=root)
    joints = []

    def add_body(node, parent):
        name = node.attrib['name']
        body_id = model.body_name2id(name)
        origin = model.body_pos[body_id]
        orientation = Rotation.from_quat(np.roll(model.body_quat[body_id], -1))
        link = ET.SubElement(robot, 'link', name=name)
        start = int(model.body_jntadr[body_id])
        previous = parent
        local_offset = np.zeros(3)
        for index in range(start, start + int(model.body_jntnum[body_id])):
            joint = model.joint_id2name(index)
            kind = {2: 'prismatic', 3: 'revolute'}.get(int(model.jnt_type[index]))
            if kind is None or not joint:
                raise ValueError(f'Hardware body {name} has an unsupported non-scalar joint')
            frame = f'disproof_rua_joint_{index}'
            ET.SubElement(robot, 'link', name=frame)
            point = model.jnt_pos[index]
            axis = model.jnt_axis[index]
            ref = float(model.qpos0[model.jnt_qposadr[index]])
            if previous == parent:
                offset = origin + orientation.apply(point)
                rotation = orientation
            else:
                offset = point - local_offset
                rotation = Rotation.identity()
            if kind == 'revolute':
                rotation = rotation * Rotation.from_rotvec(-ref * axis)
            else:
                offset = offset - ref * rotation.apply(axis)
            limits = model.jnt_range[index] if model.jnt_limited[index] else (
                [-np.pi, np.pi] if kind == 'revolute' else [-10., 10.])
            _joint(robot, joint, kind, previous, frame, offset, rotation, axis=axis, limits=limits)
            joints.append(joint)
            local_offset = point
            previous = frame
        if previous == parent:
            _joint(robot, f'disproof_rua_body_{body_id}', 'fixed', parent, name, origin, orientation)
        else:
            _joint(robot, f'disproof_rua_body_{body_id}', 'fixed', previous, name, -local_offset)
        _colliders(model, body_id, link, directory)
        for child in node.findall('body'):
            add_body(child, name)

    for node in world.findall('body'):
        add_body(node, root)
    if not joints:
        raise ValueError('Hardware MJCF has no compiled robot joints')
    path = directory / 'hardware.urdf'
    ET.ElementTree(robot).write(path, encoding='unicode')
    return path, joints
