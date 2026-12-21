from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


class InvalidMotion(ValueError):
    """A numerical fault in one well-formed observation or prediction."""


def normalized_grip(value):
    grip = np.asarray(value, dtype=np.float64)
    if not np.isfinite(grip).all() or np.any((grip < -1e-6) | (grip > 1 + 1e-6)):
        raise InvalidMotion("expected normalized gripper in [0,1]")
    return np.clip(grip, 0.0, 1.0)


def _finite(value, shape, name):
    value = np.asarray(value, dtype=np.float64)
    if value.shape[-len(shape) :] != shape:
        raise ValueError(f"{name} must have trailing shape {shape}")
    if not np.isfinite(value).all():
        raise InvalidMotion(f"{name} must be finite with trailing shape {shape}")
    return value


def pose7_to_matrix(pose):
    """Simulator convention: xyz, quaternion wxyz."""
    pose = _finite(pose, (7,), "pose7")
    if np.any(np.linalg.norm(pose[..., 3:], axis=-1) < 1e-12):
        raise InvalidMotion("zero quaternion")
    result = np.broadcast_to(np.eye(4), pose.shape[:-1] + (4, 4)).copy()
    result[..., :3, :3] = (
        Rotation.from_quat(pose[..., [4, 5, 6, 3]].reshape(-1, 4))
        .as_matrix()
        .reshape(pose.shape[:-1] + (3, 3))
    )
    result[..., :3, 3] = pose[..., :3]
    return result


def matrix_to_pose7(matrix):
    matrix = _finite(matrix, (4, 4), "transform")
    quat = Rotation.from_matrix(matrix[..., :3, :3].reshape(-1, 3, 3)).as_quat()
    quat = quat[..., [3, 0, 1, 2]].reshape(matrix.shape[:-2] + (4,))
    return np.concatenate((matrix[..., :3, 3], quat), axis=-1)


def matrix_to_pose9(matrix):
    matrix = _finite(matrix, (4, 4), "transform")
    return np.concatenate(
        (matrix[..., :3, 3], matrix[..., :2, :3].reshape(matrix.shape[:-2] + (6,))), axis=-1
    )


def pose9_to_matrix(pose):
    pose = _finite(pose, (9,), "pose9")
    a, b = (pose[..., 3:6], pose[..., 6:9])
    norm = np.linalg.norm(a, axis=-1, keepdims=True)
    if np.any(norm < 1e-12):
        raise InvalidMotion("degenerate first rotation row")
    a = a / norm
    b = b - np.sum(a * b, axis=-1, keepdims=True) * a
    norm = np.linalg.norm(b, axis=-1, keepdims=True)
    if np.any(norm < 1e-12):
        raise InvalidMotion("degenerate second rotation row")
    b = b / norm
    result = np.broadcast_to(np.eye(4), pose.shape[:-1] + (4, 4)).copy()
    result[..., :3, :3] = np.stack((a, b, np.cross(a, b)), axis=-2)
    result[..., :3, 3] = pose[..., :3]
    return result


def relative_eef(reference, target):
    """Cumulative local SE(3) targets; keep absolute target gripper values."""
    reference = _finite(reference, (20,), "reference")
    target = _finite(target, (20,), "target")
    result = target.copy()
    for start in (0, 10):
        transform = np.linalg.inv(
            pose9_to_matrix(reference[..., start : start + 9])
        ) @ pose9_to_matrix(target[..., start : start + 9])
        result[..., start : start + 9] = matrix_to_pose9(transform)
    return result


def absolute_eef(reference, relative):
    reference = _finite(reference, (20,), "reference")
    relative = _finite(relative, (20,), "relative")
    result = relative.copy()
    for start in (0, 10):
        transform = pose9_to_matrix(reference[..., start : start + 9]) @ pose9_to_matrix(
            relative[..., start : start + 9]
        )
        result[..., start : start + 9] = matrix_to_pose9(transform)
    return result


def pose_error(actual, target):
    """Return position error in metres and geodesic rotation error in degrees."""
    actual = _finite(actual, (4, 4), "actual")
    target = _finite(target, (4, 4), "target")
    position = np.linalg.norm(actual[..., :3, 3] - target[..., :3, 3], axis=-1)
    rotation = actual[..., :3, :3] @ np.swapaxes(target[..., :3, :3], -1, -2)
    angle = Rotation.from_matrix(rotation.reshape(-1, 3, 3)).magnitude()
    return (position, np.rad2deg(angle).reshape(position.shape))


class X5Kinematics:
    """Read the exact six-joint URDF chain; no hard-coded DH parameters."""

    def __init__(self, urdf):
        self.urdf = Path(urdf).resolve()
        raw = self.urdf.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        joints = {j.find("child").get("link"): j for j in ET.fromstring(raw).findall("joint")}
        chain, link = ([], "link6")
        while link != "base_link":
            joint = joints[link]
            chain.append(joint)
            link = joint.find("parent").get("link")
        chain.reverse()
        self.joint_names = tuple((j.get("name") for j in chain))
        if self.joint_names != tuple((f"joint{i}" for i in range(1, 7))):
            raise ValueError(f"unexpected X5 chain: {self.joint_names}")
        self.chain = []
        for joint in chain:
            if joint.get("type") not in ("revolute", "continuous"):
                raise ValueError("X5 conversion expects six revolute joints")
            origin = joint.find("origin")
            transform = np.eye(4)
            transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            transform[:3, :3] = Rotation.from_euler(
                "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            ).as_matrix()
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            if not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-12:
                raise ValueError("invalid joint axis")
            self.chain.append((transform, axis / np.linalg.norm(axis)))

    def forward(self, q):
        q = _finite(q, (6,), "X5 joints")
        result = np.broadcast_to(np.eye(4), q.shape[:-1] + (4, 4)).copy()
        for i, (origin, axis) in enumerate(self.chain):
            motion = np.broadcast_to(np.eye(4), result.shape).copy()
            motion[..., :3, :3] = (
                Rotation.from_rotvec((q[..., i, None] * axis).reshape(-1, 3))
                .as_matrix()
                .reshape(q.shape[:-1] + (3, 3))
            )
            result = result @ origin @ motion
        return result

    def convert(self, joints):
        joints = _finite(joints, (14,), "bimanual joints")
        grips = normalized_grip(joints[..., [6, 13]])
        return np.concatenate(
            (
                matrix_to_pose9(self.forward(joints[..., 7:13])),
                grips[..., 1:2],
                matrix_to_pose9(self.forward(joints[..., :6])),
                grips[..., :1],
            ),
            axis=-1,
        )
