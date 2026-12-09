"""Coordinate transforms at the dataset and controller boundaries."""

import numpy as np


TOOL = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float64)


def transform(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape == (3, 4):
        matrix = np.vstack((matrix, [0, 0, 0, 1]))
    if matrix.shape != (4, 4) or not (
        np.isfinite(matrix).all()
        and np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-5)
        and np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-4)
        and np.isclose(np.linalg.det(matrix[:3, :3]), 1, atol=1e-4)
    ):
        raise ValueError("Expected a finite rigid camera transform")
    return matrix


def head_to_base(matrix, convention):
    matrix = transform(matrix)
    if convention == "opencv_world_to_camera":
        return np.linalg.inv(matrix)
    if convention == "gl_camera_to_world":
        return matrix @ np.diag([1, -1, -1, 1])
    raise ValueError(f"Unknown extrinsic convention {convention}")


def matrix_row(values, index):
    return values[index] if values.ndim == 3 else values[...]


def wxyz_matrix(quat):
    quat = np.asarray(quat, dtype=np.float64)
    norm = np.linalg.norm(quat, axis=-1)
    if not np.allclose(norm, 1, atol=1e-4):
        raise ValueError("Expected finite unit WXYZ quaternions")
    w, x, y, z = np.moveaxis(quat / norm[..., None], -1, 0)
    return np.stack((
        1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y),
        2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x),
        2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y),
    ), axis=-1).reshape(*quat.shape[:-1], 3, 3)


def rotation6d(matrix):
    return np.concatenate((matrix[..., :, 0], matrix[..., :, 1]), axis=-1)


def matrix6d(columns):
    x, y = np.split(np.asarray(columns, dtype=np.float64), 2, axis=-1)
    x = x / np.linalg.norm(x, axis=-1, keepdims=True)
    y = y - (x*y).sum(-1, keepdims=True)*x
    y = y / np.linalg.norm(y, axis=-1, keepdims=True)
    matrix = np.stack((x, y, np.cross(x, y)), axis=-1)
    if not np.isfinite(matrix).all():
        raise ValueError("Invalid rot6d basis")
    return matrix


def pose6d(pose, *, tool_axes=False):
    rotation = wxyz_matrix(pose[..., 3:])
    if tool_axes:
        rotation = rotation @ TOOL
    return np.concatenate((pose[..., :3], rotation6d(rotation)), axis=-1)


def tool_wire(values, *, to_model):
    from scipy.spatial.transform import Rotation

    result = np.array(values, dtype=np.float32, copy=True)
    arms = result.reshape(-1, 8)
    if to_model:
        rotation = wxyz_matrix(arms[:, 3:7]) @ TOOL
        arms[:, 3:7] = Rotation.from_matrix(rotation).as_quat()
    else:
        rotation = Rotation.from_quat(arms[:, 3:7]).as_matrix() @ TOOL.T
        arms[:, 3:7] = Rotation.from_matrix(rotation).as_quat()[:, [3, 0, 1, 2]]
    return result
