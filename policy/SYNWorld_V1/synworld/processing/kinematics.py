"""Forward kinematics and end-effector features for the two X5 arms."""

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

FloatArray = NDArray[np.float32]

# Each link contributes a translation in meters, a fixed roll in radians and a joint axis.
# Link 6 defines the end-effector frame, before the gripper.
_X5_CHAIN = (
    ((0.0, 0.0, 0.0605), 0.0, 2),
    ((0.02, 0.0, 0.04), 0.0, 1),
    ((-0.264, 0.0, 0.0), 3.1416, 1),
    ((0.245, 0.0, -0.056), 0.0, 1),
    ((0.06775, 0.0005, -0.0865), 0.0, 2),
    ((0.02895, 0.0, 0.0865), -3.1416, 0),
)
_BASE_POSITIONS = np.array([[-0.30, -0.45, 0.765], [0.30, -0.45, 0.765]])


def _rotation_matrices(quaternions: FloatArray) -> FloatArray:
    """Normalize scalar-first quaternions and form rotation matrices in FP32."""
    normalized = quaternions / np.max(np.abs(quaternions), axis=-1, keepdims=True)
    normalized /= np.linalg.norm(normalized, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(normalized, -1, 0)
    entries = (
        1 - 2 * (y * y + z * z),
        2 * (x * y - z * w),
        2 * (x * z + y * w),
        2 * (x * y + z * w),
        1 - 2 * (x * x + z * z),
        2 * (y * z - x * w),
        2 * (x * z - y * w),
        2 * (y * z + x * w),
        1 - 2 * (x * x + y * y),
    )
    return np.stack(entries, axis=-1).reshape((*quaternions.shape[:-1], 3, 3))


# Express poses in each arm's right/down/forward frame.
_AXES = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], dtype=np.float32)
_BASE_ROTATION = _rotation_matrices(np.array([0.707, 0, 0, 0.707], dtype=np.float32))
_WORLD_TO_LOCAL = _AXES @ _BASE_ROTATION.T


def _forward_kinematics(joints: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Convert [ticks, 12] joint angles in radians to world positions and orientations."""
    arms = joints.reshape(-1, 2, 6)
    position = _BASE_POSITIONS
    rotation = Rotation.from_euler("z", np.full((2 * len(arms), 1), np.pi / 2))
    for i, (offset, roll, axis) in enumerate(_X5_CHAIN):
        position = position + rotation.apply(offset).reshape(-1, 2, 3)
        if roll:
            rotation = rotation * Rotation.from_euler("x", roll)
        rotation = rotation * Rotation.from_rotvec(arms[..., i].reshape(-1, 1) * np.eye(3)[axis])
    # Keep the chain in FP64 and round before converting its quaternions to matrices.
    quaternions = rotation.as_quat(scalar_first=True).reshape(-1, 2, 4).astype(np.float32)
    return position.astype(np.float32), _rotation_matrices(quaternions)


def pose_features(joints: FloatArray, grippers: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return motion for each interval and the absolute pose at the final tick.

    Each arm contributes XYZ, a rotation vector and one gripper measurement.
    Translations use adjacent ticks. Rotations are relative to the latest measurement.
    """
    positions, rotations = _forward_kinematics(joints)
    motion, current = [], []
    for arm, base in enumerate(_BASE_POSITIONS.astype(np.float32)):
        offsets = positions[:, arm] - base
        xyz = offsets @ _WORLD_TO_LOCAL.T
        orientation = _WORLD_TO_LOCAL @ rotations[:, arm] @ _AXES.T
        relative = orientation[:-1] @ orientation[-1].T
        vectors = Rotation.from_matrix(relative).as_rotvec().astype(np.float32)
        grip = grippers[:, arm : arm + 1]
        motion.extend((np.diff(xyz, axis=0), vectors, grip[:-1]))

        # Preserve the single-row FP32 matrix product for the absolute pose.
        final_xyz = offsets[-1:] @ _WORLD_TO_LOCAL.T
        final_vector = Rotation.from_matrix(orientation[-1:]).as_rotvec().astype(np.float32)
        current.extend((final_xyz, final_vector, grip[-1:]))
    return np.concatenate(motion, axis=-1), np.concatenate(current, axis=-1)[0]
