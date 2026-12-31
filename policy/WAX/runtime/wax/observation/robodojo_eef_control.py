import numpy as np


def rotation_6d_to_matrix(rotation_6d: np.ndarray) -> np.ndarray:
    """Convert ``[..., 6]`` column-major 6D rotations to ``[..., 3, 3]``.

    The two halves are the first and second *columns* of the target matrix, as
    produced by ``np.concatenate((rotation[..., :, 0], rotation[..., :, 1]))``.
    Gram-Schmidt re-orthonormalizes them, which a diffusion model's raw output
    generally is not.
    """

    value = np.asarray(rotation_6d, dtype=np.float64)
    if value.shape[-1] != 6:
        raise ValueError(f"rotation_6d must end with 6 channels, got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError("rotation_6d contains NaN or infinity")

    first = value[..., 0:3]
    second = value[..., 3:6]

    first_norm = np.linalg.norm(first, axis=-1, keepdims=True)
    if (first_norm <= 1e-8).any():
        raise ValueError("rotation_6d first column is degenerate")
    basis_x = first / first_norm

    projection = np.sum(basis_x * second, axis=-1, keepdims=True)
    residual = second - projection * basis_x
    residual_norm = np.linalg.norm(residual, axis=-1, keepdims=True)
    if (residual_norm <= 1e-8).any():
        raise ValueError("rotation_6d columns are collinear")
    basis_y = residual / residual_norm

    basis_z = np.cross(basis_x, basis_y)
    return np.stack((basis_x, basis_y, basis_z), axis=-1)


def matrix_to_rotation_6d(matrix: np.ndarray) -> np.ndarray:
    """Inverse of :func:`rotation_6d_to_matrix` for round-trip checks."""

    value = np.asarray(matrix, dtype=np.float64)
    if value.shape[-2:] != (3, 3):
        raise ValueError(f"matrix must end with [3, 3], got {value.shape}")
    return np.concatenate((value[..., :, 0], value[..., :, 1]), axis=-1)
