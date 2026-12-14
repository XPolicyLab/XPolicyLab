"""ARX5 simulator poses ↔ Giga World Policy EEF20, with explicit rounding.

Quaternion convention is wxyz. Position is relative to the environment origin;
the policy uses each arm's base frame.
"""

import numpy as np

BASE_POSITIONS = {"left": np.array([-.3, -.45, .765]), "right": np.array([.3, -.45, .765])}
BASE_QUATERNION = np.array([.707, 0., 0., .707])
BASE_QUATERNION /= np.linalg.norm(BASE_QUATERNION)


def unit(q):
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1)
    if not np.isfinite(q).all() or (norm < 1e-8).any():
        raise ValueError("Quaternion must be finite and nonzero")
    return q / norm[..., None]


def multiply(a, b):
    w, x, y, z = np.moveaxis(a, -1, 0)
    v, i, j, k = np.moveaxis(b, -1, 0)
    return np.stack((w*v-x*i-y*j-z*k, w*i+x*v+y*k-z*j,
                     w*j-x*k+y*v+z*i, w*k+x*j-y*i+z*v), axis=-1)


def matrix(q):
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                     2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                     2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), axis=-1).reshape(q.shape[:-1]+(3, 3))


def transform(pose, arm, *, to_world):
    pose = np.asarray(pose, dtype=np.float64)
    q = unit(pose[..., 3:])
    base = unit(BASE_QUATERNION)
    rotation = matrix(base)
    if to_world:
        xyz = np.einsum("ij,...j->...i", rotation, pose[..., :3]) + BASE_POSITIONS[arm]
        q = multiply(base, q)
    else:
        xyz = np.einsum("ij,...j->...i", rotation.T, pose[..., :3] - BASE_POSITIONS[arm])
        q = multiply(base * np.array([1., -1., -1., -1.]), q)
    return np.concatenate((xyz, q), axis=-1)


def quaternion_from_columns(columns):
    first, second = columns[..., :3], columns[..., 3:]
    length = np.linalg.norm(first, axis=-1, keepdims=True)
    if (length <= 1e-8).any():
        raise ValueError("Degenerate rotation columns")
    x = first / length
    y = second - np.sum(x * second, axis=-1, keepdims=True) * x
    length = np.linalg.norm(y, axis=-1, keepdims=True)
    if (length <= 1e-8).any():
        raise ValueError("Parallel rotation columns")
    y = y / length
    matrices = np.stack((x, y, np.cross(x, y)), axis=-1)
    result = []
    for r in matrices.reshape(-1, 3, 3):
        trace = float(np.trace(r))
        if trace > 0:
            s = 2 * np.sqrt(trace + 1)
            q = np.array([.25*s, (r[2,1]-r[1,2])/s, (r[0,2]-r[2,0])/s, (r[1,0]-r[0,1])/s])
        elif r[0,0] > r[1,1] and r[0,0] > r[2,2]:
            s = 2 * np.sqrt(1+r[0,0]-r[1,1]-r[2,2])
            q = np.array([(r[2,1]-r[1,2])/s, .25*s, (r[0,1]+r[1,0])/s, (r[0,2]+r[2,0])/s])
        elif r[1,1] > r[2,2]:
            s = 2 * np.sqrt(1+r[1,1]-r[0,0]-r[2,2])
            q = np.array([(r[0,2]-r[2,0])/s, (r[0,1]+r[1,0])/s, .25*s, (r[1,2]+r[2,1])/s])
        else:
            s = 2 * np.sqrt(1+r[2,2]-r[0,0]-r[1,1])
            q = np.array([(r[1,0]-r[0,1])/s, (r[0,2]+r[2,0])/s, (r[1,2]+r[2,1])/s, .25*s])
        q /= np.linalg.norm(q)
        result.append(-q if q[0] < 0 else q)
    return np.stack(result).reshape(columns.shape[:-1]+(4,))


def state_to_eef20(state):
    parts = []
    for arm in ("left", "right"):
        pose = np.asarray(state[f"{arm}_ee_pose"], dtype=np.float64).reshape(-1).copy()
        grip = np.asarray(state[f"{arm}_ee_joint_state"], dtype=np.float64).reshape(-1)
        if pose.shape != (7,) or grip.shape != (1,) or not np.isfinite(pose).all() or not np.isfinite(grip).all():
            raise ValueError("Expected finite pose [7] and gripper [1] for each arm")
        norm = float(np.linalg.norm(pose[3:]))
        if norm < 1e-8 or ((grip < -1e-8) | (grip > 1+1e-8)).any():
            raise ValueError("Invalid arm quaternion or gripper openness")
        pose[3:] /= norm
        base_pose = transform(pose, arm, to_world=False)
        # Preserve the pose-validation and EEF packing rounding boundaries.
        base_pose[3:] = unit(base_pose[3:])
        q = unit(base_pose[3:]).astype(np.float32)[None]
        w, x, y, z = (q[:, i] for i in range(4))
        columns = np.stack([1.-2.*(y*y+z*z), 2.*(x*y+w*z), 2.*(x*z-w*y),
                            2.*(x*y-w*z), 1.-2.*(x*x+z*z), 2.*(y*z+w*x)], axis=-1)[0]
        parts.extend((base_pose[:3], columns.astype(np.float64), np.clip(grip, 0, 1)))
    return np.concatenate(parts).astype(np.float32)


def eef20_to_native(action):
    action = np.asarray(action, dtype=np.float64)
    if action.shape != (20,) or not np.isfinite(action).all():
        raise ValueError("Expected a finite EEF20 action")
    native = {}
    for arm, start in (("left", 0), ("right", 10)):
        pose = np.concatenate((action[start:start+3], quaternion_from_columns(action[start+3:start+9])))
        native[f"{arm}_ee_pose"] = transform(pose, arm, to_world=True).astype(np.float32)
        native[f"{arm}_ee_joint_state"] = np.clip(action[start+9:start+10], 0, 1).astype(np.float32)
    return native
