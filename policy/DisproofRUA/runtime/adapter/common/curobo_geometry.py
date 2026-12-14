"""Convert observed geometry into bounded cuRobo collision inputs."""

import numpy as np
from scipy.spatial.transform import Rotation


MAX_OBSTACLES = 1024
PAYLOAD_SPHERES = 27
VOXEL_EDGE = .008
NEAR_ROBOT_EDGE = .002
RETURN_PADDING = .001


def region_pose(value: dict) -> tuple[np.ndarray, Rotation]:
    return np.asarray(value['position'], float), Rotation.from_quat(value['quaternion'])


def inside(points: np.ndarray, region: dict, margin: float = 0.) -> np.ndarray:
    """Whether point centres lie inside an explicit oriented region."""
    position, rotation = region_pose(region['pose'])
    local = rotation.inv().apply(points - position) if len(points) else np.empty((0, 3))
    return np.all(np.abs(local) <= np.asarray(region['extent']) / 2 + margin, axis=1)


def observed_boxes(points: np.ndarray, *, capacity: int = MAX_OBSTACLES,
                   near_robot: np.ndarray | None = None) -> tuple[list[dict], float]:
    """Bound occupied cells and keep their measured shape where they touch the robot."""
    points = np.asarray(points, float).reshape(-1, 3)
    if not np.isfinite(points).all():
        raise ValueError('Collision geometry must contain finite XYZ points')
    cell = VOXEL_EDGE
    while True:
        coordinates, membership = np.unique(np.floor(points / cell), axis=0, return_inverse=True)
        if len(coordinates) <= capacity:
            break
        cell *= 2
    lower = coordinates * cell
    upper = lower + cell
    bounds = [(low, high) for low, high in zip(lower, upper)]
    if near_robot is None or not len(coordinates):
        return [_box(low, high) for low, high in bounds], cell

    # Only cells reaching the measured arm need finer occupancy. Check the
    # padded returns there instead of declaring the entire cell occupied.
    centres = lower + cell / 2
    affected = np.zeros(len(coordinates), bool)
    for *center, radius in near_robot:
        if radius > 0:
            gap = np.maximum(abs(centres - center) - cell / 2, 0.)
            affected |= np.linalg.norm(gap, axis=1) <= radius
    remaining = capacity - len(bounds)
    refined = []
    for index, (low, high) in enumerate(bounds):
        if not affected[index]:
            refined.append(_box(low, high))
            continue
        observed = points[membership == index]
        children, groups = np.unique(np.floor(observed / NEAR_ROBOT_EDGE), axis=0, return_inverse=True)
        if len(children) - 1 <= remaining:
            for child_id, child in enumerate(children * NEAR_ROBOT_EDGE):
                refined.append(_return_box(observed[groups == child_id], child, child + NEAR_ROBOT_EDGE))
            remaining -= len(children) - 1
        else:
            # A full cache can still represent every return in a single box.
            refined.append(_return_box(observed, low, high))
    return refined, cell


def _box(low, high) -> dict:
    return {'dims': (high - low).tolist(), 'pose': [*((low + high) / 2).tolist(), 1., 0., 0., 0.]}


def _return_box(points: np.ndarray, low: np.ndarray, high: np.ndarray) -> dict:
    lower = np.maximum(low, points.min(axis=0) - RETURN_PADDING)
    upper = np.minimum(high, points.max(axis=0) + RETURN_PADDING)
    return _box(lower, upper)


def occupancy_report(boxes: list[dict], cell: float) -> dict:
    return {'obstacle_voxels': len(boxes), 'resolution_m': cell,
            'minimum_occupied_edge_m': min((min(box['dims']) for box in boxes), default=cell),
            'refined_obstacle_voxels': sum(min(box['dims']) < cell - 1e-7 for box in boxes)}


def solid_box(region: dict) -> dict:
    position, rotation = region_pose(region['pose'])
    return {'pose': [*position, *np.roll(rotation.as_quat(), 1)], 'dims': region['extent']}


def payload_geometry(region: dict) -> tuple[np.ndarray, float]:
    """A small conservative sphere cover of an observed, oriented load box."""
    half = np.asarray(region['extent'], float) / 2 + .002
    local = np.stack(np.meshgrid(*[half[i] * np.array([-2/3, 0., 2/3]) for i in range(3)],
                                 indexing='ij'), axis=-1).reshape(PAYLOAD_SPHERES, 3)
    position, rotation = region_pose(region['pose'])
    return position + rotation.apply(local), float(np.linalg.norm(half / 3))


def outside_contact(points: np.ndarray, contact: dict) -> np.ndarray:
    """Exclude the declared contact surface within 4 mm measurement uncertainty."""
    return points[~inside(points, contact, .004)]
