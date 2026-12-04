"""Pure geometry and motion-progress calculations; no device I/O."""
from math import isfinite, pi
from collections.abc import Iterable

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from scipy.sparse.csgraph import dijkstra
from shapely.affinity import translate
from shapely.geometry import LineString, MultiPoint, Point, Polygon
from shapely.ops import nearest_points

from disproof_rua.types import Pose, Region


def motion_stalled(samples: list[tuple[float, float, float]], *,
                   position_tolerance_m: float, rotation_tolerance_rad: float,
                   window_s: float = 1.) -> bool:
    """Detect sustained lack of goal progress from (elapsed s, metres, radians).

    The window confirms a plateau; it is not a motion deadline. Improvement in
    either unfinished error permits continuing, including rotation before
    translation. Compare median excess over arrival tolerance to reject jitter;
    near arrival, require less improvement so slow convergence can continue.
    Callers decide whether a plateau should yield for inspection. Contact and
    held-object progress may differ from TCP progress; this does not classify it.
    A stall describes this execution, not global target unreachability.
    """
    limits = np.asarray([position_tolerance_m, rotation_tolerance_rad, window_s])
    if not np.isfinite(limits).all() or (limits <= 0).any():
        raise ValueError('Use positive finite arrival tolerances and observation window')
    if len(samples) < 6:
        return False
    values = np.asarray(samples, dtype=float)
    if (values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all()
            or (values[:, 1:] < 0).any() or (np.diff(values[:, 0]) <= 0).any()):
        raise ValueError('Use ordered finite elapsed times and nonnegative pose errors')
    if values[-1, 0] - values[0, 0] < window_s:
        return False
    if (values[-1, 1:] <= limits[:2]).all():
        return False
    start = max(0, int(np.searchsorted(values[:, 0], values[-1, 0] - window_s, side='right')) - 1)
    window = values[start:]
    excess = np.maximum(window[:, 1:] / limits[:2] - 1., 0.)
    first = window[:, 0] <= window[0, 0] + window_s / 3
    last = window[:, 0] >= window[-1, 0] - window_s / 3
    before = np.median(excess[first], axis=0)
    after = np.median(excess[last], axis=0)
    minimum_progress = np.minimum(.02, .05 * before)
    return bool(np.all(before - after <= minimum_progress))


def offset_pose(pose: Pose, dx: float = 0., dy: float = 0., dz: float = 0.) -> Pose:
    position = np.asarray(pose.position) + [dx, dy, dz]
    return Pose(tuple(position), pose.quaternion)


def contact_tangent(points: list[tuple[float, float, float]], direction: np.ndarray,
                    axis: np.ndarray) -> np.ndarray:
    """Estimate a bounded next tangent from a measured planar contact path.

    A robust circle fit needs four separated, non-collinear samples. Otherwise
    retain the supplied direction. This is an observed TCP path, not a known
    object joint or a collision model.
    """
    if len(points) < 4:
        return direction
    cloud = np.asarray(points[-12:])
    origin = cloud.mean(axis=0)
    basis = np.column_stack((direction, np.cross(axis, direction)))
    local = (cloud - origin) @ basis
    singular = np.linalg.svd(local, compute_uv=False)
    span = float(np.linalg.norm(np.ptp(local, axis=0)))
    if span < .04 or singular[1] < .02 * singular[0]:
        return direction
    seed = np.linalg.lstsq(np.c_[2 * local, np.ones(len(local))],
                           np.sum(local * local, axis=1), rcond=None)[0]
    radius = float(np.sqrt(max(0., seed[2] + np.dot(seed[:2], seed[:2]))))
    if radius <= 0:
        return direction
    def residual(parameters):
        return np.linalg.norm(local - parameters[:2], axis=1) - parameters[2]
    fit = least_squares(residual, (*seed[:2], radius), loss='soft_l1',
                        f_scale=.003, max_nfev=50)
    if (not fit.success or not span / 2 <= fit.x[2] <= 20 * span
            or np.max(np.abs(residual(fit.x))) > min(.005, span / 10)):
        return direction
    radial = basis @ (local[-1] - fit.x[:2])
    tangent = np.cross(axis, radial)
    tangent /= np.linalg.norm(tangent)
    if np.dot(tangent, direction) < 0:
        tangent = -tangent
    turn = np.arctan2(np.dot(axis, np.cross(direction, tangent)), np.dot(direction, tangent))
    return Rotation.from_rotvec(axis * np.clip(turn, -.2, .2)).apply(direction)


def rebase_pose(pose: Pose, reference: Pose, current: Pose) -> Pose:
    """Carry a world pose with its reference frame's measured rigid motion."""
    rotation = Rotation.from_quat(current.quaternion) * Rotation.from_quat(reference.quaternion).inv()
    position = rotation.apply(np.asarray(pose.position) - reference.position) + current.position
    orientation = rotation * Rotation.from_quat(pose.quaternion)
    return Pose(tuple(position), tuple(orientation.as_quat()))


def downward_pose(position: tuple[float, float, float], yaw: float = 0.,
                  reference: Pose | None = None) -> Pose:
    x, z = np.array([np.cos(yaw), np.sin(yaw), 0.]), np.array([0., 0., -1.])
    rotation = np.column_stack((x, np.cross(z, x), z))
    candidates = [Rotation.from_matrix(rotation), Rotation.from_matrix(rotation @ np.diag([-1., -1., 1.]))]
    if reference is not None:
        current = Rotation.from_quat(reference.quaternion)
        candidates.sort(key=lambda candidate: (candidate * current.inv()).magnitude())
    return Pose(position, tuple(candidates[0].as_quat()))


def grasp_poses(region: Region, current: Pose, max_opening_m: float,
                clearance: float, depth: float, edge: str | None = None, *,
                approach: tuple[float, float, float] | None = None,
                closing_axis: tuple[float, float, float] | None = None) -> tuple[Pose, Pose]:
    if not all(isfinite(v) for v in (clearance, depth, max_opening_m)) or clearance <= 0 or depth < 0:
        raise ValueError('Use a positive clearance and nonnegative insertion depth')
    if edge not in (None, '-x', '+x', '-y', '+y'):
        raise ValueError('Choose an observed rim edge: -x, +x, -y or +y')
    if closing_axis is not None and approach is None:
        raise ValueError('An explicit closing axis requires an approach direction')
    if approach is not None:
        if edge is not None:
            raise ValueError('Select a visible contact patch for a directional grasp, without an edge offset')
        rotation = grasp_rotation(approach, closing_axis, current)
        closing, direction = rotation.as_matrix()[:, 0], rotation.as_matrix()[:, 2]
        box = Rotation.from_quat(region.pose.quaternion).as_matrix()
        width = np.abs(box.T @ closing) @ np.asarray(region.extent)
        if width > max_opening_m:
            raise ValueError('Observed span along the closing axis exceeds the gripper opening')
        half_depth = float(np.abs(box.T @ direction) @ np.asarray(region.extent) / 2)
        surface = np.asarray(region.pose.position) - direction * half_depth
        quaternion = tuple(rotation.as_quat())
        above = Pose(tuple(surface - direction * clearance), quaternion)
        grasp = Pose(tuple(surface + direction * depth), quaternion)
        return above, grasp
    if edge is None and min(region.extent[:2]) > max_opening_m:
        raise ValueError('Observed span exceeds gripper opening; choose a suitable edge or another strategy')
    x, y, z = region.pose.position
    top = z + region.extent[2] / 2
    yaw = 0. if region.extent[0] <= region.extent[1] else pi / 2
    if edge is not None:
        sign = -1 if edge[0] == '-' else 1
        if edge[1] == 'x':
            x, yaw = x + sign * region.extent[0] / 2, 0.
        else:
            y, yaw = y + sign * region.extent[1] / 2, pi / 2
    above = downward_pose((x, y, top + clearance), yaw=yaw, reference=current)
    return above, Pose((x, y, top - depth), above.quaternion)


def grasp_rotation(approach: tuple[float, float, float],
                   closing_axis: tuple[float, float, float] | None,
                   reference: Pose, *, allow_flip: bool = True) -> Rotation:
    """Construct a tool frame from world approach (+Z) and jaw-closing (+X) axes.

    Directions describe observed contact geometry; this does not establish
    reachability or clearance. Preserve the current jaw direction when possible
    unless the caller needs the signed closing axis exactly.
    """
    direction = np.asarray(approach, dtype=float)
    if direction.shape != (3,) or not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-8:
        raise ValueError('Approach must be a finite nonzero world direction')
    direction = direction / np.linalg.norm(direction)
    current = Rotation.from_quat(reference.quaternion)
    closing = np.asarray(closing_axis if closing_axis is not None else current.as_matrix()[:, 0], dtype=float)
    if closing.shape != (3,) or not np.isfinite(closing).all():
        raise ValueError('Closing axis must be a finite world direction')
    closing = closing - direction * np.dot(closing, direction)
    if np.linalg.norm(closing) < 1e-8:
        if closing_axis is not None:
            raise ValueError('Closing axis must not be parallel to the approach')
        closing = np.eye(3)[int(np.argmin(np.abs(direction)))]
        closing = closing - direction * np.dot(closing, direction)
    closing = closing / np.linalg.norm(closing)
    rotation = np.column_stack((closing, np.cross(direction, closing), direction))
    if not allow_flip:
        return Rotation.from_matrix(rotation)
    candidates = [Rotation.from_matrix(rotation), Rotation.from_matrix(rotation @ np.diag([-1., -1., 1.]))]
    return min(candidates, key=lambda candidate: (candidate * current.inv()).magnitude())


def tilted_grasp_poses(above: Pose, grasp: Pose, reference: Pose,
                       tilt: float = pi / 6) -> tuple[Pose, Pose]:
    """Tilt a downward grasp about its closing axis; keep its centre and approach height.

    tilt is a positive angle in radians, at most pi/4. Choose its sign to
    reduce rotation from reference, and approach along the tilted tool axis.
    These geometric targets do not establish arm reachability or clearance.
    """
    if not isfinite(tilt) or not 0 < tilt <= pi / 4:
        raise ValueError('Grasp tilt must be positive and at most pi/4 radians')
    original = Rotation.from_quat(grasp.quaternion)
    height = above.position[2] - grasp.position[2]
    if height <= 0 or not np.allclose(original.as_matrix()[:, 2], (0., 0., -1.), atol=1e-6):
        raise ValueError('Use a downward grasp with an approach above it')
    current = Rotation.from_quat(reference.quaternion)
    choices = [original * Rotation.from_rotvec((sign * tilt, 0., 0.)) for sign in (-1, 1)]
    rotation = min(choices, key=lambda candidate: (candidate * current.inv()).magnitude())
    axis = rotation.as_matrix()[:, 2]
    position = np.asarray(grasp.position) - axis * height / -axis[2]
    quaternion = tuple(rotation.as_quat())
    return Pose(tuple(position), quaternion), Pose(grasp.position, quaternion)


def placement_poses(region: Region, current: Pose, clearance: float,
                    offset: tuple[float, float] = (0., 0.)) -> tuple[Pose, Pose, Pose, Pose]:
    if not isfinite(clearance) or clearance <= 0:
        raise ValueError('Placement clearance must be positive')
    if len(offset) != 2 or not all(isfinite(v) for v in offset):
        raise ValueError('Placement offset needs two finite world-frame distances')
    surface = offset_pose(region.pose, dx=offset[0], dy=offset[1], dz=region.extent[2] / 2 + clearance)
    release = Pose(surface.position, current.quaternion)
    return _placement_path(current, release)


def object_placement_poses(surface: Region, carried: Region, current: Pose,
                           clearance: float, *, reference: Region | None = None,
                           direction: tuple[float, float] | None = None,
                           gap: float = .01) -> tuple[Pose, Pose, Pose, Pose]:
    """Fit a visible held body on an observed horizontal support without rotating it.

    Compensate the measured TCP/body offset and bottom height. A reference and
    world-XY direction constrain the entire footprint beyond that reference.
    Visible boxes do not establish hidden geometry, containment or arm clearance.
    """
    if not isfinite(clearance) or clearance <= 0 or not isfinite(gap) or gap < 0:
        raise ValueError('Use positive release clearance and nonnegative footprint gap')
    support_corners, held_corners = _region_corners(surface), _region_corners(carried)
    support = MultiPoint(support_corners[:, :2]).convex_hull
    if support.area < 1e-10:
        raise ValueError('Observe a horizontal support with a measurable footprint')
    offsets = np.unique(held_corners[:, :2] - carried.pose.position[:2], axis=0)
    inset = support.buffer(-gap)
    feasible = inset
    # For convex boxes, fitting all translated vertices fits the whole footprint.
    for dx, dy in offsets:
        feasible = feasible.intersection(translate(inset, xoff=-dx, yoff=-dy))
    preferred = np.asarray(surface.pose.position[:2])
    if reference is not None:
        axis = np.asarray(direction, dtype=float)
        if axis.shape != (2,) or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-8:
            raise ValueError('A beside placement needs a finite nonzero world-XY direction')
        axis = axis / np.linalg.norm(axis)
        boundary = float(np.max(_region_corners(reference)[:, :2] @ axis) - np.min(offsets @ axis) + gap)
        anchor = np.asarray(reference.pose.position[:2])
        anchor = anchor + axis * (boundary - np.dot(anchor, axis))
        side = np.array([-axis[1], axis[0]])
        reach = float(np.max(np.linalg.norm(support_corners[:, :2] - anchor, axis=1)) + 1.)
        half_plane = Polygon([anchor - side * reach, anchor + side * reach,
                              anchor + side * reach + axis * reach,
                              anchor - side * reach + axis * reach])
        feasible = feasible.intersection(half_plane)
        preferred = anchor + axis * 1e-6
    elif direction is not None:
        raise ValueError('A placement direction requires a reference object')
    if feasible.is_empty:
        raise ValueError('The visible held footprint does not fit this support; observe a larger area or choose another strategy')
    center = nearest_points(feasible, Point(preferred))[0]
    tcp_offset = np.asarray(current.position) - carried.pose.position
    release = Pose((center.x + tcp_offset[0], center.y + tcp_offset[1],
                    float(np.max(support_corners[:, 2]) + clearance + current.position[2]
                          - np.min(held_corners[:, 2]))), current.quaternion)
    return _placement_path(current, release)


def _region_corners(region: Region) -> np.ndarray:
    signs = np.array([[x, y, z] for x in (-1., 1.) for y in (-1., 1.) for z in (-1., 1.)])
    local = signs * np.asarray(region.extent) / 2
    return Rotation.from_quat(region.pose.quaternion).apply(local) + region.pose.position


def _placement_path(current: Pose, release: Pose) -> tuple[Pose, Pose, Pose, Pose]:
    x, y, _ = release.position
    travel_z = max(current.position[2], release.position[2] + .1)
    return (Pose((current.position[0], current.position[1], travel_z), current.quaternion),
            Pose((x, y, travel_z), current.quaternion), release,
            Pose((x, y, travel_z), current.quaternion))


def _footprint(region: Region):
    """Project all eight corners of an observed box into world XY."""
    return MultiPoint(_region_corners(region)[:, :2]).convex_hull


def approach_pose(region: Region, current: Pose, standoff: float,
                  direction: tuple[float, float] | None = None) -> Pose:
    """Face a visible target from outside its XY footprint, preserving base height.

    standoff is the base-centre distance from the observed footprint, in metres;
    it must include robot-body clearance. This is a candidate operating pose,
    not an obstacle map, arm-reach test or collision-free route guarantee.
    direction, when supplied, points from the desired base side into the target.
    """
    if not isfinite(standoff) or standoff <= 0:
        raise ValueError('Use a positive finite base-centre standoff in metres')
    footprint = _footprint(region)
    boundary = footprint.buffer(standoff).boundary
    centre = np.asarray(region.pose.position[:2])
    if direction is None:
        station = nearest_points(boundary, Point(current.position[:2]))[0]
    else:
        axis = np.asarray(direction, dtype=float)
        if axis.shape != (2,) or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-8:
            raise ValueError('Approach direction must be a finite nonzero world-XY vector')
        axis = axis / np.linalg.norm(axis)
        reach = float(np.linalg.norm(np.asarray(footprint.bounds[2:]) - footprint.bounds[:2]) + standoff + 1.)
        station = boundary.intersection(LineString([centre, centre - axis * reach]))
        if not isinstance(station, Point) or station.is_empty:
            raise ValueError('No approach station on the selected side of this visible target')
    yaw = np.arctan2(centre[1] - station.y, centre[0] - station.x)
    return Pose((station.x, station.y, current.position[2]),
                tuple(Rotation.from_euler('z', yaw).as_quat()))


def navigation_waypoints(current: Pose, target: Pose, obstacles: Iterable[Region],
                         clearance: float) -> list[Pose]:
    """Shortest XY route around explicit observed footprints, padded for the robot.

    clearance must include body/load size and tracking error. Only the supplied
    visible geometry is considered; this is not a map of hidden/free space or a
    swept-body collision check. Intermediate stations preserve current heading.
    """
    if not isfinite(clearance) or clearance <= 0:
        raise ValueError('Use a positive finite base-centre obstacle clearance')
    polygons = [_footprint(region).buffer(clearance, join_style='mitre') for region in obstacles]
    if not polygons:
        return [target]
    points = [current.position[:2], target.position[:2]]
    if any(polygon.contains(Point(point)) for polygon in polygons for point in points):
        raise ValueError('Start or goal is inside an inflated observed obstacle; inspect clearance and choose another station')
    if all(LineString(points).relate_pattern(polygon, 'F********') for polygon in polygons):
        return [target]
    for polygon in polygons:
        points.extend((point[0], point[1]) for point in list(polygon.exterior.coords)[:-1]
                      if not any(other.contains(Point(point)) for other in polygons))
    graph = np.full((len(points), len(points)), np.inf)
    np.fill_diagonal(graph, 0.)
    for i, start in enumerate(points):
        for j in range(i + 1, len(points)):
            end = points[j]
            line = LineString([start, end])
            # Boundary contact is permitted with the already padded polygon;
            # the segment's interior must not enter any obstacle interior.
            if all(line.relate_pattern(polygon, 'F********') for polygon in polygons):
                graph[i, j] = graph[j, i] = np.linalg.norm(np.asarray(end) - start)
    distances, previous = dijkstra(graph, directed=False, indices=0, return_predecessors=True)
    if not isfinite(distances[1]):
        raise ValueError('No route around the supplied observed obstacles')
    indices, index = [1], 1
    while previous[index] != 0:
        index = int(previous[index])
        indices.append(index)
    indices.reverse()
    return [Pose((float(points[i][0]), float(points[i][1]), current.position[2]), current.quaternion)
            for i in indices[:-1]] + [target]


def planar_error(current: Pose, target: Pose) -> tuple[float, float]:
    """Measured XY distance in metres and shortest heading error in radians."""
    distance = float(np.linalg.norm(np.asarray(target.position[:2]) - current.position[:2]))
    yaw = (Rotation.from_quat(target.quaternion).as_euler('xyz')[2]
           - Rotation.from_quat(current.quaternion).as_euler('xyz')[2])
    return distance, float(abs(np.arctan2(np.sin(yaw), np.cos(yaw))))

def on_grasp_approach(current: Pose, above: Pose, target: Pose) -> bool:
    """Check only pose alignment with a selected straight approach, not clearance."""
    start, end = np.asarray(above.position), np.asarray(target.position)
    direction = end - start
    length = float(np.linalg.norm(direction))
    if length < 1e-8:
        nearest = end
    else:
        progress = float(np.dot(np.asarray(current.position) - start, direction) / length**2)
        nearest = start + np.clip(progress, 0., 1.) * direction
    angle = (Rotation.from_quat(target.quaternion) * Rotation.from_quat(current.quaternion).inv()).magnitude()
    return bool(np.linalg.norm(np.asarray(current.position) - nearest) <= .005 and angle <= .12)


def similar_grasp(first: dict, second: dict, *, symmetric_jaws: bool = False) -> bool:
    """Compare target and entry direction; never infer global unreachability."""
    a, b = first['target'], second['target']
    if np.linalg.norm(np.asarray(a.position) - b.position) > .01:
        return False
    angle = (Rotation.from_quat(a.quaternion) * Rotation.from_quat(b.quaternion).inv()).magnitude()
    if symmetric_jaws:
        flipped = Rotation.from_quat(b.quaternion) * Rotation.from_rotvec((0., 0., pi))
        angle = min(angle, (Rotation.from_quat(a.quaternion) * flipped.inv()).magnitude())
    entry_a = np.asarray(a.position) - first['pregrasp'].position
    entry_b = np.asarray(b.position) - second['pregrasp'].position
    length_a, length_b = np.linalg.norm(entry_a), np.linalg.norm(entry_b)
    if min(length_a, length_b) < 1e-8:
        return False
    return bool(angle <= .12 and np.dot(entry_a / length_a, entry_b / length_b) >= np.cos(.12))


def geometric_grasps(cloud: np.ndarray, current: Pose, max_opening_m: float,
                     clearance: float, depth: float, sequence: int = 0, *,
                     viewpoint: tuple[float, float, float] | None = None,
                     symmetric_jaws: bool = False) -> list[dict]:
    """Offer downward and observed-surface grasps, without I/O.

    These are geometric suggestions, not predicted contacts or reachable arm
    poses. A caller screens the complete gripper against observed geometry.
    The score describes observed span margin only, not task success.
    """
    points = np.asarray(cloud, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 9 or not np.isfinite(points).all():
        raise ValueError('Geometric grasps need at least nine finite observed XYZ points')
    lower, upper = np.quantile(points, [.05, .95], axis=0)
    extent = np.maximum(upper - lower, .001)
    region = Region(sequence, Pose(tuple((lower + upper) / 2), (0., 0., 0., 1.)), tuple(extent))
    candidates = []
    for edge in (None, '-x', '+x', '-y', '+y'):
        try:
            above, target = grasp_poses(region, current, max_opening_m, clearance, depth, edge)
        except ValueError:
            # The centre can be wider than the hand while an observed rim fits.
            if edge is None and min(extent[:2]) > max_opening_m:
                continue
            raise
        rotation = Rotation.from_quat(target.quaternion)
        for tilt in (0., -pi / 6, pi / 6):
            orientation = rotation * Rotation.from_rotvec((tilt, 0., 0.))
            direction = orientation.as_matrix()[:, 2]
            position = np.asarray(target.position)
            quaternion = tuple(orientation.as_quat())
            span = float(np.abs(orientation.as_matrix()[:, 0]) @ extent)
            candidates.append({
                'pregrasp': Pose(tuple(position - direction * clearance), quaternion),
                'target': Pose(tuple(position), quaternion),
                'score': float(1 - min(span / max_opening_m, 1.)),
                'score_kind': 'observed_span_margin',
                'geometry_parameters': {'edge': edge, 'tilt_rad': tilt, 'depth_m': depth},
            })
    # Only use a stable visible surface normal. A line-like or volumetric patch
    # does not establish which side the hand can enter; retain the old options.
    if viewpoint is not None:
        center = points.mean(axis=0)
        values, axes = np.linalg.eigh(np.cov((points - center).T))
        if values[1] > 1e-10 and values[0] < .25 * values[1]:
            normal = axes[:, 0]
            if np.dot(normal, np.asarray(viewpoint) - center) < 0:
                normal = -normal
            for vertical in (0., -.5, .35):
                direction = -normal + np.array((0., 0., vertical))
                if np.linalg.norm(direction) < 1e-8:
                    continue
                for closing in (axes[:, 1], axes[:, 2]):
                    try:
                        above, target = grasp_poses(region, current, max_opening_m,
                            clearance, depth, approach=tuple(direction), closing_axis=tuple(closing))
                    except ValueError:
                        continue
                    rotation = Rotation.from_quat(target.quaternion).as_matrix()
                    span = float(np.abs(rotation[:, 0]) @ extent)
                    candidates.append({'pregrasp': above, 'target': target,
                        'score': float(1 - min(span / max_opening_m, 1.)),
                        'score_kind': 'observed_span_margin',
                        'geometry_parameters': {'surface_approach': tuple(rotation[:, 2]),
                                                'depth_m': depth}})
    if symmetric_jaws:
        for candidate in list(candidates):
            rotation = Rotation.from_quat(candidate['target'].quaternion) * Rotation.from_rotvec((0., 0., pi))
            quaternion = tuple(rotation.as_quat())
            candidates.append({**candidate,
                'pregrasp': Pose(candidate['pregrasp'].position, quaternion),
                'target': Pose(candidate['target'].position, quaternion),
                'geometry_parameters': {**candidate['geometry_parameters'], 'jaw_half_turn': True}})
    return candidates


def rank_grasps(candidates: list[dict], current: Pose, *,
                avoid: list[dict] | None = None, limit: int | None = 12,
                symmetric_jaws: bool = False) -> list[dict]:
    """Prefer diverse, accessible-looking proposals; no arm-reachability claim.

    avoid is caller-supplied evidence of failed approaches in the same setup.
    It affects ordering only. Omit it after changing station, route or target.
    Call separately for each source: scores have meaning only within that source.
    Only nearly identical TCP/entry poses are merged. Symmetric jaw poses can
    require different arm configurations, so half turns remain distinct options.
    """
    avoided = [] if avoid is None else avoid
    for candidate in [*candidates, *avoided]:
        if not all(isinstance(candidate.get(key), Pose) for key in ('target', 'pregrasp')):
            raise ValueError('Grasp candidates need target and pregrasp Poses')
    reference = Rotation.from_quat(current.quaternion)
    metrics = [(float((Rotation.from_quat(c['target'].quaternion) * reference.inv()).magnitude()),
                float(np.linalg.norm(np.asarray(c['pregrasp'].position) - current.position)))
               for c in candidates]
    score_order = sorted(range(len(candidates)), key=lambda i: -candidates[i]['score'])
    motion_order = sorted(range(len(candidates)), key=lambda i: metrics[i])
    score_ranks = {index: rank for rank, index in enumerate(score_order)}
    motion_ranks = {index: rank for rank, index in enumerate(motion_order)}
    prior_failure = [any(similar_grasp(c, old, symmetric_jaws=symmetric_jaws) for old in avoided)
                     for c in candidates]
    order = sorted(range(len(candidates)), key=lambda i: (
        prior_failure[i], score_ranks[i] + motion_ranks[i], score_ranks[i]))
    selected = []
    for index in order:
        candidate = candidates[index]
        duplicate = next((previous for previous in selected if all(
            np.linalg.norm(np.asarray(candidate[key].position) - previous[key].position) <= .0005
            and (Rotation.from_quat(candidate[key].quaternion)
                 * Rotation.from_quat(previous[key].quaternion).inv()).magnitude() <= pi / 360
            for key in ('target', 'pregrasp'))), None)
        if duplicate is not None:
            duplicate.setdefault('duplicates', []).append({
                'model_index': candidate.get('model_index'), 'score': candidate['score'],
                'geometry_parameters': candidate.get('geometry_parameters')})
            continue
        selected.append({**candidate, 'selection': {
            'previously_failed_approach': prior_failure[index],
            'wrist_rotation_rad': metrics[index][0], 'pregrasp_distance_m': metrics[index][1]}})
    # Bring distinct entries/wrists forward before applying a display limit.
    # Keep all remaining contact positions, and keep failed approaches last.
    ordered = []
    for failed in (False, True):
        remaining = [c for c in selected if c['selection']['previously_failed_approach'] == failed]
        covered = []
        for candidate in remaining:
            rotation = Rotation.from_quat(candidate['target'].quaternion)
            if all((rotation * previous.inv()).magnitude() > pi / 4 for previous in covered):
                ordered.append(candidate)
                covered.append(rotation)
        ordered.extend(c for c in remaining if not any(c is old for old in ordered))
    return ordered if limit is None else ordered[:limit]


def inside_body(points, body, padding=.001):
    if not len(points):
        return np.zeros(0, dtype=bool)
    lower, upper = np.asarray(body['bounds'])
    broad = ((points >= lower - padding) & (points <= upper + padding)).all(axis=1)
    indices = np.flatnonzero(broad)
    result = np.zeros(len(points), dtype=bool)
    if len(indices):
        planes = np.asarray(body['planes'])
        result[indices] = (points[indices] @ planes[:, :3].T + planes[:, 3] <= padding).all(axis=1)
    return result


def without_current_hand(points, tcp, geometry):
    rotation = Rotation.from_quat(tcp.quaternion).as_matrix()
    root = np.asarray(tcp.position) - rotation @ np.asarray(geometry['model_base_to_native_tcp_m'])
    local = (points - root) @ rotation
    own = np.zeros(len(points), dtype=bool)
    for body in geometry['collision_bodies']:
        own |= inside_body(local, body, padding=.004)
    return points[~own]


def collision_at(root_position, rotation, tree, bodies, radius):
    if tree is None:
        return None
    indices = tree.query_ball_point(root_position, radius)
    if not len(indices):
        return None
    points = (tree.data[indices] - root_position) @ rotation
    for body in bodies:
        if np.count_nonzero(inside_body(points, body)) >= 3:
            return body['name']
    return None


def check_grasp_geometry(above, target, cloud, all_tree, obstacle_tree, geometry):
    """Check observed contact and endpoint geometry; corridor flags are advisory."""
    lift_m = .08
    rotation = Rotation.from_quat(target.quaternion).as_matrix()
    offset = np.asarray(geometry['model_base_to_native_tcp_m'])
    root = np.asarray(target.position) - rotation @ offset
    above_root = np.asarray(above.position) - rotation @ offset
    local = (cloud - root) @ rotation
    params = geometry['sweep_volume_params']
    center = np.asarray(params['offset_open'])
    half = np.asarray(params['extents_open']) / 2
    half[1:] -= .002
    contacts = int((np.abs(local - center) <= half).all(axis=1).sum())
    if contacts < 9:
        return {'valid': False, 'reason': 'insufficient_observed_contact_margin', 'contact_points': contacts}
    bodies = geometry['collision_bodies']
    palm = [body for body in bodies if body['role'] == 'palm']
    fingers = [body for body in bodies if body['role'] == 'finger']
    radius = geometry['collision_radius_m']
    endpoint_collision = collision_at(root, rotation, all_tree, palm, radius)
    if endpoint_collision is None:
        endpoint_collision = collision_at(root, rotation, obstacle_tree, fingers, radius)
    if endpoint_collision is not None:
        return {'valid': False, 'reason': 'observed_endpoint_collision',
                'body': endpoint_collision, 'contact_points': contacts}
    warnings = []
    count = max(2, int(np.ceil(np.linalg.norm(above_root - root) / .008)) + 1)
    for position in np.linspace(above_root, root, count):
        collision = collision_at(position, rotation, all_tree, palm, radius)
        if collision is None:
            collision = collision_at(position, rotation, obstacle_tree, fingers, radius)
        if collision is not None:
            warnings.append({'reason': 'observed_approach_collision', 'body': collision})
            break
    for z in np.linspace(0, lift_m, 11):
        collision = collision_at(root + [0, 0, z], rotation, obstacle_tree, palm, radius)
        if collision is not None:
            warnings.append({'reason': 'observed_palm_lift_collision', 'body': collision})
            break
    return {'valid': True, 'contact_points': contacts,
            'warnings': warnings,
            'scope': 'Endpoint gripper check only. Corridor flags are diagnostic, not a complete-arm planning result.'}
