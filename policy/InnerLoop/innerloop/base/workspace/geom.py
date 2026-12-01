# Copyright 2026 Qoo Tech (Q0-Preview) and RPent-RSI contributors.
# Licensed under the Apache License, Version 2.0; see third_party/LICENSE.Q0-Preview.Apache-2.0.
# Derived from Q0-Preview XPolicyLab/policy/Q0_Preview/harness/helpers/vlm_geom.py.
# Changes: module renamed geom; observation paths relative to the work directory; targets may carry
# until_contact; draw() saves a camera image with world points and planned gripper poses projected onto it;
# offset_on_plane() and hand_shift_to() turn measured pixels into the move that brings two things together;
# locate() is the world point seen in two cameras.
"""Agent calculation helpers (world frame, metres); not a robot controller.

The harness configures current observation calibration automatically. Use camera_ray,
project_camera, pixel_scale and plane_pixel_scale with a camera NAME string. The
at_height and triangulate accept the NumPy origin/direction arrays returned by
camera_ray.
"""
import numpy as np
from scipy.optimize import least_squares

#: Height of the table's top plane in the world frame (the platform's table, as in geometry_context.md). An
#: observation of another platform names its own in ``platform.table_surface_z_m`` (configure() takes it).
TABLE_Z = 0.765


def at_height(origin, direction, z):
    """World point where a forward ray reaches z; reject parallel/backward intersections."""
    origin, direction = _vec3(origin, 'origin'), _vec3(direction, 'direction')
    z = _scalar(z, 'z (world metres)')
    if abs(direction[2]) < 1e-10:
        raise ValueError('Ray is parallel to the requested height plane')
    distance = (z - origin[2]) / direction[2]
    if distance < 0:
        raise ValueError('Height plane intersects behind the ray origin')
    return origin + distance * direction


def triangulate(p1, d1, p2, d2):
    """Midpoint of the closest approach of two rays and their miss distance."""
    p1, d1, p2, d2 = [_vec3(v, name) for v, name in zip((p1,d1,p2,d2), ('p1','d1','p2','d2'))]
    if np.linalg.norm(np.cross(d1, d2)) <= 1e-10*np.linalg.norm(d1)*np.linalg.norm(d2):
        raise ValueError('Triangulation needs two nonzero, nonparallel camera rays')
    s = np.linalg.lstsq(np.c_[d1, -d2], p2 - p1, rcond=None)[0]
    q1, q2 = p1 + s[0] * d1, p2 + s[1] * d2
    return (q1 + q2) / 2, float(np.linalg.norm(q1 - q2))


def fit_circle_px(xs, ys):
    """Least-squares circle (uc, vc, r) through boundary pixels, and its rms residual in px."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if xs.ndim != 1 or xs.shape != ys.shape or len(xs) < 3 or not np.isfinite([xs, ys]).all():
        raise ValueError('fit_circle_px needs matching 1D x/y arrays with at least three finite pixels')
    x0 = [xs.mean(), ys.mean(), 0.25 * (np.ptp(xs) + np.ptp(ys))]
    res = least_squares(lambda q: np.hypot(xs - q[0], ys - q[1]) - q[2], x0)
    return res.x, float(np.sqrt(np.mean(res.fun ** 2)))


# Camera helpers use the calibration attached to the observation.
import json
from scipy.spatial.transform import Rotation
_CALIBRATION = {}


def _numeric_array(value, shape, name):
    try:
        result = np.asarray(value)
    except (TypeError, ValueError):
        result = None
    description = '3-vector [x,y,z]' if shape == (3,) else 'array of shape '+str(shape)
    if (result is None or result.shape != shape or result.dtype.kind not in 'iuf'
            or not np.isfinite(result).all()):
        raise ValueError(f'{name} must be a finite numeric {description}')
    return result.astype(float)


def _vec3(value, name):
    return _numeric_array(value, (3,), name)


def _scalar(value, name):
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value) or not np.isreal(value):
        raise ValueError(f'{name} must be one finite number')
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f'{name} must be one finite number') from None
    if not np.isfinite(result):
        raise ValueError(f'{name} must be one finite number')
    return result


def _camera(camera, observation_id=None):
    calibration = _CALIBRATION
    if observation_id is not None:
        # Keep the current calibration untouched when inspecting a historical frame.
        import observation_io as obs
        calibration = obs.state(observation_id)['calibration']
    if not isinstance(camera, str) or camera not in calibration:
        raise ValueError('camera must be a configured name: '+', '.join(calibration))
    return calibration[camera]


#: Finger-region offsets of grasp_reference_for (the ARX X5's); another platform's observation names its own in
#: ``platform.grasp_regions`` (configure() takes them).
_GRASP_REGIONS = {'front_tip': (.01257, -.000002, -.00014012),
                  'distal_pad_bbox_center': (.00507, -.000002, -.00144044),
                  'grasp_reference': (0., 0., 0.)}
_REGIONS = dict(_GRASP_REGIONS)


def configure(observation_path):
    """Load observation.json, not its directory or manifest; normally done by the harness."""
    global _CALIBRATION, TABLE_Z, _REGIONS
    with open(observation_path) as stream:
        state = json.load(stream)
    _CALIBRATION = state['calibration']
    platform = state.get('platform') or {}
    table = platform.get('table_surface_z_m')
    if table is not None:
        TABLE_Z = _scalar(table, 'platform table_surface_z_m')
    regions = platform.get('grasp_regions')
    if isinstance(regions, dict):
        _REGIONS = {**_GRASP_REGIONS, **{str(k): tuple(_vec3(v, 'grasp region')) for k, v in regions.items()}}


def camera_ray(camera, u, v, *, observation_id=None):
    """Camera name + pixel -> (world origin, unnormalized world direction), two NumPy vectors.

    Uses USD/OpenGL calibration (+X right,+Y up,-Z forward). Omit observation_id for
    the latest observation, or pass the same ID used to load a historical image.
    """
    c = _camera(camera, observation_id)
    u, v = _scalar(u, 'u (pixel x)'), _scalar(v, 'v (pixel y)')
    K, T = np.asarray(c['K']), np.asarray(c['camera_to_world'])
    optical = np.linalg.solve(K, [u, v, 1.])
    gl = optical * [1, -1, -1]
    return T[:3, 3].copy(), T[:3, :3] @ gl


def project_camera(camera, world_point, *, observation_id=None):
    """Camera name + world point -> NumPy [u,v], or None for a point behind the camera."""
    c = _camera(camera, observation_id)
    K, T = np.asarray(c['K']), np.asarray(c['camera_to_world'])
    gl = T[:3, :3].T @ (_vec3(world_point, 'world_point')-T[:3, 3])
    optical = gl*[1, -1, -1]
    if optical[2] <= 0:
        return None
    pixel = K @ optical
    return pixel[:2]/pixel[2]


def pixel_scale(camera, world_point, *, observation_id=None):
    """Local frontoparallel mm/pixel at an estimated point, not a global constant."""
    c = _camera(camera, observation_id)
    K, T = np.asarray(c['K']), np.asarray(c['camera_to_world'])
    depth = -(T[:3, :3].T @ (_vec3(world_point, 'world_point')-T[:3, 3]))[2]
    if depth <= 0:
        raise ValueError('Point is behind the camera')
    return {'depth_m': float(depth), 'horizontal_mm_per_pixel': float(1000*depth/K[0,0]),
            'vertical_mm_per_pixel': float(1000*depth/K[1,1])}


def plane_pixel_scale(camera, u, v, surface_point, surface_normal, *, observation_id=None):
    """Metres per pixel on an observed plane, accounting for view foreshortening."""
    p, n = _vec3(surface_point, 'surface_point'), _vec3(surface_normal, 'surface_normal')
    if np.linalg.norm(n) < 1e-10:
        raise ValueError('surface_normal must be nonzero')
    u, v = _scalar(u, 'u (pixel x)'), _scalar(v, 'v (pixel y)')
    def hit(x, y):
        origin, direction = camera_ray(camera, x, y, observation_id=observation_id)
        denom = float(n @ direction)
        if abs(denom) < 1e-8:
            raise ValueError('Ray is parallel to plane')
        distance = float(n @ (p-origin))/denom
        if distance <= 0:
            raise ValueError('Plane is behind camera')
        return origin + distance*direction
    center = hit(u, v)
    return {'point': center, 'du_world_m': hit(u+1, v)-center, 'dv_world_m': hit(u, v+1)-center}


def _on_plane(camera, u, v, point, normal, observation_id):
    origin, direction = camera_ray(camera, u, v, observation_id=observation_id)
    denominator = float(normal @ direction)
    if abs(denominator) < 1e-8:
        raise ValueError('The ray through this pixel is parallel to the plane')
    distance = float(normal @ (point-origin))/denominator
    if distance <= 0:
        raise ValueError('The plane is behind the camera along this pixel')
    return origin + distance*direction


def _pixel_pair(value, name):
    result = _numeric_array(value, (2,), name) if np.shape(value) == (2,) else None
    if result is None:
        raise ValueError(f'{name} must be a pixel [u, v]')
    return float(result[0]), float(result[1])


def offset_on_plane(camera, uv_from, uv_to, surface_point, surface_normal=None, *, observation_id=None):
    """World displacement (metres) from what is seen at pixel uv_from to what is seen at uv_to in ONE image.

    Both pixels are taken on one plane: the plane through surface_point with surface_normal, or, without a normal,
    the plane through surface_point that faces the camera. With a camera that stays still, this is the move that
    carries a held tip seen at uv_from onto a site seen at uv_to, when both are about as far away as surface_point.
    """
    c = _camera(camera, observation_id)
    point = _vec3(surface_point, 'surface_point')
    if surface_normal is None:
        normal = np.asarray(c['camera_to_world'])[:3, :3] @ np.array([0., 0., -1.])
    else:
        normal = _vec3(surface_normal, 'surface_normal')
        if np.linalg.norm(normal) < 1e-10:
            raise ValueError('surface_normal must be nonzero')
    a = _on_plane(camera, *_pixel_pair(uv_from, 'uv_from'), point, normal, observation_id)
    b = _on_plane(camera, *_pixel_pair(uv_to, 'uv_to'), point, normal, observation_id)
    return b - a


def locate(view_a, view_b, *, observation_id=None):
    """World point seen in two cameras, with how far the two rays miss each other.

    Each view is [camera, [u, v]], or a region returned by look.region (its camera and centroid are used). Returns a
    dict: point (world metres, the midpoint of the rays' closest approach), miss_mm (the distance between the rays
    there: a few millimetres when the same feature was matched in both images), height_above_table_mm.
    Both views must belong to one observation (the latest, or observation_id): the scene must not have moved
    between them.
    """
    def parse(view, name):
        if isinstance(view, dict):
            if not view.get('ok') or 'centroid_uv' not in view or not view.get('camera'):
                raise ValueError(f'{name} must be [camera, [u, v]] or a region with ok True (from look.region)')
            return view['camera'], _pixel_pair(view['centroid_uv'], f'{name} pixel'), view.get('source_observation_id')
        try:
            camera, uv = view
        except (TypeError, ValueError):
            raise ValueError(f'{name} must be [camera, [u, v]] or a region from look.region') from None
        return camera, _pixel_pair(uv, f'{name} pixel'), None

    camera_a, uv_a, oid_a = parse(view_a, 'view_a')
    camera_b, uv_b, oid_b = parse(view_b, 'view_b')
    if camera_a == camera_b:
        raise ValueError('the two views must come from two different cameras')
    named = {oid for oid in (observation_id, oid_a, oid_b) if oid is not None}
    if len(named) > 1:
        raise ValueError('the two views must belong to the same observation')
    oid = next(iter(named), None)  # a plain pixel is taken to be of the same observation as the other view
    origin_a, direction_a = camera_ray(camera_a, *uv_a, observation_id=oid)
    origin_b, direction_b = camera_ray(camera_b, *uv_b, observation_id=oid)
    point, miss = triangulate(origin_a, direction_a, origin_b, direction_b)
    for name, origin, direction in (('view_a', origin_a, direction_a), ('view_b', origin_b, direction_b)):
        if float((point - origin) @ direction) <= 0:
            raise ValueError(f'the point lies behind the camera of {name}: the two pixels do not show the same thing')
    return {'point': point, 'miss_mm': float(1000*miss), 'height_above_table_mm': float(1000*(point[2] - TABLE_Z))}


def hand_shift_to(arm, thing, *, z=None, distance_m=None, observation_id=None):
    """Translation of an arm that puts its tool axis through the thing seen in ITS OWN wrist image.

    thing is a pixel [u, v] of that wrist image, or a region returned by look.region for that camera (its centroid
    is used). Say how far the thing is: z, its world height in metres (the plane z is used; for a region, the
    height of its middle), or distance_m, how far beyond the grasp point it lies along the tool axis. Returns a
    dict: shift (world metres; translate the arm's target by it), point (where the thing is taken to be),
    axis_point (where the tool axis meets the same plane now), along_jaw_mm and across_jaw_mm (the shift along the
    jaw direction, p0 toward p1, and across it).

    With a region the dict also says how the thing lies under the hand: length_mm and width_mm (its extents on that
    plane), long_axis_to_jaw_deg (0: the jaw runs along its length, so the fingers would close on its two ends;
    90: the fingers would close across its width), and turn, a rotation vector about the tool axis (with turn_deg)
    that brings the jaw across the width: geom.rotate_points(target, pivot=result['point'], rotation_vector=
    result['turn']).

    The wrist camera sits beside the tool axis, across the jaw direction. The part of the shift along the jaw
    therefore does not depend on the distance given; the part across the jaw does (a third to a half of a millimetre
    per millimetre of error in the distance), so measure again after moving when that part matters.
    """
    import observation_io as obs
    if arm not in ('left', 'right'):
        raise ValueError("arm must be 'left' or 'right'")
    if (z is None) == (distance_m is None):
        raise ValueError('give exactly one of z (world height of the thing) and distance_m (beyond the grasp point)')
    region = thing if isinstance(thing, dict) else None
    if region is not None:
        if not region.get('ok') or 'centroid_uv' not in region:
            raise ValueError('thing must be a pixel [u, v] or a region with ok True (from look.region)')
        if region.get('camera') not in (None, f'cam_{arm}_wrist'):
            raise ValueError(f"the region was measured in {region.get('camera')}; hand_shift_to needs the image of "
                             f'cam_{arm}_wrist, the camera on the arm that moves')
        if observation_id is None:
            observation_id = region.get('source_observation_id')
        uv = region['centroid_uv']
    else:
        uv = thing
    state = obs.state(observation_id)['state'][arm]
    grasp, tool, jaw = (_vec3(state[k], k) for k in ('grasp_point', 'tool_axis', 'jaw_axis'))
    tool = tool/np.linalg.norm(tool)
    jaw = jaw - tool*(tool @ jaw)
    jaw = jaw/np.linalg.norm(jaw)
    if z is not None:
        normal, on_plane = np.array([0., 0., 1.]), np.array([0., 0., _scalar(z, 'z (world metres)')])
        if abs(float(normal @ tool)) < .2:
            raise ValueError('the tool axis is nearly level: give distance_m instead of z')
    else:
        normal, on_plane = tool, grasp + _scalar(distance_m, 'distance_m')*tool
    point = _on_plane(f'cam_{arm}_wrist', *_pixel_pair(uv, 'uv'), on_plane, normal, observation_id)
    axis_point = grasp + (float(normal @ (on_plane-grasp))/float(normal @ tool))*tool
    shift = point - axis_point
    result = {'shift': shift, 'point': point, 'axis_point': axis_point,
              'along_jaw_mm': float(1000*(shift @ jaw)), 'across_jaw_mm': float(1000*(shift @ np.cross(tool, jaw))),
              'distance_mm': float(1000*np.linalg.norm(shift))}
    if region is not None and all(k in region for k in ('axis_deg', 'length_px', 'width_px')):
        camera = f'cam_{arm}_wrist'
        u, v = _pixel_pair(uv, 'centroid_uv')
        angle = np.radians(_scalar(region['axis_deg'], 'axis_deg'))
        along, across = np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])

        def span(direction, extent_px):
            half = .5*_scalar(extent_px, 'extent')
            a = _on_plane(camera, *(np.array([u, v]) - half*direction), on_plane, normal, observation_id)
            b = _on_plane(camera, *(np.array([u, v]) + half*direction), on_plane, normal, observation_id)
            return b - a

        long_world, wide_world = span(along, region['length_px']), span(across, region['width_px'])
        flat = long_world - tool*(tool @ long_world)  # seen along the tool axis
        if np.linalg.norm(flat) > 1e-9:
            flat = flat/np.linalg.norm(flat)
            cross = np.cross(tool, jaw)
            # Angle from the jaw to the long axis about the tool axis, folded into (-90, 90]: a line has no sense.
            phi = float(np.degrees(np.arctan2(flat @ cross, flat @ jaw)))
            phi = (phi + 90.) % 180. - 90.
            turn = phi - 90. if phi > 0 else phi + 90.  # the smaller turn that puts the jaw across the long axis
            result.update(length_mm=float(1000*np.linalg.norm(long_world)), width_mm=float(1000*np.linalg.norm(wide_world)),
                          long_axis_to_jaw_deg=abs(phi), turn_deg=float(turn), turn=np.radians(turn)*tool,
                          long_axis=flat)
    return result


def _target(target):
    from copy import deepcopy
    if not isinstance(target, dict):
        raise ValueError('target must be a single-arm action dict with target_points and orientation_point')
    required = {'target_points', 'orientation_point'}
    if not required <= target.keys() or target.keys() - required - {'contact_constraint', 'until_contact'}:
        raise ValueError('target needs target_points and orientation_point, with optional contact_constraint and '
                         'until_contact; convert an observed arm with geom.target_from_state(arm_state)')
    result = deepcopy(target)
    result['target_points'] = _numeric_array(target['target_points'], (2, 3), 'target_points').tolist()
    result['orientation_point'] = _vec3(target['orientation_point'], 'orientation_point').tolist()
    return result


def target_from_state(arm_state):
    """Single observed arm -> action dict. Preserve point order; put o 0.1 m behind midpoint.

    Pass obs.state()['state']['left'] or ['right'], not the complete observation.
    Does not infer gripper commands or contact constraints.
    """
    if not isinstance(arm_state, dict) or not {'gripper_pose_points', 'tool_axis'} <= arm_state.keys():
        raise ValueError("arm_state must be obs.state()['state']['left'] or ['right']")
    points = _numeric_array(arm_state['gripper_pose_points'], (2, 3), 'gripper_pose_points')
    tool = _vec3(arm_state['tool_axis'], 'tool_axis')
    if np.linalg.norm(tool) < 1e-10:
        raise ValueError('tool_axis must be nonzero')
    return {'target_points': points.tolist(),
            'orientation_point': (points.mean(axis=0)-.1*tool/np.linalg.norm(tool)).tolist()}


def translate_points(target, displacement):
    """Action dict -> new dict; translate three points in world metres, keep other fields."""
    target = _target(target)
    d = _vec3(displacement, 'displacement')
    target['target_points'] = [(np.asarray(p)+d).tolist() for p in target['target_points']]
    target['orientation_point'] = (np.asarray(target['orientation_point'])+d).tolist()
    return target


def rotate_points(target, pivot, rotation_vector):
    """New action dict rotated about a world pivot; rotation_vector is axis-angle radians.

    Vector direction is the world rotation axis; its norm is the angle, not Euler angles.
    Point order and other fields, including any fixed-world contact plane, are retained.
    """
    target = _target(target)
    r, p = Rotation.from_rotvec(_vec3(rotation_vector, 'rotation_vector')), _vec3(pivot, 'pivot')
    target['target_points'] = [(p+r.apply(np.asarray(q)-p)).tolist() for q in target['target_points']]
    target['orientation_point'] = (p+r.apply(np.asarray(target['orientation_point'])-p)).tolist()
    return target


def grasp_reference_for(working_point, tool_axis, jaw_axis, region='front_tip'):
    """Measured robot offsets; visual object/working-point estimation remains the caller's job."""
    t=_vec3(tool_axis,'tool_axis')
    if np.linalg.norm(t) < 1e-10:
        raise ValueError('tool_axis must be nonzero')
    t=t/np.linalg.norm(t)
    j=_vec3(jaw_axis,'jaw_axis');j=j-t*np.dot(t,j)
    if np.linalg.norm(j) < 1e-10:
        raise ValueError('jaw_axis must have a component perpendicular to tool_axis')
    j=j/np.linalg.norm(j)
    lateral=np.cross(t,j)
    offsets=_REGIONS
    if region not in offsets: raise ValueError('Unknown robot working region')
    x,y,z=offsets[region]
    return _vec3(working_point,'working_point')-x*t-y*j-z*lateral


def projection_jacobian(camera, world_point, epsilon_m=.0001, *, observation_id=None):
    """2x3 local pixels/metre Jacobian at a supplied point, with the current camera fixed."""
    p=_vec3(world_point, 'world_point');columns=[]
    epsilon_m = _scalar(epsilon_m, 'epsilon_m')
    if epsilon_m <= 0:
        raise ValueError('epsilon_m must be positive')
    for axis in np.eye(3):
        hi=project_camera(camera,p+epsilon_m*axis,observation_id=observation_id)
        lo=project_camera(camera,p-epsilon_m*axis,observation_id=observation_id)
        if hi is None or lo is None: raise ValueError('Point behind camera')
        columns.append((hi-lo)/(2*epsilon_m))
    return np.column_stack(columns)


def draw(camera, path, points=(), targets=(), lines=(), box=None, *, observation_id=None):
    """Save a camera image with world-frame marks projected onto it; return its path and what was drawn.

    points: world points, each [x,y,z] or (label, [x,y,z]); drawn as crosses with their label (or index).
    targets: action targets (dicts with target_points and orientation_point), e.g. a pose about to be submitted;
        each is drawn as its two finger reference points (0 and 1), the jaw line between them and the approach
        line from the orientation point to their midpoint (the tool points along it).
    lines: pairs of world points.
    box: optional [x0,y0,x1,y1] in original pixels: the saved image is that crop at native resolution.
    path: a PNG/JPEG path inside the work directory, outside observations/.

    A mark is drawn where the calibrated camera sees that world point, so a mark that sits beside the object it was
    computed for shows a wrong estimate before any motion. Marks behind the camera are counted, not drawn.
    """
    from pathlib import Path
    from PIL import Image, ImageDraw
    import observation_io as obs
    pixels = obs.image(camera, observation_id)
    height, width = pixels.shape[:2]
    work = Path.cwd().resolve()
    if not isinstance(path, str) or not path.strip():
        raise ValueError('path must be a PNG/JPEG path inside the work directory, e.g. marks/a.png')
    destination = (work/path.removeprefix('/work/')).resolve()
    if (not destination.is_relative_to(work) or destination.is_relative_to(work/'observations')
            or destination.suffix.lower() not in ('.png', '.jpg', '.jpeg')):
        raise ValueError('path must stay inside the work directory, outside observations, with a PNG/JPEG extension')
    image = Image.fromarray(pixels)
    pen = ImageDraw.Draw(image)
    drawn, behind = [], 0

    def pixel(world):
        nonlocal behind
        uv = project_camera(camera, world, observation_id=observation_id)
        if uv is None:
            behind += 1
            return None
        return float(uv[0]), float(uv[1])

    def cross(uv, colour, label):
        u, v = uv
        pen.line([(u-5, v), (u+5, v)], fill=colour, width=1)
        pen.line([(u, v-5), (u, v+5)], fill=colour, width=1)
        if label:
            pen.text((u+6, v-12), str(label), fill=colour)
        drawn.append({'label': None if label is None else str(label), 'pixel': [round(u, 1), round(v, 1)],
                      'inside_image': bool(0 <= u < width and 0 <= v < height)})

    for index, item in enumerate(points):
        label, world = (item[0], item[1]) if isinstance(item, (tuple, list)) and len(item) == 2 and isinstance(item[0], str) else (index, item)
        uv = pixel(world)
        if uv is not None:
            cross(uv, (255, 235, 0), label)
    for index, item in enumerate(targets):
        target = _target(item)
        p0, p1 = (np.asarray(q, float) for q in target['target_points'])
        ends = [pixel(p0), pixel(p1), pixel((p0+p1)/2), pixel(target['orientation_point'])]
        if ends[0] is not None and ends[1] is not None:
            pen.line([ends[0], ends[1]], fill=(255, 0, 255), width=2)
        if ends[2] is not None and ends[3] is not None:
            pen.line([ends[3], ends[2]], fill=(0, 255, 255), width=1)
        for name, uv in zip(('0', '1'), ends[:2]):
            if uv is not None:
                cross(uv, (255, 0, 255), f't{index}.{name}')
    for a, b in lines:
        ua, ub = pixel(a), pixel(b)
        if ua is not None and ub is not None:
            pen.line([ua, ub], fill=(0, 255, 0), width=1)
    offset = [0, 0]
    if box is not None:
        bounds = np.asarray(box)
        if bounds.shape != (4,) or bounds.dtype.kind not in 'iu':
            raise ValueError('box must be four integer pixels (x0,y0,x1,y1); x1/y1 are exclusive')
        x0, y0, x1, y1 = [int(v) for v in bounds]
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(f'box must be nonempty and inside the {width}x{height} original image')
        image, offset = image.crop((x0, y0, x1, y1)), [x0, y0]
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, **({'quality': 95} if destination.suffix.lower() != '.png' else {}))
    _, manifest = obs.manifest(observation_id)
    return {'path': str(destination.relative_to(work)), 'camera': camera,
            'source_observation_id': manifest['observation_id'], 'drawn': drawn, 'behind_camera': behind,
            'original_pixel_offset_xy': offset, 'size_wh': list(image.size)}
