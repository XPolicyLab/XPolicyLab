# Copyright 2026 Qoo Tech (Q0-Preview) and RPent-RSI contributors.
# Licensed under the Apache License, Version 2.0; see third_party/LICENSE.Q0-Preview.Apache-2.0.
# Derived from Q0-Preview XPolicyLab/policy/Q0_Preview/harness/helpers/vlm_geom.py.
# Changes: module renamed geom; observation paths relative to the work directory; draw() projects world points,
# planned gripper poses, epipolar height rays and pixel coordinate grids; ray_at_z(), at_xy(), cross-observation
# locate() and hull_3d() provide single/multi-view 3D geometry; offset_on_plane(), hand_shift_to() and
# visual_correction() turn image offsets into world shifts; pose_target() and move_feature() build and rigidly
# transform signed 3D gripper targets.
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


def ray_at_z(camera, uv, z=None, *, observation_id=None):
    """World point where pixel ``uv = [u, v]`` of ``camera`` intersects horizontal height ``z`` (default ``TABLE_Z``)."""
    u, v = _pixel_pair(uv, 'uv')
    origin, direction = camera_ray(camera, u, v, observation_id=observation_id)
    return at_height(origin, direction, TABLE_Z if z is None else z)


def at_xy(camera, uv, xy, *, observation_id=None):
    """World point ``[x, y, z]`` on the vertical line through ``xy = [x, y]`` closest to ``camera``'s ray at ``uv``.

    Measures the 3D height of an elevated feature (upper rim, tip, apex or feature) vertically above a known
    table/base ``[x, y]`` from a single calibrated view, even when other cameras are occluded. Returns a dict with
    ``point`` (``[x, y, z]``), ``z``, ``height_above_table_mm``, and ``miss_mm`` (horizontal ray-to-axis miss; a large
    ``miss_mm`` indicates the feature is laterally offset from ``xy``).
    """
    u, v = _pixel_pair(uv, 'uv')
    arr_xy = np.asarray(xy, dtype=float).reshape(-1)
    if arr_xy.size not in (2, 3) or not np.isfinite(arr_xy[:2]).all():
        raise ValueError('xy must be [x, y] (or [x, y, z], whose x, y are used) in world metres')
    target_xy = arr_xy[:2].copy()
    origin, direction = camera_ray(camera, u, v, observation_id=observation_id)
    d_norm = np.linalg.norm(direction)
    if d_norm < 1e-10:
        raise ValueError('zero camera ray direction')
    d_hat = direction / d_norm
    horiz_sq = float(d_hat[0] ** 2 + d_hat[1] ** 2)
    if horiz_sq < 1e-8:
        raise ValueError('camera ray is nearly vertical; height along a vertical line cannot be resolved from it')
    s = float(((target_xy - origin[:2]) @ d_hat[:2]) / horiz_sq)
    if s <= 0:
        raise ValueError('the vertical line through xy lies behind this camera ray')
    ray_pt = origin + s * d_hat
    z = float(ray_pt[2])
    miss_m = float(np.linalg.norm(ray_pt[:2] - target_xy))
    point = np.array([float(target_xy[0]), float(target_xy[1]), z])
    return {
        'point': point,
        'z': z,
        'height_above_table_mm': float(1000.0 * (z - TABLE_Z)),
        'miss_mm': float(1000.0 * miss_m),
    }


def locate(view_a, view_b, *, observation_id=None):
    """World point seen in two calibrated views (two cameras of one observation, or motion stereo across two observations).

    Each view is ``[camera, [u, v]]``, ``[camera, [u, v], observation_id]``, or a ``Region`` dict returned by
    ``look.region`` / ``look.segment`` (its camera, centroid and ``source_observation_id`` are used). Returns a dict:
    ``point`` (world metres), ``miss_mm`` (ray separation at closest approach), ``height_above_table_mm``, and
    ``ray_angle_deg`` (angle between the two viewing rays). When two different observations are supplied, the target
    feature must have remained stationary in the world frame between them.
    """
    def parse(view, name):
        if isinstance(view, dict):
            if not view.get('ok') or 'centroid_uv' not in view or not view.get('camera'):
                raise ValueError(f'{name} must be [camera, [u, v]] or a region with ok True (from look.region/segment)')
            return view['camera'], _pixel_pair(view['centroid_uv'], f'{name} pixel'), view.get('source_observation_id')
        try:
            seq = list(view)
        except TypeError:
            raise ValueError(f'{name} must be [camera, [u, v]] or a region from look.region/segment') from None
        if len(seq) == 2:
            return seq[0], _pixel_pair(seq[1], f'{name} pixel'), None
        if len(seq) == 3:
            return seq[0], _pixel_pair(seq[1], f'{name} pixel'), seq[2]
        raise ValueError(f'{name} must be [camera, [u, v]], [camera, [u, v], observation_id], or a region dict')

    camera_a, uv_a, oid_a = parse(view_a, 'view_a')
    camera_b, uv_b, oid_b = parse(view_b, 'view_b')
    eff_a = oid_a if oid_a is not None else (observation_id if observation_id is not None else oid_b)
    eff_b = oid_b if oid_b is not None else (observation_id if observation_id is not None else oid_a)
    if camera_a == camera_b and eff_a == eff_b:
        raise ValueError('the two views must come from two different cameras (or two different observations after camera motion)')
    origin_a, direction_a = camera_ray(camera_a, *uv_a, observation_id=eff_a)
    origin_b, direction_b = camera_ray(camera_b, *uv_b, observation_id=eff_b)
    if np.linalg.norm(origin_a - origin_b) < 0.005:
        raise ValueError('the two camera positions are less than 5 mm apart; use a wider camera baseline')
    point, miss = triangulate(origin_a, direction_a, origin_b, direction_b)
    for name, origin, direction in (('view_a', origin_a, direction_a), ('view_b', origin_b, direction_b)):
        if float((point - origin) @ direction) <= 0:
            raise ValueError(f'the point lies behind the camera of {name}: the two pixels do not show the same thing')
    ua = direction_a / np.linalg.norm(direction_a)
    ub = direction_b / np.linalg.norm(direction_b)
    ray_angle = float(np.degrees(np.arccos(np.clip(abs(float(ua @ ub)), 0.0, 1.0))))
    pa = project_camera(camera_a, point, observation_id=eff_a)
    pb = project_camera(camera_b, point, observation_id=eff_b)
    reproj_px = float(max(
        np.linalg.norm(pa - np.asarray(uv_a)) if pa is not None else 0.0,
        np.linalg.norm(pb - np.asarray(uv_b)) if pb is not None else 0.0,
    ))
    return {'point': point, 'miss_mm': float(1000*miss), 'height_above_table_mm': float(1000*(point[2] - TABLE_Z)),
            'ray_angle_deg': round(ray_angle, 2), 'reproj_error_px': round(reproj_px, 2)}


def hull_3d(views, *, grid_mm=4.0, z_min=None, z_max=None, observation_id=None):
    """3D visual hull carved from 2 or more segmented ``Region`` masks (``look.region`` or ``look.segment``).

    Works identically on textureless, shiny or patterned objects: every 3D voxel whose projection falls inside the
    foreground ``mask`` of every supplied calibrated view is retained. Returns ``{'ok': True, 'center', 'size',
    'yaw_deg', 'bottom_z', 'top_z', 'height_mm', 'top_point', 'principal_ends', 'voxel_count'}`` (ready for
    ``scene.add(name, h['center'], h['size'], yaw_deg=h['yaw_deg'])`` and height/grasp planning), or
    ``{'ok': False, 'reason': ...}`` when the masks do not intersect in 3D.
    """
    from scipy import ndimage

    seq = list(views) if isinstance(views, (list, tuple)) else []
    if len(seq) < 2:
        raise ValueError('hull_3d requires at least two Region dicts (from look.region or look.segment)')
    step = _scalar(grid_mm, 'grid_mm') / 1000.0
    if not 0.001 <= step <= 0.025:
        raise ValueError('grid_mm must lie between 1.0 and 25.0 mm')
    z_lo = TABLE_Z if z_min is None else _scalar(z_min, 'z_min')
    z_hi = (z_lo + 0.32) if z_max is None else _scalar(z_max, 'z_max')
    if z_hi <= z_lo + step:
        raise ValueError('z_max must exceed z_min by more than grid_mm')

    parsed = []
    origins = []
    x_lows, x_highs, y_lows, y_highs = [], [], [], []
    for idx, reg in enumerate(seq):
        if not isinstance(reg, dict) or not reg.get('ok') or 'mask' not in reg or not reg.get('camera'):
            raise ValueError(f'views[{idx}] must be an ok=True Region dict with mask and camera (from look.region/segment)')
        mask = np.asarray(reg['mask'], dtype=bool)
        oid = reg.get('source_observation_id', observation_id)
        cal = _camera(reg['camera'], oid)
        K, T = np.asarray(cal['K'], float), np.asarray(cal['camera_to_world'], float)
        origins.append(T[:3, 3])
        clipped = bool(reg.get('touches_border', False))
        parsed.append((mask, K, T[:3, :3].T, T[:3, 3], clipped))
        if not clipped:
            x0, y0, x1, y1 = reg['bbox_xyxy']
            xs_c, ys_c = [], []
            for uu in (x0, x1):
                for vv in (y0, y1):
                    orig, direc = camera_ray(reg['camera'], uu, vv, observation_id=oid)
                    if abs(direc[2]) > 1e-6:
                        for zz in (z_lo, z_hi):
                            dist = (zz - orig[2]) / direc[2]
                            if dist > 0:
                                pt = orig + dist * direc
                                xs_c.append(pt[0])
                                ys_c.append(pt[1])
            if xs_c:
                x_lows.append(min(xs_c) - 0.02)
                x_highs.append(max(xs_c) + 0.02)
                y_lows.append(min(ys_c) - 0.02)
                y_highs.append(max(ys_c) + 0.02)

    max_base = max(np.linalg.norm(origins[i] - origins[j]) for i in range(len(origins)) for j in range(i + 1, len(origins)))
    if max_base < 0.005:
        raise ValueError('views in hull_3d must come from camera positions at least 5 mm apart')

    x_min = max(x_lows) if x_lows else -0.45
    x_max = min(x_highs) if x_highs else 0.45
    y_min = max(y_lows) if y_lows else -0.45
    y_max = min(y_highs) if y_highs else 0.45
    if x_max <= x_min or y_max <= y_min:
        return {'ok': False, 'reason': 'the 2D bounding boxes of the supplied views do not overlap in the workspace'}

    vol_est = ((x_max - x_min) / step) * ((y_max - y_min) / step) * ((z_hi - z_lo) / step)
    if vol_est > 450_000:
        step = float(((x_max - x_min) * (y_max - y_min) * (z_hi - z_lo) / 450_000) ** (1.0 / 3.0))

    xs = np.arange(x_min + 0.5 * step, x_max, step)
    ys = np.arange(y_min + 0.5 * step, y_max, step)
    zs = np.arange(z_lo + 0.5 * step, z_hi, step)
    if not (len(xs) and len(ys) and len(zs)):
        return {'ok': False, 'reason': 'empty voxel search range'}

    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing='ij')
    shape3 = gx.shape
    pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    alive = np.ones(len(pts), dtype=bool)

    seen_count = np.zeros(len(pts), dtype=np.int16)
    for mask, K, R_wc, t_wc, clipped in parsed:
        idx = np.flatnonzero(alive)
        if not len(idx):
            break
        sub = pts[idx]
        gl = (sub - t_wc) @ R_wc.T
        opt_z = -gl[:, 2]
        in_front = opt_z > 0.01
        valid_sub = np.zeros(len(idx), dtype=bool)
        obs_sub = np.zeros(len(idx), dtype=bool)
        if np.any(in_front):
            g_ok = gl[in_front]
            oz = opt_z[in_front]
            u = np.rint(K[0, 0] * (g_ok[:, 0] / oz) + K[0, 2]).astype(np.intp)
            v = np.rint(K[1, 1] * (-g_ok[:, 1] / oz) + K[1, 2]).astype(np.intp)
            h_im, w_im = mask.shape
            in_im = (u >= 0) & (u < w_im) & (v >= 0) & (v < h_im)
            hit = np.zeros(len(oz), dtype=bool)
            hit[in_im] = mask[v[in_im], u[in_im]]
            if clipped:
                # Object touches this view's border: do not carve away parts outside this view's FoV
                valid_sub[in_front] = np.where(in_im, hit, True)
            else:
                valid_sub[in_front] = hit
            obs_sub[in_front] = in_im & hit
        alive[idx] = valid_sub
        seen_count[idx] += obs_sub.astype(np.int16)
    alive &= (seen_count >= 1)

    if not np.any(alive):
        return {'ok': False, 'reason': 'masks do not intersect in 3D within [z_min, z_max]; check correspondence or widen z_max'}

    occ = alive.reshape(shape3)
    labels, num = ndimage.label(occ)
    if num > 1:
        counts = np.bincount(labels.ravel())[1:]
        occ = labels == (int(np.argmax(counts)) + 1)
    vox = np.column_stack([gx[occ], gy[occ], gz[occ]])
    bottom_z = float(vox[:, 2].min() - 0.5 * step)
    clearance_z = float(vox[:, 2].max() + 0.5 * step)

    # Estimate true object top height free of the oblique frustum roof/shadow: across the lowest occupied footprint,
    # the near-side roof rise and far-side shadow drop cancel at the median column roof.
    any_xy = occ.any(axis=2)
    col_top_idx = occ.shape[2] - 1 - occ[:, :, ::-1].argmax(axis=2)
    col_bot_idx = occ.argmax(axis=2)
    col_top = zs[col_top_idx] + 0.5 * step
    col_bot = zs[col_bot_idx] - 0.5 * step
    lowest_k = int(np.flatnonzero(occ.any(axis=(0, 1)))[0])
    base_slice = occ[:, :, lowest_k]
    base_core = ndimage.binary_erosion(base_slice, iterations=1)
    if not base_core.any():
        base_core = base_slice if base_slice.any() else any_xy
    top_z = float(np.clip(np.median(col_top[base_core]), bottom_z + step, clearance_z))

    # Intersect bottom and top slices to cancel both far-side floor shadow and near-side oblique roof widening
    # (falling back to the mid-height slice for overhanging/tilted shapes whose top and base do not overlap).
    k_top = int(np.argmin(np.abs(zs - (top_z - 0.5 * step))))
    trunk_xy = occ[:, :, lowest_k] & occ[:, :, k_top]
    if int(trunk_xy.sum()) < 4:
        k_mid = int(np.argmin(np.abs(zs - 0.5 * (bottom_z + top_z))))
        trunk_xy = occ[:, :, k_mid] if occ[:, :, k_mid].any() else any_xy
    tx, ty = gx[:, :, 0][trunk_xy], gy[:, :, 0][trunk_xy]
    cx, cy = float(tx.mean()), float(ty.mean())
    xy = np.column_stack([tx - cx, ty - cy])
    if len(xy) >= 3 and np.ptp(xy, axis=0).max() > 1e-6:
        _, vecs = np.linalg.eigh(xy.T @ xy / len(xy))
        major, minor = vecs[:, 1], vecs[:, 0]
        if major[0] < 0 or (major[0] == 0 and major[1] < 0):
            major = -major
        if major[0] * minor[1] - major[1] * minor[0] < 0:
            minor = -minor
    else:
        major, minor = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    p_maj, p_min = xy @ major, xy @ minor
    dx = float(np.ptp(p_maj) + step)
    dy = float(np.ptp(p_min) + step)
    dz = float(top_z - bottom_z)
    yaw_deg = float(np.degrees(np.arctan2(major[1], major[0])))
    if yaw_deg <= -90.0:
        yaw_deg += 180.0
    elif yaw_deg > 90.0:
        yaw_deg -= 180.0
    mid_z = 0.5 * (bottom_z + top_z)
    end_lo = np.array([*(np.array([cx, cy]) + float(np.percentile(p_maj, 2)) * major), mid_z])
    end_hi = np.array([*(np.array([cx, cy]) + float(np.percentile(p_maj, 98)) * major), mid_z])
    return {
        'ok': True,
        'center': np.array([cx, cy, mid_z]),
        'size': np.array([dx, dy, dz]),
        'yaw_deg': round(yaw_deg, 1),
        'bottom_z': round(bottom_z, 4),
        'top_z': round(top_z, 4),
        'clearance_z': round(clearance_z, 4),
        'height_mm': round(1000.0 * (top_z - TABLE_Z), 1),
        'top_point': np.array([cx, cy, top_z]),
        'principal_ends': [end_lo, end_hi],
        'voxel_count': int(len(vox)),
    }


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
    if not required <= target.keys() or target.keys() - required - {'contact_constraint'}:
        raise ValueError('target needs target_points and orientation_point, with optional contact_constraint; '
                         'convert an observed arm with geom.target_from_state(arm_state)')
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


def pose_target(point, tool_axis=(0., 0., -1.), jaw_axis=(-1., 0., 0.), *, arm=None, match_arm_jaw=False,
                span_m=0.04, back_m=0.08, observation_id=None):
    """Build an action target ``{'target_points': [p0, p1], 'orientation_point': o}`` at ``point``.

    Orthogonalizes ``jaw_axis`` perpendicular to ``tool_axis`` while preserving its exact sign by default (required
    for ``home_jaw_axis``, asymmetric tools, held objects and oriented placements). Only when ``match_arm_jaw=True``
    and ``arm`` ('left', 'right', or an observed arm dict) are explicitly supplied for a 180°-symmetric grasp does it
    pick whichever sign of ``±jaw_axis`` is closer to that arm's current ``jaw_axis``.
    """
    p = _vec3(point, 'point')
    t = _vec3(tool_axis, 'tool_axis')
    if np.linalg.norm(t) < 1e-10:
        raise ValueError('tool_axis must be nonzero')
    t = t / np.linalg.norm(t)
    j = _vec3(jaw_axis, 'jaw_axis')
    j = j - t * float(t @ j)
    if np.linalg.norm(j) < 1e-10:
        raise ValueError('jaw_axis must have a component perpendicular to tool_axis')
    j = j / np.linalg.norm(j)
    span = _scalar(span_m, 'span_m')
    back = _scalar(back_m, 'back_m')
    if not 0.005 <= span <= 0.085 or back < 0.005:
        raise ValueError('span_m must lie in 0.005..0.085 m and back_m must be >= 0.005 m')
    if arm is not None and match_arm_jaw:
        if isinstance(arm, str):
            if arm not in ('left', 'right'):
                raise ValueError("arm must be 'left', 'right', an arm_state dict, or None")
            import observation_io as obs
            cur_jaw = _vec3(obs.state(observation_id)['state'][arm]['jaw_axis'], 'current jaw_axis')
        elif isinstance(arm, dict) and 'jaw_axis' in arm:
            cur_jaw = _vec3(arm['jaw_axis'], 'current jaw_axis')
        else:
            raise ValueError("arm must be 'left', 'right', an arm_state dict, or None")
        cur_perp = cur_jaw - t * float(t @ cur_jaw)
        if np.linalg.norm(cur_perp) > 1e-6 and float(j @ cur_perp) < -1e-6:
            j = -j
    half = 0.5 * span * j
    return {'target_points': [(p - half).tolist(), (p + half).tolist()],
            'orientation_point': (p - back * t).tolist()}


def _shortest_arc_rotation(u_from, u_to):
    a = _vec3(u_from, 'feature_axis')
    b = _vec3(u_to, 'to_axis')
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-10 or nb < 1e-10:
        raise ValueError('feature_axis and to_axis must be nonzero')
    a, b = a / na, b / nb
    dot = float(np.clip(a @ b, -1.0, 1.0))
    if dot > 1.0 - 1e-10:
        return Rotation.identity()
    if dot < -1.0 + 1e-8:
        ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        ortho = np.cross(a, ref)
        ortho /= np.linalg.norm(ortho)
        return Rotation.from_rotvec(np.pi * ortho)
    cross = np.cross(a, b)
    axis = cross / np.linalg.norm(cross)
    return Rotation.from_rotvec(np.arccos(dot) * axis)


def move_feature(arm_or_target, feature_point, to_point, *, feature_axis=None, to_axis=None,
                 tilt_axis=None, tilt_deg=0.0, observation_id=None):
    """Object-centric rigid-body pose & pivot transform for a held part or finger working point.

    Given ``arm_or_target`` ('left', 'right', an observed arm_state dict, or a target dict), rigidly moves the gripper
    target so a world-measured point ``feature_point`` on the held object or fingers lands at ``to_point``. Optional
    ``feature_axis`` -> ``to_axis`` applies the shortest-arc 3D rotation about ``to_point`` to align an object axis with
    a destination axis, and optional ``tilt_axis`` + ``tilt_deg`` rotates by ``tilt_deg`` degrees about ``tilt_axis``
    through ``to_point`` while keeping ``feature_point`` stationary at ``to_point``.
    """
    if isinstance(arm_or_target, str):
        if arm_or_target not in ('left', 'right'):
            raise ValueError("arm_or_target must be 'left', 'right', an arm_state dict, or a target dict")
        import observation_io as obs
        base_target = target_from_state(obs.state(observation_id)['state'][arm_or_target])
    elif isinstance(arm_or_target, dict) and 'gripper_pose_points' in arm_or_target:
        base_target = target_from_state(arm_or_target)
    else:
        base_target = _target(arm_or_target)

    p_from = _vec3(feature_point, 'feature_point')
    p_to = _vec3(to_point, 'to_point')
    if (feature_axis is None) != (to_axis is None):
        raise ValueError('give both feature_axis and to_axis, or neither')

    moved = translate_points(base_target, p_to - p_from)
    if feature_axis is not None:
        r_align = _shortest_arc_rotation(feature_axis, to_axis)
        moved = rotate_points(moved, p_to, r_align.as_rotvec())
    deg = _scalar(tilt_deg, 'tilt_deg')
    if abs(deg) > 1e-12:
        if tilt_axis is None:
            raise ValueError('tilt_axis is required when tilt_deg is nonzero')
        ax = _vec3(tilt_axis, 'tilt_axis')
        if np.linalg.norm(ax) < 1e-10:
            raise ValueError('tilt_axis must be nonzero')
        ax = ax / np.linalg.norm(ax)
        moved = rotate_points(moved, p_to, np.radians(deg) * ax)
    return moved


def visual_correction(matches, world_ref, *, plane_normal=None, gain=1.0, max_step_m=0.06, observation_id=None):
    """Closed-loop visual servoing world shift from observed pixel error in one or more stationary cameras.

    ``matches`` is either ``(camera, uv_current, uv_goal)`` (single view: solved on the plane through ``world_ref``
    with ``plane_normal``, default horizontal ``[0, 0, 1]``) or a list of 2+ tuples
    ``[(cam_a, uv_cur_a, uv_goal_a), (cam_b, uv_cur_b, uv_goal_b), ...]`` (multi-view: full 3D ``[dx, dy, dz]``
    solved by damped least squares over stacked 2x3 image Jacobians with no plane assumption).
    Returns ``{'shift': np.ndarray(3,), 'shift_mm': float, 'pixel_error_px': float, 'predicted_residual_px': float}``.
    """
    ref = _vec3(world_ref, 'world_ref')
    g = _scalar(gain, 'gain')
    cap = _scalar(max_step_m, 'max_step_m')
    if not 0.0 < g <= 2.0 or cap <= 0.0:
        raise ValueError('gain must lie in (0, 2] and max_step_m must be positive')

    if (isinstance(matches, (list, tuple)) and len(matches) == 3 and isinstance(matches[0], str)):
        items = [matches]
    elif isinstance(matches, (list, tuple)) and len(matches) >= 1:
        items = list(matches)
    else:
        raise ValueError('matches must be (camera, uv_current, uv_goal) or a non-empty list of such 3-tuples')

    J_rows, du_rows = [], []
    for idx, item in enumerate(items):
        if not isinstance(item, (list, tuple)) or len(item) not in (3, 4):
            raise ValueError(f'matches[{idx}] must be (camera, uv_current, uv_goal[, observation_id])')
        cam = item[0]
        uv_cur = np.asarray(_pixel_pair(item[1], f'matches[{idx}] uv_current'))
        uv_goal = np.asarray(_pixel_pair(item[2], f'matches[{idx}] uv_goal'))
        oid = item[3] if len(item) == 4 else observation_id
        J_rows.append(projection_jacobian(cam, ref, observation_id=oid))
        du_rows.append(uv_goal - uv_cur)

    J = np.vstack(J_rows)
    du = np.concatenate(du_rows)
    err_px = float(np.sqrt(np.mean(du ** 2)))

    if len(items) == 1:
        n = np.array([0., 0., 1.]) if plane_normal is None else _vec3(plane_normal, 'plane_normal')
        if np.linalg.norm(n) < 1e-10:
            raise ValueError('plane_normal must be nonzero')
        n = n / np.linalg.norm(n)
        seed = np.array([1., 0., 0.]) if abs(n[0]) < 0.9 else np.array([0., 1., 0.])
        b1 = np.cross(n, seed)
        b1 /= np.linalg.norm(b1)
        b2 = np.cross(n, b1)
        B = np.column_stack([b1, b2])  # 3x2 basis on the plane
        Jp = J @ B  # 2x2
        JTJ = Jp.T @ Jp + 1e-4 * np.eye(2)
        alpha = np.linalg.solve(JTJ, Jp.T @ du)
        raw_shift = B @ alpha
    else:
        if plane_normal is not None:
            n = _vec3(plane_normal, 'plane_normal')
            if np.linalg.norm(n) < 1e-10:
                raise ValueError('plane_normal must be nonzero')
            n = n / np.linalg.norm(n)
            seed = np.array([1., 0., 0.]) if abs(n[0]) < 0.9 else np.array([0., 1., 0.])
            b1 = np.cross(n, seed)
            b1 /= np.linalg.norm(b1)
            b2 = np.cross(n, b1)
            B = np.column_stack([b1, b2])
            Jp = J @ B
            alpha = np.linalg.solve(Jp.T @ Jp + 1e-4 * np.eye(2), Jp.T @ du)
            raw_shift = B @ alpha
        else:
            JTJ = J.T @ J
            reg = max(1e-4, 1e-6 * float(np.trace(JTJ))) * np.eye(3)
            raw_shift = np.linalg.solve(JTJ + reg, J.T @ du)

    shift = g * raw_shift
    norm = float(np.linalg.norm(shift))
    if norm > cap:
        shift = shift * (cap / norm)
        norm = cap
    pred_res = float(np.sqrt(np.mean((du - J @ shift) ** 2)))
    return {
        'shift': shift,
        'shift_mm': round(1000.0 * norm, 2),
        'pixel_error_px': round(err_px, 2),
        'predicted_residual_px': round(pred_res, 2),
    }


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


def draw(camera, path, points=(), targets=(), lines=(), box=None, *, rays=(), grid=False, scale=1, observation_id=None):
    """Save a camera image with world-frame marks projected onto it; return its path and what was drawn.

    points: world points, each [x,y,z] or (label, [x,y,z]); drawn as crosses with their label (or index).
    targets: action targets (dicts with target_points and orientation_point), e.g. a pose about to be submitted;
        each is drawn as its two finger reference points (0 and 1), the jaw line between them and the approach
        line from the orientation point to their midpoint (the tool points along it).
    lines: pairs of world points.
    box: optional [x0,y0,x1,y1] in original pixels: saves that crop (upscaled when ``scale > 1``).
    rays: optional epipolar height rulers projected from another camera's pixel, each ``(src_cam, [u, v])`` or
        ``(label, src_cam, [u, v])``; draws the calibrated ray across ``z = TABLE_Z .. TABLE_Z + 0.35 m`` with height ticks.
    grid: ``True`` (auto step 10/20/50/100 px by crop size) or integer pixel step >= 5; draws original-image ``(u, v)`` rulers.
    scale: integer 1..8 zoom factor for ``box`` crops (clamped so output long edge <= 1000 px for ``return_images``).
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
    if isinstance(scale, bool) or not isinstance(scale, (int, np.integer)) or not 1 <= int(scale) <= 8:
        raise ValueError('scale must be an integer between 1 and 8')
    offset = [0, 0]
    crop_pixels = pixels
    if box is not None:
        bounds = np.asarray(box)
        if bounds.shape != (4,) or bounds.dtype.kind not in 'iu':
            raise ValueError('box must be four integer pixels (x0,y0,x1,y1); x1/y1 are exclusive')
        x0, y0, x1, y1 = [int(v) for v in bounds]
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(f'box must be nonempty and inside the {width}x{height} original image')
        crop_pixels, offset = pixels[y0:y1, x0:x1], [x0, y0]
    cw0, ch0 = crop_pixels.shape[1], crop_pixels.shape[0]
    image = Image.fromarray(crop_pixels)
    if int(scale) > 1:
        eff = min(float(int(scale)), 1000.0 / float(max(cw0, ch0)))
        out_w, out_h = max(1, int(round(cw0 * eff))), max(1, int(round(ch0 * eff)))
        if (out_w, out_h) != (cw0, ch0):
            image = image.resize((out_w, out_h), Image.Resampling.NEAREST)
    sx, sy = image.width / float(cw0), image.height / float(ch0)
    pen = ImageDraw.Draw(image)
    drawn, behind = [], 0

    if grid:
        cw, ch = image.size
        orig_span = max(cw0, ch0)
        if not isinstance(grid, bool) and int(grid) >= 5:
            g_step = int(grid)
        else:
            g_step = 10 if orig_span <= 90 else (20 if orig_span <= 200 else (50 if orig_span <= 360 else 100))
        u_start = ((offset[0] + g_step - 1) // g_step) * g_step
        v_start = ((offset[1] + g_step - 1) // g_step) * g_step
        for gu in range(u_start, offset[0] + cw0, g_step):
            lx = (gu - offset[0]) * sx
            pen.line([(lx, 0), (lx, ch)], fill=(180, 220, 255), width=1)
            pen.text((lx + 2, 2), str(gu), fill=(255, 255, 140))
        for gv in range(v_start, offset[1] + ch0, g_step):
            ly = (gv - offset[1]) * sy
            pen.line([(0, ly), (cw, ly)], fill=(180, 220, 255), width=1)
            pen.text((2, ly + 2), str(gv), fill=(255, 255, 140))

    def pixel(world):
        nonlocal behind
        uv = project_camera(camera, world, observation_id=observation_id)
        if uv is None:
            behind += 1
            return None
        return float(uv[0]), float(uv[1])

    def canvas(uv):
        return (uv[0] - offset[0]) * sx, (uv[1] - offset[1]) * sy

    def cross(uv, colour, label):
        u, v = uv
        cu, cv = canvas(uv)
        pen.line([(cu-5, cv), (cu+5, cv)], fill=colour, width=1)
        pen.line([(cu, cv-5), (cu, cv+5)], fill=colour, width=1)
        if label:
            pen.text((cu+6, cv-12), str(label), fill=colour)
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
            pen.line([canvas(ends[0]), canvas(ends[1])], fill=(255, 0, 255), width=2)
        if ends[2] is not None and ends[3] is not None:
            pen.line([canvas(ends[3]), canvas(ends[2])], fill=(0, 255, 255), width=1)
        for name, uv in zip(('0', '1'), ends[:2]):
            if uv is not None:
                cross(uv, (255, 0, 255), f't{index}.{name}')
    for a, b in lines:
        ua, ub = pixel(a), pixel(b)
        if ua is not None and ub is not None:
            pen.line([canvas(ua), canvas(ub)], fill=(0, 255, 0), width=1)
    for r_idx, r_item in enumerate(rays):
        if isinstance(r_item, (tuple, list)) and len(r_item) == 2:
            r_label, src_cam, src_uv = f'r{r_idx}', r_item[0], r_item[1]
        elif isinstance(r_item, (tuple, list)) and len(r_item) == 3:
            r_label, src_cam, src_uv = str(r_item[0]), r_item[1], r_item[2]
        else:
            raise ValueError('each item in rays must be (src_camera, [u, v]) or (label, src_camera, [u, v])')
        su, sv = _pixel_pair(src_uv, 'rays uv')
        s_orig, s_dir = camera_ray(src_cam, su, sv, observation_id=observation_id)
        if abs(s_dir[2]) > 1e-6:
            z_ticks = [round(TABLE_Z + dz, 3) for dz in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35)]
            uv_ticks = []
            for zz in z_ticks:
                dist = (zz - s_orig[2]) / s_dir[2]
                if dist > 0:
                    p_uv = pixel(s_orig + dist * s_dir)
                    if p_uv is not None:
                        uv_ticks.append((zz, canvas(p_uv)))
            if len(uv_ticks) >= 2:
                pen.line([c_uv for _, c_uv in uv_ticks], fill=(255, 165, 0), width=2)
                for ti, (zz, (tu, tv)) in enumerate(uv_ticks):
                    pen.ellipse([(tu - 2, tv - 2), (tu + 2, tv + 2)], fill=(255, 165, 0))
                    if ti in (0, 2, 4, 6):
                        tag = f'{r_label}:{zz:.2f}' if ti == 0 else f'{zz:.2f}'
                        pen.text((tu + 4, tv - 10), tag, fill=(255, 200, 80))
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, **({'quality': 95} if destination.suffix.lower() != '.png' else {}))
    _, manifest = obs.manifest(observation_id)
    out = {'path': str(destination.relative_to(work)), 'camera': camera,
           'source_observation_id': manifest['observation_id'], 'drawn': drawn, 'behind_camera': behind,
           'original_pixel_offset_xy': offset, 'size_wh': list(image.size)}
    if int(scale) > 1:
        out['scale_xy'] = [round(sx, 4), round(sy, 4)]
    return out
