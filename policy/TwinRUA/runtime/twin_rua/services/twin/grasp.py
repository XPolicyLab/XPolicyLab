"""Advisory grasp geometry in the measured grasp-site frame (+X approach, +Y jaw)."""
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation
from twin_rua.services.environment.contracts import RequestRejected

_AXIAL = ('axial', 'cylinder', 'capsule', 'frustum', 'tapered', 'cone')
_ROUND = ('sphere', 'ellipsoid')


def closure_blocked(report, arm):
    target = (report.get('targets') or {}).get(arm) or {}
    return (target.get('grasp_closure') or {}).get('feasible') is False


def projected_width(row, local_direction, size):
    """Full support span along a unit direction in the fitted object's frame."""
    kind = row.get('primitive') or row.get('family')
    spans = np.asarray(local_direction, float) * size
    if kind in _ROUND:
        return float(np.linalg.norm(spans))
    if kind in _AXIAL:
        # Ring templates use local Z. A capsule is retained on a box fit
        # and follows its long axis instead.
        k = np.argmax(size) if kind == 'capsule' else 2
        return float(np.hypot(spans[(k+1) % 3], spans[(k+2) % 3]) + abs(spans[k]))
    return float(np.abs(spans).sum())


def _approach_axes(approach, jaw=None):
    x = np.asarray(approach, float)
    norm = np.linalg.norm(x)
    if x.shape != (3,) or not np.isfinite(norm) or norm < 1e-9:
        raise RequestRejected('Use a nonzero world approach direction, for example [0,0,-1].')
    x = x / norm
    if jaw is None:
        # Project world up onto the plane normal to +X, keeping the old polar convention.
        jaw = [0., 1., 0.] if abs(x[2]) >= .999 else np.cross([0., 0., 1.], x)
    j = np.asarray(jaw, float)
    j_norm = np.linalg.norm(j)
    if j.shape != (3,) or not np.isfinite(j_norm) or j_norm < 1e-9:
        raise RequestRejected('Use a finite nonzero three-component jaw_axis.')
    z = np.cross(x, j / j_norm)
    z_norm = np.linalg.norm(z)
    if z_norm < 1e-6:
        raise RequestRejected('Use a nonzero jaw_axis independent of approach.')
    z /= z_norm
    return np.column_stack((x, np.cross(z, x), z))

def _site(xyz, axes):
    if np.linalg.norm(axes[:2, 0]) < 1e-9:
        return xyz.tolist() + [0., float(-np.sign(axes[2, 0])*np.pi/2), float(np.arctan2(-axes[0, 1], axes[1, 1]))]
    return xyz.tolist() + Rotation.from_matrix(axes).as_euler('xyz').tolist()

def rounded(points, pixels=False):
    """Circularity of a convex outline, discounting sparse or concave masks."""
    xy = np.asarray(points, float)
    if xy.ndim != 2 or len(xy) < 8 or xy.shape[1] < 2 or not np.isfinite(xy).all():
        return False
    xy = xy[:, :2]
    try:
        hull = ConvexHull(xy)
    except QhullError:
        return False
    x, y = xy.T
    area = len(xy) if pixels else abs(x @ np.roll(y, 1) - y @ np.roll(x, 1))/2
    return len(hull.vertices) >= 8 and area >= .93*hull.volume and 4*np.pi*hull.volume > .915*hull.area**2

def grasp_stability_risk(row):
    size = np.asarray(row.get('size_m'), float)
    if size.shape != (3,) or min(size) <= 0 or not np.isfinite(size).all():
        return False
    _, width, length = sorted(size)
    kind = row.get('primitive') or row.get('family')
    if kind in _AXIAL or kind in _ROUND or length >= 1.8*width:
        return True
    footprint = row.get('footprint') or {}
    if footprint.get('valid', True) and not footprint.get('clipped'):
        length, width = footprint.get('obb_extent_xy_m', (length, width))
        if length >= 1.8*width or width < .085 and rounded(footprint.get('polygon_xyz_m')):
            return True
    return bool(row.get('rounded_silhouette') and width < .085)

def finger_bounds(hand, gap, pads=False):
    geometry = hand.get('contact_geometry', {})
    bounds = []
    for finger in geometry.get('fingers', {}).values():
        shift = np.asarray(finger.get('translation_per_gap_m', [0]*3))*(gap - geometry.get('reference_opening_m', 0))
        pad = finger.get('pad_bounds_m')
        parts = [pad] if pads else finger.get('finger_segments_m') or [finger.get('finger_bounds_m', pad)]
        bounds.extend(np.asarray(b) + shift for b in parts if b is not None)
    return np.asarray(bounds)


# X5 mount and housing bounds include 0.5 mm for mesh quantization.
_X5_WRIST_CAMERA_BOUNDS_SITE = np.array([
    [[-.10264, -.03382, .00035], [-.08350, .03383, .07339]],
    [[-.09201, -.04558, .04114], [-.06098, .04559, .07041]],
])
_X5_BODY_BOUNDS_SITE = np.array([
    [[-.1494, -.0870, -.0292], [-.0653, .0870, .0312]],
    [[-.0778, -.0380, -.0298], [.0085, .0380, .0313]],
])


def _box_corners(boxes) -> np.ndarray:
    boxes = np.asarray(boxes, float).reshape(-1, 2, 3)
    boxes = boxes[np.isfinite(boxes).all(axis=(1, 2))]
    indices = np.indices((2, 2, 2)).reshape(3, -1).T
    return boxes[:, indices, np.arange(3)].reshape(-1, 3)


def _fixed_wrist_accessory_bounds_in_site(model: dict) -> list:
    """Compose fixed descendants in link order. Model IDs are local to a calibration."""
    site = model.get('grasp_site') or {}
    parent = site.get('parent')
    if not parent or site.get('T_parent_from_site') is None:
        return []
    try:
        inverse = np.linalg.inv(np.asarray(site['T_parent_from_site'], float))
    except (TypeError, ValueError, np.linalg.LinAlgError):
        return []
    if inverse.shape != (4, 4) or not np.isfinite(inverse).all():
        return []
    transforms = {parent: inverse}
    joints = [j for j in model.get('joints') or () if j.get('type') == 'fixed']
    while True:
        count = len(transforms)
        for joint in joints:
            base, child = joint.get('parent'), joint.get('child')
            if base not in transforms or not child or child in transforms:
                continue
            frame = np.asarray(joint.get('T_parent_from_joint'), float)
            if frame.shape == (4, 4) and np.isfinite(frame).all():
                transforms[child] = transforms[base] @ frame
        if len(transforms) == count:
            break
    boxes = []
    for source in ('visual_geometry', 'collision_geometry'):
        for part in model.get(source) or ():
            link = part.get('link')
            if link == parent or link not in transforms:
                continue
            vertices = np.asarray(part.get('vertices'), float)
            if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
                continue
            frame = transforms[link]
            points = vertices @ frame[:3, :3].T + frame[:3, 3]
            if np.isfinite(points).all():
                boxes.append([points.min(axis=0), points.max(axis=0)])
    return boxes


def distal_hand_envelope_in_site(
    robot: dict | None, arm: str, gap: float | None = None, *, fallback_x5: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return all hand and fixed accessory box corners in grasp-site metres."""
    config = ((robot or {}).get('arms') or {}).get(arm) or {}
    hand = config.get('hand') or {}
    model = ((robot or {}).get('models') or {}).get(config.get('model_id')) or {}
    if not isinstance(gap, (int, float)) or not np.isfinite(gap):
        gap = (hand.get('contact_geometry') or {}).get('reference_opening_m', 0.)
    try:
        fingers = finger_bounds(hand, gap)
        links = ('link6',) if len(fingers) else ('link6', 'link7', 'link8')
        body = list(fingers)
        for link in links:
            bounds = np.asarray(hand.get(link + '_bounds_at_zero_joint_m'), float)
            if bounds.shape == (2, 3):
                body.append(bounds)
        body = _box_corners(body)
    except (AttributeError, TypeError, ValueError):
        body = np.empty((0, 3))
    try:
        accessories = _fixed_wrist_accessory_bounds_in_site(model)
    except (AttributeError, KeyError, TypeError, ValueError):
        accessories = []
    if fallback_x5 or (model.get('grasp_site') or {}).get('name') == 'x5_grasp_site':
        if not len(body):
            body = _box_corners(_X5_BODY_BOUNDS_SITE)
        if not accessories:
            accessories = _X5_WRIST_CAMERA_BOUNDS_SITE
    fixed = _box_corners(accessories)
    return np.vstack((body, fixed)), fixed


def grasp_advice(rows, target, arm, robot=None):
    """Optional geometry must never invalidate a motion receipt."""
    try:
        return _assess(rows, target, arm, robot)
    except (TypeError, ValueError, IndexError, KeyError, AttributeError):
        return None

def _assess(rows, target, arm, robot):
    nearest, score = None, np.inf
    for uid, row in rows.items():
        if (row.get('merged_into') or row.get('held_by') == arm or not row.get('pose_valid', True)
                or row.get('identity_state') == 'unresolved' or row.get('tracking') in ('lost', 'uncertain', 'occluded', 'historical')):
            continue
        try:
            size, center = (np.asarray(row.get(k), float) for k in ('size_m', 'xyz_m'))
            if size.shape != (3,) or center.shape != (3,) or min(size) <= 0 or not np.isfinite([size, center]).all():
                continue
            footprint = row.get('footprint') or {}
            # A planar footprint would discard the tilt of a fitted curved body.
            kind = row.get('primitive') or row.get('family')
            if (kind not in _AXIAL and kind not in _ROUND
                    and footprint.get('valid') and not footprint.get('clipped') and footprint.get('pose_reliable')
                    and 'major_yaw_deg' in footprint and 'obb_extent_xy_m' in footprint):
                size = np.r_[footprint['obb_extent_xy_m'], size[2]]
                axes = Rotation.from_euler('z', footprint['major_yaw_deg'], degrees=True).as_matrix()
                center = np.r_[footprint.get('centroid_xy_m', center[:2]), center[2]]
            else:
                axes = Rotation.from_quat(row.get('quaternion_wxyz', [1,0,0,0]), scalar_first=True).as_matrix()
            delta = target[:3] - center
            if np.linalg.norm(delta) > np.linalg.norm(size)/2 + .01:
                continue
            local = abs(delta @ axes)
            distance = np.linalg.norm(local/size)
            if distance < score and np.all(local <= size/2 + .008):
                nearest, score = (uid, row, size, center, delta, axes), distance
        except (TypeError, ValueError):
            continue
    if nearest is None:
        return
    uid, row, size, center, delta, axes = nearest
    if not grasp_stability_risk(row):
        return
    approach, jaw, _ = Rotation.from_euler('xyz', target[3:]).as_matrix().T
    k = size.argmax()
    length, width = size[k], np.median(size)
    long = axes[:, k]
    kind = row.get('primitive') or row.get('family')
    axial = length >= 1.2*width or kind in _AXIAL
    if axial and length < 1.2*width:
        long = axes[:, 2]
    cross = np.cross(approach, long)
    aligned = _approach_axes(approach, cross if axial and np.linalg.norm(cross) > 1e-6 else jaw)
    # Opposite jaw signs grip the same span. Prefer camera-up for side entry.
    if abs(approach[2]) < .999 and abs(aligned[2, 2]) > 1e-6:
        flip = aligned[2, 2] < 0
    else:
        flip = aligned[:, 1] @ jaw < 0
    if flip:
        aligned[:, 1:] *= -1
    width = projected_width(row, aligned[:, 1] @ axes, size)
    lateral = delta - approach*(delta @ approach)
    offset = abs(delta @ aligned[:, 1]) if axial and np.linalg.norm(cross) > .2 else np.linalg.norm(lateral)
    tilt = np.degrees(np.arcsin(min(1., abs(jaw @ long)))) if axial else 0
    hand = (robot or {}).get('arms', {}).get(arm, {}).get('hand', {})
    pads = finger_bounds(hand, width, pads=True)
    depth = (delta - long*(delta @ long) if axial else delta) @ approach
    warning = {}
    if tilt > 25:
        warning['axis_misalignment_deg'] = round(float(tilt), 1)
    if offset > min(.008, .15*width):
        warning['off_center_mm'] = round(float(offset)*1000, 1)
    tapered = kind in ('ellipsoid', 'sphere', 'capsule', 'frustum', 'tapered', 'cone') or row.get('rounded_silhouette')
    pad_miss = max(0, depth + pads[:,0,0].max(), -depth - pads[:,1,0].min()) if len(pads) else abs(depth)
    curved = tapered or not axial or kind in ('axial', 'cylinder')
    if (curved and pad_miss > .2*projected_width(row, approach @ axes, size)
            or tapered and axial and abs(delta @ long) > .32*length):
        warning['curved_slope_risk'] = True
    maximum = hand.get('opening_model', {}).get('max_opening_m', hand.get('max_opening_m'))
    if maximum and 0 < maximum < width + .002:
        return dict(uid=uid, **warning, projected_width_m=float(width), max_opening_m=maximum,
                    advice="Whole-body grasp exceeds opening clearance. Inspect a local rim, handle or edge for a pinch.")
    if warning:
        site = center + (long*(delta @ long) if axial and abs(delta @ long) <= .32*length else 0)
        support = row.get('support_z_m')
        bounds = finger_bounds(hand, width)
        if support is not None and len(bounds) and not row.get('held_by'):
            site[2] = max(site[2], support + .005 - (bounds * aligned[2]).min(axis=1).sum(axis=1).min())
        if np.linalg.norm(site - target[:3]) > .001 or tilt > 25:
            return dict(uid=uid, **warning, recommended_grasp_pose=_site(site, aligned))
