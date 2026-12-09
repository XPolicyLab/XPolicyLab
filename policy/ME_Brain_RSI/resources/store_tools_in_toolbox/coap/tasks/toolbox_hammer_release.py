"""Register the hammer slot and track the held shaft using public RGB observations."""
from functools import lru_cache

import cv2
import numpy as np

from coap.motion import quat_matrix
from coap.tasks.toolbox_r11_seeded_a import public_geometry


SHIFTS = np.linspace(-0.012, 0.012, 25)


def project(points, camera):
    origin, rotation, fx, fy, width, height = camera
    local = (points - origin) @ rotation
    depth = -local[:, 2]
    scale = np.maximum(depth, 1e-6)
    pixels = np.column_stack((width / 2 + fx * local[:, 0] / scale,
                              height / 2 - fy * local[:, 1] / scale))
    return pixels, depth


def view(ctx, name):
    rgb = np.ascontiguousarray(ctx.vision[name]['color'][..., :3], dtype=np.uint8)
    h, w = rgb.shape[:2]
    return rgb, (*ctx.perception.camera_geometry(name, ctx.state, rgb.shape), w, h)


@lru_cache(maxsize=1)
def aperture_model():
    """Identify the tray's through-hole from occupancy of its public 3D mesh."""
    _, box, _ = public_geometry()
    spacing = 0.0015
    origin = box[:, :2].min(axis=0) - 5 * spacing
    grid = np.rint((box[:, :2] - origin) / spacing).astype(int)
    occupied = np.zeros(tuple((grid.max(axis=0) + 6)[::-1]), np.uint8)
    occupied[grid[:, 1], grid[:, 0]] = 255
    occupied = cv2.morphologyEx(occupied, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, tree = cv2.findContours(occupied, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    hole = max((c for c, entry in zip(contours, tree[0]) if entry[3] >= 0), key=cv2.contourArea)
    border = origin + spacing * hole[:, 0, :]
    local = ((box[:, :2] >= border.min(axis=0) - 0.012) &
             (box[:, :2] <= border.max(axis=0) + 0.012))
    return box[np.all(local, axis=1)], np.r_[border.mean(axis=0), 0.]


def projected_aperture(points, center, camera):
    """Rasterize the surround so both lips of the opening determine visibility."""
    uv, depth = project(points, camera)
    middle = project(center[None], camera)[0][0]
    w, h = camera[-2:]
    if depth.min() < 0.025 or np.any(middle < 0) or np.any(middle >= [w, h]):
        return None
    xy = np.rint(uv).astype(int)
    inside = np.all((xy >= 0) & (xy < [w, h]), axis=1)
    mask = np.zeros((h, w), np.uint8)
    mask[xy[inside, 1], xy[inside, 0]] = 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if tree is None:
        return None
    for contour, entry in zip(contours, tree[0]):
        if entry[3] >= 0 and cv2.pointPolygonTest(contour, tuple(middle), False) >= 0:
            return contour[:, 0, :].astype(float)
    return None


def tray_offset(rgb, camera, points, center):
    """Track the opening beside the hammer recess; both move with the rigid tray."""
    boundary = projected_aperture(points, center, camera)
    if boundary is None or len(boundary) < 16:
        return None
    motion = project((center + [0, 0.001, 0])[None], camera)[0][0] - project(center[None], camera)[0][0]
    if np.linalg.norm(motion) < 0.2:
        return None
    # Compare end arcs whose normals constrain world Y and suppress long side walls.
    tangent = np.roll(boundary, -3, axis=0) - np.roll(boundary, 3, axis=0)
    normals = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    direction = normals @ motion / np.maximum(np.linalg.norm(normals, axis=1) * np.linalg.norm(motion), 1e-8)
    boundary = boundary[np.abs(direction) > 0.55]
    if len(boundary) < 8:
        return None
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    wood = cv2.inRange(hsv, (0, 40, 25), (26, 255, 255))
    wood = cv2.morphologyEx(wood, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    distance = cv2.distanceTransform(255 - cv2.Canny(wood, 80, 140), cv2.DIST_L2, 3)
    costs = []
    coverage = []
    for dy in SHIFTS:
        x, y = (boundary + 1000 * dy * motion).astype(np.float32).T
        values = cv2.remap(distance, x[:, None], y[:, None], cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=12).ravel()
        # A finger can cover one end of the through-hole at close range.
        near = np.partition(values, len(values) // 2)[:len(values) // 2]
        costs.append(float(np.mean(np.minimum(near, 8))))
        coverage.append(float(np.mean(values <= 2)))
    best = int(np.argmin(costs))
    far = np.abs(SHIFTS - SHIFTS[best]) >= 0.006
    if (best in (0, len(SHIFTS) - 1) or coverage[best] < 0.25 or costs[best] > 2 or
            np.min(np.asarray(costs)[far]) - costs[best] < 0.3):
        return None
    return float(SHIFTS[best])


def shaft_seam(rgb, camera, origin, axes, reference=None):
    """Locate the steel-to-rubber transition in adjacent strips inside the shaft."""
    axis = np.linspace(-0.035, 0.035, 141)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    centerline = origin + axis[:, None] * axes[:, 0]
    contrasts = []
    for lateral in np.linspace(-0.002, 0.002, 5):
        uv, depth = project(centerline + lateral * axes[:, 2], camera)
        valid = np.all((uv >= 1) & (uv < [gray.shape[1] - 1, gray.shape[0] - 1]), axis=1) & (depth > 0.025)
        x, y = uv.astype(np.float32).T
        profile = cv2.remap(gray, x[:, None], y[:, None], cv2.INTER_LINEAR).ravel().astype(float)
        # Require a bright shaft followed by a dark handle across the same boundary.
        length = 6
        before = np.convolve(profile, np.ones(length) / length, 'valid')[:-length]
        after = np.convolve(profile, np.ones(length) / length, 'valid')[length:]
        contrast = before - after
        supported = np.convolve(valid.astype(int), np.ones(2 * length, int), 'valid') == 2 * length
        contrast[~supported | (before < 70) | (after > 100)] = -np.inf
        contrasts.append(contrast)
    # A specular highlight can be sharper than the material boundary in one strip.
    # Require the transition to occur at the same longitudinal location in a majority.
    joint = np.median(contrasts, axis=0)
    positions = axis[length:length + len(joint)]
    if reference is not None:
        joint[np.abs(positions - reference) > SHIFTS[-1]] = -np.inf
    best = int(np.argmax(joint))
    return float(positions[best]) if joint[best] >= 40 else None


class HammerRelease:
    def __init__(self):
        self.tray = []
        self.shaft = []
        self.errors = []
        self.reference = None

    def _tray(self, ctx, names):
        box = ctx.memory['toolbox_geometry']['box']
        rotation = np.asarray(box['box_rotation'])
        translation = np.asarray(box['box_translation'])
        points, center = aperture_model()
        points = points @ rotation.T + translation
        center = rotation @ center + translation
        for name in names:
            if name in ctx.vision:
                offset = tray_offset(*view(ctx, name), points, center)
                if offset is not None:
                    self.tray.append((ctx.steps, name, offset))

    def close(self, ctx, arm, item, grasp):
        self.grip = ctx.tcp(arm).copy()
        self.orientation = quat_matrix(ctx.state[arm + '_ee_pose'][3:])
        self.grip_error = float(self.grip[1] - grasp[1])
        try:
            self._tray(ctx, ('cam_head',))
            name = 'cam_' + arm + '_wrist'
            if name in ctx.vision:
                self.reference = shaft_seam(*view(ctx, name), np.asarray(item['source']),
                                            np.asarray(item['source_rotation']))
        except (ValueError, KeyError, IndexError, OSError, cv2.error) as error:
            self.errors.append(type(error).__name__)

    def observe(self, ctx, item, arm):
        try:
            name = 'cam_' + arm + '_wrist'
            self._tray(ctx, ('cam_head', name))
            if self.reference is None or name not in ctx.vision:
                return
            relative = quat_matrix(ctx.state[arm + '_ee_pose'][3:]) @ self.orientation.T
            axes = relative @ np.asarray(item['source_rotation'])
            origin = relative @ (np.asarray(item['source']) - self.grip) + ctx.tcp(arm)
            seam = shaft_seam(*view(ctx, name), origin, axes, self.reference)
            if seam is not None:
                self.shaft.append((ctx.steps, name, float((seam - self.reference) * axes[1, 0])))
        except (ValueError, KeyError, IndexError, OSError, cv2.error) as error:
            self.errors.append(type(error).__name__)

    def target(self, target):
        record = dict(observations=[(t, name, 'slot', dy, 'aperture') for t, name, dy in self.tray] +
                      [(t, name, 'hammer', dy, 'shaft_seam') for t, name, dy in self.shaft],
                      errors=self.errors, shift_y_m=0., grip_error_y_m=self.grip_error)
        cameras = {r[1] for r in self.tray}
        if 'cam_head' not in cameras or len(cameras) < 2 or len({r[0] for r in self.tray}) < 2:
            return target, dict(record, status='insufficient_views', feature='slot')
        if len({r[0] for r in self.shaft}) < 2:
            return target, dict(record, status='insufficient_views', feature='hammer')
        tray = [np.median([r[2] for r in self.tray if r[1] == name]) for name in cameras]
        shaft = [r[2] for r in self.shaft]
        if np.ptp(tray) > 0.006 or np.ptp(shaft) > 0.004:
            return target, dict(record, status='inconsistent_views')
        shift = float(np.median(tray) - np.median(shaft) + self.grip_error)
        if abs(shift) > SHIFTS[-1]:
            return target, dict(record, status='outside_local_search')
        return target + np.array([0., shift, 0.]), dict(record, status='rgb_alignment', shift_y_m=shift)
