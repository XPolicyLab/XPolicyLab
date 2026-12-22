"""Opt-in directions on copies of calibrated RGB views. All screen vectors use right/down axes."""

from io import BytesIO
import math

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from twin_rua.services.environment.contracts import RequestRejected
from twin_rua.services.twin.reach import _wrist_matrix
from twin_rua.tools.gripper.pose import quaternion_multiply, rpy_to_quaternion
from twin_rua.tools.toolkit import ImageAttachment
from .press_aliases import resolve_press_camera
from .twin_coordinates import _read_calibration
from .twin_crops import _source, finite_number

_DARK = (12, 20, 34)
_SLATE = (22, 26, 32)
_LIGHT = (245, 248, 255)
_MOVE = (255, 219, 106)
_WORLD = {"+X": (255, 116, 116), "+Y": (111, 242, 154), "+Z": (107, 193, 255)}
_YELLOW = (255, 240, 0)
_CYAN = (0, 235, 255)
_GREEN = (40, 255, 80)
_MAGENTA = (255, 50, 210)
_ORANGE = (255, 165, 0)
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_STEPS = np.linspace(0., 1., 32)
_MIN_MOVE = .003 - 1e-12  # Allow roundoff when subtracting two absolute positions.
_DEPTH_THRESHOLD = .40
_DIRECTIONS = ('right', 'down-right', 'down', 'down-left', 'left', 'up-left', 'up', 'up-right')


def _vec3(value) -> np.ndarray | None:
    if isinstance(value, (list, tuple)) and any(isinstance(x, bool) for x in value):
        return None
    if isinstance(value, np.ndarray) and value.dtype == np.bool_:
        return None
    try:
        v = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError):
        return None
    return v if v.shape == (3,) and np.isfinite(v).all() else None


def _axis(value) -> np.ndarray:
    v = _vec3(value)
    if v is None or (length := math.hypot(*v)) <= 1e-12:
        raise RequestRejected('Supply a finite, nonzero world rotation axis.')
    return v / length


def _reference(axis, approach):
    top = abs(axis[2]) < .90
    candidates = ([0, 0, 1],) if top else (_vec3(approach), [0, 1, 0], [1, 0, 0])
    for v in candidates:
        if v is not None:
            radial = v - (axis @ v) * axis
            if (length := np.linalg.norm(radial)) > 1e-8:
                return radial / length, 'top' if top else 'forward'


def _depth(z):
    if z <= -_DEPTH_THRESHOLD:
        return 'out_toward_camera'
    if z >= _DEPTH_THRESHOLD:
        return 'into_away_from_camera'
    return 'in_plane'


def _screen_direction(delta, z):
    length = math.hypot(*delta)
    if length <= 1e-12:
        return [0., 0.], 'into-view' if z > 0 else 'out-of-view'
    octant = math.floor(math.atan2(delta[1], delta[0]) / (math.pi / 4) + .5) % 8
    return (delta / length).tolist(), _DIRECTIONS[octant]


def _jacobian(k, point):
    """Derivative of the pinhole projection at an optical-frame point."""
    x, y, z = point
    if z <= .02:
        return np.eye(2, 3)
    return np.array([[k[0, 0] / z, 0., -k[0, 0] * x / z**2],
                     [0., k[1, 1] / z, -k[1, 1] * y / z**2]])


def _projected_arcs(k, point, radial, tangent, scale):
    """Use one perspective projection for the image and VIEW, relative to the pivot."""
    jac = _jacobian(k, point)
    basis = np.column_stack((radial, tangent))
    screen = jac @ basis
    z = point[2]
    # Keep the illustrative ring compact on close wrist views. The perspective
    # denominator below makes J(P) @ offset / (1 + dz/z) an exact pixel offset.
    size = np.linalg.norm(screen, ord=2)
    radius = min(.065, 56 / size, .2 * z) if z > .02 else 1.
    depth = basis[2] * radius / z if z > .02 else np.zeros(2)
    # Size the ring in native pixels, then project both arcs and their tangents
    # in display pixels. An anisotropic resize can reverse a tangent dot product.
    screen = np.asarray(scale)[:, None] * screen
    display_radius = radius * np.linalg.norm(screen, ord=2)
    initial = screen[:, 1]
    if np.linalg.norm(initial) <= 1e-12:
        # Looking directly along the tangent. Both signs project to the same
        # point at first order, so use the separated depth symbols and SIDE.
        start = radius * screen[:, 0] / (1 + depth[0])
        return [start[None, :], start[None, :]], display_radius

    def arc(sign):
        def samples(sweep):
            a = _STEPS * sweep
            circle = np.stack((np.cos(a), sign * np.sin(a)))
            velocity = np.stack((-np.sin(a), sign * np.cos(a)))
            divisor = 1 + depth @ circle
            pixels = (screen @ circle) / divisor
            derivative = ((screen @ velocity) - pixels * (depth @ velocity)) / divisor
            return radius * pixels.T, derivative.T

        sweep = math.radians(50)
        pixels, derivative = samples(sweep)
        # Test against both the exact arc tangent and the local pivot direction.
        forward = derivative[0]
        unsafe = ((derivative @ forward < .25 * (forward @ forward)) |
                  (derivative @ (sign * initial) <= 0))
        if unsafe.any():
            last = np.argmax(unsafe) - 1
            if last <= 0:
                return pixels[:1]
            pixels, _ = samples(sweep * _STEPS[last])
        return pixels

    return [arc(1), arc(-1)], display_radius


def _legend(angle):
    req, opp = ('+', '-') if angle > 0 else ('-', '+')
    return f'GREEN: {req}REQ ({abs(math.degrees(angle)):.1f}deg) | MAGENTA: {opp}OPP | CYAN: +AXIS'


def _ink(rgb, alpha=1.):
    # Premultiplied RGBA keeps the outer antialiased pixels free of dark fringes.
    return (*[round(c * alpha) for c in rgb], round(255 * alpha))


def _xy(p):
    return tuple(np.rint(np.asarray(p) * 2).astype(np.int32))


def _panel(layer, rect, radius=7, alpha=.78):
    x, y, right, bottom = rect
    line = _ink(_DARK, alpha)
    cv2.rectangle(layer, _xy((x + radius, y)), _xy((right - radius, bottom)), line, -1)
    cv2.rectangle(layer, _xy((x, y + radius)), _xy((right, bottom - radius)), line, -1)
    for u in (x + radius, right - radius):
        for v in (y + radius, bottom - radius):
            cv2.circle(layer, _xy((u, v)), 2 * radius, line, -1, cv2.LINE_AA)


def _text(layer, label, center, color, size=.38):
    weight = 3 if size >= .48 else 2
    (w, h), _ = cv2.getTextSize(label, _FONT, 2 * size, weight)
    x, y = _xy(center)
    cv2.putText(layer, label, (x - w // 2, y + h // 2), _FONT, 2 * size, _ink(color), weight, cv2.LINE_AA)


def _marker(layer, center, color, z, r=6):
    """Circle-dot for a tip coming out, circle-cross for a tail going in."""
    cv2.circle(layer, _xy(center), 2 * r + 2, _ink(_DARK, .9), -1, cv2.LINE_AA)
    cv2.circle(layer, _xy(center), 2 * r, _ink(color), 3, cv2.LINE_AA)
    if z < 0:
        cv2.circle(layer, _xy(center), r - 1, _ink(color), -1, cv2.LINE_AA)
    else:
        for sign in (-1, 1):
            d = np.array([1, sign]) * .47 * r
            cv2.line(layer, _xy(center - d), _xy(center + d), _ink(color), 3, cv2.LINE_AA)


def _arrow(layer, pixels, color, width=3., z=0., *, halo=True):
    """Taper a translucent ribbon by distance, finishing in a swept dart."""
    if len(pixels) < 2:
        return
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(pixels, axis=0), axis=1))]
    length = distance[-1]
    if length < .6:
        return
    into, out = z >= _DEPTH_THRESHOLD, z <= -_DEPTH_THRESHOLD
    head = min(width * (4.4 if out else 3.5), length * .67)
    tip = pixels[-1]
    base = np.array([np.interp(length - head, distance, col) for col in pixels.T])
    along = tip - base
    along /= max(math.hypot(*along), 1e-12)
    wing = np.array([-along[1], along[0]]) * min(head * .53, width * 2.1)
    dart = [tip, base + wing, base + .32 * head * along, base - wing]

    def polygon(vertices, ink):
        pts = np.rint(2 * np.asarray(vertices)).astype(np.int32)
        if halo:
            cv2.polylines(layer, [pts], True, _ink(_DARK, .55), 6, cv2.LINE_AA)
        cv2.fillPoly(layer, [pts], ink, cv2.LINE_AA)

    stop = length - .6 * head
    stride = max(5., min(10., stop / 2)) if into else stop
    first, last = 0., stop
    if into and len(pixels) == 2:
        # A zoomed crop may include only a few dashes of a long displacement.
        center = np.array(layer.shape[1::-1]) / 4
        extent = np.linalg.norm(center) + 2 * stride
        middle = np.linalg.norm(center - pixels[0])
        first = max(0., math.floor((middle - extent) / stride) * stride)
        last = min(stop, middle + extent)
    for start in np.arange(first, last, stride):
        end = min(stop, start + stride * (.63 if into else 1.))
        s = np.r_[start, distance[(distance > start) & (distance < end)], end]
        line = np.column_stack([np.interp(s, distance, col) for col in pixels.T])
        delta = np.gradient(line, axis=0)
        normals = np.column_stack((-delta[:, 1], delta[:, 0])) / np.maximum(
            np.linalg.norm(delta, axis=1, keepdims=True), 1e-12)
        taper = 1 + (s / length - .5) * (.85 if out else -.85 if into else 0.)
        offset = normals * (.5 * width * taper[:, None])
        polygon(np.vstack((line + offset, (line - offset)[::-1])), _ink(color, .82))
    polygon(dart, _ink(color))


def _place_inset(layer, inset, *, left):
    """Keep the corner panels clear of the image center even on small crops."""
    h, w = layer.shape[:2]
    ih, iw = inset.shape[:2]
    scale = min(1., .44 * h / ih, (.25 if left else .68) * w / iw)
    width, height = max(1, int(iw * scale)), max(1, int(ih * scale))
    if scale < 1:
        inset = cv2.resize(inset, (width, height), interpolation=cv2.INTER_AREA)
    margin = min(10, h // 25, w // 40)
    x, y = (margin if left else w - width - margin), h - height - margin
    region = layer[y:y+height, x:x+width]
    mask = inset[:, :, 3] != 0
    region[mask] = inset[mask]
    return x / 2, y / 2, (x + width) / 2, (y + height) / 2


def _world_axes_inset(layer, optical):
    inset = np.zeros((140, 140, 4), np.uint8)
    _panel(inset, (0, 0, 69, 69))
    origin = np.array([34., 34.])
    marks = []
    for (name, color), d in zip(_WORLD.items(), optical.T):
        tip = origin + 15 * d[:2]
        if math.hypot(*d[:2]) > .15:
            _arrow(inset, np.array([origin, tip]), color, 1.9, halo=False)
        marks.append((name, color, d))
    cv2.circle(inset, _xy(origin), 4, _ink((240, 245, 255)), -1, cv2.LINE_AA)
    # Choose the nearest free label slot around the rim, including for a
    # foreshortened axis whose depth symbol would otherwise cover the origin.
    slots = [np.array([x, y]) for x, y in ((35, 11), (56, 11), (58, 35), (56, 57),
                                           (35, 58), (13, 57), (12, 35), (13, 11))]
    for name, color, d in sorted(marks, key=lambda m: abs(m[2][2])):
        index = max(range(len(slots)), key=lambda i: (slots[i] - origin) @ d[:2] /
                    np.linalg.norm(slots[i] - origin))
        pos = slots.pop(index)
        if abs(d[2]) >= _DEPTH_THRESHOLD:
            _marker(inset, pos + [0, -5], color, d[2], 4)
            pos[1] += 6
        _text(inset, name, pos, color, .34)
    return _place_inset(layer, inset, left=True)


def _separate_arcs(paths, origin, z, edge_on, spacing):
    """Slide coincident strokes sideways without changing either projected tangent."""
    span = paths[0][-1] - paths[1][-1]
    length = np.linalg.norm(span)
    if length < 2 * spacing and (edge_on or abs(z) >= _DEPTH_THRESHOLD):
        along = span if length > 1e-6 else paths[0][0] - origin
        along_norm = np.linalg.norm(along)
        if along_norm <= 1e-9:
            return
        side = np.array([-along[1], along[0]]) / along_norm
        paths[0] += spacing * side
        paths[1] -= spacing * side
    elif edge_on and abs(z) >= _DEPTH_THRESHOLD:
        side = np.array([-span[1], span[0]]) / length
        if (paths[0][0] - origin) @ side < 0:
            side = -side
        paths[0 if z > 0 else 1] += spacing * side


def _compass(layer, arcs, radius, z, edge_on):
    dual = abs(z) >= _DEPTH_THRESHOLD
    width = 194 if dual else 92
    inset = np.zeros((182, 2 * width, 4), np.uint8)
    _panel(inset, (0, 0, width - 1, 90))
    light = (222, 233, 248)
    origin = np.array([46., 43.])
    _text(inset, 'VIEW', (46, 9), light, .34)
    cv2.circle(inset, _xy(origin), 53, _ink((109, 132, 156)), 2, cv2.LINE_AA)
    paths = [origin + arc * (23 / radius) for arc in arcs]
    _separate_arcs(paths, origin, z, edge_on, 3)
    for i, (name, color) in enumerate((('REQ', _GREEN), ('OPP', _MAGENTA))):
        path = paths[i]
        depth = z if i == 0 else -z
        _arrow(inset, path, color, 2.2, depth, halo=False)
        if dual and len(path) == 1:
            _marker(inset, origin + [-12 + 24*i, 0], color, depth, 6)
        x = 23 + i * 45
        if dual:
            _marker(inset, (x - 13, 80), color, depth, 5)
            x += 6
        _text(inset, name, (x, 80), color, .36)
    cv2.circle(inset, _xy(origin), 5, _ink(_YELLOW), -1, cv2.LINE_AA)
    if dual:
        cv2.line(inset, _xy((92, 9)), _xy((92, 81)), _ink((87, 108, 134)), 1, cv2.LINE_AA)
        _text(inset, 'SIDE', (145, 9), light, .34)
        cv2.rectangle(inset, _xy((97, 35)), _xy((108, 43)), _ink(light), -1)
        lens = np.array([[109, 37], [114, 34], [114, 44], [109, 41]])
        cv2.fillConvexPoly(inset, 2 * lens, _ink(light), cv2.LINE_AA)
        _text(inset, 'CAM', (106, 51), light, .29)
        cv2.line(inset, _xy((153, 23)), _xy((153, 60)), _ink(light), 2, cv2.LINE_AA)
        cv2.circle(inset, _xy((153, 60)), 5, _ink(_YELLOW), -1, cv2.LINE_AA)
        a = _STEPS * 1.14
        for side, label in ((-1, 'OUT'), (1, 'INTO')):
            color = _GREEN if z * side > 0 else _MAGENTA
            path = np.column_stack((153 + side * 34 * np.sin(a), 60 - 34 * np.cos(a)))
            _arrow(inset, path, color, 2.6, side, halo=False)
            _text(inset, label, (153 + side * 21, 78), color, .36)
    return _place_inset(layer, inset, left=False)


def _dashboard_axes(panel, optical):
    h, w = np.array(panel.shape[:2]) // 2
    compact = w < 140
    _text(panel, 'WORLD AXES', (w / 2, 16), _LIGHT, .48 if compact else .52)
    origin = np.array([w / 2, h / 2 + 10])
    axes = list(zip(_WORLD.items(), optical.T))
    for (_, color), d in axes:
        tip = origin + (26 if compact else 35) * d[:2]
        _arrow(panel, np.array([origin, tip]), color, 3.5, halo=False)
    cv2.circle(panel, _xy(origin), 7, _ink(_LIGHT), -1, cv2.LINE_AA)

    # Put labels near their tips, reserving the clearest directions first.
    for (name, color), d in sorted(axes, key=lambda axis: abs(axis[1][2])):
        if abs(d[2]) >= _DEPTH_THRESHOLD:
            name += ' OUT' if d[2] < 0 else ' IN'
        half = cv2.getTextSize(name, _FONT, 1., 3)[0][0] / 4 + 4
        target = origin + [58 * d[0], 46 * d[1]]
        xs = np.clip([target[0], origin[0] - half - 5, origin[0] + half + 5, 0, w], half + 2, w - half - 2)
        slots = [(x, origin[1] + dy) for x in xs for dy in (-46, -28, 0, 28, 46)]
        for x, y in sorted(slots, key=lambda pos: np.linalg.norm(pos - target)):
            x0, y0 = _xy((x - half, y - 8))
            x1, y1 = _xy((x + half, y + 8))
            if not np.any(panel[y0:y1, x0:x1] != _SLATE):
                _text(panel, name, (x, y), color, .50)
                break


def _dashboard_view(panel, meta, turn):
    h, w = np.array(panel.shape[:2]) // 2
    compact = w < 160
    ring = 29 if compact else 40
    origin = np.array([w / 2, h / 2 + 1])
    cv2.circle(panel, _xy(origin), 2 * ring, _ink((129, 150, 174)), 3, cv2.LINE_AA)
    if turn is not None:
        arcs, radius, edge_on = turn
        z = meta['requested_depth_z']
        summary = f"{meta['requested_angle_deg']:+.0f} deg"
        paths = [origin + arc * ((ring - 4) / radius) for arc in arcs]
        _separate_arcs(paths, origin, z, edge_on, 6)
        for i, (name, color) in enumerate((('REQ', _GREEN), ('OPP', _MAGENTA))):
            depth = z if i == 0 else -z
            _arrow(panel, paths[i], color, 4, depth, halo=False)
            if len(paths[i]) == 1:
                cv2.circle(panel, _xy(paths[i][0]), 8, _ink(color), -1, cv2.LINE_AA)
            if abs(depth) >= _DEPTH_THRESHOLD:
                name += ': OUT' if depth < 0 else ': IN'
            pos = (w / 2, h - 28 + 17 * i) if compact else (w * (.25 + .5 * i), h - 14)
            _text(panel, name, pos, color, .50)
    else:
        summary = f"{1000 * np.linalg.norm(meta['translation_delta_world_m']):.0f}mm"
        z = meta['translation_depth_z']
        offset = (ring - 7) * np.array(meta['translation_screen_uv'])
        _arrow(panel, np.array([origin - offset, origin + offset]), _MOVE, 4, z, halo=False)
        direction = meta['translation_screen_dir'].upper()
        if abs(z) >= _DEPTH_THRESHOLD:
            direction = 'OUT' if z < 0 else 'IN'
        if compact:
            _text(panel, 'MOVE:', (w / 2, h - 28), _MOVE, .48)
            _text(panel, direction, (w / 2, h - 11), _MOVE, .48)
        else:
            _text(panel, 'MOVE: ' + direction, (w / 2, h - 14), _MOVE, .48)
    if compact:
        _text(panel, 'VIEW', (w / 2, 12), _LIGHT, .52)
        _text(panel, summary, (w / 2, 29), _LIGHT, .48)
    else:
        _text(panel, 'VIEW  ' + summary, (w / 2, 16), _LIGHT, .52)
    cv2.circle(panel, _xy(origin), 7, _ink(_YELLOW), -1, cv2.LINE_AA)


def _dashboard_side(panel, meta):
    h, w = np.array(panel.shape[:2]) // 2
    _text(panel, 'SIDE DEPTH', (w / 2, 16), _LIGHT, .52)
    cam, y = max(21, w * .13), h / 2 - 6
    cv2.rectangle(panel, _xy((cam - 16, y - 10)), _xy((cam + 4, y + 10)), _ink(_LIGHT), -1)
    lens = np.array([[7, -5], [16, -10], [16, 10], [7, 5]]) + [cam, y]
    cv2.fillConvexPoly(panel, np.rint(2 * lens).astype(np.int32), _ink(_LIGHT), cv2.LINE_AA)
    _text(panel, 'CAM', (cam, y + 26), _LIGHT, .50)

    turn = 'requested_depth_z' in meta
    z = meta['requested_depth_z' if turn else 'translation_depth_z']
    x = (w + 2 * cam) / 2
    radius = min(56, w - x - 8)
    if abs(z) < _DEPTH_THRESHOLD:
        cv2.line(panel, _xy((x - 20, y)), _xy((x + 20, y)), _ink(_LIGHT), 5, cv2.LINE_AA)
        _text(panel, 'IN PLANE', (w / 2, h - 16), _LIGHT, .52)
    elif turn:
        y += 35
        cv2.line(panel, _xy((x, y - radius)), _xy((x, y)), _ink(_LIGHT), 5, cv2.LINE_AA)
        a = _STEPS * 1.26
        for side, label in ((-1, 'OUT'), (1, 'INTO')):
            color = _GREEN if z * side > 0 else _MAGENTA
            path = np.column_stack((x + side * radius * np.sin(a), y - radius * np.cos(a)))
            _arrow(panel, path, color, 5, side, halo=False)
            _text(panel, label, (min(x, w - 53) + side * 27, h - 16), color, .52)
    else:
        tip = x + np.sign(z) * radius
        _arrow(panel, np.array([[x, y], [tip, y]]), _MOVE, 5, z, halo=False)
        _text(panel, 'OUT' if z < 0 else 'INTO', (x, y + 28), _MOVE, .52)
    cv2.circle(panel, _xy((x, y)), 8, _ink(_YELLOW), -1, cv2.LINE_AA)


def _dashboard(w, h, optical, meta, turn):
    height = max(136, round(h * .29))
    strip = np.full((2 * height, 2 * w, 3), _SLATE, np.uint8)
    left, right = 2 * round(.32 * w), 2 * round(.66 * w)
    _dashboard_axes(strip[:, :left], optical)
    _dashboard_view(strip[:, left:right], meta, turn)
    _dashboard_side(strip[:, right:], meta)
    strip[:4] = (112, 132, 154)
    for x in (left, right):
        strip[18:-14, x-1:x+1] = (77, 91, 108)
    return cv2.resize(strip, (w, height), interpolation=cv2.INTER_AREA)


def _labels(layer, labels, occupied, meta, *, large):
    """Reserve tip and inset bounds before placing the pills."""
    h, w = np.array(layer.shape[:2]) // 2
    size = .52 if large else .39
    for (x, y), label, color, left in sorted(labels, key=lambda item: item[2] not in (_GREEN, _MAGENTA)):
        # A 3 mm nudge can be less than two pixels. Repeat its direction
        # inside the badge without exaggerating the projected displacement.
        cue = color == _MOVE and (not large or abs(meta['translation_depth_z']) < _DEPTH_THRESHOLD)
        extra = 26 if cue else 0
        height = 26 if cue or large else 18
        width = cv2.getTextSize(label, _FONT, 2 * size, 3 if large else 2)[0][0] / 2 + 12 + extra
        sides = [x + 10, x - width - 10]
        if left:
            sides.reverse()
        step = 30 if large else 16
        candidates = [(u, y + dy * step - height / 2) for dy in (0, -1, 1, -2, 2, -3, 3) for u in sides]
        if cue and not large:
            candidates.extend([(w - width - 5, 5), (5, 32)])
        for u, v in candidates:
            if not (2 <= u <= w - width - 2 and 2 <= v <= h - height - 2):
                continue
            if any(u < right and u + width > l and v < bottom and v + height > top
                   for l, top, right, bottom in occupied):
                continue
            if layer[int(2*v):int(2*(v+height)), int(2*u):int(2*(u+width)), 3].any():
                continue
            occupied.append((u - 2, v - 2, u + width + 2, v + height + 2))
            _panel(layer, (u, v, u + width, v + height), radius=8)
            _text(layer, label, (u + (width + extra) / 2, v + height / 2), color, size)
            if cue:
                center = np.array([u + 16, v + height / 2])
                z = meta['translation_depth_z']
                if abs(z) >= _DEPTH_THRESHOLD:
                    _marker(layer, center, color, z)
                else:
                    offset = 9 * np.array(meta['translation_screen_uv'])
                    _arrow(layer, np.array([center - offset, center + offset]), color, 2.2, halo=False)
            break


def draw_direction_overlay_on_canvas(canvas, box, scale, camera_cal, *, point_world=None, axis_world=None,
                                     angle_rad=None, reference_point_world=None, tcp_approach_world=None,
                                     start_world=None, end_world=None, tcp_path=None,
                                     append_dashboard: bool = False) -> tuple[np.ndarray, dict]:
    """Keep the crop grid intact. Full-frame previews can append a separate direction strip."""
    k, transform, _ = camera_cal
    optical = transform[:3, :3].T
    h, w = canvas.shape[:2]
    layer = np.zeros((2 * h, 2 * w, 4), np.uint8)
    x0, y0, x1, y1 = box
    labels, occupied = [], []
    meta = dict(world_axes_screen={name: _screen_direction(d[:2], d[2])[1]
                                   for name, d in zip(_WORLD, optical.T)})

    def camera(xyz):
        return (np.asarray(xyz) - transform[:3, 3]) @ optical.T

    def pixel(uv):
        return (uv - [x0, y0] + .5) * scale - .5

    def project(path):
        points = camera(path)
        if np.any(points[:, 2] <= .02):
            return None
        uv = (points @ k[:2].T) / points[:, 2:]
        return pixel(uv) if np.all(np.abs(uv) < 1e5) else None

    def mark(xy, text, color, left=False):
        x, y = xy
        visible = 0 <= x < w and 0 <= y < h
        if visible:
            occupied.append((x - 8, y - 8, x + 8, y + 8))
        if visible or (not append_dashboard and color == _MOVE):
            labels.append((xy, text, color, left))

    def arrow(pixels, color, text, z=0., width=3., *, halo=True):
        if pixels is None:
            return
        _arrow(layer, pixels, color, width, z, halo=halo)
        tip = pixels[-1]
        if abs(z) >= _DEPTH_THRESHOLD:
            text += ' OUT' if z < 0 else ' INTO'
            delta = tip - pixels[0]
            length = math.hypot(*delta)
            if append_dashboard:
                if length < .6:
                    cv2.circle(layer, _xy(tip), 8, _ink(color), -1, cv2.LINE_AA)
            else:
                if length > .5:
                    tip = tip + delta * (9 / length)
                    if color in (_GREEN, _MAGENTA) and np.linalg.norm(tip - center) < 14:
                        normal = np.array([-delta[1], delta[0]]) / length
                        tip += normal * (14 if (tip - center) @ normal >= 0 else -14)
                _marker(layer, tip, color, z)
        mark(tip, text, color, tip[0] < pixels[0, 0])

    movement = None
    if start_world is not None or end_world is not None:
        start, end = _vec3(start_world), _vec3(end_world)
        if start is None or end is None:
            raise RequestRejected('Supply finite world start and end points.')
        delta = end - start
        if (distance := np.linalg.norm(delta)) >= _MIN_MOVE:
            d = optical @ (delta / distance)
            uv, direction = _screen_direction(_jacobian(k, camera(start)) @ d, d[2])
            meta.update(translation_delta_world_m=delta.tolist(), translation_screen_uv=uv,
                        translation_screen_dir=direction, translation_depth_dir=_depth(d[2]),
                        translation_depth_z=float(d[2]))
            movement = project([start, end])
        elif point_world is None:
            return canvas.copy(), dict(rendered=False, reason='below_translation_threshold')

    if point_world is not None or start_world is None:
        point, axis, angle = _vec3(point_world), _axis(axis_world), finite_number(angle_rad)
        if point is None or not angle:
            raise RequestRejected('Supply a finite world pivot point and a finite nonzero angle in radians.')
        radial, kind = _reference(axis, tcp_approach_world)
        tangent = np.sign(angle) * np.cross(axis, radial)
        p, d = camera(point), optical @ tangent
        screen = _jacobian(k, p) @ d
        z = float(d[2])
        req_uv, req_dir = _screen_direction(screen, z)
        opp_uv, opp_dir = _screen_direction(-screen, -z)
        arcs, radius = _projected_arcs(k, p, optical @ radial, d, scale)
        uv = (k @ p)[:2] / p[2] if p[2] > .02 else None
        center = np.floor(pixel(uv) + .5) if uv is not None else None
        in_frame = (uv is not None and x0 <= uv[0] <= x1 and y0 <= uv[1] <= y1
                    and 0 <= center[0] < w and 0 <= center[1] < h)
        pixel_rc = uv[::-1].tolist() if uv is not None and (in_frame or not append_dashboard) else None
        meta.update(in_frame=bool(in_frame), pivot_pixel_rc=pixel_rc,
                    reference_kind=kind, requested_angle_deg=math.degrees(angle), opposite_angle_deg=-math.degrees(angle),
                    requested_tilt_world=tangent.tolist(), opposite_tilt_world=(-tangent).tolist(),
                    requested_screen_uv=req_uv, requested_screen_dir=req_dir,
                    requested_depth_dir=_depth(z), requested_depth_z=z,
                    opposite_screen_uv=opp_uv, opposite_screen_dir=opp_dir,
                    opposite_depth_dir=_depth(-z), opposite_depth_z=-z)

        arrow(project([point - .055 * axis, point + .055 * axis]), _CYAN, '+AXIS', width=2.)
        ref = _vec3(reference_point_world)
        if ref is not None and np.linalg.norm(np.cross(ref - point, axis)) >= .015:
            tcp_path = _tcp_path(ref, point, axis, angle)
    if movement is not None:
        arrow(movement, _MOVE, 'MOVE->', meta['translation_depth_z'], 3.5)
    elif not append_dashboard and 'translation_depth_z' in meta:
        z_move = meta['translation_depth_z']
        suffix = ' OUT' if z_move <= -_DEPTH_THRESHOLD else ' INTO' if z_move >= _DEPTH_THRESHOLD else ''
        mark((w, 18), 'MOVE->' + suffix, _MOVE, left=True)
    if tcp_path is not None and np.linalg.norm(tcp_path - tcp_path[0], axis=1).max() >= _MIN_MOVE:
        # Keep the gold chord visible around a nearly coincident orange swing.
        arrow(project(tcp_path), _ORANGE, 'TCP->', width=1.65 if movement is not None else 2.5,
              halo=movement is None)

    turn = None
    if point_world is not None:
        edge_on = abs((optical @ axis) @ p) < .40 * np.linalg.norm(p)
        if center is not None and np.all(np.abs(center) < 1e6):
            paths = [center + path for path in arcs]
            _separate_arcs(paths, center, z, edge_on, 8)
            arrow(paths[0], _GREEN, '+REQ' if angle > 0 else '-REQ', z)
            arrow(paths[1], _MAGENTA, '-OPP' if angle > 0 else '+OPP', -z)
        if in_frame:
            cv2.circle(layer, _xy(center), 11, _ink(_DARK, .68), -1, cv2.LINE_AA)
            cv2.circle(layer, _xy(center), 8, _ink(_YELLOW), -1, cv2.LINE_AA)
            mark(center, 'P', _YELLOW)
        if append_dashboard:
            turn = arcs, radius, edge_on
        else:
            occupied.append(_compass(layer, arcs, radius, z, edge_on))
            if w >= 220 and h >= 120:
                occupied.append((5, 5, 215, 27))
                _panel(layer, occupied[-1], 9)
                _text(layer, f'REQ {math.degrees(angle):+.1f} deg', (60, 16), _GREEN, .4)
                _text(layer, 'OPP', (130, 16), _MAGENTA, .4)
                _text(layer, '+AXIS', (182, 16), _CYAN, .4)
    if not append_dashboard:
        occupied.append(_world_axes_inset(layer, optical))
    _labels(layer, labels, occupied, meta, large=append_dashboard)
    rgba = cv2.resize(layer, (w, h), interpolation=cv2.INTER_AREA)
    background = canvas.astype(np.uint16) * (255 - rgba[:, :, 3:])
    out = np.minimum(rgba[:, :, :3] + (background + 127) // 255, 255).astype(np.uint8)
    if append_dashboard:
        out = np.vstack((out, _dashboard(w, h, optical, meta, turn)))
    return out, meta


def _preview_arm(episode, manifest, request, result, arms):
    transform = request.get('transform', {})
    best = result.get('best')
    req_arm = request.get('arm')
    arm = (req_arm if req_arm in arms else None) or transform.get('arm') or (best.get('arm') if isinstance(best, dict) else best)
    if arm:
        return arm
    if uid := transform.get('held_uid') or transform.get('uid'):
        ep_twin = getattr(episode, 'twin', None)
        if ep_twin is not None and hasattr(ep_twin, 'cv'):
            with ep_twin.cv:
                rows = dict(getattr(ep_twin, 'rows', {}))
        else:
            rows = dict(getattr(ep_twin, 'rows', {})) if ep_twin is not None else {}
        twin = manifest.get('twin') or {}
        row = rows.get(uid) or twin.get('rows', {}).get(uid) or manifest.get('rows', {}).get(uid)
        if not row:
            row = next((r for r in twin.get('objects', ()) if r.get('uid') == uid), {})
        if row.get('held_by'):
            return row['held_by']
    if plans := result.get('candidates'):
        return plans[0]['arm']
    if 'pose' in request and (reports := result.get('arms')):
        live_arms = getattr(getattr(episode, 'state', None), 'arms', None) or {}
        def rank(name):
            report = reports[name]
            if isinstance(report, list):
                report = report[0] if report else {}
            reachable = bool(report) and bool(report.get('reachable', True))
            holding = False
            if len(reports) > 1:
                holding, _, _ = _arm_holding_object(episode, manifest, name, arms, live_arms)
            position = report.get('predicted_position_error_m', report.get('position_error_m', report.get('error')))
            orientation = report.get('predicted_orientation_error_rad', report.get('orientation_error_rad'))
            return (not (holding and reachable), not reachable, position if position is not None else math.inf,
                    orientation if orientation is not None else math.inf)
        return min(reports, key=rank)
    return next(iter(arms)) if len(arms) == 1 else None


def _default_views(cameras, arm):
    active = f'{arm}_wrist' if arm else None
    others = sorted(name for name in cameras if name.endswith('_wrist') and name != active)
    return [name for name in ['head', active, *others] if name in cameras]


def _validate_overlay_cameras(episode, manifest, overlay_cameras, *, arm=None):
    """Bind calibration and decoded RGB to one exposure before preview side effects."""
    sid = manifest['snapshot_id']
    cameras = manifest.get('cameras') or {}
    selected = {}
    if overlay_cameras is not None:
        if len(overlay_cameras) == 0:
            raise RequestRejected('overlay_cameras must name at least one calibrated camera.')
        if len(overlay_cameras) > 3:
            raise RequestRejected('overlay_cameras accepts at most 3 cameras.')
    raw_seen = set()
    names = _default_views(cameras, arm) if overlay_cameras is None else overlay_cameras
    for name in names:
        if overlay_cameras is not None:
            if name in raw_seen:
                raise RequestRejected(f'Duplicate overlay camera {name!r}.')
            raw_seen.add(name)
            resolved = resolve_press_camera(episode, sid, name)
            if resolved['snapshot_id'] != sid:
                raise RequestRejected('Direction overlays require the preview snapshot.')
            name = resolved['camera']
            if name in selected:
                raise RequestRejected(f'Duplicate overlay camera {name!r}.')
        elif name in selected:
            continue
        cal = _read_calibration(manifest, name)
        if cal is None:
            if overlay_cameras is None:
                continue
            raise RequestRejected(f'{name} requires a calibrated camera in this snapshot.')
        try:
            rgb = np.asarray(_source(episode, cameras[name]))
        except (KeyError, OSError) as exc:
            raise RequestRejected(f'{name} requires readable RGB in this snapshot.') from exc
        selected[name] = cal, rgb
    return selected


def _pose_turn(tcp, pose):
    q0 = Rotation.from_matrix(tcp[:3, :3]).as_quat(scalar_first=True)
    q1 = rpy_to_quaternion(pose[3:])
    if q0 @ q1 < 0:
        q1 = -q1
    rel = quaternion_multiply(q1, q0 * [1, -1, -1, -1])
    sine = np.linalg.norm(rel[1:])
    angle = 2 * math.atan2(sine, rel[0])
    if angle >= math.pi - 1e-3:
        return None, None, 'ambiguous_180_turn'
    if angle < 1e-4:
        return None, None, 'zero_rotation'
    return rel[1:] / sine, angle, None


def _tcp_path(start, pivot, axis, turn):
    steps = _STEPS
    if abs(turn) > math.pi:
        # Include the farthest point even when a full turn ends at the start.
        steps = np.unique(np.append(steps, math.pi / abs(turn)))
    rotation = Rotation.from_rotvec(np.outer(steps * turn, axis))
    return pivot + rotation.apply(start - pivot)


def render_kinematics_direction_overlay(episode, manifest, kinematics_request, kinematics_result, *,
                                        overlay_cameras=None, preloaded=None) -> tuple[dict, list[ImageAttachment]]:
    """Show the requested turn sign and the synthesized TCP step independently of reach."""
    transform = kinematics_request.get('transform', {})
    arms = (manifest.get('state') or {}).get('arms', {})
    live_arms = getattr(getattr(episode, 'state', None), 'arms', {})
    arm = _preview_arm(episode, manifest, kinematics_request, kinematics_result, arms or live_arms)
    tcp = _wrist_matrix(arms.get(arm))
    if tcp is None:
        tcp = _wrist_matrix(live_arms.get(arm))
    start = tcp[:3, 3] if tcp is not None else None
    goal = kinematics_result.get('tcp_pose', kinematics_request.get('pose'))
    end = _vec3(goal[:3]) if goal is not None else None
    axis = angle = path = None
    reason = 'no_rotation_specified'
    if pivot := transform.get('pivot'):
        point = _vec3(pivot['point_world'])
        axis, angle = _axis(pivot['axis_world']), pivot['angle_rad']
        if start is not None:
            raw_turn = kinematics_result.get('turn_rad')
            step = angle if raw_turn is None else raw_turn
            path = _tcp_path(start, point, axis, step)
            end = path[-1]
    elif 'axis_world' in transform:
        point = _vec3(transform['feature_world'])
        a, b = _axis(transform['axis_world']), _axis(transform['target_axis_world'])
        cross, dot = np.cross(a, b), a @ b
        sine = np.linalg.norm(cross)
        if sine < 1e-8:
            if dot < 0:
                return dict(rendered=False, reason='ambiguous_180_turn'), []
            reason = 'zero_rotation'
        else:
            axis, angle = cross / sine, math.atan2(sine, dot)
    elif goal is not None and ('pose' in kinematics_request or (end is not None and _vec3(goal[3:]) is not None)):
        if tcp is None:
            return dict(rendered=False, reason='no_current_tcp_pose'), []
        point = start
        axis, angle, turn_reason = _pose_turn(tcp, goal)
        if 'feature_world' not in transform or turn_reason != 'zero_rotation':
            reason = turn_reason

    if 'target_world' in transform and start is not None and end is None:
        offset = start - _vec3(transform['feature_world'])
        if axis is not None:
            offset = Rotation.from_rotvec(axis * angle).apply(offset)
        end = _vec3(transform['target_world']) + offset

    move = start is not None and end is not None and np.linalg.norm(end - start) >= _MIN_MOVE
    info, spec = {}, {}
    if reason == 'ambiguous_180_turn':
        info.update(rotation_ambiguous_180=True)
        if move:
            info.update(rotation_skipped_reason=reason)
    if axis is not None:
        info.update(point_world=point.tolist(), axis_world=axis.tolist(), requested_angle_deg=math.degrees(angle),
                    opposite_angle_deg=-math.degrees(angle), legend=_legend(angle))
        spec.update(point_world=point, axis_world=axis, angle_rad=angle, tcp_path=path,
                    tcp_approach_world=tcp[:3, 0] if tcp is not None else None)
    if move:
        spec.update(start_world=start, end_world=end)
    if not spec:
        return dict(rendered=False, reason=reason, **info), []
    if start is not None and end is not None:
        info['tcp_trajectory_kind'] = 'pivot_arc' if path is not None else 'linear_tcp_goal'

    if preloaded is None:
        preloaded = _validate_overlay_cameras(episode, manifest, overlay_cameras, arm=arm)
    names = _default_views(preloaded, arm)[:3] if overlay_cameras is None else list(preloaded)
    if not names:
        return dict(rendered=False, reason='no_calibrated_cameras'), []
    views, images = {}, []
    for name in names:
        cal, rgb = preloaded[name]
        h, w = cal[2]
        out, views[name] = draw_direction_overlay_on_canvas(
            rgb, (0, 0, w-1, h-1), (1, 1), cal, append_dashboard=True, **spec)
        buf = BytesIO()
        Image.fromarray(out).save(buf, format="PNG")
        images.append(ImageAttachment(buf.getvalue(), mime_type='image/png', name=f'direction_overlay_{name}'))
    return dict(rendered=True, arm=arm, cameras_rendered=names, image_cameras=[im.name for im in images],
                views=views, dashboard_appended=True,
                pixel_coordinate_note='Bottom direction panel is appended below the native frame; '
                                      'use raw capture_scene RGB for native pixel coordinates.', **info), images


def _twin_rows_snapshot(episode, manifest) -> dict:
    ep_twin = getattr(episode, 'twin', None)
    if ep_twin is not None:
        if hasattr(ep_twin, 'cv'):
            with ep_twin.cv:
                rows = dict(getattr(ep_twin, 'rows', {}) or {})
        else:
            rows = dict(getattr(ep_twin, 'rows', {}) or {})
        if rows:
            return rows
    twin = manifest.get('twin') or {}
    if isinstance(twin.get('rows'), dict) and twin['rows']:
        return dict(twin['rows'])
    if isinstance(manifest.get('rows'), dict) and manifest['rows']:
        return dict(manifest['rows'])
    objs = twin.get('objects')
    if isinstance(objs, list):
        return {r['uid']: r for r in objs if isinstance(r, dict) and r.get('uid')}
    return {}


def _arm_field(arm_state, name, default=None):
    if arm_state is None:
        return default
    if isinstance(arm_state, dict):
        return arm_state.get(name, default)
    return getattr(arm_state, name, default)


def _jaw_physically_holding(episode, arm, arms, live_arms) -> tuple[bool, float]:
    """Return (is_jaw_holding, advisory_below_z_m) purely from measured closed/obstructed gripper jaws."""
    arm_state = (arms or {}).get(arm)
    if arm_state is None:
        arm_state = (live_arms or {}).get(arm)
    cmd = _arm_field(arm_state, 'gripper_command')
    meta = _arm_field(arm_state, 'metadata')
    meta = meta if isinstance(meta, dict) else {}
    gap = meta.get('gripper_opening_m')
    min_gap = meta.get('min_opening_m')
    if min_gap is None:
        env_meta = getattr(getattr(getattr(episode, 'description', None), 'environment', None), 'metadata', None)
        env_meta = env_meta if isinstance(env_meta, dict) else {}
        models = env_meta.get('gripper_opening_models')
        model = models.get(arm) if isinstance(models, dict) else None
        min_gap = model.get('min_opening_m', 0.001) if isinstance(model, dict) else 0.001
    if (isinstance(cmd, (int, float)) and not isinstance(cmd, bool) and math.isfinite(cmd) and cmd <= 0.05
            and isinstance(gap, (int, float)) and not isinstance(gap, bool) and math.isfinite(gap)
            and isinstance(min_gap, (int, float)) and not isinstance(min_gap, bool) and math.isfinite(min_gap)
            and float(gap) > float(min_gap) + 0.005):
        return True, (0.055 if float(gap) > float(min_gap) + 0.015 else 0.0)
    return False, 0.0


def _trusted_row_geom(row) -> bool:
    """True when a Twin row has credible pose, quality, tracking, identity, and admission."""
    if not isinstance(row, dict):
        return False
    adm = row.get('admission')
    return (
        row.get('pose_valid') is not False
        and row.get('quality') != 'rejected'
        and row.get('tracking') not in ('uncertain', 'lost', 'historical', 'merged')
        and row.get('identity_state') != 'unresolved'
        and not row.get('missing')
        and not row.get('merged_into')
        and not (isinstance(adm, dict) and adm.get('state') == 'rejected')
    )


def _arm_holding_details(episode, manifest, arm, arms, live_arms, rows=None, tcp_pos=None):
    """Return (is_holding, extra_xy_m, extra_below_z_m, extra_above_z_m, jaw_holding, held_boxes, bound_uids)."""
    if not arm:
        return False, 0.0, 0.0, 0.0, False, [], set()
    rows = _twin_rows_snapshot(episode, manifest) if rows is None else rows
    jaw_holding, jaw_below_z = _jaw_physically_holding(episode, arm, arms, live_arms)
    holding, extra_xy, extra_below_z, extra_above_z = jaw_holding, 0.0, 0.0, 0.0
    held_boxes = []
    bound_uids: set[str] = set()
    for uid_key, row in rows.items():
        if not isinstance(row, dict):
            continue
        if row.get('tracking') in ('lost', 'historical', 'merged') or row.get('missing'):
            continue
        # Reject rows owned by another arm BEFORE checking candidate/confirmed bindings.
        if row.get('held_by') not in (None, arm):
            continue
        att = row.get('attachment')
        att_arm = att.get('arm') if isinstance(att, dict) else None
        att_state = att.get('state') if isinstance(att, dict) else None
        cc = att.get('contact_conflict') if isinstance(att, dict) else None
        if cc:
            continue
        if att_arm not in (None, arm) and att_state in ('confirmed', 'candidate', 'suspect'):
            continue
        confirmed_bound = row.get('held_by') == arm or (att_arm == arm and att_state == 'confirmed')
        cand_bound = (
            att_arm == arm and att_state in ('candidate', 'suspect')
            and (jaw_holding or bool(att.get('contact_observed') or att.get('thin_contact_observed')))
        )
        if not (confirmed_bound or cand_bound):
            continue
        trusted_held_geom = _trusted_row_geom(row)
        box = _row_obb(row, min_height_m=0.0, strict_quat=True) if trusted_held_geom else None
        if box is not None and tcp_pos is not None:
            xyz_h, rot_h, sz_h, he_h = box
            # Exact local-OBB surface distance: rejects distant elongated barriers while admitting arbitrarily long grasped bars!
            loc_tcp = rot_h.T @ (tcp_pos - xyz_h)
            excess = np.maximum(np.abs(loc_tcp) - 0.5 * sz_h, 0.0)
            if float(np.linalg.norm(excess)) <= 0.10 + 1e-9:
                holding = True
                bound_uids.add(str(row.get('uid') or uid_key))
                held_boxes.append((xyz_h, rot_h, sz_h, he_h))
                extra_xy = max(extra_xy, max(
                    abs(float(tcp_pos[0] - xyz_h[0])) + float(he_h[0]),
                    abs(float(tcp_pos[1] - xyz_h[1])) + float(he_h[1]),
                ))
                extra_below_z = max(extra_below_z, max(0.0, float(tcp_pos[2] - (xyz_h[2] - he_h[2]))))
                extra_above_z = max(extra_above_z, max(0.0, float((xyz_h[2] + he_h[2]) - tcp_pos[2])))
                continue
        if confirmed_bound:
            holding = True
            # Never suppress obstacles via untrusted geometry; only add to bound_uids when geometry is trusted and tcp_pos unavailable.
            if trusted_held_geom and box is not None and tcp_pos is None:
                bound_uids.add(str(row.get('uid') or uid_key))
        elif tcp_pos is None:
            holding = True
        if confirmed_bound or tcp_pos is None:
            sz = _vec3(row.get('size_m'))
            if sz is not None and bool(np.all(sz > 0.0)):
                extra_xy = max(extra_xy, min(0.05, 0.40 * float(max(sz[0], sz[1]))))
                extra_below_z = max(extra_below_z, min(0.14, 0.70 * float(sz[2])))
    # Apply the blind jaw-only height placeholder only when no Twin held geometry gave a real extent.
    if jaw_holding and not held_boxes and extra_below_z <= 0.0:
        extra_below_z = jaw_below_z
    return holding, extra_xy, extra_below_z, extra_above_z, jaw_holding, held_boxes, bound_uids


def _arm_holding_object(episode, manifest, arm, arms, live_arms, rows=None) -> tuple[bool, float, float]:
    """Return (is_holding, extra_xy_margin_m, extra_below_z_m) for the active arm."""
    holding, extra_xy, extra_below_z, _, _, _, _ = _arm_holding_details(episode, manifest, arm, arms, live_arms, rows=rows)
    return holding, extra_xy, extra_below_z


def _row_obb(row, *, min_height_m: float = 0.0, strict_quat: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Return (xyz, rot_3x3, local_size_m, world_aabb_half_extents) for a valid positive-size row."""
    xyz = _vec3(row.get('xyz_m'))
    sz = _vec3(row.get('size_m'))
    if xyz is None or sz is None or not bool(np.all(sz > 0.0)):
        return None
    rot = np.eye(3, dtype=float)
    he = 0.5 * sz
    valid_q = False
    q = row.get('quaternion_wxyz')
    if q is not None:
        try:
            q_raw = np.asarray(q)
            if q_raw.ndim == 1 and q_raw.shape == (4,) and q_raw.dtype != bool:
                if not any(isinstance(x, (bool, np.bool_)) for x in q_raw.tolist()):
                    qf = np.asarray(q_raw, dtype=float)
                    if np.isfinite(qf).all() and float(np.linalg.norm(qf)) > 1e-6:
                        rot = Rotation.from_quat([qf[1], qf[2], qf[3], qf[0]]).as_matrix()
                        he = 0.5 * (np.abs(rot) @ sz)
                        valid_q = True
        except (TypeError, ValueError, OverflowError):
            pass
    if strict_quat and not valid_q:
        return None
    if min_height_m > 0.0 and 2.0 * float(he[2]) < min_height_m:
        return None
    return xyz, rot, sz, he


def _box_world_half_extents(row) -> tuple[np.ndarray, np.ndarray] | None:
    obb = _row_obb(row, min_height_m=0.025)
    return (obb[0], obb[3]) if obb is not None else None


def _select_preview_arm_for_request(episode, manifest, kinematics_request, kinematics_result, arms, live_arms, rows=None):
    avail = arms or live_arms or {}
    if 'pose' in kinematics_request or 'transform' in kinematics_request:
        return _preview_arm(episode, manifest, kinematics_request, kinematics_result, avail)
    if 'poses' in kinematics_request:
        if kinematics_request.get('arm'):
            return kinematics_request['arm']
        reports = kinematics_result.get('arms') if isinstance(kinematics_result, dict) else None
        if isinstance(reports, dict) and reports:
            def _score(name):
                rep = reports[name]
                items = rep if isinstance(rep, list) else [rep]
                reachable = sum(1 for item in items if isinstance(item, dict) and item.get('reachable'))
                holding, _, _ = _arm_holding_object(episode, manifest, name, arms, live_arms, rows)
                return (not (holding and reachable > 0), -reachable, not holding, name)
            return min(reports, key=_score)
        return next(iter(avail)) if len(avail) == 1 else None
    return None


def transit_obstacle_warning(episode, manifest, kinematics_request, kinematics_result) -> dict | None:
    """Advisory sweep check against non-held Twin objects along the interior corridor of a pose/poses/transform preview."""
    from twin_rua.services.twin.validation import object_kind
    if not isinstance(kinematics_request, dict):
        return None
    if not ({'pose', 'poses', 'transform'} & kinematics_request.keys()):
        return None
    state_dict = manifest.get('state') if isinstance(manifest, dict) else None
    arms = (state_dict.get('arms') if isinstance(state_dict, dict) else None) or {}
    live_arms = getattr(getattr(episode, 'state', None), 'arms', None) or {}
    if not isinstance(arms, dict):
        arms = {}
    if not isinstance(live_arms, dict):
        live_arms = {}
    rows = _twin_rows_snapshot(episode, manifest)
    if not rows:
        return None
    arm = _select_preview_arm_for_request(episode, manifest, kinematics_request, kinematics_result, arms, live_arms, rows)
    if not arm:
        return None
    tcp = _wrist_matrix(arms.get(arm))
    if tcp is None:
        tcp = _wrist_matrix(live_arms.get(arm))
    if tcp is None:
        return None
    p0 = tcp[:3, 3]

    # Collect sweep point arrays: [(pose_idx_or_None, target_end_vec3, interior_pts_Nx3, is_pivot_arc, target_rot_3x3_or_None)]

    def _pose_rot(pose_seq):
        if isinstance(pose_seq, (list, tuple, np.ndarray)) and len(pose_seq) >= 6:
            try:
                rpy = [float(pose_seq[3]), float(pose_seq[4]), float(pose_seq[5])]
                if all(math.isfinite(a) for a in rpy):
                    q = rpy_to_quaternion(rpy)  # canonical fixed-axis XYZ: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)
                    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
            except (TypeError, ValueError):
                pass
        return None

    is_holding, held_xy, held_below_z, held_above_z, jaw_holding, held_boxes, bound_uids = _arm_holding_details(
        episode, manifest, arm, arms, live_arms, rows=rows, tcp_pos=p0)

    obstacles = []
    jaw_matched_boxes = []
    for uid, row in rows.items():
        if not isinstance(row, dict):
            continue
        row_uid = str(row.get('uid') or uid)
        if (row_uid in bound_uids
                or row.get('merged_into')
                or row.get('tracking') in ('lost', 'historical', 'merged') or row.get('missing')
                or row.get('pose_valid') is False):
            continue
        att = row.get('attachment')
        adm = row.get('admission')
        if (row.get('quality') == 'rejected'
                or (row.get('quality') == 'coarse'
                    and (row.get('tracking') == 'uncertain' or row.get('identity_state') == 'unresolved'))
                or (isinstance(adm, dict) and adm.get('state') == 'rejected')):
            continue
        label = str(row.get('label') or '')
        if object_kind(label) == 'robot':
            continue
        # H7-2: Obtain OBB with zero min height BEFORE payload identification so thin jaw-held plates are matched!
        obb = _row_obb(row, min_height_m=0.0)
        if obb is None:
            continue
        xyz_b, rot_b, sz_b, he_b = obb
        # H7-1: Shared ownership, conflict, AND geometry-trust check before BOTH duplicate-suppression branches!
        other_arm_or_conflict = (
            (row.get('held_by') not in (None, arm))
            or (isinstance(att, dict) and (
                (att.get('arm') not in (None, arm) and att.get('state') in ('confirmed', 'candidate', 'suspect'))
                or bool(att.get('contact_conflict'))
            ))
        )
        # H9-2: Exclude hollow / open-top / cavity / rim_only containers before BOTH geometry-only suppression branches!
        trusted_match = (
            not other_arm_or_conflict
            and not (row.get('hollow') or row.get('open_top') or row.get('cavity') or row.get('rim_only'))
            and _trusted_row_geom(row)
            and _row_obb(row, min_height_m=0.0, strict_quat=True) is not None
        )
        # Suppress unlinked duplicate UIDs ONLY with positive oriented same-object evidence:
        # (a) mutual strict-interior local-OBB center containment + symmetric sorted-3D-size match (ratio <= 1.6x)
        #     + center distance within min(100mm, max(45mm, 25% of shorter major length)) against a trusted held OBB, OR
        # (b) when jaws are physically holding with no bound Twin row yet, TCP lies strictly inside the actual
        #     shape interior (fit.py:vertices() for axial/cylinder/frustum/tapered, 3D ellipsoid, or 2mm-inset box)
        #     of a trusted, unowned, conflict-free, compact jaw-graspable object within 35mm of its center.
        if trusted_match and held_boxes:
            dup_of_held = False
            sb = np.sort(sz_b)
            for xyz_h, rot_h, sz_h, _ in held_boxes:
                sh = np.sort(sz_h)
                max_sep = min(0.10, max(0.045, 0.25 * min(float(np.max(sz_b)), float(np.max(sz_h)))))
                if (float(np.linalg.norm(xyz_b - xyz_h)) <= max_sep + 1e-9
                        and bool(np.all(np.maximum(sb / sh, sh / sb) <= 1.6 + 1e-9))
                        and bool(np.all(np.abs(rot_h.T @ (xyz_b - xyz_h)) < 0.5 * sz_h - 1e-6))
                        and bool(np.all(np.abs(rot_b.T @ (xyz_h - xyz_b)) < 0.5 * sz_b - 1e-6))):
                    dup_of_held = True
                    break
            if dup_of_held:
                continue
        elif trusted_match and jaw_holding:
            if (float(min(sz_b[0], sz_b[1])) <= 0.095
                    and float(max(sz_b[0], sz_b[1])) <= 0.11
                    and float(sz_b[2]) <= 0.25
                    and float(np.linalg.norm(p0 - xyz_b)) <= 0.035 + 1e-9):
                loc = rot_b.T @ (p0 - xyz_b)
                fam_b = row.get('family')
                # M8-2: Thickness-aware strict interior inset (handles very thin 2-6mm plates while still rejecting touching faces).
                inset_vec = np.minimum(0.002, 0.25 * sz_b)
                if fam_b in ('cylinder', 'axial', 'frustum', 'tapered'):
                    hz = 0.5 * float(sz_b[2])
                    hz_in = float(inset_vec[2])
                    if hz > hz_in and abs(float(loc[2])) < hz - hz_in:
                        z_norm = float(loc[2]) / hz  # [-1, +1]
                        if fam_b == 'tapered':
                            r_scale = 1.0 if z_norm <= 0.0 else 1.0 - (2.0 / 3.0) * z_norm
                        elif fam_b == 'frustum':
                            r_scale = 0.66 + 0.34 * 0.5 * (z_norm + 1.0)
                        else:
                            r_scale = 1.0
                        rx = 0.5 * float(sz_b[0]) * r_scale
                        ry = 0.5 * float(sz_b[1]) * r_scale
                        inside_shape = (
                            rx > 1e-4 and ry > 1e-4
                            and (float(loc[0]) / rx) ** 2 + (float(loc[1]) / ry) ** 2 < 1.0 - 1e-2
                        )
                    else:
                        inside_shape = False
                elif fam_b == 'ellipsoid':
                    rx, ry, hz = 0.5 * float(sz_b[0]), 0.5 * float(sz_b[1]), 0.5 * float(sz_b[2])
                    inside_shape = (
                        rx > 1e-4 and ry > 1e-4 and hz > 1e-4
                        and (float(loc[0]) / rx) ** 2 + (float(loc[1]) / ry) ** 2 + (float(loc[2]) / hz) ** 2 < 1.0 - 1e-2
                    )
                elif fam_b in (None, '', 'box'):
                    inside_shape = bool(np.all(np.abs(loc) < 0.5 * sz_b - inset_vec))
                else:
                    inside_shape = False
                if inside_shape:
                    # H6-3: Incorporate credible jaw-only payload geometry into carried clearance envelope.
                    jaw_matched_boxes.append((xyz_b, rot_b, sz_b, he_b))
                    continue
        if 2.0 * float(he_b[2]) < 0.025:
            continue
        obstacles.append((row_uid, label, xyz_b, he_b))
    if not obstacles:
        return None

    all_payload_boxes = list(held_boxes) + jaw_matched_boxes
    for xyz_m, _, _, he_m in jaw_matched_boxes:
        held_xy = max(held_xy, max(
            abs(float(p0[0] - xyz_m[0])) + float(he_m[0]),
            abs(float(p0[1] - xyz_m[1])) + float(he_m[1]),
        ))
        held_below_z = max(held_below_z, max(0.0, float(p0[2] - (xyz_m[2] - he_m[2]))))
        held_above_z = max(held_above_z, max(0.0, float((xyz_m[2] + he_m[2]) - p0[2])))

    payload_max_radius = max(
        (float(np.linalg.norm(xyz_h - p0) + 0.5 * np.linalg.norm(sz_h)) for xyz_h, _, sz_h, _ in all_payload_boxes),
        default=0.0,
    )

    def _rot_payload_span(rot_end) -> float:
        if rot_end is None or payload_max_radius <= 0.0:
            return 0.0
        ang = float(np.linalg.norm(Rotation.from_matrix(rot_end @ tcp[:3, :3].T).as_rotvec()))
        return 2.0 * payload_max_radius * math.sin(min(math.pi, ang) / 2.0)

    def _dense_segment_pts(p_end: np.ndarray, *, interior_only: bool) -> np.ndarray:
        d3 = float(np.linalg.norm(p_end - p0))
        if interior_only:
            n_s = max(15, int(math.ceil(d3 / 0.015)))
            t_grid = np.linspace(0.15, 0.82, n_s)
        else:
            n_s = max(15, int(math.ceil(d3 / 0.015))) + 1
            t_grid = np.linspace(0.0, 1.0, n_s)
        return (1.0 - t_grid)[:, None] * p0 + t_grid[:, None] * p_end

    sweeps = []
    transform = kinematics_request.get('transform') if isinstance(kinematics_request.get('transform'), dict) else {}
    pivot = transform.get('pivot') if isinstance(transform.get('pivot'), dict) else None
    if pivot is not None:
        pt = _vec3(pivot.get('point_world'))
        ax = _vec3(pivot.get('axis_world'))
        ang = pivot.get('angle_rad')
        raw_turn = kinematics_result.get('turn_rad') if isinstance(kinematics_result, dict) else None
        step_ang = raw_turn if isinstance(raw_turn, (int, float)) and not isinstance(raw_turn, bool) and math.isfinite(raw_turn) else ang
        if (pt is not None and ax is not None and (ax_n := math.hypot(*ax)) > 1e-12
                and isinstance(step_ang, (int, float)) and not isinstance(step_ang, bool) and math.isfinite(step_ang)
                and abs(float(step_ang)) > 1e-4):
            ax_u = ax / ax_n
            arc = _tcp_path(p0, pt, ax_u, float(step_ang))
            arc_span = float(np.max(np.linalg.norm(arc[:, :2] - p0[:2], axis=1)))
            rot_end = Rotation.from_rotvec(ax_u * float(step_ang)).as_matrix() @ tcp[:3, :3]
            rot_span = _rot_payload_span(rot_end)
            # H9-1 & H9-3: Evaluate rotational/combined payload qualification first and preserve full path when qualified.
            if rot_span >= 0.08 or (rot_span > 1e-4 and arc_span + rot_span >= 0.08):
                sweeps.append((None, arc[-1], arc, True, rot_end))
            elif arc_span >= 0.08:
                sweeps.append((None, arc[-1], arc[4:-4], True, rot_end))
    elif 'poses' in kinematics_request and isinstance(kinematics_request['poses'], list):
        # 1-based index matches reach.py `input_index` and `best_feasible_index` (enumerate(targets, 1)).
        for i, p in enumerate(kinematics_request['poses'], 1):
            if isinstance(p, (list, tuple, np.ndarray)) and len(p) >= 3:
                v = _vec3(p[:3])
                rot_end = _pose_rot(p)
                if v is not None:
                    horiz = math.hypot(float(v[0] - p0[0]), float(v[1] - p0[1]))
                    rot_span = _rot_payload_span(rot_end)
                    if rot_span >= 0.08 or (rot_span >= 0.015 and horiz + rot_span >= 0.08):
                        sweeps.append((i, v, _dense_segment_pts(v, interior_only=False), True, rot_end))
                    elif horiz >= 0.08:
                        sweeps.append((i, v, _dense_segment_pts(v, interior_only=True), False, rot_end))
    else:
        goal = (kinematics_result.get('tcp_pose') if isinstance(kinematics_result, dict) else None)
        if goal is None:
            goal = kinematics_request.get('pose')
        if isinstance(goal, (list, tuple, np.ndarray)) and len(goal) >= 3:
            v = _vec3(goal[:3])
            rot_end = _pose_rot(goal)
            if v is not None:
                horiz = math.hypot(float(v[0] - p0[0]), float(v[1] - p0[1]))
                rot_span = _rot_payload_span(rot_end)
                if rot_span >= 0.08 or (rot_span >= 0.015 and horiz + rot_span >= 0.08):
                    sweeps.append((None, v, _dense_segment_pts(v, interior_only=False), True, rot_end))
                elif horiz >= 0.08:
                    sweeps.append((None, v, _dense_segment_pts(v, interior_only=True), False, rot_end))
    if not sweeps:
        return None

    base_margin_xy = 0.028 + held_xy
    base_margin_below_z = 0.025 + held_below_z
    base_margin_above_z = 0.020 + held_above_z

    def _sweep_margins(rot_end):
        m_xy, m_bel, m_abv = base_margin_xy, base_margin_below_z, base_margin_above_z
        if rot_end is None or not all_payload_boxes:
            return m_xy, m_bel, m_abv
        r0 = tcp[:3, :3]
        d_rot = Rotation.from_matrix(rot_end @ r0.T)
        rv = d_rot.as_rotvec()
        ang = float(np.linalg.norm(rv))
        # H8-2 & M8-1: Apply adaptive rotational sampling + sagitta padding for EVERY nonzero rotation,
        #              starting at step_k=0 so both endpoints of the first sub-interval are conservatively bounded!
        if ang <= 1e-6:
            return m_xy, m_bel, m_abv
        n_steps = max(4, int(math.ceil(ang / (math.pi / 18.0))))
        dtheta = ang / n_steps
        sagitta_factor = 1.0 - math.cos(0.5 * dtheta)
        for step_k in range(0, n_steps + 1):
            frac = step_k / n_steps
            dr_f = Rotation.from_rotvec(rv * frac).as_matrix()
            for xyz_h, rot_h, sz_h, _ in all_payload_boxes:
                rel_f = dr_f @ (xyz_h - p0)
                he_f = 0.5 * (np.abs(dr_f @ rot_h) @ sz_h)
                r_box = float(np.linalg.norm(rel_f) + 0.5 * np.linalg.norm(sz_h))
                pad = r_box * sagitta_factor
                m_xy = max(m_xy, 0.028 + max(abs(float(rel_f[0])) + float(he_f[0]), abs(float(rel_f[1])) + float(he_f[1])) + pad)
                m_bel = max(m_bel, 0.025 + max(0.0, float(-(rel_f[2] - he_f[2]))) + pad)
                m_abv = max(m_abv, 0.020 + max(0.0, float(rel_f[2] + he_f[2])) + pad)
        return m_xy, m_bel, m_abv

    hits: dict[str, tuple[str, float]] = {}
    uid_indices: dict[str, set[int]] = {}
    any_pivot = False
    result = kinematics_result if isinstance(kinematics_result, dict) else {}
    best = result.get("best_feasible_index")
    best_idx = best.get(arm) if isinstance(best, dict) else None
    arm_report = result["arms"].get(arm) if isinstance(result.get("arms"), dict) else None
    direct_ok = not isinstance(arm_report, dict) or arm_report.get("reachable") is not False
    table = getattr(getattr(episode, "twin", None), "table_support_z_m", None)
    transit_z = None
    max_margin_below_z = base_margin_below_z
    for idx, p1, pts, is_pivot, rot_end in sweeps:
        margin_xy, margin_below_z, margin_above_z = _sweep_margins(rot_end)
        horiz = math.hypot(float(p1[0] - p0[0]), float(p1[1] - p0[1]))
        selected = direct_ok if idx is None else (type(best_idx) is int and idx == best_idx)
        transit = (selected and not is_pivot and not transform
                   and kinematics_request.get("profile") not in ("precision", "approach")
                   and (table is None or min(p0[2], p1[2]) > table + margin_below_z)
                   and abs(float(p1[2] - p0[2])) <= .025)
        route_top = None
        for uid, label, xyz, he in obstacles:
            top_z = float(xyz[2] + he[2])
            bot_z = float(xyz[2] - he[2])
            dist_p1_xy = max(abs(float(p1[0] - xyz[0])) - float(he[0]), abs(float(p1[1] - xyz[1])) - float(he[1]))
            # A route starting or ending at material may intentionally make contact.
            if transit and any(np.all(np.abs(p[:2] - xyz[:2]) <= he[:2] + margin_xy)
                               and bot_z - margin_above_z <= p[2] <= top_z + margin_below_z
                               for p in (p0, p1)):
                transit = False
            if not is_pivot and not is_holding and horiz < 0.14 and dist_p1_xy <= 0.04:
                continue
            in_x = np.abs(pts[:, 0] - xyz[0]) <= float(he[0]) + margin_xy
            in_y = np.abs(pts[:, 1] - xyz[1]) <= float(he[1]) + margin_xy
            in_z = (pts[:, 2] >= bot_z - margin_above_z) & (pts[:, 2] <= top_z + margin_below_z)
            if bool(np.any(in_x & in_y & in_z)):
                route_top = top_z if route_top is None else max(route_top, top_z)
                prev = hits.get(uid)
                if prev is None or top_z > prev[1]:
                    hits[uid] = (label, top_z)
                max_margin_below_z = max(max_margin_below_z, margin_below_z)
                if idx is not None:
                    uid_indices.setdefault(uid, set()).add(idx)
                if is_pivot:
                    any_pivot = True
        if transit and route_top is not None:
            transit_z = route_top + margin_below_z + .055
    if not hits:
        return None

    ordered = sorted(hits.items(), key=lambda kv: (-kv[1][1], kv[0]))[:3]
    max_top_z = max(tz for _, (_, tz) in ordered)
    rec_z = round(transit_z if transit_z is not None else max_top_z + max_margin_below_z + 0.055, 4)
    uid_list = ", ".join(u for u, _ in ordered)
    kind = "Pivot arc" if any_pivot else "Direct path"
    note = (f"{kind} for {arm} arm has possible envelope overlap (broad-phase advisory) "
            f"with {uid_list} (max top_z={max_top_z:.3f} m).")
    if transit_z is not None:
        note += f" Lift vertically to z>={rec_z:.3f} m before translating laterally, then descend."
    warning = {
        "arm": arm,
        "obstacles": [{"uid": u, "label": lbl, "top_z_m": round(tz, 4)} for u, (lbl, tz) in ordered],
        "recommended_transit_z_m": rec_z,
        "note": note,
    }
    if 'poses' in kinematics_request:
        affected = sorted({i for indices in uid_indices.values() for i in indices})
        warning["affected_pose_indices"] = affected
        warning["index_base"] = 1
        warning["note"] += f" Affects 1-based poses input_index {affected}."
        if isinstance(best_idx, int) and not isinstance(best_idx, bool):
            warning["best_feasible_affected"] = best_idx in affected
            if best_idx in affected:
                warning["note"] += f" best_feasible_index={best_idx} IS affected."
    return warning


def auto_overlay_plan(episode, manifest, kinematics_request, kinematics_result, *,
                      transit_warning=None) -> tuple[str | None, list[str], str | None]:
    """Decide whether to auto-attach a lean <=2-camera direction overlay for high-risk turns or obstacle sweeps."""
    if not isinstance(kinematics_request, dict):
        return None, [], None
    modes = kinematics_request.keys() & {'pose', 'transform', 'poses', 'waypoints', 'uid', 'transfer', 'push', 'look_at'}
    if modes not in ({'pose'}, {'transform'}):
        return None, [], None
    if getattr(episode, 'artifact_mirror', None) is None:
        return None, [], None

    state_dict = manifest.get('state') if isinstance(manifest, dict) else None
    arms = (state_dict.get('arms') if isinstance(state_dict, dict) else None) or {}
    live_arms = getattr(getattr(episode, 'state', None), 'arms', None) or {}
    if not isinstance(arms, dict):
        arms = {}
    if not isinstance(live_arms, dict):
        live_arms = {}
    arm = _preview_arm(episode, manifest, kinematics_request, kinematics_result, arms or live_arms)
    reason = None
    transform = kinematics_request.get('transform') if isinstance(kinematics_request.get('transform'), dict) else {}

    pivot = transform.get('pivot')
    if isinstance(pivot, dict):
        ang = pivot.get('angle_rad')
        if isinstance(ang, (int, float)) and not isinstance(ang, bool) and math.isfinite(ang) and abs(float(ang)) >= math.radians(10.0):
            reason = 'pivot_turn'
    elif 'axis_world' in transform and 'target_axis_world' in transform:
        a, b = _vec3(transform.get('axis_world')), _vec3(transform.get('target_axis_world'))
        if a is not None and b is not None:
            na, nb = math.hypot(*a), math.hypot(*b)
            if na > 1e-12 and nb > 1e-12:
                au, bu = a / na, b / nb
                ang = math.atan2(float(np.linalg.norm(np.cross(au, bu))), float(au @ bu))
                if math.radians(15.0) <= ang < math.pi - 1e-3:
                    reason = 'axis_turn'

    if reason is None and arm:
        is_holding, _, _ = _arm_holding_object(episode, manifest, arm, arms, live_arms)
        if is_holding:
            tcp = _wrist_matrix(arms.get(arm))
            if tcp is None:
                tcp = _wrist_matrix(live_arms.get(arm))
            goal = (kinematics_result.get('tcp_pose') if isinstance(kinematics_result, dict) else None)
            if goal is None:
                goal = kinematics_request.get('pose')
            if (tcp is not None and isinstance(goal, (list, tuple, np.ndarray)) and len(goal) == 6
                    and _vec3(goal[:3]) is not None and _vec3(goal[3:]) is not None):
                axis, angle, _ = _pose_turn(tcp, goal)
                if axis is not None and angle is not None and abs(float(angle)) >= math.radians(25.0):
                    # Routine pure vertical-Z yaw (< 120 deg) does not need 2 full-frame overlay images;
                    # auto-attach only on off-axis tilt (horizontal axis component >= sin(25 deg)) or large >= 120 deg turns.
                    horiz_axis = math.hypot(float(axis[0]), float(axis[1]))
                    if abs(float(angle)) >= math.radians(120.0) or horiz_axis >= math.sin(math.radians(25.0)):
                        reason = 'held_rotation'

    if reason is None and transit_warning is not None:
        reason = 'transit_obstacle'

    if reason is None:
        return None, [], arm

    cameras = manifest.get('cameras') if isinstance(manifest, dict) else None
    cameras = cameras if isinstance(cameras, dict) else {}
    cal_cams = [name for name in _default_views(cameras, arm) if _read_calibration(manifest, name) is not None][:2]
    if not cal_cams:
        return None, [], arm
    return reason, cal_cams, arm
