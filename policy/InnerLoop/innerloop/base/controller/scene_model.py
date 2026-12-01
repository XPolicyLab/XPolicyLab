"""Obstacles the planner registered from its own measurements, and the robot's clearance from them.

Nothing here comes from the simulator. An obstacle is a box, or an upright cylinder, with a name, a centre, full
extents and a yaw about the vertical, as the planner measured it in the images. A held thing is a box fixed in
the hand's frame (tool axis, jaw axis, their cross product), declared by the planner when it has grasped it.
The motion layer keeps the arm's collision spheres and the held thing away from every obstacle a move does not
name in ``touch``; the planner keeps the list true. Naming a thing in ``touch`` lets the fingers and the held
thing touch or enter it. The rest of the arm (hand body, wrist camera, forearm) may then be above the thing or
inside its outline, as it is when the fingers reach into a box, but still may not come at it from the side: in
the first episodes a whole box named in ``touch`` let the wrist sweep its flap and push the box away, twice.
"""
from __future__ import annotations

import math

import numpy as np

ARMS = ('left', 'right')
MAX_OBSTACLES = 40
MAX_NAME = 40
#: The clearance a move keeps from a registered obstacle (m), and how much closer than its start a move may come
#: when the arm already stands inside that margin (it has just released the thing, or holds its neighbour).
SCENE_CLEARANCE_M = .003
SCENE_ESCAPE_SLACK_M = .0005
SHAPES = ('box', 'cylinder')


class SceneError(ValueError):
    pass


def _number(value, low, high, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise SceneError(f'{name}: a finite number in [{low}, {high}] is required')
    return float(value)


def _triple(value, low, high, name):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise SceneError(f'{name}: three numbers are required')
    return [_number(v, low, high, name) for v in value]


def _name(value, where):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= MAX_NAME:
        raise SceneError(f'{where}: a name of 1 to {MAX_NAME} characters is required')
    return value.strip()


def obstacle(name, center, size, yaw_deg=0., shape='box') -> dict:
    """One obstacle, checked: a box (``size`` = full extents along its own x, y and the vertical) or an upright
    cylinder (``size`` = [diameter, diameter, height]); ``center`` is the middle of its volume, world metres."""
    if shape not in SHAPES:
        raise SceneError(f'shape: one of {", ".join(SHAPES)}')
    return {'name': _name(name, 'obstacle'), 'center': _triple(center, -2., 2.5, 'center'),
            'size': _triple(size, .002, 1.5, 'size'), 'yaw_deg': _number(yaw_deg, -360., 360., 'yaw_deg'),
            'shape': shape}


def held(size, offset=(0., 0., 0.), name=None) -> dict:
    """The thing in a hand: a box in the hand's frame. ``size`` = full extents along (tool axis, jaw axis, their
    cross product), ``offset`` = its centre from the grasp point in the same axes (metres)."""
    return {'name': None if name is None else _name(name, 'held thing'),
            'size': _triple(size, .002, 1., 'held size'), 'offset': _triple(offset, -1., 1., 'held offset')}


def validate_scene(scene) -> dict:
    """``{'obstacles': [...], 'held': {'left': ..., 'right': ...}}``, checked and normalized. None gives the empty scene."""
    if scene is None:
        return {'obstacles': [], 'held': {a: None for a in ARMS}}
    if not isinstance(scene, dict) or set(scene) - {'obstacles', 'held'}:
        raise SceneError('scene: an object with obstacles and held is required')
    items = scene.get('obstacles') or []
    if not isinstance(items, list) or len(items) > MAX_OBSTACLES:
        raise SceneError(f'scene.obstacles: a list of at most {MAX_OBSTACLES} obstacles is required')
    out, seen = [], set()
    for item in items:
        if not isinstance(item, dict) or set(item) - {'name', 'center', 'size', 'yaw_deg', 'shape'}:
            raise SceneError('scene.obstacles: each obstacle has name, center, size and optionally yaw_deg and shape')
        entry = obstacle(item.get('name'), item.get('center'), item.get('size'), item.get('yaw_deg', 0.),
                         item.get('shape', 'box'))
        if entry['name'] in seen:
            raise SceneError(f'scene.obstacles: the name {entry["name"]!r} is used twice')
        seen.add(entry['name'])
        out.append(entry)
    holds = scene.get('held') or {}
    if not isinstance(holds, dict) or set(holds) - set(ARMS):
        raise SceneError('scene.held: an object with left and right is required')
    kept = {}
    for arm in ARMS:
        item = holds.get(arm)
        if item is None:
            kept[arm] = None
            continue
        if not isinstance(item, dict) or set(item) - {'name', 'size', 'offset'}:
            raise SceneError(f'scene.held.{arm}: size, and optionally offset and name')
        kept[arm] = held(item.get('size'), item.get('offset', (0., 0., 0.)), item.get('name'))
    return {'obstacles': out, 'held': kept}


def distances(points, radii, item) -> np.ndarray:
    """Signed distance of each sphere (centre ``points``, ``radii``) from one obstacle: negative inside it."""
    points = np.asarray(points, float).reshape(-1, 3)
    radii = np.broadcast_to(np.asarray(radii, float), (len(points),))
    yaw = math.radians(item['yaw_deg'])
    c, s = math.cos(yaw), math.sin(yaw)
    local = points - np.asarray(item['center'], float)
    local = np.stack([c * local[:, 0] + s * local[:, 1], -s * local[:, 0] + c * local[:, 1], local[:, 2]], axis=1)
    half = np.asarray(item['size'], float) / 2
    if item['shape'] == 'cylinder':
        radial = np.linalg.norm(local[:, :2], axis=1) - half[0]
        axial = abs(local[:, 2]) - half[2]
        outside = np.hypot(np.maximum(radial, 0.), np.maximum(axial, 0.))
        return outside + np.minimum(np.maximum(radial, axial), 0.) - radii
    q = abs(local) - half
    outside = np.linalg.norm(np.maximum(q, 0.), axis=1)
    return outside + np.minimum(q.max(axis=1), 0.) - radii


def inside_outline(points, item) -> np.ndarray:
    """Per point, whether it lies within the thing's outline seen from above (at any height)."""
    points = np.asarray(points, float).reshape(-1, 3)
    yaw = math.radians(item['yaw_deg'])
    c, s = math.cos(yaw), math.sin(yaw)
    local = points[:, :2] - np.asarray(item['center'], float)[:2]
    x, y = c * local[:, 0] + s * local[:, 1], -s * local[:, 0] + c * local[:, 1]
    half = np.asarray(item['size'], float) / 2
    if item['shape'] == 'cylinder':
        return np.hypot(x, y) <= half[0]
    return (abs(x) <= half[0]) & (abs(y) <= half[1])


def held_points(pose, item) -> np.ndarray:
    """Points over a held box in world coordinates (corners, edge and face middles, centre), for the hand pose
    ``pose`` = (grasp point, rotation whose columns are tool axis, jaw axis and their cross product)."""
    p, r = pose
    half = np.asarray(item['size'], float) / 2
    grid = np.array([[i, j, k] for i in (-1., 0., 1.) for j in (-1., 0., 1.) for k in (-1., 0., 1.)])
    local = np.asarray(item['offset'], float) + grid * half
    return np.asarray(p, float) + local @ np.asarray(r, float).T


def required_clearance(start: float) -> float:
    """What a move must keep from an obstacle, given the clearance it starts with: the full margin, or, when it
    starts inside the margin (the hand has just let the thing go), no closer than it started."""
    start = float(start)
    return SCENE_CLEARANCE_M if start >= SCENE_CLEARANCE_M else start - SCENE_ESCAPE_SLACK_M


def nearest(points, radii, names, item):
    """The closest sphere to one obstacle: (distance, the sphere's name, its centre)."""
    d = distances(points, radii, item)
    i = int(np.argmin(d))
    return float(d[i]), names[i], np.asarray(points, float).reshape(-1, 3)[i]
