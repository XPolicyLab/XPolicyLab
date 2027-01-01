"""Seeing calls (outline, locate, pixel_to_point, point_to_pixel, frame, camera_info, view) as functions of the episode's
RobotSoftware.  Pictures that view attaches are kept in ``software.viewed`` until the model has received the turn's results."""

from __future__ import annotations

import numpy as np

from .arguments import is_number, one_point, world_point
from .sight_reports import (Located, Outline, Picture, PointFix, Projection, ProjectionList, ViewNote, flat_outlines,
                                                projected_pixel)
from .state_reports import ArmReport
from ..core.faults import BadRequest
from ..core.observation import CAMERA_NAMES
from ..sight import drawing
from ..sight import points as surface_points
from ..sight.cameras import cameras_of, known_camera
from ..sight.silhouette import arms_before


_NO_SCENE = "this run has no perception service: outline, locate and surface points cannot be used"


def _required(scene):
    if scene is None:
        raise BadRequest(_NO_SCENE)
    return scene


def perception(software):
    """The perception service, or BadRequest when this run has none."""
    return _required(software.scene)


def _forwarded(method: str):
    """The work of a native call that hands its arguments on, as they came, to the perception service's ``method``."""
    def work(software, *args, **kwargs):
        return getattr(perception(software), method)(*args, **kwargs)
    work.__name__ = work.__qualname__ = method
    return work


def _named(software, cam):
    return known_camera(cam), software.snap


def outline(software, cam, query=None, *, box=None):
    cam = known_camera(cam)
    if isinstance(query, Projection):
        query = projected_pixel(query, cam)
    elif isinstance(query, list) and any(isinstance(item, Projection) for item in query):
        query = [projected_pixel(item, cam) for item in query]
    return perception(software).outline(cam, query, box=box)


locate = _forwarded("locate")  #: locate(software, target, *, cams): the robot's declaration fills in cams


def pixel_to_point(software, cam, pixel, *, on="surface"):
    given = software, known_camera(cam), pixel
    return surface_points.pixel_to_point(*given, on=on)


def point_to_pixel(software, cam, xyz):
    cam = known_camera(cam)
    one = one_point(xyz)
    points = [world_point(xyz)] if one else [world_point(item) for item in xyz]
    snap = software.snap
    camera = cameras_of(snap)[cam]
    pixels = [camera.pixel(point) for point in points]
    hidden = [None] * len(points)
    seen = [k for k, pixel in enumerate(pixels) if pixel is not None]
    if seen:
        # the arms as in the pictures, with the openings of squeezing grippers as perception draws them; drawn once for all points
        openings = None if software.scene is None else software.scene.openings(snap)
        for k, arm in zip(seen, arms_before(camera, snap.arms_in_pictures, openings, [points[k] for k in seen])):
            hidden[k] = arm
    _, depths = camera.project(np.asarray(points, float).reshape(-1, 3))
    made = [Projection(cam, tuple(float(v) for v in point), None if pixel is None else tuple(round(v, 1) for v in pixel), pixel is not None,
                       round(float(depth), 4), arm) for point, pixel, depth, arm in zip(points, pixels, depths, hidden)]
    return made[0] if one else ProjectionList(made)


def frame(software, cam="head") -> Picture:
    cam, snap = _named(software, cam)
    picture = snap.images.get(cam)
    if picture is not None:
        return Picture.taken(picture, cam, snap.step, cameras_of(snap)[cam].report())
    raise BadRequest(f"the {cam} camera is missing from the latest frame")


def camera_info(software, cam="head"):
    name, snap = _named(software, cam)
    lenses = cameras_of(snap)
    return lenses[name].report()


def view(software, cams="head", *, world=None, outlines=None, marks=None, grid=False, crop=None, zoom=None, tile=False,
         note=None) -> ViewNote:
    if isinstance(cams, str) and cams == "all":
        cams = CAMERA_NAMES
    names = [known_camera(c) for c in ([cams] if isinstance(cams, str) or not hasattr(cams, "__iter__") else list(cams))]
    if not names:
        raise BadRequest("view needs a camera: name one or more")
    if crop is not None and len(names) > 1:
        raise BadRequest("view: crop works on a single camera only")
    points, marks = world_marks(world), pixel_marks(marks, names)
    snap = software.snap
    cameras, drawn, notes = cameras_of(snap), [], []
    for cam in names:
        image = snap.images.get(cam)
        if image is None:
            notes.append(f"no {cam} picture")
            continue
        picture, more = drawing.draw(image, cam=cam, grid=bool(grid), marks=_marks_on(marks, cam), world=points,
                                     outlines=outlines_to_draw(outlines, cam),
                                     crop=crop, zoom=zoom, project=lambda point, camera=cameras[cam]: camera.pixel(world_point(point)))
        drawn.append((cam, picture))
        notes += more
    if not drawn:
        raise BadRequest("view: none of the cameras asked for has a picture right now")
    software.viewed.update(dict.fromkeys((cam for cam, _ in drawn), snap))
    added = {"grid": grid, "marks": marks, "world": points, "outlines": outlines, "crop": crop}
    return attach_views(software, drawn, notes, added, tile and len(drawn) > 1, note)


_MARKS = "view: marks= takes pixels, (x, y) or (x, y, 'label'), one or a list (a Projection counts as one); points of the world go in world="


def pixel_marks(marks, names: list[str]) -> list | None:
    """view(marks=...) as a list: one pixel, a list of them or an (N, 2) array.  A Projection among them needs a pixel in one of
    the pictures shown."""
    if marks is None:
        return None
    if isinstance(marks, np.ndarray):
        marks = list(marks) if marks.ndim == 2 else [marks]
    elif isinstance(marks, Projection) or (isinstance(marks, (list, tuple)) and len(marks) in (2, 3) and all(map(is_number, marks[:2]))):
        marks = [marks]
    elif not isinstance(marks, (list, tuple)):
        raise BadRequest(_MARKS)
    for mark in marks:
        if isinstance(mark, Projection):
            projected_pixel(mark)
            if mark.cam not in names:
                raise BadRequest(f"view: a Projection in marks= is a pixel of the {mark.cam} picture, which this view does not show")
    return list(marks)


def _marks_on(marks, cam: str) -> list | None:
    # the marks drawn on one camera's picture: a Projection only on its own camera's
    if marks is None:
        return None
    return [mark.xy if isinstance(mark, Projection) else mark for mark in marks if not isinstance(mark, Projection) or mark.cam == cam]


_WORLD = "view: world= takes points of the world - (x, y, z), ((x, y, z), 'label'), a Located, a PointFix - one or a list, or an (N, 3) array"


def _a_point(value) -> bool:
    # one point of the world as world_point reads it, not a list of them
    if isinstance(value, (Located, PointFix, ArmReport)):
        return True
    if isinstance(value, np.ndarray):
        return value.shape == (3,)
    return isinstance(value, (list, tuple)) and len(value) == 3 and all(map(is_number, value))


def world_marks(world) -> list | None:
    """The items view(world=...) draws, each a point or (point, 'label'): from one such item, a list of them, or an (N, 3) array.
    Anything else is refused, naming the item."""
    if world is None:
        return None
    if isinstance(world, np.ndarray):
        if world.shape != (3,) and (world.ndim != 2 or world.shape[1] != 3):
            raise BadRequest(_WORLD)
        items = list(world.reshape(-1, 3))
    elif _a_point(world) or (isinstance(world, (list, tuple)) and len(world) == 2 and _a_point(world[0]) and
                             (world[1] is None or isinstance(world[1], str))):
        items = [world]
    elif isinstance(world, (list, tuple)):
        items = list(world)
    else:
        raise BadRequest(_WORLD)
    for k, item in enumerate(items):
        point, _ = drawing.point_and_label(item)
        try:
            world_point(point)
        except BadRequest:
            raise BadRequest(f"view: world item {k} is not a point: {_WORLD[6:]}") from None
    return items


def attach_views(software, drawn, notes, added, side_by_side, note) -> ViewNote:
    """Hand the drawn pictures to the model (one tiled picture, or one per camera) and say what was attached."""
    extras = ", ".join(name for name, on in added.items() if on)
    extras = f" ({extras})" if extras else ""
    note = f" — {note}" if note else ""
    names = [cam for cam, _ in drawn]
    what = ", ".join(names) + extras
    if side_by_side:
        software.attach("look", drawing.tiled([picture for _, picture in drawn]), f"view: {what}{note} (side by side)")
        return ViewNote(names, what + ", side by side", notes)
    for cam, picture in drawn:
        software.attach("look", picture, f"view: {cam}{extras}{note}")
    return ViewNote(names, what, notes)


def outlines_to_draw(outlines, cam: str) -> list[tuple[np.ndarray, str]]:
    """What view() draws on one camera's picture: (outline pixels, caption) for every outline given."""
    if outlines is None:
        return []
    drawn = (_drawn_on(item, cam) for item in flat_outlines(outlines))
    return [(own.pixels, label) for own, label in drawn if own is not None]


def _drawn_on(item, cam: str):
    """(the outline of ``item`` on camera ``cam`` or None, its caption)."""
    if isinstance(item, Outline):
        return (item if item.cam == cam else None), f"#{item.id} {item.label}"
    if isinstance(item, Located):
        return item.masks.get(cam), f"L{item.id} {item.label}"
    raise BadRequest("view: outlines= takes what outline or locate returned: Outlines, Located, or a Located's .masks")
