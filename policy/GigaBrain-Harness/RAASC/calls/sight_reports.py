"""What the seeing and measuring calls return."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .motion_reports import xyz_text
from ..core.faults import BadRequest


class ObjectNotFound(Exception):
    """The position of something that was not found was used."""


def _lines(value) -> str:
    return "\n".join(map(repr, value))


def _noted(head: str, notes, word: str = "note") -> str:
    """``head`` and a line under it for each note, led by ``word``."""
    return "\n".join([head, *(f"  {word}: {n}" for n in notes)])


def _outline_text(outline: "Outline") -> str:
    left, upper, right, lower = outline.box  # half-open, as crop= takes it (x1, y1 one past the last pixel)
    parts = [f"Outline#{outline.id} '{outline.label}' in the {outline.cam} picture: {outline.area} pixels with score {outline.score:.2f}, "
             f"centred near ({outline.centroid[0]:.0f}, {outline.centroid[1]:.0f}), box=({left}, {upper}, {right}, {lower})"]
    if outline.robot_share:  # any share, no gate
        parts.append(f", the robot covers {100 * outline.robot_share:.0f}% of it")
    return "".join(parts)


@dataclass
class _Segment:
    """What the segmenter gives for one object in one picture."""

    id: int
    cam: str
    label: str
    score: float
    pixels: np.ndarray  #: bool (H, W)
    box: tuple[int, int, int, int]  #: x0, y0, x1, y1; x1 and y1 one past the last pixel (half-open, as crop=)
    centroid: tuple[float, float]  #: (x, y)
    area: int


@dataclass
class Outline(_Segment):
    """The pixels of one object in one picture, as SAM3 outlined them."""

    # the software's own bookkeeping, after the segmenter's fields
    seq: int = 0  #: observation the picture belongs to
    robot_share: float = 0.0  #: share of it on the robot's own pixels
    prompt: dict[str, Any] = field(default_factory=dict)
    frame_id: str = ""  #: the picture's own name, where pictures have one

    __repr__ = __str__ = _outline_text  # set in the class body, so the dataclass keeps it


class OutlineList(list):
    """Prints one outline per line."""

    def __repr__(self) -> str:
        return _lines(self) if self else "[] (no match. Words for its looks, colour and shape, may work; so may a pixel on it: robot.outline(cam, (x, y)))"

    __str__ = __repr__


_NESTED = (dict, list, tuple)


def _leaves(group):
    """The items of a list, tuple or dict (its values), and of every one of those nested in it, in order."""
    for item in group.values() if isinstance(group, dict) else group:
        if isinstance(item, _NESTED):
            yield from _leaves(item)
        else:
            yield item


def flat_outlines(value) -> list:
    """One item, or lists, tuples and dicts of items nested in any way, as a flat list."""
    if isinstance(value, _NESTED):
        return list(_leaves(value))
    return [] if value is None else [value]


class ViewSet(dict):
    """An object's outlines by camera; adding them to others gives a list."""

    def _joined(self, other, own_first: bool) -> list:
        own, given = list(self.values()), flat_outlines(other)
        return own + given if own_first else given + own

    def __add__(self, other):
        return self._joined(other, True)

    def __radd__(self, other):
        return self._joined(other, False)


def _view_set(masks) -> ViewSet:
    return masks if isinstance(masks, ViewSet) else ViewSet(masks or {})


@dataclass
class Located:
    """Everything perception worked out about one object in three dimensions."""

    id: int
    label: str
    found: bool
    center_xyz: tuple[float, float, float] | None = None
    top: float | None = None
    size: tuple[float, float, float] | None = None  #: length (long side), width, height (m)
    grip_yaw: float | None = None  #: yaw that closes down-pointing fingers across the short side (None: round)
    on: str = "table"  #: what it rests on: "table (bottom +0 mm)", "Located#2 (bottom -3 mm)", "held by left"
    on_z: float | None = None
    views: list[str] = field(default_factory=list)
    err_mm: float | None = None  #: how far its place may be off (solids.SolidFit)
    warning: str | None = None
    why_missing: str | None = None
    candidates: list[str] = field(default_factory=list)
    masks: dict[str, Outline] = field(default_factory=ViewSet)
    seq: int = 0
    round: bool = False
    notes: list[str] = field(default_factory=list)
    step: int | None = None  #: episode step of the pictures
    frame_ids: dict[str, str] = field(default_factory=dict)  #: camera -> frame_id of its outline
    explained: dict[str, float] = field(default_factory=dict)  #: camera -> share of its outline the solid explains
    top_err_mm: float | None = None  #: what a pixel is worth as a height at its top (several cameras)
    top_clear: float | None = None  #: the highest its top may be when part of it is hidden (m): what passes over it keeps clear of it
    shape_mm: float = 0.0  #: how far it may reach past its footprint (a rim, a shoulder, a handle): see solids.SolidFit
    edge_mm: float | None = None  #: one camera: the error its edges have if the guessed height is right (else err_mm)
    #: camera -> shares of its bounding solid the picture shows ('seen') and hides past its edge ('edge'), behind the robot
    #: ('robot') and behind other objects measured in the same pictures ('objects')
    seen: dict[str, dict[str, float]] = field(default_factory=dict)
    steps_ago: int | None = None  #: known_objects only: steps since its pictures were taken
    carried_since: tuple[str, ...] = ()  #: known_objects only: hands that carried it and let go of it (set it down or handed it
    #: over) after it was measured
    in_hand: str | None = None  #: known_objects only: the hand that carries it now
    moved_mm: float | None = None  #: known_objects only, in a hand: how far the hand has taken its middle since it was measured or
    #: let go of (from the hand's pose now and when it took hold)

    def __post_init__(self):
        self.masks = _view_set(self.masks)

    @property
    def _reason(self) -> str:
        return self.why_missing or "no outline"

    def _not_found(self) -> ObjectNotFound:
        number = f"Located#{self.id} " if self.id else ""
        return ObjectNotFound(f"no position for {number}'{self.label}': it was not found ({self._reason})")

    @property
    def center(self) -> tuple[float, float, float]:
        place = self.center_xyz if self.found else None
        if place is None:
            raise self._not_found()
        return place

    @property
    def xyz(self) -> tuple[float, float, float]:
        return self.center

    @property
    def keep_out(self):
        """The box move_around and the paths keep out of (software._box_of: the footprint grown by shape_mm, up to the highest its top
        may be); None when it is held or was not measured."""
        from .scene_memory import box_of
        return box_of(self)

    def _keep_out_text(self) -> str:
        box = self.keep_out
        if box is None:
            return ""
        across = f"⌀{2000 * box.half[0]:.0f}mm" if box.round else f"{2000 * box.half[0]:.0f}×{2000 * box.half[1]:.0f}mm yaw {box.heading:.0f}°"
        return f"  keep_out {across} z {box.bottom:.3f}–{box.top:.3f}"

    def _view_text(self, cam: str) -> str:
        text = f"{cam} {self.explained[cam]:.2f}" if cam in self.explained else cam
        shares = self.seen.get(cam)
        if not shares or shares.get("seen", 1.0) >= 1.0:
            return text
        hidden = ", ".join(f"{why} {share:.2f}" for why, share in shares.items() if why != "seen" and share > 0.0)
        return f"{text} seen {shares['seen']:.2f}" + (f" ({hidden})" if hidden else "")

    def _support(self) -> str:
        plain = self.on_z is None or self.on.startswith(("table", "something", "z "))
        return self.on if plain else f"{self.on} (z {self.on_z:.3f})"

    def _measured(self) -> str:
        size = "×".join(f"{v:.3f}" for v in self.size) if self.size else "?"
        round_ = " round" if self.round else ""
        yaw = "any" if self.grip_yaw is None else f"{self.grip_yaw:.0f}°"
        count = len(self.views)
        error = "" if self.err_mm is None else f" ±{self.err_mm:.0f}mm"
        # each view with the share of its outline the solid explains, and how much of it the picture shows when not all
        views = ", ".join(self._view_text(v) for v in self.views)
        where = "is" if self.on.startswith("held") else "lies on"  # held: "is held by left"
        return (f"{where} {self._support()}, centred at {xyz_text(self.center_xyz)}{error}, top surface at z {self.top:.3f}, measures "
                f"{size}{round_}, grip it at yaw {yaw}; from {count} view{'' if count == 1 else 's'} - {views}{self._keep_out_text()}")

    def __repr__(self) -> str:
        name = (f"Located#{self.id}" if self.id else "Located") + f" '{self.label}'"
        if self.found:
            lines = [name + (f"  ⚠ {self.warning}" if self.warning else "") + "  " + self._measured()]
        else:
            lines = [f"{name}  NOT FOUND: {self._reason}", *(f"  candidate: {c}" for c in self.candidates)]
        return "\n".join(lines + [f"  note: {n}" for n in self.notes] + self._freshness())

    def _freshness(self) -> list[str]:
        """known_objects: how old the measurement is and which hands carried it since (a push or a bump is not tracked)."""
        if self.steps_ago is None:
            return []
        ago = f"  measured at step {self.step} ({self.steps_ago} step{'' if self.steps_ago == 1 else 's'} back)"
        held = "" if not self.in_hand else f"now held in the {self.in_hand} hand" + (
            "" if self.moved_mm is None else f", moved {self.moved_mm:.0f} mm with it") + ": it travels with the hand"
        if self.carried_since:
            let_go = f"carried and let go of by {' then '.join(self.carried_since)} since" + (f"; {held}" if held else "")
            return [f"{ago}; {let_go}: it is likely elsewhere now - measure it again"]
        return [f"{ago}; {held or 'no hand has carried it since'}"]

    __str__ = __repr__


class LocatedList(list):
    """Prints one object per line."""

    def __repr__(self) -> str:
        return _lines(self) if self else "[] (nothing measured yet)"

    __str__ = __repr__


@dataclass
class Projection:
    """Where a world point falls in one camera's picture."""

    cam: str
    xyz: tuple[float, float, float]
    xy: tuple[float, float] | None  #: the pixel; None outside the picture or behind the camera
    inside: bool
    depth_m: float  #: distance in front of the camera along its view axis (<= 0: behind it)
    hidden_by: str | None = None  #: 'left' / 'right': that arm's surface is between camera and point at its pixel or one away

    def __repr__(self) -> str:
        head = f"Projection of {xyz_text(self.xyz)} into {self.cam}"
        if self.xy is None:
            return f"{head}: {'behind the camera' if self.depth_m <= 1e-6 else 'outside the picture'}"
        hidden = "" if self.hidden_by is None else f", hidden by the {self.hidden_by} arm"
        return f"{head}: pixel ({self.xy[0]}, {self.xy[1]}){hidden}"

    __str__ = __repr__

    def __bool__(self) -> bool:
        return bool(self.inside)


def projected_pixel(value, cam: str | None = None):
    """For a call that takes a pixel: a Projection as its .xy, refused when it has none or belongs to another camera than
    ``cam``; any other value as it is."""
    if not isinstance(value, Projection):
        return value
    if cam is not None and value.cam != cam:
        raise BadRequest(f"this Projection is a pixel of the {value.cam} picture, not of the {cam} one")
    if value.xy is None:
        where = "behind the camera" if value.depth_m <= 1e-6 else "outside the picture"
        raise BadRequest(f"this Projection is not in the {value.cam} picture ({where}), so it has no pixel")
    return value.xy


class ProjectionList(list):
    """Prints one projection per line."""

    def __repr__(self) -> str:
        return _lines(self) if self else "[]"

    __str__ = __repr__


@dataclass
class _PixelPoint:
    """A world point found for a picked pixel; it unpacks and indexes as the (x, y, z) ``_point()`` gives."""

    xyz: tuple[float, float, float] | None
    cam: str
    pixel: tuple[float, float]
    source: str

    def __len__(self):
        return 3

    def __iter__(self):
        return iter(self._point())

    def __getitem__(self, i):
        return self._point()[i]


@dataclass
class PointFix(_PixelPoint):
    """Where in the world a picked pixel lies, and how that was found."""

    # how good the point is, after the fields that place it
    gap_mm: float | None = None
    angle_deg: float | None = None
    warning: str | None = None
    others: list[str] = field(default_factory=list)
    mm_per_px: float | None = None  #: how far one pixel of picking error moves the point
    gap_px: float | None = None  #: how far the two rays of a pair pass apart, in pixels of the two cameras there

    def _point(self):
        point = self.xyz
        if point is not None:
            return point
        raise ObjectNotFound(f"{self.cam} pixel {self.pixel}: nothing in the world could be placed there ({self.warning})")

    def _add_warning(self, text: str) -> None:
        """Put a warning before those it has."""
        self.warning = text if self.warning is None else f"{text}; {self.warning}"

    def _found_text(self, pixel: str) -> str:
        parts = [f"PointFix ({self.source}): world point {xyz_text(self.xyz)}, from {self.cam} pixel {pixel}"]
        if self.gap_mm is not None:  # a pair of views: how far apart the two rays pass and at what angle they cross
            pixels = "" if self.gap_px is None else f" ({self.gap_px:.1f} px)"
            parts.append(f"  the two rays miss each other by {self.gap_mm:.1f} mm{pixels} and cross at {self.angle_deg:.0f}°")
        if self.mm_per_px is not None:
            parts.append(f"  (~{self.mm_per_px:.1f} mm per pixel)")
        if self.warning:
            parts.append(f"  ⚠ {self.warning}")
        return "".join(parts)

    def __repr__(self) -> str:
        pixel = f"({self.pixel[0]:.0f}, {self.pixel[1]:.0f})"
        if self.xyz is None:
            return f"PointFix from {self.cam} pixel {pixel}: NONE, no world point behind it — {self.warning}"
        return _noted(self._found_text(pixel), self.others, "also")

    __str__ = __repr__


@dataclass
class ViewNote:
    """Tells which camera pictures robot.view added to the result of this cell, and what was drawn on them."""

    cams: list[str]
    caption: str
    notes: list[str] = field(default_factory=list)

    def __repr__(self) -> str:  # in the class body, so the dataclass keeps it
        return _noted(f"[picture attached: {self.caption}]", self.notes)

    __str__ = __repr__


def _plain(value):
    """``value`` with every Picture in it, also inside lists, tuples and dicts, seen as a plain ndarray."""
    if isinstance(value, Picture):
        return value.view(np.ndarray)
    if type(value) in (list, tuple):
        return type(value)(_plain(item) for item in value)
    if type(value) is dict:
        return {key: _plain(item) for key, item in value.items()}
    return value


def _on_plain(method):
    """``method`` of ndarray run on the plain array a Picture holds, so its result is a plain array or number."""
    def plain_method(self, *args, **kwargs):
        return method(np.ndarray.view(self, np.ndarray), *_plain(args), **_plain(kwargs))
    plain_method.__name__, plain_method.__doc__ = method.__name__, method.__doc__
    return plain_method


class Picture(np.ndarray):
    """A camera picture (uint8, H x W x 3, RGB) that also keeps .cam, .step and .camera (the CameraReport of the moment it was
    taken).  Whatever is computed from it, slices and copies included, is a plain numpy array or number."""

    #: help(<a Picture>) prints this line and the three below, not the members every numpy array has
    _help_head = "a numpy array (uint8, H x W x 3, RGB); what numpy or cv2 work out from it is a plain array or number"
    cam: str | None = None
    step: int | None = None
    camera: Any = None

    def _mark(self, cam=None, step=None, camera=None) -> None:
        self.cam, self.step, self.camera = cam, step, camera

    @classmethod
    def _marked(cls, pixels: np.ndarray, *marks) -> "Picture":
        made = pixels.view(cls)
        made._mark(*marks)
        return made

    @classmethod
    def taken(cls, image: np.ndarray, cam: str, step: int | None, camera) -> "Picture":
        return cls._marked(np.array(image), cam, step, camera)

    def __array_finalize__(self, obj) -> None:
        self._mark()

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        out = kwargs.get("out")
        if out:
            kwargs["out"] = _plain(out)
        result = getattr(ufunc, method)(*_plain(inputs), **kwargs)
        if out:  # in place (f += 1, out=f): what it wrote into
            return out[0] if len(out) == 1 else out
        return result

    def __array_function__(self, func, types, args, kwargs):
        return func(*_plain(args), **_plain(kwargs))

    def view(self, *args, **kwargs):
        made = np.ndarray.view(self, *args, **kwargs)
        return np.ndarray.view(made, np.ndarray) if type(made) is Picture else made

    @property
    def T(self):
        return np.ndarray.view(self, np.ndarray).T

    @property
    def real(self):
        return np.ndarray.view(self, np.ndarray).real

    @property
    def imag(self):
        return np.ndarray.view(self, np.ndarray).imag

    @property
    def flat(self):
        return np.ndarray.view(self, np.ndarray).flat

    def __reduce__(self):
        rebuild, args, state = super().__reduce__()
        return rebuild, args, (state, self.cam, self.step, self.camera)

    def __setstate__(self, state) -> None:
        base, cam, step, camera = state
        self._mark(cam, step, camera)
        super().__setstate__(base)


for _name in ("__getitem__", "__iter__", "__copy__", "__deepcopy__", "copy", "astype", "reshape", "ravel", "flatten", "transpose",
              "squeeze", "swapaxes", "repeat", "take", "diagonal", "compress", "dot", "round", "conj", "conjugate", "byteswap", "choose",
              "getfield", "nonzero", "argsort", "argpartition", "searchsorted", "trace", "clip", "cumsum", "cumprod", "sum", "prod",
              "mean", "std", "var", "min", "max", "ptp", "all", "any", "argmax", "argmin", "__array__"):
    setattr(Picture, _name, _on_plain(getattr(np.ndarray, _name)))
del _name
