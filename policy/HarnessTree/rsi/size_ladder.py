"""Recover a nesting-doll size ladder from co-visible instance measurements."""

from dataclasses import dataclass
from math import isfinite, sqrt
from statistics import median


MIN_MATCH = 0.75
DOLL_COUNT = 5
COLLISION_PADDING_M = 0.006


@dataclass(frozen=True)
class DollMeas:
    sam_area: float | None = None
    obl_bh_px: float | None = None
    height_m: float | None = None
    length_m: float | None = None
    width_m: float | None = None
    views: int = 0
    match: float = 0.0
    score: float = 0.0


@dataclass(frozen=True)
class SizeLadder:
    order: list[int]
    heights_m: list[float]
    area_ratio: list[float]
    obl_bh: list[float]
    hx: list[float]
    hy: list[float]
    grasp_width: list[float]
    cue: str
    height_scale: str
    footprint_scale: str


def _valid(value):
    return value is not None and isfinite(value) and value > 0


def _trusted_height(doll):
    return doll.views >= 2 and doll.match >= MIN_MATCH and _valid(doll.height_m)


def _strict(values):
    return all(left < right for left, right in zip(values, values[1:]))


def _scale(values, sizes):
    ratios = [value / size for value, size in zip(values, sizes) if _valid(value)]
    return median(ratios) if ratios else None


def invert_size_ladder(meas: list[DollMeas]) -> SizeLadder:
    """Return five small-to-large ranks. Relative outputs are not metres."""
    candidates = [idx for idx, doll in enumerate(meas)
                  if any(_valid(value) for value in (doll.height_m, doll.obl_bh_px, doll.sam_area))]
    if len(candidates) < DOLL_COUNT:
        raise ValueError(f"expected {DOLL_COUNT} dolls with size evidence, got {len(candidates)}")
    selected = sorted(candidates, key=lambda idx: (_trusted_height(meas[idx]), meas[idx].score, meas[idx].match),
                      reverse=True)[:DOLL_COUNT]

    cues = (
        ("height_m", [doll.height_m if _trusted_height(doll) else None for doll in meas]),
        ("obl_bh_px", [doll.obl_bh_px for doll in meas]),
        ("sam_area", [doll.sam_area for doll in meas]),
    )
    for cue, values in cues:
        if not all(_valid(values[idx]) for idx in selected):
            continue
        order = sorted(selected, key=values.__getitem__)
        ordered = [values[idx] for idx in order]
        if _strict(ordered):
            break
    else:
        raise ValueError("no common size cue establishes five strictly ordered ranks")

    dolls = [meas[idx] for idx in order]
    sizes = [value / ordered[0] for value in ordered]
    if cue == "sam_area":
        sizes = [sqrt(size) for size in sizes]

    trusted = [doll.height_m if _trusted_height(doll) else None for doll in dolls]
    # Top-down SAM area ranks well but its weak prism "height_m" is foreshortened
    # footprint proxy — do not promote that into a metric height unit.
    height_unit = _scale(trusted, sizes)
    if height_unit is None and cue != "sam_area":
        height_unit = _scale([doll.height_m for doll in dolls], sizes)
    heights = [size * height_unit for size in sizes] if height_unit else sizes.copy()
    observed = [value if value is not None else fit for value, fit in zip(trusted, heights)]
    if height_unit and _strict(observed):
        heights = observed

    lengths = [doll.length_m for doll in dolls]
    widths = [doll.width_m for doll in dolls]
    length_unit, width_unit = _scale(lengths, sizes), _scale(widths, sizes)
    footprint_scale = "metric" if length_unit or width_unit else "height_proxy" if height_unit else "relative"
    fallback = length_unit or width_unit or height_unit or 1.0
    diameters = [max(length if _valid(length) else size * (length_unit or fallback),
                     width if _valid(width) else size * (width_unit or fallback))
                 for size, length, width in zip(sizes, lengths, widths)]
    padding = COLLISION_PADDING_M if footprint_scale != "relative" else 0.0
    extents = [diameter / 2 + padding for diameter in diameters]
    areas = [doll.sam_area for doll in dolls]
    oblique = [doll.obl_bh_px for doll in dolls]
    return SizeLadder(
        order=order, heights_m=heights,
        area_ratio=[area / areas[0] for area in areas] if all(map(_valid, areas)) else [],
        obl_bh=oblique if all(map(_valid, oblique)) else [],
        hx=extents, hy=extents.copy(), grasp_width=diameters, cue=cue,
        height_scale="metric" if height_unit else "relative", footprint_scale=footprint_scale,
    )
