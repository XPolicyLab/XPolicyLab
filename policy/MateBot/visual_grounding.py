"""Triangulate a physical landmark from current calibrated RGB pixels."""

import math


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _ray(camera, pixel):
    u, v = pixel
    if not (0 <= u < camera["width"] and 0 <= v < camera["height"]):
        raise ValueError("Landmark is outside the current RGB frame")
    k, transform = camera["intrinsic_matrix"], camera["extrinsic_matrix"]
    local = [(u - k[0][2]) / k[0][0], -(v - k[1][2]) / k[1][1], -1]
    direction = [_dot(row[:3], local) for row in transform[:3]]
    norm = math.sqrt(_dot(direction, direction))
    return [row[3] for row in transform[:3]], [x / norm for x in direction]


def triangulate(cameras, matches):
    """Reject shallow baselines, occluded mismatches and points behind a view."""
    if not isinstance(matches, dict) or len(matches) != 2:
        raise ValueError("Mark the same landmark in two distinct current cameras")
    views = [(cameras[name], uv) for name, uv in matches.items()]
    (p, a), (q, b) = [_ray(camera, uv) for camera, uv in views]
    cosine = max(-1, min(1, _dot(a, b)))
    if abs(cosine) > math.cos(math.radians(5)):
        raise ValueError("Landmark parallax is below 5 degrees")
    offset = [y - x for x, y in zip(p, q)]
    ab, bb = _dot(a, offset), _dot(b, offset)
    t = (ab - cosine * bb) / (1 - cosine ** 2)
    s = (cosine * ab - bb) / (1 - cosine ** 2)
    if min(t, s) <= 0:
        raise ValueError("Landmark is behind a camera")
    xyz = [(x + t * dx + y + s * dy) / 2 for x, dx, y, dy in zip(p, a, q, b)]
    residuals = {}
    for name, (camera, uv) in zip(matches, views):
        k, transform = camera["intrinsic_matrix"], camera["extrinsic_matrix"]
        delta = [xyz[i] - transform[i][3] for i in range(3)]
        x, y, z = [_dot([transform[i][axis] for i in range(3)], delta) for axis in range(3)]
        if z >= 0:
            raise ValueError("Reprojected landmark is behind a camera")
        predicted = (k[0][2] - k[0][0] * x / z, k[1][2] + k[1][1] * y / z)
        residuals[name] = round(math.dist(predicted, uv), 3)
    if max(residuals.values()) > 3:
        raise ValueError(f"Landmark reprojection exceeds 3 pixels: {residuals}")
    return {"xyz": [round(x, 5) for x in xyz], "error_px": residuals,
            "parallax_deg": round(math.degrees(math.acos(cosine)), 2)}
