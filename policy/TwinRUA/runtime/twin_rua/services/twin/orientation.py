"""Choose a consistent local frame for symmetric Twin templates."""
import numpy as np
from scipy.spatial.transform import Rotation


def _rotation(row: dict) -> Rotation | None:
    try:
        q = np.asarray(row.get('quaternion_wxyz'), dtype=float)
    except (ValueError, TypeError, OverflowError):
        return None
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) <= 1e-9:
        return None
    return Rotation.from_quat(q, scalar_first=True)


def canonical_yaw_deg(row: dict) -> float | None:
    rotation = _rotation(row)
    if rotation is not None:
        return float(rotation.as_euler('xyz', degrees=True)[2])
    try:
        yaw = float(row.get('yaw_deg'))
    except (ValueError, TypeError, OverflowError):
        return None
    return yaw if np.isfinite(yaw) else None


def _size(row: dict) -> np.ndarray | None:
    try:
        size = np.asarray(row.get('size_m'), dtype=float)
    except (ValueError, TypeError, OverflowError):
        return None
    if size.shape == (3,) and np.isfinite(size).all() and size.min() > 0:
        return size
    return None


def _swap_matches(size: np.ndarray, prior: np.ndarray) -> bool:
    return abs(size[:2][::-1] - prior[:2]).sum() < abs(size[:2] - prior[:2]).sum() - .005


def _oriented(row: dict, quaternion) -> dict:
    out = dict(row, quaternion_wxyz=quaternion)
    out['yaw_deg'] = canonical_yaw_deg(out)
    return out


def align_equivalent_orientation(candidate: dict, previous: dict | None, *, allow_xy_swap: bool = True) -> dict:
    """Minimize SO(3) distance over discrete local-Z symmetries of the fitted mesh."""
    if previous is None or candidate.get('held_by') or previous.get('held_by'):
        return candidate
    current, prior = _rotation(candidate), _rotation(previous)
    if current is None or prior is None:
        return candidate
    family = candidate.get('family') or previous.get('family') or 'box'
    size, old = _size(candidate), _size(previous)
    matches = size is not None and old is not None and _swap_matches(size, old)
    if (candidate.get('quality') == 'coarse' and candidate.get('pose_rms_px') is None
            and candidate.get('rms_px') is None
            and np.allclose(candidate['quaternion_wxyz'], [1, 0, 0, 0], atol=1e-6)):
        if allow_xy_swap and matches and family in ('box', 'wall', 'cylinder', 'frustum', 'hole'):
            candidate = dict(candidate, size_m=size[[1, 0, 2]].tolist())
        return _oriented(candidate, previous['quaternion_wxyz'])

    aspect = max(size[:2]) / max(min(size[:2]), 1e-6) if size is not None else np.inf
    axial = family in ('axial', 'tapered', 'cylinder', 'frustum', 'hole', 'wall')
    circular = axial and size is not None and aspect <= 1.001
    if circular:
        angles = [k * (2 * np.pi / 16) for k in range(16)]
    elif axial or family == 'box':
        angles = [0., np.pi]
        if allow_xy_swap and size is not None and (aspect <= 1.15 or matches):
            angles.extend([np.pi/2, -np.pi/2])
    elif family in ('ellipsoid', 'tray'):
        angles = [0., np.pi]
    else:
        return _oriented(candidate, candidate['quaternion_wxyz'])

    options = current * Rotation.from_euler('z', np.asarray(angles, dtype=float).reshape(-1, 1))
    distances = (options * prior.inv()).magnitude()
    if circular:
        tied = np.flatnonzero(distances <= distances.min() + 1e-12)
        index = min(tied, key=lambda i: abs((angles[i] + np.pi) % (2 * np.pi) - np.pi))
    else:
        tied = np.flatnonzero(distances <= distances.min() + 1e-4)

        def tie_break(i):
            diff = 0.
            if size is not None and old is not None:
                diff = abs((size[:2][::-1] if i >= 2 else size[:2]) - old[:2]).sum()
            return diff, abs(angles[i])

        index = min(tied, key=tie_break)
        if index >= 2:
            candidate = dict(candidate, size_m=size[[1, 0, 2]].tolist())
    quaternion = options[index].as_quat(scalar_first=True).tolist() if index else candidate['quaternion_wxyz']
    return _oriented(candidate, quaternion)


def retain_geometry(row: dict, before: dict, previous: dict) -> dict:
    """Express a fit in the retained asset's axes before fixing its dimensions."""
    size, old = _size(row), _size(before)
    if (not row.get('held_by') and not previous.get('held_by') and row['family'] == before['family']
            and row['family'] in ('box', 'wall', 'cylinder', 'frustum', 'hole')
            and size is not None and old is not None and _swap_matches(size, old)
            and np.allclose(size[:2][::-1], old[:2], rtol=.2)):
        rotation = _rotation(row)
        if rotation is not None:
            # The half-turn choice below also covers the opposite quarter turn.
            turned = rotation * Rotation.from_euler('z', np.pi/2)
            row = _oriented(row, turned.as_quat(scalar_first=True).tolist())
    row = dict(row, family=before['family'], size_m=list(before['size_m']))
    return align_equivalent_orientation(row, previous, allow_xy_swap=False)
