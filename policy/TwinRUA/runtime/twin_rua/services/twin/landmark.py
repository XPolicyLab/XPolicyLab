"""Pure tools for current-episode, public, calibrated observations. No RPC side effects."""
import numpy as np


def _array(data, shape):
    a = np.asarray(data, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f'expected finite {shape}')
    return a


def _unit(v):
    n = np.linalg.norm(v)
    if n <= np.finfo(float).eps:
        raise ValueError('zero direction')
    return v / n


def landmark(observation, pixels, pixel_sigma=1.0, *, diagnostics=False):
    """Same physical feature, native pixels in two or more cameras of one exposure.

    Official calibration is world_from_camera, OpenGL convention. Pixel Gaussian
    errors qualify the reported covariance only; caller verifies RGB identity.
    Large uncertainty is evidence, never silently replaced by an assumed height.
    """
    if len(pixels) < 2:
        return {'status': 'unknown', 'reason': 'single_view', 'observation_id': observation['observation_id']}
    if not np.isfinite(pixel_sigma) or pixel_sigma <= 0:
        raise ValueError('invalid pixel precision')
    rays = []
    for view, uv in pixels.items():
        calib = observation['vision'][view]
        K = _array(calib['intrinsic_matrix'], (3, 3))
        E = _array(calib['extrinsic_matrix'], (4, 4))
        uv = _array(uv, (2,))
        world_from_cv = E[:3, :3] @ np.diag([1, -1, -1])
        direction = _unit(world_from_cv @ np.linalg.solve(K, [*uv, 1]))
        rays.append((view, uv, K, world_from_cv, E[:3, 3], direction))
    projectors = np.array([np.eye(3) - np.outer(direction, direction) for *_, direction in rays]); A = projectors.sum(axis=0)
    if np.linalg.matrix_rank(A) < 3:
        return {'status': 'unknown', 'reason': 'degenerate_rays', 'observation_id': observation['observation_id']}
    try:
        world = np.linalg.solve(A, sum(M @ ray[-2] for M, ray in zip(projectors,rays)))
    except np.linalg.LinAlgError:
        return {'status': 'unknown', 'reason': 'degenerate_rays', 'observation_id': observation['observation_id']}
    errors = {}; jac = []
    for view, uv, K, R, origin, _ in rays:
        cam = R.T @ (world-origin)
        if cam[2] <= 0:
            return {'status': 'unknown', 'reason': 'behind_camera', 'observation_id': observation['observation_id']}
        h = K @ cam; pix = h[:2] / h[2]; errors[view] = float(np.linalg.norm(pix-uv))
        jac.extend(((K[:2] - pix[:, None]*K[2]) / h[2]) @ R.T)
    J = np.asarray(jac)
    normal = J.T @ J
    try:
        if np.isfinite(normal).all() and np.linalg.cond(normal) <= 1e12:
            covariance = np.linalg.inv(normal) * pixel_sigma**2
        else:
            return {'status': 'unknown', 'reason': 'singular_jacobian', 'observation_id': observation['observation_id']}
    except np.linalg.LinAlgError:
        return {'status': 'unknown', 'reason': 'singular_jacobian', 'observation_id': observation['observation_id']}
    detail = {}
    if diagnostics:
        angle = max(np.arccos(np.clip(abs(a[-1] @ b[-1]), 0, 1)) for i,a in enumerate(rays) for b in rays[:i])
        detail = dict(covariance_m2=covariance.tolist(), ray_angle_deg=float(np.degrees(angle)))
    return {**detail, 'status':'estimated','observation_id':observation['observation_id'],'step':observation['step'],
            'xyz':world.tolist(),'per_view_error_px':errors, 'sigma_max_m':float(np.sqrt(np.linalg.eigvalsh(covariance)[-1])),
            'ray_condition':float(np.linalg.cond(A)), 'pixel_sigma_assumed':float(pixel_sigma)}
