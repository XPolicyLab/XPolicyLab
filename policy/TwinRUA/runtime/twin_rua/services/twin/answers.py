"""Provenance for action-facing twin answers."""
import numpy as np


def feature_delta(cameras, observations, plane_z_m=None):
    """Independent one-native-pixel noise. Plane height and calibration errors are outside this model."""
    from .fit import triangulate
    from .relocate import ray_plane
    names = [o['camera'] for o in observations]
    plane = plane_z_m is not None
    def unknown(reason):
        return dict(status='unknown', reason=reason, cameras_used=names, contact_ready=False)
    if len(set(names)) != len(names) or not 1 <= len(names) <= 3:
        return unknown('require_distinct_cameras')
    if plane != (len(names) == 1):
        return unknown('need_second_view_or_one_common_plane')
    if plane and not np.isfinite(plane_z_m):
        return unknown('invalid_plane_intersection')
    points, covariance = [], np.zeros((3, 3))
    for key in ('fixed_rc', 'moving_rc'):
        pixels = {o['camera']:o[key][::-1] for o in observations}
        if any(not (0 <= x < cameras[n]['image_size'][1] and 0 <= y < cameras[n]['image_size'][0])
               for n,(x,y) in pixels.items()):
            return unknown('pixel_out_of_frame')
        if plane:
            camera, rc = cameras[names[0]], observations[0][key]
            point = ray_plane(camera, rc, plane_z_m)
            k, t = np.asarray(camera['intrinsic_K']), np.asarray(camera['T_world_from_optical'])
            rays = t[:3,:3] @ np.linalg.inv(k)
            ray = rays @ [*rc[::-1], 1.]
            if point is None or not np.isfinite(point).all() or abs(ray[2]) < np.sin(np.deg2rad(1))*np.linalg.norm(ray):
                return unknown('invalid_plane_intersection')
            jac = (plane_z_m-t[2,3])/ray[2] * (rays[:,:2] - np.outer(ray, rays[2,:2])/ray[2])
            covariance += jac @ jac.T
        else:
            fit = triangulate(cameras, pixels, diagnostics=True)
            if fit.get('status') != 'estimated':
                return unknown(fit.get('reason', 'invalid_calibration'))
            if fit['ray_angle_deg'] < 1 or max(fit['per_view_error_px'].values()) > 3:
                return unknown('weak_baseline_or_correspondence')
            point = fit['xyz']
            covariance += fit['covariance_m2']
        points.append(point)
    delta = np.subtract(*points)
    if not np.isfinite(delta).all() or not np.isfinite(covariance).all():
        return unknown('unstable_geometry')
    sigma = float(np.sqrt(np.linalg.eigvalsh(covariance)[-1]))
    reason = 'common_plane_z_assumed' if plane else 'calibrated_correspondence'
    return dict(status='conditional' if plane else 'measured', cameras_used=names, contact_ready=False,
                delta_m=delta.tolist(), uncertainty_mm=1000*sigma, basis=reason,
                reason='unresolved_at_noise_scale' if np.linalg.norm(delta) <= 2*sigma else reason,
                **(dict(assumed_plane_z_m=plane_z_m, z_constrained=True) if plane else {}))


def estimate(status, reason, snapshot=None, age=None, value=None):
    result = dict(status=status, reason=reason, snapshot_id=snapshot, age_steps=age)
    if value is not None:
        result['estimate'] = value
    return result

def _object_age(row, step, now):
    if now is None:
        return None
    seen_step = row.get('last_seen_step')
    if seen_step is not None:
        return max(0, now - seen_step)
    if step is not None:
        offset = row.get('steps_since_seen')
        if offset is not None or row.get('visible_cameras'):
            return max(0, now - step + (offset or 0))
    return None


def _refresh_evidence_age(evidence, row, step, now):
    if not isinstance(evidence, dict) or now is None:
        return evidence
    age = _object_age(row, step, now)
    if age is None:
        return evidence
    pos = evidence.get('position')
    if isinstance(pos, dict) and pos.get('status') != 'unknown':
        existing_age = pos.get('age_steps')
        resolved_age = max(existing_age, age) if isinstance(existing_age, int) else age
        pos['age_steps'] = resolved_age
        if pos.get('status') == 'observed':
            pos['reason'] = 'earlier_rgb_fit' if resolved_age > 0 else 'rgb_fit'
        sup = evidence.get('support')
        if isinstance(sup, dict) and sup.get('status') == 'inferred':
            sup['age_steps'] = resolved_age
    return evidence


def object_evidence(row, snapshot, step, now, reasons=()):
    seen = row.get('last_seen_snapshot') or row.get('source') or snapshot
    age = _object_age(row, step, now)
    xyz = row.get('xyz_m')
    measured = (bool(row.get('visible_cameras')) and row.get('pose_valid', True)
                and row.get('tracking') not in ('lost', 'occluded', 'uncertain')
                and row.get('quality') in ('conditional', 'fit')
                and row.get('identity_state') != 'unresolved'
                and row.get('pose_source') not in ('kinematic', 'attachment_hypothesis', 'release_prediction', 'slip_loss', 'last_observation'))
    if xyz is None:
        status, reason = 'unknown', 'no_position'
    elif measured:
        status, reason = 'observed', 'rgb_fit'
    else:
        status = 'inferred'
        reason = (row.get('identity_limitation') or next(iter(reasons), None)
                  or row.get('basis') or row.get('pose_source') or 'unverified_position')
    position = estimate(status, reason, seen, age, xyz)
    if measured and age:
        position['reason'] = 'earlier_rgb_fit'
    prior = row.get('support_z_m')
    support = (estimate('inferred', 'support_height_prior', seen, age, prior) if prior is not None
               else estimate('unknown', 'support_contact_unverified', snapshot))
    result = dict(position=position, surface=estimate('unknown', 'no_surface_measurement', snapshot), support=support)
    if row.get('family') == 'box' and 'quaternion_wxyz' in row:
        result['orientation'] = 'Geometric proxy-box axes only. Verify digit, face or ridge alignment in raw RGB.'
    return result

def annotate_answer(name, output, twin_block, now):
    snapshot = output.get('snapshot_id')
    step = output.get('native_steps')
    if snapshot is not None and snapshot == twin_block.get('snapshot_id') and twin_block.get('native_steps') is not None:
        step = twin_block['native_steps']
    age = max(0, now - step) if isinstance(step, int) and isinstance(now, int) else None
    geometry = output.get('geometry', {})
    reasons = geometry.get('reasons', [])
    evidence = output.pop('_geometry_evidence', None)
    if evidence is not None:
        _refresh_evidence_age(evidence, output, step, now)
    if pair := output.get('feature_delta'):
        output['geometry_evidence'] = dict(displacement=estimate(pair['status'], pair['reason'], snapshot, age))
        return
    if name == 'check_reach' or 'kinematics' in output:
        output['geometry_evidence'] = dict(preview=estimate(
            'inferred', 'reach_preview_no_physical_execution', snapshot, age))
        return
    if evidence is None and output.get('xyz_m') is not None:
        evidence = object_evidence(output, snapshot, step, now, reasons)
    if evidence is None:
        evidence = dict(position=estimate('unknown', next(iter(reasons), 'no_position'), snapshot, age),
                        surface=estimate('unknown', 'no_surface_measurement', snapshot, age),
                        support=estimate('unknown', 'support_contact_unverified', snapshot, age))
    point = geometry.get('point_xyz')
    if point is not None and output.get('method') == 'triangulate' and geometry.get('valid'):
        evidence['position'] = estimate('inferred' if output.get('snapshots_used') else 'observed',
                                        geometry.get('assumption', 'calibrated_rgb_correspondence'), snapshot, age, point)
    surface = output.get('surface')
    if surface:
        if surface.get('found'):
            evidence['surface'] = estimate('inferred', 'fitted_template_intersection', snapshot, age,
                                           surface['xyz_m'])
        else:
            evidence['surface'] = estimate('unknown', next(iter(reasons), 'no_surface_measurement'),
                                           snapshot, age)
        plane = surface.get('plane_estimate')
        if plane is not None:
            evidence['conditional_projection'] = estimate(
                'inferred' if plane.get('valid') else 'unknown', 'caller_assumed_plane',
                snapshot, age, plane.get('xyz_m'))
    for obj in output.get('objects', []):
        existing = obj.get('geometry_evidence')
        if existing is None:
            obj['geometry_evidence'] = object_evidence(obj, snapshot, step, now, reasons)
        else:
            _refresh_evidence_age(existing, obj, step, now)
    if len(output.get('objects', [])) == 1:
        obj = output['objects'][0]['geometry_evidence']
        evidence['position'] = obj['position']
        evidence['support'] = obj['support']
    output['geometry_evidence'] = evidence
