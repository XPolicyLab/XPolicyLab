"""Refine a rigid asset's pose without changing its object-local geometry."""
from __future__ import annotations

from copy import deepcopy
import math

import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import binary_dilation, shift
from scipy.spatial.transform import Rotation

from .fit import triangulate, inconsistent, contour, residual_edges, vertices
from .grasp import rounded
from .orientation import align_equivalent_orientation, canonical_yaw_deg
from .visibility import set_visibility
from .attachment import (
    half_height, release_support, coarse_single_view_constant_grip, reference, pose, relative_drift, excessive_drift, has_slip_evidence,
    resting_lift_unmeasured, MAX_REFIT_ROTATION_DEG,
)
from .validation import independent, center_floor, floor_z, decode, geometry_errors, hollow, overlap, silhouette

def fit_pose(previous: dict, frame: dict, views: dict, *, occluders: dict | None = None,
             resting: bool = False, tracking_fix: bool = False, post_contact: bool = False, host=None,
             motion_seed_xy=None, first_step_shifted: bool = False, confirmed_moving: bool = False,
             planar_velocity_xy=None, planar_dt: int | None = None) -> dict:
    """Resting corrections are planar translations and yaw only."""
    input_previous = previous
    binding = previous.get('attachment', {})
    if binding.get('state') in ('candidate','suspect') and 'reference_pose' in binding:
        previous = reference(previous)
    local = vertices(previous['family']) * previous['size_m']
    center = np.asarray(previous['xyz_m'])
    rotation = Rotation.from_quat(previous['quaternion_wxyz'], scalar_first=True)
    prior_world = rotation.apply(local) + center
    length = max(float(np.linalg.norm(previous['size_m'])), .001)

    cameras = frame['public']['cameras']
    calibrated = {n: np.asarray(c['T_world_from_optical']) for n,c in cameras.items()
                  if n in views and c.get('intrinsic_K') is not None and c.get('T_world_from_optical') is not None}
    active_views = dict(views)
    if tracking_fix and len(views) >= 2:
        active_views = {n:views[n] for n,t in calibrated.items() if np.min((prior_world-t[:3,3]) @ t[:3,2]) > .02} or active_views
    observations, centers, clear, measured = [], {}, [], {}
    curved = previous.get('rounded_silhouette', False)
    for name, evidence in active_views.items():
        if name not in calibrated:
            continue
        mask = measured[name] = decode(evidence)
        y, x = np.nonzero(mask)
        if not len(x):
            continue
        points = np.column_stack((x, y))
        blocked = binary_dilation(occluders[name], iterations=7) if occluders and name in occluders else None
        bounds, censored, edge = contour(points, mask.shape, blocked)
        centers[name] = points.mean(0)
        # Resting relocation already checks its measured departure and mask ownership.
        if not edge and (not censored.any() or resting and not previous.get('pose_valid', True)):
            clear.append(name)
        if not curved and previous['family'] == 'box' and len(points) >= 100 and not censored.any():
            curved = rounded(points, pixels=True)
        observations.append((np.asarray(cameras[name]['intrinsic_K']), calibrated[name], bounds, censored))
    row = dict(previous)
    explicit_support = row.pop('support_state_explicit', False)
    if curved:
        row['rounded_silhouette'] = True
    if not resting and not row.get('thickness_uncertain') and any(hollow(m, frame, n) for n,m in measured.items() if m.any()):
        row['thickness_uncertain'] = True
    if 'attachment' in row:
        row['attachment'] = deepcopy(row['attachment'])
    def rejected(reasons, residual=None):
        result = dict(previous, quality='weak', pose_valid=False, yaw_deg=canonical_yaw_deg(previous),
                      pose_rejection=reasons, tracking='uncertain',
                      views=active_views, measurement_snapshot=frame['sid'],
                      rejected_pose_rms_px=residual,
                      basis='Pose update rejected; last estimate retained. Re-observe before contact.')
        result.pop('support_state_explicit', None)
        result['fit_failures'] = previous.get('fit_failures', 0) + 1
        return set_visibility(result, active_views, frame['sid'], previous, frame.get('step'))
    if not observations:
        return rejected(['no_calibrated_silhouette'])

    clipped = len(observations) - len(clear)
    floor = floor_z(frame)
    finite_floor = floor is not None and math.isfinite(floor)
    if clipped == len(observations) >= 2 and inconsistent(triangulate(cameras, centers), floor):
        return rejected(['incompatible_clipped_views'])
    attachment_state = binding.get('state')
    free_tabletop = attachment_state != 'confirmed' and not previous.get('held_by')
    post_contact = free_tabletop and (post_contact or attachment_state in ('candidate', 'suspect'))
    releasing = attachment_state == 'released' or previous.get('unsupported_midair')
    single = free_tabletop and not independent(cameras, centers if releasing else clear)
    anchored = (previous.get('multiview_depth') or independent(cameras, previous.get('views', {}))
                or str(previous.get('support_source', '')).startswith('multiview'))
    # Retain the full-outline lift test only for a provisional fixed-camera estimate.
    displaced = False
    if single and not anchored and len(observations) == 1 and clear and (post_contact or attachment_state == 'released'):
        name = clear[0]
        prior, mask = silhouette(previous, cameras[name]), measured[name]
        old = previous.get('views', {}).get(name, {})
        if ('wrist' not in name.casefold() and .75*prior.sum() < mask.sum() < 1.35*prior.sum()
                and overlap(mask, prior) < .7 and (not old.get('png') or overlap(mask, decode(old)) < .7)):
            offset = np.argwhere(mask).mean(0) - np.argwhere(prior).mean(0)
            if np.linalg.norm(offset) > max(4, .2*np.sqrt(prior.sum())):
                displaced = overlap(mask, shift(prior, np.rint(offset), order=0)) >= .75
    anchor = previous.get('pose_anchor_xyz_m', previous['xyz_m'])
    support_state = previous.get('support_state')
    single_elevated = single and finite_floor and center[2] > floor + half_height(previous) + .015
    # An inferred table label cannot resolve depth against an elevated multiview measurement.
    keep_anchored_z = (
        single_elevated and anchored and not releasing and support_state in ('on_table', 'dropped')
        and not explicit_support and previous.get('support_source') != 'hint'
    )
    elevated_table_override = (
        free_tabletop and support_state in ('on_table', 'dropped') and finite_floor
        and previous.get('support_source') != 'hint' and not keep_anchored_z
        and (releasing or support_state == 'dropped' or (explicit_support and single_elevated)
             or previous.get('support_source') == 'bearer'
             or center[2] > floor + half_height(previous) + .02)
    )
    if elevated_table_override:
        support = floor
    elif releasing or (free_tabletop and support_state in ('on_table', 'dropped') and previous.get('support_source') == 'hint'):
        support = release_support(previous, frame)
    else:
        support = None
    retain_elevated_z = keep_anchored_z or (
        single_elevated and support_state == 'on_object' and (support is None or support <= floor + .015)
    )
    if retain_elevated_z:
        support = None
        anchor = [*anchor[:2], float(center[2])]
        displaced = False
    landing = support + half_height(previous) if support is not None else None
    # Independent views can measure a fall farther than a small object's normal correction limit.
    stack_landing = None
    if free_tabletop and finite_floor and previous.get('support_source') == 'reacquired_elevated':
        if not single or (
            single_elevated and attachment_state == 'reacquired' and clear and independent(cameras, centers)
            and not inconsistent(triangulate(cameras, centers), floor)
        ):
            stack_landing = floor + half_height(previous)
    if landing is not None:
        anchor = [*anchor[:2], landing]
        if previous.get('unsupported_midair') or center[2] > landing + .015:
            displaced = False
    elif single and not resting and not retain_elevated_z:
        from .tracking import stationary_z
        z = stationary_z(host, frame, previous, measured)
        if z is not None:
            anchor, displaced = [*anchor[:2], z], False
    use_resting = resting or (single and not displaced)
    row['edge_censored'] = bool(clipped and len(observations) - clipped < 2)
    def _velocity_aligned(target_xy):
        if (planar_velocity_xy is None or not isinstance(planar_dt, int) or isinstance(planar_dt, bool)
                or planar_dt < 1 or not (tracking_fix and free_tabletop and use_resting and not row['edge_censored'])):
            return False
        v_raw = np.asarray(planar_velocity_xy, float)
        if v_raw.ndim != 1 or v_raw.size < 2 or not np.isfinite(v_raw[:2]).all():
            return False
        v_prev = v_raw[:2]
        s_prev = float(np.linalg.norm(v_prev))
        if s_prev < 0.0008:
            return False
        t_raw = np.asarray(target_xy, float)
        if t_raw.ndim != 1 or t_raw.size < 2 or not np.isfinite(t_raw[:2]).all():
            return False
        dxy = t_raw[:2] - np.asarray(previous['xyz_m'][:2], float)
        dist = float(np.linalg.norm(dxy))
        if dist < 0.004:
            return False
        speed = dist / planar_dt
        cos_sim = float(np.dot(v_prev, dxy) / max(s_prev * dist, 1e-12))
        return bool(cos_sim >= 0.90 and 0.50 <= speed / s_prev <= 2.00 and speed <= 0.025)

    vel_seed_ok = bool(motion_seed_xy is not None and _velocity_aligned(motion_seed_xy))
    seeded_motion = bool(
        motion_seed_xy is not None and tracking_fix and free_tabletop and use_resting
        and not row['edge_censored']
        and (vel_seed_ok or (first_step_shifted and not confirmed_moving))
    )
    if use_resting and (single or landing is not None):
        seed_xy = np.asarray(motion_seed_xy, float)[:2] if seeded_motion else center[:2]
        center = np.array([seed_xy[0], seed_xy[1], anchor[2]])
    elif seeded_motion:
        seed_xy = np.asarray(motion_seed_xy, float)[:2]
        center = np.array([seed_xy[0], seed_xy[1], anchor[2]])

    def _solve(is_resting: bool):
        def transform(p):
            p = np.r_[p[:2], 0., 0., 0., p[2]] if is_resting else p.copy()
            orientation = Rotation.from_rotvec(p[3:]) * rotation
            rotated = orientation.apply(local)
            if not is_resting:
                p[2] = max(p[2], max(center_floor(floor), floor-.12-rotated[:,2].min()) - center[2])
            return p, orientation, rotated + center + p[:3]

        def residual(p):
            p, _, world = transform(p)
            errors = [d for obs in observations for d in residual_edges(world, *obs)]
            # Resolve underconstrained directions toward the previous measured pose.
            errors.extend(p[:3] / length)
            errors.extend(p[3:] * .5)
            return errors

        # Anchor visual corrections so small errors cannot accumulate.
        scale, minimum, maximum, rot_limit = (.35, .01, .05, .4)
        if tracking_fix:
            scale, minimum, maximum, rot_limit = (.55, .03, .10, .8) if is_resting else (.45, .02, .08, .65)
        translation_limit = np.clip(length * scale, minimum, maximum)
        bnds = np.r_[[translation_limit] * 2, rot_limit] if is_resting else np.r_[[translation_limit] * 3, [rot_limit] * 3]
        drop_slip = bool(landing is not None and (binding.get('slip_detected') or previous.get('unsupported_midair')))
        if post_contact or landing is not None:
            bnds[:2] = .125 if drop_slip else .085  # Leave 5 mm solver margin around radial acceptance limit.
        lower = -bnds
        if landing is not None and not is_resting and center[2] > landing:
            lower[2] = landing - center[2]
        elif stack_landing is not None and not is_resting:
            lower[2] = min(lower[2], stack_landing - center[2])
        fit = least_squares(residual, np.zeros(len(bnds)), bounds=(lower, bnds), loss='soft_l1', max_nfev=120 if tracking_fix else 70)
        rms = float(np.sqrt(np.mean(np.square(residual(fit.x)[:16 * len(observations)]))))
        correction, orientation, _ = transform(fit.x)
        retained_multiview = (
            len(observations) == 1 and anchored and is_resting and not post_contact
            and not row['edge_censored'] and rms <= 3.0
            and (previous.get('asset') or {}).get('status') == 'supported'
        )
        cand = dict(row, xyz_m=(center + correction[:3]).round(5).tolist(),
            quaternion_wxyz=orientation.as_quat(scalar_first=True).round(6).tolist(),
            views=active_views, pose_rms_px=round(rms, 2), measurement_snapshot=frame['sid'],
            pose_resting_constrained=bool(is_resting),
            quality=('conditional' if retained_multiview else 'coarse') if len(observations) == 1 else 'weak' if rms > 6 else 'conditional',
            basis='Rigid asset pose fit; shape held fixed; unobserved directions use prior pose.',
        )
        # A measured landing supersedes the previous stack height before support validation.
        landed = (
            stack_landing is not None and not is_resting and center[2] > stack_landing + .015
            and cand['xyz_m'][2] < center[2] and cand['xyz_m'][2] - half_height(cand) <= floor + .015
        )
        if landed:
            cand.update(support_z_m=floor, support_source='proxy', support_state='dropped')
        errs = geometry_errors(cand, frame, occluders=occluders)
        if sum(np.count_nonzero(~item[3]) for item in observations) < 4:
            errs.append('occluded_pose_underconstrained')
        if not fit.success and not (tracking_fix and rms <= 3.0):
            errs.append('solver_not_converged')
        reliable = tracking_fix and rms <= 3.0 and not any(e.startswith('silhouette_mismatch') for e in errs)
        dropping = landing is not None and landing - .001 <= cand['xyz_m'][2] <= previous['xyz_m'][2] + .02
        at_lower = fit.x <= lower * .98
        if landed or (dropping and not is_resting and center[2] > landing):
            at_lower[2] = False  # Contact with the support plane is a valid endpoint.
        near_limit = np.any((fit.x >= bnds * .98) | at_lower)
        if (not dropping and not landed and abs(correction[2]) > translation_limit) or near_limit and not reliable:
            errs.append('correction_limit')
        clip_limit = .008 if free_tabletop and not post_contact and previous.get('pose_valid', True) else .03
        delta = np.subtract(cand['xyz_m'], anchor)
        if dropping or landed:
            delta[2] = 0.
        if row['edge_censored'] and np.linalg.norm(delta) > clip_limit:
            errs.append('clipped_pose_jump')
        cum_limit = max(.08, length * 1.0) if (tracking_fix and rms <= 3.0) else max(.04, length * .6)
        confirmed_planar = bool(
            tracking_fix and free_tabletop and is_resting and not row['edge_censored'] and rms <= 3.0
            and _velocity_aligned(cand['xyz_m'])
        )
        if dropping:
            if np.linalg.norm(fit.x[:2]) > max(.12 if drop_slip else .08, length):
                errs.append('unconfirmed_cumulative_motion')
        elif landed:
            if (np.linalg.norm(fit.x[:2]) > .08) if post_contact else (free_tabletop and np.linalg.norm(delta[:2]) > cum_limit):
                errs.append('unconfirmed_cumulative_motion')
        elif post_contact:
            if np.linalg.norm(fit.x[:2]) > .08 or abs(cand['xyz_m'][2] - anchor[2]) > cum_limit:
                errs.append('unconfirmed_cumulative_motion')
        elif confirmed_planar:
            if np.linalg.norm(fit.x[:2]) > max(.08, length):
                errs.append('unconfirmed_cumulative_motion')
        elif free_tabletop and np.linalg.norm(np.subtract(cand['xyz_m'], anchor)) > cum_limit:
            errs.append('unconfirmed_cumulative_motion')
        return cand, errs, rms, confirmed_planar, landed

    # A clipped pair can establish a landing, but cannot authorize a lift or tilt.
    clipped_stack = single and stack_landing is not None and not resting
    cand, errors, rms, confirmed_planar, landed = _solve(use_resting and not clipped_stack)
    if clipped_stack and not landed and 'clipped_pose_jump' not in errors:
        cand, errors, rms, confirmed_planar, landed = _solve(True)
    if tracking_fix and landing is None and errors and not use_resting and free_tabletop and {'below_support_prior','correction_limit'}.intersection(errors):
        retry = _solve(True)
        if not retry[1]:
            cand, errors, rms, confirmed_planar, landed = retry
    if errors:
        return rejected(errors, round(rms, 2))
    set_visibility(cand, active_views, frame['sid'], previous, frame.get('step'))
    if attachment_state == 'confirmed' and binding.get('correction_anchor') is not None:
        from .store import wrist
        arm = frame['public']['arms'].get(binding['arm'])
        if arm is not None:
            anchor_tf = np.asarray(binding['correction_anchor'])
            relative = np.linalg.inv(wrist(arm)) @ pose(cand)
            drift = relative_drift(relative, anchor_tf)
            xy = cand['size_m'][:2]
            if ((cand.get('family') in ('cylinder', 'frustum', 'axial', 'tapered') or cand.get('rounded_silhouette'))
                    and max(xy) <= 1.25 * min(xy)
                    and drift['rel_pos_drift_m'] < .008 and drift['rel_rot_drift_deg'] <= MAX_REFIT_ROTATION_DEG
                    and not has_slip_evidence(binding)):
                axis_cos = float(np.clip(abs(np.dot(relative[:3, 2], anchor_tf[:3, 2])), -1.0, 1.0))
                drift = dict(drift, rel_rot_drift_deg=round(float(np.degrees(np.arccos(axis_cos))), 1))
            if coarse_single_view_constant_grip(cand, arm, drift):
                cand.update(xyz_m=previous['xyz_m'], quaternion_wxyz=previous['quaternion_wxyz'],
                            pose_source='kinematic', basis='Single coarse view. Retained the predicted grip pose.')
            elif excessive_drift(drift):
                result = rejected(['attachment_correction_limit'], round(rms, 2))
                result['attachment'] = dict(binding, measured_drift=drift, contact_conflict='relative_pose_drift',
                                            disputed_snapshot=frame['sid'])
                return result
    cand.update(pose_valid=True, pose_rejection=[], fit_failures=0, yaw_deg=canonical_yaw_deg(cand))
    # A failed grasp can leave the measured object at a distant stationary reference.
    if np.linalg.norm(np.subtract(cand['xyz_m'], input_previous['xyz_m'])) <= .02:
        cand = align_equivalent_orientation(cand, input_previous, allow_xy_swap=False)
    if anchored or independent(cameras, clear):
        cand['multiview_depth'] = True
    if clipped_stack and landed:
        anchor = [*anchor[:2], cand['xyz_m'][2]]
    elif (not resting_lift_unmeasured(cand, frame)
            and (displaced or (post_contact and use_resting) or confirmed_planar
                 or (not single and not row['edge_censored'] and rms <= 3.))):
        anchor = [cand['xyz_m'][0], cand['xyz_m'][1], anchor[2]] if (confirmed_planar and single) else cand['xyz_m']
        if attachment_state in ('candidate', 'suspect') and 'reference_pose' in binding:
            cand['attachment'].update(reference_pose=pose(cand).tolist(), reference_anchor=anchor)
    cand['pose_anchor_xyz_m'] = anchor
    return cand
