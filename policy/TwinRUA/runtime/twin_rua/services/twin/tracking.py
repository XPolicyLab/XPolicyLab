"""Incremental geometry updates using depth-ordered silhouettes and SAM masks."""
import time
from io import BytesIO
from statistics import median_high
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
from scipy.spatial.transform import Rotation
from .projection import projected
from .features import features
from .orientation import align_equivalent_orientation
from .reconstruct import plane, reconstruct, seed_orientation
from .relocate import _half_height, support_height
from .attachment import predict, observe as observe_attachment, correct as correct_attachment
from .validation import compatible, usable, decode, half_extents, height_collapse, overlap, silhouette
from .recovery import pixels

def _is_step_int(value):
    return isinstance(value, int) and not isinstance(value, bool)

def _arm_near_object(frame, row, margin=0.04):
    if 'xyz_m' not in row or 'size_m' not in row:
        return False
    try:
        center = np.asarray(row['xyz_m'], float)
        if center.shape != (3,) or not np.isfinite(center).all():
            return False
        extent = half_extents(row) + margin
    except (KeyError, TypeError, ValueError):
        return False
    for arm in (frame.get('public') or {}).get('arms', {}).values():
        pos = (arm.get('control_pose') or {}).get('position')
        if pos is None:
            continue
        tip = np.asarray(pos, float)
        if tip.shape == (3,) and np.isfinite(tip).all() and np.all(np.abs(tip - center) <= extent):
            return True
    return False

def _update_motion_track(host, frame, uid, prev_row, row, state):
    """Maintain confirmed planar velocity strictly for unheld, untouched moving objects."""
    if not features(host).tracking_fix:
        return
    tracks = getattr(host, 'motion_tracks', None)
    if tracks is None:
        tracks = vars(host).setdefault('motion_tracks', {})
    unheld_untouched = (
        not row.get('held_by')
        and not row.get('unsupported_midair')
        and row.get('attachment', {}).get('state') not in ('candidate', 'confirmed', 'suspect', 'released')
        and uid not in getattr(host, 'contact_since_fit', ())
        and not _arm_near_object(frame, row)
        and not _arm_near_object(frame, prev_row)
    )
    if not unheld_untouched or state == 'lost':
        tracks.pop(uid, None)
        row.pop('velocity_xy_m_per_step', None)
        return
    step = frame.get('step')
    prev = tracks.get(uid)
    valid_obs = (
        state in ('tracked', 'refitted')
        and row.get('pose_valid', True)
        and not row.get('edge_censored')
        and _is_step_int(step)
        and 'xyz_m' in row
    )
    if _is_step_int(step) and prev is not None and (step - prev['step']) > 15 and not (valid_obs and state == 'refitted'):
        tracks.pop(uid, None)
        row.pop('velocity_xy_m_per_step', None)
        prev = None
    if not valid_obs:
        return
    def _finite_rms(raw_val):
        if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
            val = float(raw_val)
            if np.isfinite(val):
                return val
        return None

    cur_xyz = [float(v) for v in row['xyz_m']]
    rms = row.get('pose_rms_px') if row.get('pose_rms_px') is not None else row.get('rms_px')
    cur_rms = _finite_rms(rms)
    stored_rms = cur_rms if (cur_rms is not None and cur_rms <= 6.0) else None
    if prev is None:
        prev_step = prev_row.get('last_seen_step')
        if _is_step_int(prev_step) and prev_step < step and 'xyz_m' in prev_row:
            p_raw = prev_row.get('pose_rms_px') if prev_row.get('pose_rms_px') is not None else prev_row.get('rms_px')
            p_val = _finite_rms(p_raw)
            p_rms = p_val if (p_val is not None and p_val <= 6.0) else None
            prev = dict(xyz_m=[float(v) for v in prev_row['xyz_m']], step=prev_step, velocity_xy=None, samples=0, rms=p_rms)
        else:
            tracks[uid] = dict(xyz_m=cur_xyz, step=step, velocity_xy=None, samples=0, rms=stored_rms)
            row.pop('velocity_xy_m_per_step', None)
            return
    prev_rms = _finite_rms(prev.get('rms'))
    # For fresh sample-0 tracks allow <=6px without a prior RMS; once samples>=1 require stable delta <=1.5px.
    rms_ok = cur_rms is not None and (
        cur_rms <= 3.0
        or (
            cur_rms <= 6.0
            and (
                (prev_rms is None and int(prev.get('samples', 0)) == 0)
                or (prev_rms is not None and abs(cur_rms - prev_rms) <= 1.5)
            )
        )
    )
    dt = step - prev['step']
    if dt <= 0:
        return
    dxy = np.asarray(cur_xyz[:2]) - np.asarray(prev['xyz_m'][:2])
    dz = abs(cur_xyz[2] - prev['xyz_m'][2])
    dist = float(np.linalg.norm(dxy))
    speed = dist / dt
    if state == 'refitted' and rms_ok and dz <= 0.006 and dist >= 0.012 and 0.0008 <= speed <= 0.025 and dt <= 60:
        v_new = dxy / dt
        v_old = prev.get('velocity_xy')
        if v_old is not None:
            v_old_arr = np.asarray(v_old, float)[:2]
            s_old = float(np.linalg.norm(v_old_arr))
            cos_sim = float(np.dot(v_old_arr, v_new) / max(s_old * speed, 1e-12))
            ratio = speed / max(s_old, 1e-12)
            if cos_sim >= 0.90 and 0.50 <= ratio <= 2.00:
                v_est = (0.5 * v_old_arr + 0.5 * v_new).tolist()
                samples = int(prev.get('samples', 1)) + 1
            else:
                v_est = v_new.tolist()
                samples = 1
        else:
            v_est = v_new.tolist()
            samples = 1
        tracks[uid] = dict(xyz_m=cur_xyz, step=step, velocity_xy=v_est, samples=samples, rms=stored_rms)
        if samples >= 2:
            row['velocity_xy_m_per_step'] = [round(v_est[0], 5), round(v_est[1], 5)]
        else:
            row.pop('velocity_xy_m_per_step', None)
    elif (dist < 0.004 and dt >= 2) or dt > 15:
        tracks[uid] = dict(xyz_m=cur_xyz, step=step, velocity_xy=None, samples=0, rms=stored_rms)
        row.pop('velocity_xy_m_per_step', None)

def _head_rgb(frame):
    return frame.get('_tracking_head_rgb', {}).get('arr', pixels(frame, 'head'))

def _stationary_camera(frame, row):
    if not row.get('held_by') and row.get('attachment', {}).get('state') not in ('candidate','confirmed','suspect','released'):
        return frame.get('public', {}).get('cameras', {}).get('head', {}).get('T_world_from_optical')

def _stationary_head_check(host, frame, uid, row, robot_head=None, occluder_head=None, observed=None):
    """Compare fixed-head pixels outside robot and other body silhouettes."""
    ref = getattr(host, 'stationary_head_ref', {}).get(uid)
    camera = _stationary_camera(frame, {} if observed is not None else row)
    if ref is None or camera is None:
        return None
    t_ref, mask, _, xyz = ref
    rgb = _head_rgb(frame)
    if rgb is None or rgb.shape[:2] != mask.shape or not np.allclose(camera, t_ref, atol=1e-4):
        return None
    # Keep just the reference pixels per UID, even through a long loss.
    sample, z = host.head_samples[uid]
    diff = np.abs(rgb[mask].astype(float) - sample).mean(1)
    if observed is not None:
        shared = observed[mask]
        if shared.sum() >= max(40, .7*observed.sum(), .25*len(shared)) and np.mean(diff[shared] < 15) > .55:
            return z
        return None
    if row.get('xyz_m') != xyz:
        return None
    visible = np.ones(len(diff), bool)
    for cover in (robot_head, occluder_head):
        if cover is not None and cover.shape == mask.shape:
            visible &= ~cover[mask]
    if visible.sum() < 40 or visible.mean() < .35:
        return 'occluded'
    if diff[visible].mean() < 12 and np.percentile(diff[visible], 90) < 28:
        return 'tracked'

def _record_stationary_head(host, frame, uid, row, mask):
    camera = _stationary_camera(frame, row)
    if camera is None or mask is None or mask.sum() < 40 or not row.get('pose_valid', True) or row.get('identity_state') == 'unresolved':
        return
    rgb = _head_rgb(frame)
    if rgb is not None and rgb.shape[:2] == mask.shape:
        vars(host).setdefault('head_samples', {})[uid] = rgb[mask], row.get('pose_anchor_xyz_m', row['xyz_m'])[2]
        vars(host).setdefault('stationary_head_ref', {})[uid] = (np.array(camera), mask.copy(), frame['sid'], list(row['xyz_m']))

def stationary_z(host, frame, row, masks):
    uid, mask = row.get('uid'), masks.get('head')
    ref = getattr(host, 'stationary_head_ref', {}).get(uid)
    if ref and not row.get('held_by'):
        return _stationary_head_check(host, frame, uid, row, observed=ref[1] if mask is None else mask)
    if mask is not None and not row.get('held_by'):
        view = row.get('views', {}).get('head', {})
        if view.get('png') and (mask & decode(view)).sum() >= .8*mask.sum():
            return row.get('pose_anchor_xyz_m', row['xyz_m'])[2]

def clear_missing(row, sid, *, identity=False):
    fresh = identity or row.get('pose_valid') or row.get('identity_verified_snapshot') == sid
    if fresh and row.get('maintainer_missing', {}).get('snapshot') != sid:
        row.pop('maintainer_missing', None)

def update(host,f,limits,force_refit=False):
    start=time.monotonic()
    f.setdefault('table_support_z_m', getattr(host, 'table_support_z_m', None))
    previous=host.rows
    feat=features(host)
    rows=predict(previous,f,host.prior,thin_grip=feat.thin_grip_fix)
    if hasattr(host, '_burst_post_release'):
        from .relocate import release_candidates
        f['_burst_candidates'] = release_candidates(host, f, rows)
    cams=f['public']['cameras']
    predicted,robot,fractions=projected(f,rows,host.robot,visual_exclusion=feat.robot_visual_mask)
    head = next(iter(cams))
    gray = np.asarray(Image.open(BytesIO(f['rgb'][head])).convert('L'), np.int16)
    changed = host.last_gray is not None and host.last_gray.shape == gray.shape
    unexplained = (np.abs(gray-host.last_gray)>15 if changed else np.ones(gray.shape,bool)) & ~robot[head]
    f['changed'] = {head:unexplained.copy()} if changed else {}
    ts=time.monotonic()
    from .observations import collect
    masks,by_camera,confidence,ious,prompt_count=collect(host,f,rows,predicted,robot,fractions,limits)
    sam_seconds=time.monotonic()-ts
    recovery_enabled = feat.recovery
    observe_attachment(rows, f, masks, robot, robust=recovery_enabled, thin_grip=feat.thin_grip_fix)
    # Visual disagreement can also break a confirmed binding after mask collection.
    if '_burst_candidates' in f:
        f['_burst_candidates'] = release_candidates(host, f, rows)

    def _optical_z_bounds(obj_row, cam):
        t = cam.get('T_world_from_optical') if isinstance(cam, dict) else None
        if t is None or 'xyz_m' not in obj_row or 'size_m' not in obj_row:
            return None
        try:
            tm = np.asarray(t, float)
            xyz_o = np.asarray(obj_row['xyz_m'], float)
            sz_o = np.asarray(obj_row['size_m'], float)
            if tm.shape != (4, 4) or xyz_o.shape != (3,) or sz_o.shape != (3,):
                return None
            if not (np.isfinite(tm).all() and np.isfinite(xyz_o).all() and np.isfinite(sz_o).all()):
                return None
            cam_z = tm[:3, 2]
            zc = float((xyz_o - tm[:3, 3]) @ cam_z)
            lo_off = -0.5 * float(np.linalg.norm(sz_o))
            hi_off = -lo_off
            q = obj_row.get('quaternion_wxyz')
            if q is not None:
                qa = np.asarray(q, float)
                if qa.shape == (4,) and np.isfinite(qa).all() and float(np.linalg.norm(qa)) > 1e-6:
                    rot_o = Rotation.from_quat(qa, scalar_first=True).as_matrix()
                    n = rot_o.T @ cam_z
                    hs = 0.5 * np.abs(sz_o)
                    fam_o = obj_row.get('family')
                    if fam_o in ('cylinder', 'axial'):
                        h_ext = float(np.hypot(hs[0] * n[0], hs[1] * n[1]) + hs[2] * abs(n[2]))
                        lo_off, hi_off = -h_ext, h_ext
                    elif fam_o in ('frustum', 'tapered'):
                        # Exact asymmetric support over canonical cross-sectional rings matching fit.py:vertices().
                        rings = ((-hs[2], 0.66), (hs[2], 1.0)) if fam_o == 'frustum' else ((-hs[2], 1.0), (0.0, 1.0), (hs[2], 1.0 / 3.0))
                        rad_proj = float(np.hypot(hs[0] * n[0], hs[1] * n[1]))
                        nz = float(n[2])
                        lo_off = min(zr * nz - rs * rad_proj for zr, rs in rings)
                        hi_off = max(zr * nz + rs * rad_proj for zr, rs in rings)
                    elif fam_o == 'ellipsoid':
                        h_ext = float(np.linalg.norm(hs * n))
                        lo_off, hi_off = -h_ext, h_ext
                    else:
                        h_ext = float(np.abs(n) @ hs)
                        lo_off, hi_off = -h_ext, h_ext
            return zc + lo_off, zc + hi_off
        except (TypeError, ValueError):
            return None

    def foreground(uid, name):
        cover = robot[name].copy()
        cam = cams.get(name)
        uid_bounds = _optical_z_bounds(rows[uid], cam) if uid in rows else None
        for other in rows:
            if other == uid:
                continue
            prev_other = previous[other]
            if (usable(prev_other)
                    or (prev_other.get('tracking') in ('tracked', 'refitted', 'occluded')
                        and not prev_other.get('merged_into')
                        and not prev_other.get('missing')
                        and not prev_other.get('released_unseen')
                        and not prev_other.get('unsupported_midair')
                        and prev_other.get('pose_valid') is True
                        and prev_other.get('identity_state') != 'unresolved'
                        and (prev_other.get('admission') or {}).get('state') != 'rejected'
                        and prev_other.get('quality') not in ('rejected', 'release_unverified'))):
                if uid_bounds is not None:
                    other_bounds = _optical_z_bounds(rows[other], cam)
                    # A peer strictly behind `uid` along camera optical +Z cannot physically occlude `uid`.
                    if other_bounds is not None and other_bounds[0] > uid_bounds[1] + 1e-6:
                        continue
                cover |= predicted[other, name]
                if name in masks[other]:
                    cover |= masks[other][name]
        return cover

    def covered(uid, row):
        # No projected pixels can also mean out of frame. Require foreground
        # over a real projection and no usable unobstructed view.
        hidden = False
        for name, camera in cams.items():
            if 'size_m' not in row or camera.get('intrinsic_K') is None:
                hidden |= bool(robot[name].all())
                continue
            full = silhouette(row, camera)
            if not full.any():
                continue
            visible = full & ~foreground(uid, name)
            if visible.sum() >= 40 and visible.sum() >= .45 * full.sum():
                return False
            hidden |= bool((full & ~visible).any())
        return hidden

    def stationary(uid, row, *, before_fit=False):
        if 'head' not in robot or uid not in getattr(host, 'stationary_head_ref', {}):
            return None
        prior = host.stationary_head_ref[uid][1]
        cover = foreground(uid, 'head')
        observed = masks[uid].get('head')
        if cover.shape != prior.shape:
            return None
        # A missing mask needs actual overlap. For a clipped mask allow the
        # same foreground border as the pose fitter, but reject lateral shifts.
        if not cover[prior].any() and (observed is None or not binary_dilation(cover, iterations=7)[prior].any()):
            return None
        if observed is not None and (observed & ~prior).sum() > .15 * observed.sum():
            return None
        # With no visible prior pixels, let the fit report any rejection.
        if before_fit and masks[uid] and cover[prior].all():
            return None
        return _stationary_head_check(host, f, uid, row, occluder_head=cover)

    updates=[];retained=[];states={}
    motion_seeds = (f.get('_motion_seeds') or {}) if feat.tracking_fix else {}
    motion_shifted_uids = (f.get('_motion_shifted_uids') or set()) if feat.tracking_fix else set()
    motion_tracks = (getattr(host, 'motion_tracks', None) or {}) if feat.tracking_fix else {}
    step_now = f.get('step')
    for uid,row in rows.items():
        scores=ious[uid]
        contacted = uid in getattr(host, 'contact_since_fit', ())
        post_contact = not row.get('held_by') and (contacted or row.get('attachment',{}).get('state') in ('candidate','suspect'))
        if recovery_enabled and masks[uid]:
            row['identity_verified_snapshot'] = f['sid']
            row.pop('identity_limitation', None)
        elif recovery_enabled and uid in f.get('identity_rejections', {}):
            row['identity_limitation'] = sorted(f['identity_rejections'][uid])[0]
        moved_hand = any(row.get(k) != previous[uid].get(k) for k in ('held_by','xyz_m','quaternion_wxyz','attachment'))
        untouched = (not row.get('held_by') and not contacted and not post_contact and not row.get('unsupported_midair')
                     and row.get('attachment', {}).get('state') not in ('candidate', 'confirmed', 'suspect', 'released'))
        motion_seed_xy = motion_seeds.get(uid) if untouched else None
        first_step_shifted = bool(uid in motion_shifted_uids and motion_seed_xy is not None)
        track = motion_tracks.get(uid) if untouched else None
        track_vel, track_dt, confirmed_moving = None, None, False
        if (isinstance(track, dict) and track.get('velocity_xy') is not None
                and _is_step_int(step_now) and _is_step_int(track.get('step'))
                and 1 <= step_now - track['step'] <= 60 and not _arm_near_object(f, row)):
            track_vel = track['velocity_xy']
            track_dt = step_now - track['step']
            confirmed_moving = int(track.get('samples', 0)) >= 2
        low_score = not scores or max(scores) < limits.get('track_iou', .7)
        static_state = stationary(uid, previous[uid], before_fit=True) if untouched and low_score and motion_seed_xy is None else None
        if uid in f.get('_burst_candidates', {}) or row.get('pending_post_release_burst'):
            state = 'occluded' if row.get('pending_post_release_burst') else 'uncertain'
        elif static_state and (previous[uid].get('pose_valid', True) or not masks[uid]):
            state = static_state
            if state == 'tracked':
                row.update(pose_valid=True, pose_rejection=[], fit_failures=0)
                clear_missing(row, f['sid'])
                if not row.get('candidates'):
                    row.update(identity_state='observed')
                    row.pop('identity_limitation', None)
        elif (not post_contact and not row.get('unsupported_midair') and not low_score and not force_refit
              and motion_seed_xy is None
              and (row.get('pose_valid',True) or (feat.tracking_fix and not row.get('held_by')
                   and row.get('attachment',{}).get('state') not in ('released',)))
              and not (len(masks[uid])>=2 and ((row.get('asset') or {}).get('status')=='provisional'
                       or row.get('quality') not in ('conditional','fit')))):
            if feat.tracking_fix and not row.get('pose_valid', True):
                row.update(pose_valid=True, pose_rejection=[], fit_failures=0)
            state='tracked'
        elif masks[uid]:
            # Ignore weak matches relative to the best supported view.
            ordered=sorted(masks[uid],key=lambda n:-by_camera[uid][n])
            best=by_camera[uid][ordered[0]]
            evidence={n:masks[uid][n] for n in ordered if by_camera[uid][n]>=best*.3}
            prior_fit = seed_orientation(dict(label=row['label'], family=row['family'],
                                              support_z_m=support_height(row, rows, host, f)), row)
            if row.get('held_by'):
                prior_fit['support_z_m']=row['xyz_m'][2]-row['size_m'][2]/2
            if row.get('asset'):
                from .pose_fit import fit_pose
                from .reconstruct import evidence as mask_evidence
                revised=fit_pose(row,f,{n:mask_evidence(mask,'sam_tracking')[0] for n,mask in evidence.items()},
                                 occluders=robot,tracking_fix=feat.tracking_fix,post_contact=post_contact,host=host,
                                 motion_seed_xy=motion_seed_xy if feat.tracking_fix else None,
                                 first_step_shifted=bool(first_step_shifted and feat.tracking_fix),
                                 confirmed_moving=bool(confirmed_moving and feat.tracking_fix),
                                 planar_velocity_xy=track_vel if feat.tracking_fix else None,
                                 planar_dt=track_dt if feat.tracking_fix else None)
            else:
                revised = align_equivalent_orientation(reconstruct(f, evidence, prior_fit), row)
            row.update(revised)
            state='refitted' if row.get('pose_valid',True) else 'uncertain'
            if state == 'refitted' and motion_seed_xy is not None:
                by_camera[uid] = {n: overlap(m, silhouette(row, cams[n])) for n, m in masks[uid].items()}
                ious[uid] = [by_camera[uid].get(n, 0.) for n in cams if n in masks[uid]] + [0.] * max(0, len(ious[uid]) - len(masks[uid]))
            if state == 'uncertain' and untouched and (static_state or (static_state := stationary(uid, previous[uid]))):
                for key in ('xyz_m', 'pose_anchor_xyz_m', 'quaternion_wxyz', 'size_m', 'yaw_deg',
                            'rpy_deg', 'orientation', 'measurement_snapshot', 'quality'):
                    if key in previous[uid]:
                        row[key] = previous[uid][key]
                state = static_state
                if state == 'tracked':
                    row.update(pose_valid=True, pose_rejection=[], fit_failures=0)
                    clear_missing(row, f['sid'])
            # Rebuild provisional shapes only from validated multiview evidence.
            step=f.get('step') or f.get('state') or 0
            recovery=getattr(host,'recovery_steps',{})
            provisional=(row.get('asset') or {}).get('status')!='supported'
            if (state != 'occluded' and row.get('attachment',{}).get('state') not in ('candidate','confirmed','suspect','released')
                    and len(evidence)>=2 and (provisional or row.get('fit_failures',0)>=3)
                    and step-recovery.get(uid,-10)>=10):
                recovery[uid]=step;host.recovery_steps=recovery
                spec = dict(label=row['label'], family=row['family'], support_z_m=prior_fit['support_z_m'])
                candidate = reconstruct(f, evidence, seed_orientation(spec, row))
                candidate = align_equivalent_orientation(candidate, row)
                if height_collapse(row, candidate):
                    row['thickness_uncertain'] = True
                elif usable(candidate) and candidate.get('rms_px',float('inf'))<=3 and compatible(row,candidate):
                    from .identity import associate
                    from twin_rua.services.environment.contracts import RequestRejected
                    try:match=associate(f,candidate,rows,uid,
                                        anchors=host.appearance_references if recovery_enabled else None,
                                        guard=feat.identity_guard)
                    except RequestRejected:match=None
                    if match:
                        if row.get('held_by'):candidate['held_by']=row['held_by']
                        row.pop('pose_resting_constrained', None)
                        row.update(candidate,geometry_recovery=True,fit_failures=0)
                        state='refitted'
        else:
            hidden = covered(uid, row)
            if hidden and not row.get('unsupported_midair'):
                state = 'occluded'
            else:
                host.misses[uid] = host.misses.get(uid, 0) + 1
                limit = 1 if row.get('unsupported_midair') and not hidden else limits.get('lost_frames', 3)
                state = 'lost' if host.misses[uid] >= limit else 'uncertain'
                if state == 'lost' and not row.get('held_by'):
                    row.update(identity_state='unresolved', pose_valid=False)
        # A rejected metric fit does not erase observed identity.
        if state == 'occluded' and static_state == 'occluded':
            masks[uid].clear()
            row['pose_source'] = 'last_observation'
        if masks[uid]:
            clear_missing(row, f['sid'])
            if row.get('pose_valid', True) and (not row.get('candidates')
                                                or row.get('identity_verified_snapshot') == f['sid']):
                row['identity_state'] = 'observed'
            if not row.get('unsupported_midair') and row.get('attachment',{}).get('state') not in ('candidate','confirmed','suspect'):
                row['pose_source']='vision' if row.get('pose_valid',True) else 'last_observation'
        elif row.get('attachment',{}).get('state')=='confirmed':
            row['identity_state']='retained'
            state='occluded'
        elif state=='lost' or (recovery_enabled and row.get('identity_limitation')):
            row['identity_state']='unresolved'
        correct_attachment(row, f, require_identity=recovery_enabled)
        if state not in ('lost','uncertain'):host.misses[uid]=0
        # Predicted silhouettes are never recorded as measured visibility.
        states[uid]=state
        prior_state = host.track_states.get(uid)
        state_changed = state != prior_state and (state != 'tracked' or prior_state in ('lost', 'uncertain'))
        identity_changed = ((recovery_enabled or previous[uid].get('identity_state') == 'unresolved'
                             or previous[uid].get('maintainer_missing'))
                            and any(row.get(k) != previous[uid].get(k) for k in
                                    ('identity_limitation', 'identity_state', 'maintainer_missing')))
        fit_changed = state == 'occluded' and any(row.get(k) != previous[uid].get(k)
                                                  for k in ('pose_valid', 'fit_failures', 'pose_rejection'))
        if state != 'lost':
            _update_motion_track(host, f, uid, previous[uid], row, state)
        vel_changed = row.get('velocity_xy_m_per_step') != previous[uid].get('velocity_xy_m_per_step')
        if state in ('refitted', 'uncertain', 'lost') or moved_hand or identity_changed or fit_changed or state_changed or vel_changed:
            row.update(uid=uid,tracking=state)
            updates.append(row)
        else:retained.append(uid)
    if feat.relocate:
        relocate_stale(host,f,rows,states,masks,by_camera,robot,predicted,limits,updates,retained)
        for uid, rep in (getattr(host, 'relocation_reports', None) or {}).items():
            if rep.get('accepted') and uid in rows and states.get(uid) == 'refitted':
                _update_motion_track(host, f, uid, previous[uid], rows[uid], 'refitted')
    for uid, row in rows.items():
        if states.get(uid) == 'lost':
            _update_motion_track(host, f, uid, previous[uid], row, 'lost')
    for uid, row in rows.items():
        if states[uid] in ('tracked', 'refitted') and 'head' in masks[uid]:
            _record_stationary_head(host, f, uid, row, masks[uid]['head'])
        elif (feat.tracking_fix and states[uid] == 'tracked' and 'head' in (row.get('views') or {})
              and uid not in getattr(host, 'stationary_head_ref', {})):
            _record_stationary_head(host, f, uid, row, decode(row['views']['head']) & ~robot.get('head', False))
    remember_tracking(host,f,rows,states,masks,by_camera,fractions,confidence)
    for uid,row in rows.items():
        if usable(row):unexplained &= ~predicted[uid,head]
    host.last_gray=gray
    host.track_states=states
    moving_uids = sorted(u for u, row in rows.items() if row.get('velocity_xy_m_per_step') is not None)
    host.log('tracking',snapshot=f['sid'],objects=len(rows),**{s:list(states.values()).count(s) for s in
             ('tracked','refitted','occluded','lost','uncertain')},iou=[round(v,4) for vs in ious.values() for v in vs],
             iou_by_uid=by_camera,states=states,added=0,
             moving_count=len(moving_uids),moving_uids=moving_uids,
             visible={u:{n:round(fractions[u,n],4) for n in cams} for u in rows},
             prompts=prompt_count,sam_requests=getattr(host.sam,'physical_requests',1) if prompt_count else 0,
             sam_s=sam_seconds,host_s=time.monotonic()-start)
    return updates,retained,bool(not rows or unexplained.mean()>.015)

def relocate_stale(host,f,rows,states,masks,by_camera,robot,predicted,limits,updates,retained):
    """RD_TWIN_RELOCATE: wide search for stale rows; accepted rows become refitted updates."""
    host.relocation_reports = {}
    if features(host).queue_coalesce:
        lag = max(0, len(getattr(host, 'ids', ())) - getattr(host, 'covered', 0))
        if lag > 2:
            host.log('relocate_skipped_lag', snapshot=f['sid'], lag=lag)
            return
    from twin_rua.services.environment.contracts import RequestRejected
    from .identity import ProposalRejected
    from .relocate import relocate
    from .validation import overlap, silhouette
    try:
        reports=relocate(host,f,rows,states,masks,robot,predicted,f.get('changed',{}),limits)
    except (ProposalRejected, RequestRejected) as exc:
        host.log('relocate_rejected', snapshot=f['sid'], error=str(exc))
        return
    skipped = {uid: r['rejection'] for uid, r in reports.items() if r.get('skipped')}
    if skipped:
        host.log('relocate_skipped', snapshot=f['sid'], reasons=skipped)
    for uid,report in reports.items():
        if not report.get('accepted'):continue
        row=rows[uid]
        by_camera[uid]={n:overlap(m,silhouette(row,f['public']['cameras'][n])) for n,m in masks[uid].items()}
        correct_attachment(row,f,require_identity=features(host).recovery)
        states[uid]='refitted';host.misses[uid]=0
        row.update(uid=uid,tracking='refitted')
        if uid in retained:retained.remove(uid)
        if not any(r is row for r in updates):updates.append(row)
    host.relocation_reports=reports

def _probe_height(host, frame, rows, mount, bounds):
    """Accept a stopped descent only when its commanded pose is available."""
    action = frame.get('action') or {}
    if not getattr(host, 'prior', None) or action.get('execution_status') not in ('partial', 'completed'):
        return
    command = action.get('command') or action
    if not isinstance(command, dict) or action.get('action') == 'release':
        return
    commands = {command['arm']: command} if command.get('arm') is not None else command.get('arms')
    if not isinstance(commands, dict):  # Legacy release lists carry no descent targets.
        return
    for name, arm in frame['public']['arms'].items():
        before = host.prior['public']['arms'].get(name)
        requested = commands.get(name) or {}
        target = (requested.get('pose') or {}).get('position')
        target_z = target[2] if target is not None else requested.get('target_z_m')
        if not before or target_z is None or any(r.get('held_by') == name for r in rows.values()):
            continue
        pose = arm['control_pose']
        pos = np.asarray(pose['position'])
        if pos[2] >= before['control_pose']['position'][2] or not target_z <= pos[2] - .008:
            continue
        hand = (getattr(host, 'robot', None) or {}).get('arms', {}).get(name, {}).get('hand', {})
        minimum = arm.get('min_opening_m', hand.get('opening_model', {}).get('min_opening_m'))
        gap = arm.get('gripper_opening_m')
        if minimum is None or gap is None or not gap <= minimum + .002:
            continue
        if any(np.linalg.norm(pos[:2] - np.clip(pos[:2], lo[:2], hi[:2])) <= .03 for lo, hi in bounds.values()):
            continue
        geometry = hand.get('contact_geometry', {})
        if not geometry.get('fingers'):
            continue
        # Project each translated finger bound onto world Z at the measured orientation.
        z_axis = Rotation.from_quat(pose['quaternion'], scalar_first=True).as_matrix()[2]
        bottoms = []
        for finger in geometry['fingers'].values():
            shift = (gap - geometry['reference_opening_m']) * np.asarray(finger['translation_per_gap_m'])
            limits = np.asarray(finger['finger_bounds_m']) + shift
            bottoms.append(pos[2] + (limits * z_axis).min(axis=0).sum())
        bottom = float(min(bottoms))
        if mount - .06 <= bottom <= mount + .06:
            return bottom

def _update_table_support(host, frame, rows, states, masks, bounds):
    arms = frame['public']['arms']
    if not arms or any(arm.get('T_world_from_root') is None for arm in arms.values()):
        return
    mount = plane(arms)
    prev_table = getattr(host, 'table_support_z_m', None)
    if prev_table is not None and not mount - .06 <= prev_table <= mount + .06:
        prev_table = None
    probe = _probe_height(host, frame, rows, mount, bounds)
    if probe is not None:
        host._table_probe_z_m = probe
    else:
        probe = getattr(host, '_table_probe_z_m', None)
    if probe is not None and not mount - .06 <= probe <= mount + .06:
        probe = None
    calibrated = {n for n, c in frame['public'].get('cameras', {}).items()
                  if c.get('intrinsic_K') is not None and c.get('T_world_from_optical') is not None}
    candidates = {}
    censored_above = False
    for uid, row in rows.items():
        rms = row.get('pose_rms_px', row.get('rms_px'))
        source = row.get('support_source')
        if (states[uid] not in ('tracked', 'refitted') or uid in getattr(host, 'contact_since_fit', ())
                or row.get('held_by') or not row.get('pose_valid') or row.get('size_m') is None
                or source in ('hint', 'bearer', 'reacquired_elevated')
                or row.get('support_state') in ('on_object', 'in_air')
                or row.get('edge_censored') or row.get('thickness_uncertain')
                or row.get('attachment', {}).get('state') in ('candidate', 'confirmed', 'suspect', 'released')
                or rms is None or not rms <= 2.5
                or len(calibrated.intersection(masks[uid], row.get('visible_cameras', ()))) < 2):
            continue
        moving = states[uid] == 'refitted' and np.linalg.norm(np.subtract(row['xyz_m'], host.rows[uid]['xyz_m'])) > .005
        if moving and (not row.get('multiview_depth') or row.get('pose_resting_constrained')):
            continue
        bottom = row['xyz_m'][2] - _half_height(row)
        if not mount - .06 <= bottom <= mount + .06:
            continue
        prior = row.get('support_z_m')
        above_prior = source in (None, 'proxy') and prior is not None and bottom > prior + .008
        if above_prior and (prev_table is not None or prior != mount):
            censored_above = True
            continue
        if (prev_table is not None and bottom > prev_table + .008
                and (probe is None or abs(bottom - probe) > .006 + 1e-9)):
            continue
        candidates[uid] = bottom, moving, above_prior
    samples = []
    for uid, (bottom, moving, above_prior) in candidates.items():
        # A moving multiview fit can corroborate another object's height, but cannot set the plane.
        if moving:
            continue
        if (prev_table is None and (above_prior or bottom > mount + .015)
                and (probe is None or abs(bottom - probe) > .006 + 1e-9)
                and not any(other != uid and abs(z - bottom) <= .008 for other, (z, _, _) in candidates.items())):
            censored_above = True
            continue
        samples.append(bottom)
    if probe is not None:
        samples.extend([probe] * 5)
    elif prev_table is not None and len(samples) < 3:
        samples.extend([prev_table] * 2)
    # Avoid biasing the initial median down when only the upper tail was censored.
    median = median_high if censored_above and prev_table is None and probe is None else np.median
    host.table_support_z_m = float(median(samples)) if samples else None
    frame['table_support_z_m'] = host.table_support_z_m

def remember_tracking(host,f,rows,states,masks,scores,fractions,confidence):
    """Retain evidence for this exposure and contact history since a metric fit."""
    dirty=getattr(host,'contact_since_fit',set())
    bounds={}
    for uid,row in rows.items():
        if 'size_m' not in row:continue
        old=host.rows[uid]
        def box(r):
            center=np.asarray(r['xyz_m'])
            extent=half_extents(r)
            return center-extent,center+extent
        lo,hi=box(row);before,after=box(old)
        bounds[uid]=(np.minimum(lo,before),np.maximum(hi,after))
    moving={u for u,r in rows.items() if states[u]=='refitted' or r.get('held_by') or host.rows[u].get('held_by')}
    for uid,(lo,hi) in bounds.items():
        if states[uid]=='refitted':dirty.discard(uid)
        if uid in moving and (rows[uid].get('held_by') or host.rows[uid].get('held_by')):dirty.add(uid)
        for name,arm in f['public']['arms'].items():
            tip=np.asarray(arm['control_pose']['position'])
            old=np.asarray(host.prior['public']['arms'][name]['control_pose']['position']) if host.prior else tip
            if np.all(np.maximum(tip,old)>=lo-.012) and np.all(np.minimum(tip,old)<=hi+.012):dirty.add(uid)
        for other in moving-{uid}:
            a,b=bounds[other]
            if np.all(a<=hi+.005) and np.all(b>=lo-.005):dirty.add(uid)
    host.contact_since_fit=dirty
    _update_table_support(host, f, rows, states, masks, bounds)
    f['track_masks'] = {u: masks[u] for u in rows if states[u] == 'tracked'}
    host.mask_evidence={u:dict(row=host.rows[u],masks=masks[u],iou=scores[u],scores=confidence[u],
                               visible={n:fractions[u,n] for n in masks[u]},sid=f['sid'],version=getattr(host,'version',0)+1,state=states[u])
                        for u in rows}

def stationary_match(host,frame,camera,prompt,coordinates,min_score):
    frame.setdefault('table_support_z_m', getattr(host, 'table_support_z_m', None))
    if getattr(host, 'prior', None) and frame['sid'] == host.prior['sid']:
        frame['changed'] = host.prior.get('changed', {})
    evidence=getattr(host,'mask_evidence',{})
    matches=[]
    for uid,row in host.rows.items():
        item=evidence.get(uid)
        if prompt and prompt.casefold() not in (uid.casefold(),row['label'].casefold()):continue
        def _pixel_in_mask(mask, px):
            r, c = int(round(px[0])), int(round(px[1]))
            return 0 <= r < mask.shape[0] and 0 <= c < mask.shape[1] and bool(mask[r, c])
        if coordinates and (not item or item['sid']!=frame['sid'] or
                not all(o['camera'] in item['masks'] and _pixel_in_mask(item['masks'][o['camera']], o['pixel']) for o in coordinates)):continue
        matches.append(uid)
    if len(matches)!=1:return
    uid=matches[0];item=evidence.get(uid);row=host.rows[uid]
    if (not item or item['sid']!=frame['sid'] or row is not item['row'] or item['state']!='tracked'
        or row.get('quality') not in ('fit','weak','conditional') or uid in host.contact_since_fit
        or row.get('held_by') or camera not in item['masks']):return
    limits=host.controls()
    if min(item['iou'].values())<limits.get('track_iou',.7) or min(item['visible'].values())<limits.get('min_visible',.3):return
    if prompt and item['scores'][camera]<min_score:return
    return row,item
