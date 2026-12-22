"""Bounded support-plane search for stale tracks with exclusive, verified material."""
from __future__ import annotations

import time

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from twin_rua.services.environment.contracts import RequestRejected
from .orientation import align_equivalent_orientation
from .recovery import pixels, signature, appearance_conflict
from .validation import table_plane, half_extents, hollow, independent, decode, appearance, chroma, compatible, material_mask, overlap, silhouette, usable
from .identity import ProposalRejected, in_drop_column, owners as mask_owners
from .attachment import half_height, release_support

CARRIED = ('candidate', 'confirmed', 'suspect')
PIXEL_COLOR_DISTANCE = .05
MAX_ROWS = 4
MAX_POINTS = 3
OLD_PLACE_MATCH = .5
YAW_STARTS = tuple(np.arange(8) * np.pi / 4)

def _single_view_candidate(row):
    return (row.get('admission', {}).get('state') == 'candidate'
            and row.get('quality') == 'coarse' and row.get('depth_uncertain')
            and not row.get('multiview_depth') and len(row.get('visible_cameras') or ()) <= 1)

def triggered(row, misses, limits, *, post_contact=False, focused=False, changed=False):
    """Why a row needs a wide search, or None."""
    if row.get('pending_post_release_burst') or row.get('merged_into') or row.get('held_by') or 'size_m' not in row or not row.get('asset'):
        return None
    attachment = row.get('attachment', {}).get('state')
    if attachment in CARRIED or row.get('admission', {}).get('state') == 'rejected':
        return None
    if row.get('unsupported_midair') or (attachment == 'unresolved' and row.get('attachment', {}).get('contact_conflict')):
        return 'released'
    if (attachment == 'released' or post_contact) and not row.get('pose_valid', True):
        return 'released' if attachment == 'released' else 'post_contact'
    if _single_view_candidate(row):
        if 'xyz_m' not in row:
            return None
        if changed or row.get('velocity_xy_m_per_step') is not None:
            return 'motion'
        if focused:
            return 'focused'
    if row.get('tracking') == 'lost' or misses >= limits.get('lost_frames', 3):
        return 'lost'
    return 'fit_rejected' if row.get('fit_failures', 0) >= limits.get('relocate_after_failures', 2) else None

def _half_height(row):
    return float(half_extents(row)[2])

def support_height(row, rows, host=None, frame=None):
    """Keep distinct support priors, replacing the original mount default when calibrated."""
    from .reconstruct import plane, table_plane, validated_support
    if row.get('release_support_z_m') is not None:
        return row['release_support_z_m']
    prior = row.get('support_z_m')
    mount = plane((frame or {}).get('public', {}).get('arms', {}))
    proxy = table_plane(frame or {}, host)
    if mount is not None and prior is not None and abs(prior-mount) < 1e-5:
        return proxy
    height = validated_support(proxy, prior, row.get('support_source'))
    if height is not None:
        return height
    known = [z for r in rows.values() if not r.get('held_by')
             and (z := validated_support(None, r.get('support_z_m'), r.get('support_source'))) is not None]
    return float(np.median(known)) if known else None

def ray_plane(camera, pixel, height):
    """World point where the ray through a (row, col) pixel meets z = height."""
    k, t = np.asarray(camera['intrinsic_K']), np.asarray(camera['T_world_from_optical'])
    direction = t[:3, :3] @ np.linalg.solve(k, [pixel[1], pixel[0], 1.])
    if abs(direction[2]) < 1e-6:
        return None
    scale = (height - t[2, 3]) / direction[2]
    return None if scale <= 0 else t[:3, 3] + scale * direction

def _centroid(mask):
    y, x = np.nonzero(mask)
    i = np.argmin((y - y.mean())**2 + (x - x.mean())**2)
    return int(y[i]), int(x[i])

def _untouched(host, uid, reason):
    return reason not in ('released', 'post_contact') and uid not in getattr(host, 'contact_since_fit', ())

def _regions(mask, limit):
    labels, _ = ndimage.label(mask)
    areas = np.bincount(labels.ravel())[1:]
    for i in np.argsort(-areas)[:limit]:
        if areas[i] < 40:
            break
        yield areas[i], labels == i+1

def _color_points(frame, name, row, blocked, camera, center_z, untouched, *, max_radius=None, origin_xyz=None, planar=False):
    """Connected regions whose pixel colour matches the row and whose size fits the row."""
    color = row.get('appearance')
    rgb = pixels(frame, name)
    if color is None or rgb is None:
        return []
    near = np.linalg.norm(chroma(rgb) - color, axis=2) <= PIXEL_COLOR_DISTANCE
    radius = max(.08, np.linalg.norm(row['size_m'])) if untouched else max_radius
    ref_xyz = origin_xyz if origin_xyz is not None else row['xyz_m']
    points = []
    for area, region in _regions(near & ~blocked, 12):
        rim = ndimage.binary_dilation(region, iterations=3) & ~region
        if rim.any() and np.linalg.norm(np.median(rgb[region], 0) - np.median(rgb[rim], 0)) < 12:
            continue
        point = _centroid(region)
        seed = ray_plane(camera, point, center_z)
        if seed is None:
            continue
        if radius is None:
            distance = 0.
        elif planar:
            distance = float(np.linalg.norm(seed[:2] - np.asarray(ref_xyz, float)[:2]))
        else:
            distance = float(np.linalg.norm(seed - ref_xyz))
        if radius is not None and distance > radius:
            continue
        expected = silhouette(dict(row, xyz_m=seed.tolist()), camera)
        if not expected.any() or not .2 <= area / expected.sum() <= 3:
            continue
        points.append((-distance, overlap(region, expected), point))
    return [p for _, _, p in sorted(points, reverse=True)[:MAX_POINTS]]

def proposals(frame, rows, uid, reason, blocked, changed, current, height, host=None, *, burst=False):
    row = rows[uid]
    untouched = _untouched(host, uid, reason)
    center_z = height + half_height(row)
    releasing = bool(reason == 'released' or row.get('unsupported_midair') or row.get('attachment', {}).get('state') == 'unresolved')
    rel_origin = row.get('release_xyz_m') or row['xyz_m']
    post_radius = (
        max(.22, 2.0 * float(np.linalg.norm(row['size_m']))) if releasing
        else max(.25, 1.5 * float(np.linalg.norm(row['size_m'])))
    )
    out = {}
    ordered_cams = sorted(frame['public']['cameras'].items(), key=lambda kv: kv[0] != 'head')
    for name, camera in ordered_cams:
        if camera.get('intrinsic_K') is None or camera.get('T_world_from_optical') is None:
            continue
        poses = [row]
        if releasing:
            poses = [dict(row, xyz_m=[*rel_origin[:2], z]) for z in (center_z, (center_z + rel_origin[2])/2, rel_origin[2])]
        points = [_centroid(m) for pose in poses if (m := silhouette(pose, camera) & ~blocked[name]).any()]
        if name in current.get(uid, {}):
            points.append(_centroid(current[uid][name]))
        if name in changed:
            points.extend(_centroid(m) for _, m in _regions(changed[name] & ~blocked[name], 2))
        blind_wrist = False
        if 'wrist' in name.casefold() and 'head' in out:
            if releasing:
                blind_wrist = not any(
                    (s := silhouette(p, camera)).sum() > 0 and (s & ~blocked[name]).sum() >= .35 * s.sum()
                    for p in poses
                )
            else:
                prior_sil = silhouette(row, camera)
                blind_wrist = (prior_sil.sum() == 0 or (prior_sil & ~blocked[name]).sum() < .35 * prior_sil.sum())
        if not blind_wrist:
            points += _color_points(frame, name, row, blocked[name], camera, center_z, untouched,
                                    max_radius=None if untouched else post_radius,
                                    origin_xyz=rel_origin if releasing else None,
                                    planar=releasing)
        unique = [point for point in dict.fromkeys(points) if not blocked[name][point]]
        if unique:
            out[name] = unique if burst else unique[:MAX_POINTS + 2]
    return out

def _contained(a, b):
    return float(np.count_nonzero(a & b) / max(min(np.count_nonzero(a), np.count_nonzero(b)), 1))

def _plausible_size(frame, name, row, mask, center_z):
    """The mask must be about as large as the row would look resting where the mask is."""
    camera = frame['public']['cameras'][name]
    point = ray_plane(camera, _centroid(mask), center_z)
    if point is None:
        return False
    expected = silhouette(dict(row, xyz_m=point.tolist()), camera).sum()
    return expected > 0 and .25 <= mask.sum() / expected <= 4

def verified_masks(host, frame, row, uid, items, robot, others, height, *, release_z=None):
    """Masks that size, label kind, colour, appearance anchor and exclusivity all allow."""
    kept, reference = {}, row.get('appearance')
    bottom = height + half_height(row)
    levels = (bottom,) if release_z is None else (bottom, (bottom + release_z)/2, release_z)
    for name in sorted(items, key=lambda n: n != 'head'):
        masks = []
        for item in items[name]:
            if item.status != 'matched':
                continue
            mask = material_mask(item.mask, robot[name])
            if mask is None or mask.sum() < 40:
                continue
            if not any(_plausible_size(frame, name, row, mask, z) for z in levels):
                continue
            if any(overlap(mask, m) >= .3 for m in others.get(name, [])):
                continue
            color = appearance(frame, {name: mask})
            if not compatible(row, dict(appearance=color)):
                continue
            if name != 'head' and color is not None and reference is not None and np.linalg.norm(np.subtract(color, reference)) > .12:
                continue
            anchor = host.appearance_references.get(uid, {}).get(name)
            if anchor is not None and appearance_conflict(anchor, signature(pixels(frame, name), mask)):
                continue
            same = [i for i, m in enumerate(masks) if _contained(mask, m) >= .5]
            if not same:
                masks.append(mask)
            elif mask.sum() > masks[same[0]].sum():
                masks[same[0]] = mask  # A part and its whole are one object; keep the whole.
        if len(masks) > 1:
            return None, 'ambiguous:' + name  # Two distinct matching objects: no relocation.
        if masks:
            kept[name] = masks[0]
            if name == 'head':
                reference = appearance(frame, kept) or reference
    return kept, None

def _tight_plausible_size(frame, name, row, mask, center_z):
    camera = frame['public']['cameras'][name]
    point = ray_plane(camera, _centroid(mask), center_z)
    if point is None:
        return False
    expected = silhouette(dict(row, xyz_m=point.tolist()), camera).sum()
    return expected > 0 and .45 <= mask.sum() / expected <= 2.2

def seed(frame, row, masks, height, *, diag=None):
    """A support estimate needs agreement from every calibrated view, or clean multiview triangulation."""
    from .fit import triangulate
    cameras = frame['public']['cameras']
    center_z = height + half_height(row)
    seeds = {n: ray_plane(cameras[n], _centroid(m), center_z) for n, m in masks.items()}
    seeds = {n: s for n, s in seeds.items() if s is not None}
    if not seeds:
        if diag is not None:
            diag['tri_rejection'] = 'no_ray_plane_hit'
        return None, {}
    limit = max(.04, .6 * float(np.linalg.norm(row['size_m'])))
    if any(np.linalg.norm(a-b) > limit for a in seeds.values() for b in seeds.values()):
        if len(masks) >= 2 and independent(cameras, masks):
            uv = {n: (float(_centroid(m)[1]), float(_centroid(m)[0])) for n, m in masks.items()}
            tri = triangulate(cameras, uv, diagnostics=True)
            if tri.get('status') == 'estimated' and tri.get('per_view_error_px'):
                xyz = np.asarray(tri['xyz'], float)
                floor = table_plane(frame)
                base_z = floor if floor is not None else height
                ray_deg = float(tri.get('ray_angle_deg') or 0.0)
                max_err = float(max(tri['per_view_error_px'].values()))
                if not np.isfinite(xyz).all() or not (base_z - .02 <= xyz[2] <= base_z + .45):
                    if diag is not None: diag['tri_rejection'] = 'z_out_of_range'
                elif ray_deg < 5.0:
                    if diag is not None: diag['tri_rejection'] = 'ray_angle_low'
                elif max_err > 3.0:
                    if diag is not None: diag['tri_rejection'] = 'reproj_err_high'
                elif not all(_tight_plausible_size(frame, n, row, masks[n], float(xyz[2])) for n in masks):
                    if diag is not None: diag['tri_rejection'] = 'size_mismatch'
                else:
                    if diag is not None:
                        diag['seed_source'] = 'multiview_triangulation'
                    return xyz, dict(masks)
            elif diag is not None:
                diag['tri_rejection'] = f"status:{tri.get('status') or 'failed'}"
        elif diag is not None:
            diag['tri_rejection'] = 'not_independent'
        return None, {}
    if diag is not None:
        diag['seed_source'] = 'surface'
    return np.median(list(seeds.values()), axis=0), {n:masks[n] for n in seeds}

def weak(row):
    return row.get('asset', {}).get('status') != 'supported' or row.get('edge_censored') or (not row.get('held_by') and row.get('quality') in ('weak','coarse'))

def color_match(frame, row, views):
    name, mask = next(iter(views.items()))
    rgb = pixels(frame, name)
    if rgb is None or row.get('appearance') is None:
        return False
    rim = ndimage.binary_dilation(mask, iterations=3) & ~mask
    return (rim.any() and np.linalg.norm(np.median(rgb[mask],0)-np.median(rgb[rim],0)) >= 12 and
            np.linalg.norm(np.median(chroma(rgb[mask]), axis=0) - row['appearance']) <= PIXEL_COLOR_DISTANCE)

def changed_destination(views, changed):
    return any((m & changed[n]).sum() >= max(20, .1*m.sum()) for n,m in views.items() if n in changed)

def long_jump_error(frame, row, views, changed):
    if weak(row) and (sorted(row['size_m'])[1] < .018 or max(row['size_m']) < .035 or
                 any(decode(v).sum() < 256 for v in row.get('views', {}).values() if v.get('png'))):
        return 'fragment_requires_corroboration'
    if not color_match(frame, row, views):
        return 'unverified_appearance'
    if not changed_destination(views, changed):
        return 'untouched_far_jump'

def relocation_error(frame, row, xyz, report, views, changed, mono, jump):
    """Bound landings relative to measured mounts and support, even for stereo fits."""
    arms = frame['public'].get('arms', {})
    roots = [np.asarray(a['T_world_from_root'])[:2, 3] for a in arms.values() if a.get('T_world_from_root') is not None]
    floor = table_plane(frame)
    z = xyz[2] - (report['support_z_m'] if floor is None else floor)
    center = np.median(roots, axis=0) if roots else np.zeros(2)
    if not (-.10 <= z <= .65 and np.linalg.norm(xyz[:2]-center) <= .9):
        return 'outside_workspace'
    if mono and jump > .12:
        # An isolated, full departure and arrival can corroborate a displacement in a fixed view.
        limit = .32 if report['reason'] == 'lost' else .16
        if jump <= limit and 'head' in views and 'head' in changed and not weak(row):
            origin = silhouette(row, frame['public']['cameras']['head'])
            if overlap(origin | views['head'], changed['head']) >= .9:
                return
        binding, action = row.get('attachment', {}), frame.get('action') or {}
        arm = binding.get('arm')
        if not (arm in arms and binding.get('state') == 'released' and binding.get('release_snapshot') == frame['sid']
                and binding.get('confirmed_snapshot') and not binding.get('slip_detected') and action.get('action') == 'release'
                and action.get('execution_status', 'completed') in ('completed', 'partial')
                and arm in (action.get('arms') or [action.get('arm')])):
            return 'single_view_jump'

_BIN_CENTERS = np.array([16., 48., 80., 112., 144., 176., 208., 240.])

def _head_pixel_departed(camera, rgb, visible, row, head_refs):
    if not head_refs or not isinstance(head_refs, tuple) or len(head_refs) != 2:
        return False
    refs, samples = head_refs
    uid = row.get('uid')
    if not uid or not isinstance(refs, dict) or not isinstance(samples, dict):
        return False
    ref = refs.get(uid)
    sample_entry = samples.get(uid)
    if ref is None or sample_entry is None:
        return False
    t_ref, ref_mask, _, ref_xyz = ref
    sample_rgb = np.asarray(sample_entry[0])
    t_cam = camera.get('T_world_from_optical')
    if (t_cam is None or rgb.shape[:2] != ref_mask.shape
            or sample_rgb.ndim != 2 or sample_rgb.shape[1] != 3
            or sample_rgb.shape[0] != int(ref_mask.sum())
            or not np.allclose(t_cam, t_ref, atol=1e-4)
            or row.get('xyz_m') != ref_xyz):
        return False
    vis_in_ref = visible[ref_mask]
    if int(vis_in_ref.sum()) < max(40, int(0.6 * int(ref_mask.sum()))):
        return False
    diff = np.abs(rgb[ref_mask][vis_in_ref].astype(float) - sample_rgb[vis_in_ref].astype(float)).mean(axis=1)
    return bool(float(diff.mean()) >= 25.0 and float(np.mean(diff < 15.0)) < 0.35)

def _still_there(frame, row, blocked, changed=None, *, anchors=None, head_refs=None):
    """Return the first matching camera and whether any camera sees departure."""
    color, seen = row.get('appearance'), False
    uid = row.get('uid')
    uid_anchors = anchors.get(uid, {}) if isinstance(anchors, dict) and uid else {}
    achromatic = (color is not None and len(color) == 3
                  and np.isfinite(color).all() and float(np.ptp(color)) < 0.05)
    for name, camera in frame['public']['cameras'].items():
        rgb = pixels(frame, name)
        if rgb is None or camera.get('intrinsic_K') is None or camera.get('T_world_from_optical') is None:
            continue
        full_sil = silhouette(row, camera)
        visible = full_sil & ~blocked[name]
        if visible.sum() < 40:
            continue
        unoccluded = visible.sum() >= 0.6 * full_sil.sum()
        chroma_match = (
            color is not None
            and np.mean(np.linalg.norm(chroma(rgb[visible]) - color, axis=1) <= PIXEL_COLOR_DISTANCE) >= OLD_PLACE_MATCH
        )
        # Chromaticity is shadow-invariant: if a chromatic object's chroma still matches, it is still there.
        if color is not None and not achromatic and chroma_match:
            return name, True
        # Strong departure evidence overrides stale 1-frame `changed` only when >=60% unoccluded.
        if unoccluded:
            if name == 'head' and _head_pixel_departed(camera, rgb, visible, row, head_refs):
                seen = True
                continue
            anchor = uid_anchors.get(name)
            if anchor is not None:
                sig = signature(rgb, visible)
                if sig is not None and appearance_conflict(anchor, sig):
                    seen = True
                    continue
                if (achromatic and sig is not None and getattr(anchor, 'shape', None) == (3, 8)
                        and abs(float((anchor @ _BIN_CENTERS).mean()) - float((sig @ _BIN_CENTERS).mean())) >= 48.0):
                    seen = True
                    continue
        if changed and name in changed:
            if not changed_destination({name:visible}, changed):
                return name, True
            seen = True
        seen |= color is not None
        if chroma_match:
            return name, True
    return None, seen

def fit_from_seed(row, frame, start, views, height, robot, *, tracking_fix=False):
    """Search yaw at the proposed support, keeping roll and pitch fixed."""
    from .pose_fit import fit_pose
    from .reconstruct import evidence
    evidence_views = {n: evidence(m, 'sam_relocation')[0] for n, m in views.items()}
    base = Rotation.from_quat(row['quaternion_wxyz'], scalar_first=True)
    valid, best_fail = [], None
    for turn in YAW_STARTS:
        previous = dict(row, xyz_m=start.round(5).tolist(), pose_anchor_xyz_m=start.round(5).tolist(),
                        support_z_m=height, pose_valid=False,
                        quaternion_wxyz=(Rotation.from_euler('z', turn) * base)
                        .as_quat(scalar_first=True).round(6).tolist())
        previous.pop('held_by', None)
        fitted = fit_pose(previous, frame, evidence_views, occluders=robot, resting=True, tracking_fix=tracking_fix)
        if fitted.get('pose_valid'):
            delta_rad = float((Rotation.from_quat(fitted['quaternion_wxyz'], scalar_first=True) * base.inv()).magnitude())
            valid.append((fitted, float(fitted['pose_rms_px']), delta_rad))
        elif best_fail is None or (fitted.get('rejected_pose_rms_px') or float('inf')) < (best_fail.get('rejected_pose_rms_px') or float('inf')):
            best_fail = fitted
    if not valid:
        return best_fail
    # Symmetric boxes can fit several headings within subpixel silhouette noise.
    min_rms = min(c[1] for c in valid)
    equiv = [c for c in valid if c[1] <= min_rms + 0.15 + 1e-9]
    chosen = min(equiv, key=lambda c: (c[2], c[1]))[0]
    chosen.update(align_equivalent_orientation(chosen, row, allow_xy_swap=False))
    return chosen

def release_candidates(host, frame, rows):
    """Reserve at most two searches on the current exposure, including one retry after retreat."""
    if (host.sam is None or host.closing or host.host_error or frame['sid'] in host.burst_attempts or not any(
            name in frame.get('rgb', {}) and camera.get('intrinsic_K') is not None
            and camera.get('T_world_from_optical') is not None
            for name, camera in frame['public']['cameras'].items())):
        return {}
    ready = {}
    for uid, row in rows.items():
        old = host.rows.get(uid, {})
        a = row.get('attachment', {})
        if (row.get('held_by') or row.get('merged_into')
                or 'size_m' not in row or release_support(row, frame) is None):
            continue
        arm = a.get('arm') or old.get('held_by') or old.get('attachment', {}).get('arm')
        pos = frame['public']['arms'].get(arm, {}).get('control_pose', {}).get('position')
        if row.get('pending_post_release_burst'):
            origin = row.get('pending_burst_arm_pos')
            if pos is None or origin is None or np.linalg.norm(np.subtract(pos, origin)) < .035 - 1e-12:
                continue
        elif not ((old.get('held_by') or old.get('attachment', {}).get('state') == 'confirmed')
                  and (a.get('state') in ('released', 'unresolved', 'slip_loss') or row.get('pose_source') == 'slip_loss')):
            continue
        ready[uid] = pos
        if len(ready) == 2:
            break
    return ready

def _visible_projection(frame, row, blocked):
    visible = {}
    for name, cam in frame['public']['cameras'].items():
        area = silhouette(row, cam)
        free = area & ~blocked[name]
        if free.sum() >= max(40, .35 * area.sum()):
            visible[name] = free
    return visible

def _departure(frame, row, blocked, *, anchors=None, head_refs=None):
    origin = dict(row, xyz_m=row.get('release_xyz_m', row['xyz_m']))
    visible = _visible_projection(frame, origin, blocked)
    if not visible:
        return 'occluded'
    uid = row.get('uid')
    uid_anchors = anchors.get(uid, {}) if isinstance(anchors, dict) and uid else {}
    color = row.get('appearance')
    achromatic = (color is not None and len(color) == 3
                  and np.isfinite(color).all() and float(np.ptp(color)) < 0.05)
    for name, free in visible.items():
        rgb = pixels(frame, name)
        cam = frame['public']['cameras'].get(name, {})
        chroma_match = (
            color is not None and rgb is not None
            and np.mean(np.linalg.norm(chroma(rgb[free]) - color, axis=1) <= PIXEL_COLOR_DISTANCE) >= OLD_PLACE_MATCH
        )
        if color is not None and not achromatic and chroma_match:
            return 'still_present'
        full_sil = silhouette(origin, cam) if cam.get('intrinsic_K') is not None and cam.get('T_world_from_optical') is not None else None
        unoccluded = full_sil is not None and free.sum() >= 0.6 * full_sil.sum()
        if rgb is not None and unoccluded:
            if name == 'head' and _head_pixel_departed(cam, rgb, free, origin, head_refs):
                continue
            anchor = uid_anchors.get(name)
            if anchor is not None:
                sig = signature(rgb, free)
                if sig is not None and appearance_conflict(anchor, sig):
                    continue
                if (achromatic and sig is not None and getattr(anchor, 'shape', None) == (3, 8)
                        and abs(float((anchor @ _BIN_CENTERS).mean()) - float((sig @ _BIN_CENTERS).mean())) >= 48.0):
                    continue
        if color is not None and rgb is not None:
            if chroma_match:
                return 'still_present'
        elif name in frame.get('changed', {}) and not changed_destination({name: free}, frame['changed']):
            return 'still_present'
    return 'empty'

def release_search(host, frame, rows, ready):
    """One segmentation batch on the original RGB. Return exclusive measured landings by UID."""
    from .projection import projected
    from .pose_fit import fit_pose
    from .reconstruct import evidence
    cameras = {n:c for n,c in frame['public']['cameras'].items() if n in frame['rgb']
               and c.get('intrinsic_K') is not None and c.get('T_world_from_optical') is not None}
    frame = dict(frame, public=dict(frame['public'], cameras=cameras))
    robot = projected(frame, {}, host.robot, visual_exclusion=host.features.robot_visual_mask)[1]
    blocked = {n:robot[n].copy() for n in cameras}
    others = {n:[] for n in cameras}
    for uid, peer in rows.items():
        if uid in ready or peer.get('merged_into'):
            continue
        item = host.mask_evidence.get(uid, {})
        for name in cameras:
            mask = item.get('masks', {}).get(name) if item.get('sid') == frame['sid'] else None
            if mask is not None:
                others[name].append(mask)
                blocked[name] |= mask
    changed = frame.get('changed', {})
    prompts, assigned, departures = {}, {}, {}
    for uid in ready:
        row = rows[uid]
        departures[uid] = _departure(
            frame, row, blocked,
            anchors=getattr(host, 'appearance_references', None),
            head_refs=(getattr(host, 'stationary_head_ref', None), getattr(host, 'head_samples', None)),
        )
        points = proposals(frame, rows, uid, 'released', blocked, changed, {},
                           release_support(row, frame), host, burst=True)
        for name, seeds in points.items():
            prompts.setdefault(name, []).extend(seeds)
            assigned.setdefault(name, []).extend([uid] * len(seeds))
    results = host.sam.frame_points(frame['rgb'], prompts) if prompts else {}
    by_uid = {uid:{} for uid in ready}
    for name, items in results.items():
        for uid, item in zip(assigned[name], items, strict=True):
            by_uid[uid].setdefault(name, []).append(item)

    found = {}
    for uid, items in by_uid.items():
        row = rows[uid]
        height = release_support(row, frame)
        origin = row.get('release_xyz_m', row['xyz_m'])
        views, _ = verified_masks(host, frame, row, uid, items, robot, others, height, release_z=origin[2])
        if not views:
            continue
        mono = not independent(cameras, views)
        base = dict(row, xyz_m=origin, release_support_z_m=height)
        if mono:
            if departures[uid] != 'empty':
                continue
            start, views = seed(frame, row, views, height)
            if start is None:
                continue
            base.update(xyz_m=start.tolist(), pose_anchor_xyz_m=start.tolist())
        measured = {n:evidence(m, 'sam_release')[0] for n,m in views.items()}
        fitted = fit_pose(base, frame, measured, occluders=blocked, resting=mono, tracking_fix=True)
        if not fitted.get('pose_valid'):
            continue
        fitted = align_equivalent_orientation(fitted, base, allow_xy_swap=False)
        xyz = fitted['xyz_m']
        xy = np.linalg.norm(np.subtract(xyz[:2], origin[:2]))
        if (xyz[2] < height or xyz[2] > origin[2] + .02 or
                xy > max(.08, np.linalg.norm(row['size_m'])) and not changed_destination(views, changed)):
            continue
        try:
            if mask_owners(frame, views, rows, prior=True, xyz=xyz, candidate=fitted) - {uid}:
                continue
        except (ProposalRejected, RequestRejected):
            continue
        found[uid] = fitted, views
    for uid, departure in departures.items():
        fitted, views = found.get(uid, (None, {}))
        if any(other != uid and any(overlap(views[n], masks[n]) >= .3 for n in views.keys() & masks.keys())
               for other, (_, masks) in found.items()):
            fitted, views = None, {}
        if fitted is None and departure == 'empty':
            row = rows[uid]
            origin = row.get('release_xyz_m', row['xyz_m'])
            bottom = release_support(row, frame) + half_height(row)
            if not _visible_projection(frame, dict(row, xyz_m=[*origin[:2], bottom]), blocked):
                departure = 'occluded'
        yield uid, departure, fitted, views

def relocate(host, frame, rows, states, masks, robot, predicted, changed, limits):
    """Try a wide search for stale rows; return {uid: report} for every attempt."""
    from .tracking import stationary_z
    started = time.monotonic()
    reasons, skipped = {}, {}
    step = frame.get('step') or 0
    reloc_misses = vars(host).setdefault('_relocate_misses', {})
    cooldowns = vars(host).setdefault('_relocate_cooldown', {})
    for uid in cooldowns:
        cooldowns[uid] = max(0, cooldowns[uid] - 1)
    for uid, row in rows.items():
        tracking = states.get(uid, row.get('tracking'))
        candidate = _single_view_candidate(row)
        if (candidate and tracking in ('tracked', 'refitted') and row.get('pose_valid', True)
                and not row.get('fit_failures') and not row.get('unsupported_midair')):
            # Local tracking recovered. A future loss gets a new search budget.
            reloc_misses.pop(uid, None)
            cooldowns.pop(uid, None)
            continue
        focused = candidate and 0 <= step - getattr(host, 'operator_steps', {}).get(uid, -100) <= 64
        changed_here = candidate and (
            uid in (frame.get('_motion_seeds') or {}) or changed_destination(
                {n: predicted[uid, n] for n in changed if (uid, n) in predicted}, changed)
            or changed_destination(masks.get(uid, {}), changed))
        why = triggered(dict(row, tracking=tracking), host.misses.get(uid, 0), limits,
                        post_contact=uid in getattr(host, 'contact_since_fit', ()),
                        focused=focused, changed=changed_here)
        if candidate and why not in ('released', 'post_contact'):
            # Give an observed loss one search. Do not keep spending the search
            # budget on old projections without new local evidence or focus.
            last = row.get('last_seen_step')
            stale = last is not None and step - last > 64
            if not why or (why in ('lost', 'fit_rejected') and (stale or reloc_misses.get(uid, 0))):
                skipped[uid] = dict(accepted=False, skipped=True, reason='single_view_candidate',
                                    rejection='stale_or_unselected')
                continue
            if cooldowns.get(uid, 0):
                skipped[uid] = dict(accepted=False, skipped=True, reason=why, rejection='cooldown')
                continue
        if why:
            reasons[uid] = why
    for uid in frame.get('_burst_candidates', ()):
        reasons.pop(uid, None)
    for uid, why in list(reasons.items()):
        if (states.get(uid) == 'occluded' and why == 'post_contact'
                and rows[uid].get('fit_failures', 0) == 0 and not rows[uid].get('unsupported_midair')):
            reasons.pop(uid, None)
    if not reasons:
        return skipped
    cameras = list(frame['public']['cameras'])
    claimed = {n: [masks[u][n] for u in rows if u not in reasons and n in masks[u]] +
                  [predicted[u, n] for u in rows if u not in reasons and usable(rows[u]) and (u, n) in predicted]
               for n in cameras}
    blocked = {n: robot[n].copy() for n in cameras}
    for n in cameras:
        for m in claimed[n]:
            blocked[n] |= m
    reports, prompts, owners = {}, {}, {}
    rel_pos_map = vars(host).setdefault('_relocate_release_pos', {})
    bypassed_ff = vars(host).setdefault('_relocate_bypassed_ff', {})
    bypass_candidates = set()
    coalesce_on = getattr(getattr(host, 'features', None), 'queue_coalesce', False)
    if coalesce_on:
        # Immediately wake freshly released rows once the arm retreats >=35mm.
        arm_states = (frame.get('public') or {}).get('arms') or {}
        for u, why in list(reasons.items()):
            ff = rows[u].get('fit_failures', 0)
            if ff != 1:
                bypassed_ff.pop(u, None)
            if why == 'post_contact' and ff == 1 and bypassed_ff.get(u) != 1:
                bypass_candidates.add(u)
                continue
            if why == 'released':
                arm = rows[u].get('attachment', {}).get('arm')
                cp = arm_states.get(arm, {}).get('control_pose', {}).get('position')
                if cp is not None and len(cp) == 3 and (u not in rel_pos_map or np.linalg.norm(np.subtract(cp, rel_pos_map[u])) >= .035):
                    cooldowns[u] = 0
                    rel_pos_map[u] = tuple(cp)
            if cooldowns.get(u, 0) > 0:
                reasons.pop(u, None)
        if not reasons:
            return skipped
    tracking_fix = getattr(getattr(host, 'features', None), 'tracking_fix', False)
    def priority(u):
        age = -(rows[u].get('last_seen_step') or 0)
        rank = (reasons[u] != 'released', reasons[u] not in ('focused', 'motion'))
        return (*rank, reloc_misses.get(u, 0), age) if tracking_fix or coalesce_on else (*rank, age)
    for uid in sorted(reasons, key=priority)[:MAX_ROWS]:
        if uid in bypass_candidates:
            bypassed_ff[uid] = 1
        height = support_height(rows[uid], rows, host, frame)
        if height is None:
            reports[uid] = dict(reason=reasons[uid], accepted=False, rejection='no_support_prior')
            continue
        for name, points in proposals(frame, rows, uid, reasons[uid], blocked, changed, masks, height, host).items():
            prompts.setdefault(name, []).extend(points)
            owners.setdefault(name, []).extend([uid] * len(points))
        reports[uid] = dict(reason=reasons[uid], accepted=False, support_z_m=round(height, 4))
    search_s = time.monotonic() - started
    results = host.sam.frame_points(frame['rgb'], prompts) if prompts else {}
    sam_s = time.monotonic() - started - search_s
    by_uid = {}
    for name, items in results.items():
        for uid, item in zip(owners[name], items, strict=True):
            by_uid.setdefault(uid, {}).setdefault(name, []).append(item)
    chosen = {}
    for uid, report in reports.items():
        if 'rejection' in report:
            continue
        old = rows[uid]
        dropping = bool(old.get('unsupported_midair') or reasons[uid] == 'released')
        rel_z = old.get('release_xyz_m', old['xyz_m'])[2] if dropping else None
        found, why = verified_masks(host, frame, old, uid, by_uid.get(uid, {}), robot, claimed,
                                    report['support_z_m'], release_z=rel_z)
        if why or not found:
            report['rejection'] = why or 'no_matching_mask'
            continue
        z = None if dropping else stationary_z(host, frame, host.rows[uid], found)
        if not dropping and z is None and not independent(frame['public']['cameras'], found) and old.get('pose_anchor_xyz_m'):
            z = old['pose_anchor_xyz_m'][2]
        if z is not None:
            report['support_z_m'] = float(z - half_height(old))
        seed_diag = {}
        start, views = seed(frame, old, found, report['support_z_m'], diag=seed_diag)
        report.update(seed_diag)
        if start is None:
            report['rejection'] = 'no_support_intersection'
            continue
        if (not dropping and independent(frame['public']['cameras'], views)
                and abs(float(start[2]) - (report['support_z_m'] + half_height(old))) > .005):
            report['support_z_m'] = round(float(start[2] - half_height(old)), 4)
        fitted = fit_from_seed(old, frame, start, views, report['support_z_m'], robot, tracking_fix=tracking_fix)
        if not fitted.get('pose_valid'):
            report.update(rejection='fit_gates', fit_rejection=fitted.get('pose_rejection'),
                          rejected_pose_rms_px=fitted.get('rejected_pose_rms_px'))
            continue
        if any(hollow(mask, frame, n) for n,mask in views.items()):
            fitted['thickness_uncertain'] = True
        prior = host.rows[uid]
        delta = np.subtract(fitted['xyz_m'], old['xyz_m'])
        fall = delta[2] < -.015 and in_drop_column(old, fitted)
        jump = float(np.linalg.norm(delta[:2] if dropping and delta[2] < 0 else delta))
        mono = not independent(frame['public']['cameras'], views)
        guarded = mono and (jump > .12 or weak(prior) or fitted.get('edge_censored') or not color_match(frame, prior, views))
        why = None
        try:
            if any(mask_owners(dict(frame, track_masks=masks), views, registry, prior=True, xyz=fitted['xyz_m'], candidate=dict(fitted, uid=uid)) - {uid}
                   for registry in (rows, host.rows)):
                why = 'mask_owned'
        except (ProposalRejected, RequestRejected):
            why = 'identity_ambiguous'
        if why is None:
            if fitted.get('edge_censored') and (mono or jump > .04):
                why = 'clipped_single_view_jump' if mono else 'clipped_multiview_jump'
            elif guarded or jump > min(.12, max(.04, .6 * np.linalg.norm(old['size_m']))):
                stayed, seen = _still_there(
                    frame, old, blocked, changed,
                    anchors=getattr(host, 'appearance_references', None),
                    head_refs=(getattr(host, 'stationary_head_ref', None), getattr(host, 'head_samples', None)),
                )
                untouched = _untouched(host, uid, report['reason'])
                if stayed:
                    why = 'old_place_still_matches:' + stayed
                elif (guarded or jump > .12 or untouched) and not seen:
                    why = 'old_place_occluded'
                elif guarded and not fall:
                    why = long_jump_error(frame, prior, views, changed)
                elif not fall and (untouched or jump > .12 and report['reason'] == 'lost') and not changed_destination(views, changed):
                    why = 'untouched_far_jump'
        why = why or relocation_error(frame, old, fitted['xyz_m'], report, views, changed, mono, jump)
        if why:
            report.update(rejection=why, jump_m=round(jump, 4))
            continue
        chosen[uid] = (fitted, views, jump)
        report.update(cameras=sorted(views), seed_xyz_m=start.round(4).tolist())
    # One measured mask cannot re-locate two rows.
    for uid, (fitted, views, moved) in chosen.items():
        report = reports[uid]
        if any(other != uid and (any(overlap(views[n], images[n]) >= .3 for n in views.keys() & images.keys())
               or not views.keys() & images.keys() and mask_owners(frame, views, {other:r}, xyz=fitted['xyz_m']))
               for other,(r,images,_) in chosen.items()):
            report['rejection'] = 'shared_mask'
            continue
        old = rows[uid]
        fitted['pose_anchor_xyz_m'] = fitted['xyz_m']
        report.update(accepted=True, from_xyz_m=old['xyz_m'], xyz_m=fitted['xyz_m'], moved_m=round(moved, 4),
                      quality=fitted.get('quality'), pose_rms_px=fitted.get('pose_rms_px'))
        old.update(fitted, relocated=dict(snapshot=frame['sid'], reason=report['reason'], cameras=report['cameras'],
                                          moved_m=round(moved, 4)),
                   identity_state='observed', identity_verified_snapshot=frame['sid'], pose_source='vision')
        masks[uid] = dict(views)
    for uid, report in reports.items():
        accepted = report.get('accepted')
        reloc_misses[uid] = 0 if accepted else reloc_misses.get(uid, 0)+1
        if coalesce_on or _single_view_candidate(rows[uid]):
            cooldowns[uid] = 0 if accepted else min(16, 4 * (2 ** min(2, reloc_misses[uid] // 2)))
            if accepted:
                rel_pos_map.pop(uid, None)
                bypassed_ff.pop(uid, None)
        report.update(search_s=round(search_s, 4), sam_s=round(sam_s, 4))
    host.log('relocate', snapshot=frame['sid'], prompts=sum(map(len, prompts.values())),
             attempts={u: {k: v for k, v in r.items() if k in (
                 'reason', 'accepted', 'rejection', 'fit_rejection', 'rejected_pose_rms_px',
                 'moved_m', 'jump_m', 'support_z_m', 'cameras', 'seed_source', 'tri_rejection')}
                       for u, r in reports.items()},
             host_s=round(time.monotonic() - started - sam_s, 4), sam_s=round(sam_s, 4))
    return {**skipped, **reports}
