"""Metric scene reconstruction from public camera grids and robot measurements."""
from io import BytesIO
import base64
import hashlib
import math
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes
from scipy.spatial import ConvexHull
from twin_rua.services.environment.contracts import RequestRejected
from twin_rua.services.environment.input_errors import InputRejected
from twin_rua.services.perception.contracts import PointQuery, TextQuery
from twin_rua.telemetry.logging import get_logger

logger = get_logger("twin.reconstruct")
from .orientation import align_equivalent_orientation, canonical_yaw_deg
from .fit import measure, triangulate, inconsistent
from .visibility import set_visibility
from .validation import half_extents, independent, plane, table_plane, center_floor, floor_z, decode, hollow, annotate, appearance, label_color_conflict, material_mask, compatible, usable, world_vertices
from .attachment import bearer_surface_z_at, valid_bearer_geometry
from .identity import associate, owners
from .refine import bounds, centered, zoom_segment
from .validation import silhouette

def project(camera, xyz):
    tf = np.asarray(camera['T_world_from_optical'])
    optical = (np.asarray(xyz)-tf[:3,3]) @ tf[:3,:3]
    if optical[2] <= 0:
        return None
    grid = np.asarray(camera['intrinsic_K']) @ optical
    u,v = np.rint(grid[:2]/grid[2]).astype(int)
    h,w = camera['image_size']
    return [int(v), int(u)] if 0 <= v < h and 0 <= u < w else None

def validated_support(proxy, hint, source=None):
    """A distant support needs independent evidence, including when reused."""
    if hint is None or not np.isfinite(hint):
        return proxy
    if source in ('bearer', 'multiview_confirmed'):
        return float(hint)
    if proxy is None:
        return None if hint == 0 and source != 'proxy' else float(hint)
    return float(hint) if -.02 <= hint-proxy <= .15 else proxy

def ray_estimate(camera, uv, z, span):
    k,t = np.asarray(camera['intrinsic_K']),np.asarray(camera['T_world_from_optical'])
    ray=t[:3,:3] @ np.linalg.solve(k,[*uv,1.])
    depth=(z-t[2,3])/ray[2] if abs(ray[2])>1e-8 else -1
    basis='ray intersects assumed support plane'
    if depth<=0:
        # A length prior is necessary when the support is behind the camera.
        depth=.06*k[0,0]/max(span[0],1)
        basis='ray with 0.06 m apparent-width prior'
    width,height=np.maximum(1,span)*depth/np.diag(k)[:2]
    return (t[:3,3]+depth*ray).tolist(), [width,width,height],basis

def evidence(mask, source):
    y,x=np.nonzero(mask)
    stream=BytesIO()
    Image.fromarray(np.asarray(mask,bool)).save(stream,format='PNG')
    return {'png':base64.b64encode(stream.getvalue()).decode(),'source':source,
            'box':[int(x.min()),int(y.min()),int(x.max()),int(y.max())]}, np.column_stack((x,y))

def segment_detail(client, data, prompt=None, point=None, min_score=0):
    query=TextQuery(text=prompt) if point is None else PointQuery(point=point)
    match=client.segment(data,query=query,min_score=min_score)
    return (match.mask if match.status == 'matched' else None), getattr(match, 'score', None), match.status

def segment(client, data, prompt=None, point=None, min_score=0):
    mask, score, _ = segment_detail(client, data, prompt, point, min_score)
    return mask, float(score or 0) if mask is not None else 0.

def patch(camera, point):
    h,w=camera['image_size']
    v,u=point
    if not 0<=v<h or not 0<=u<w:
        raise InputRejected('point outside selected camera')
    mask=np.zeros((h,w),bool)
    mask[max(0,v-1):v+2,max(0,u-1):u+2]=True
    return mask

def _mask_iou(a, b) -> float:
    a_b = np.asarray(a, bool)
    b_b = np.asarray(b, bool)
    if a_b.shape != b_b.shape:
        return 0.0
    union = int(np.count_nonzero(a_b | b_b))
    if union <= 0:
        return 0.0
    return float(np.count_nonzero(a_b & b_b)) / float(union)


def _verify_label_color_with_sam(sam, frame, masks, label, *, primary, robot_masks=None) -> bool:
    """Secondary SAM3 semantic verification when the fast pixel-color check flags a mismatch."""
    text = str(label or '').strip()
    if sam is None or not text or not isinstance(frame, dict):
        return False
    rgb_map = frame.get('rgb') or {}
    cameras = (frame.get('public') or {}).get('cameras') or {}
    cam = primary if primary in rgb_map and primary in masks else next(
        (name for name in masks if name in rgb_map), None
    )
    if cam is None:
        return False
    cand_mask = np.asarray(masks[cam], bool)
    if not cand_mask.any():
        return False
    robot_mask = None
    if isinstance(robot_masks, dict) and cam in robot_masks:
        candidate_robot_mask = np.asarray(robot_masks[cam], bool)
        if candidate_robot_mask.shape == cand_mask.shape:
            robot_mask = candidate_robot_mask
    cache = frame.get('_sam_color_cache')
    digest = hashlib.blake2b(np.ascontiguousarray(cand_mask).tobytes(), digest_size=8).digest()
    cache_key = ('verify', cam, text, cand_mask.shape, digest)
    if isinstance(cache, dict) and cache_key in cache:
        return bool(cache[cache_key])
    verified = False
    try:
        full_key = ('full', cam, text)
        if isinstance(cache, dict) and full_key in cache:
            sam_mask, score = cache[full_key]
        else:
            sam_mask, score, _ = segment_detail(sam, rgb_map[cam], prompt=text, min_score=0.45)
            if isinstance(cache, dict):
                cache[full_key] = (sam_mask, score)
        robot_overlap = bool(robot_mask is not None and np.any(robot_mask & cand_mask))
        if sam_mask is not None:
            sam_mask = np.asarray(sam_mask, bool)
            if robot_mask is not None and robot_mask.shape == sam_mask.shape:
                sam_mask = sam_mask & ~robot_mask
            score_f = float(score) if score is not None else float('nan')
            iou = _mask_iou(sam_mask, cand_mask)
            verified = bool(math.isfinite(score_f) and score_f >= 0.45 and iou >= 0.50)
        if sam_mask is None or (robot_overlap and not verified):
            # Full-frame miss or robot occlusion masking the candidate: try one padded zoom check.
            cam_meta = cameras.get(cam)
            if cam_meta is not None:
                z = zoom_segment(sam, rgb_map[cam], cam_meta, box=bounds(cand_mask), prompt=text, min_score=0.55)
                z_score = float(z.score) if z.score is not None else float('nan')
                z_mask = None if z.mask is None else np.asarray(z.mask, bool)
                if z_mask is not None and robot_mask is not None and robot_mask.shape == z_mask.shape:
                    z_mask = z_mask & ~robot_mask
                verified = bool(z_mask is not None and math.isfinite(z_score) and z_score >= 0.55
                                and _mask_iou(z_mask, cand_mask) >= 0.55)
    except Exception as exc:
        logger.warning("Secondary SAM3 color verification failed for label=%r cam=%s: %s", text, cam, exc)
    if isinstance(cache, dict):
        cache[cache_key] = verified
    return verified


def _is_trace_spec(obj) -> bool:
    if not isinstance(obj, dict):
        return False
    if obj.get('mode') == 'trace':
        return True
    if 'maintainer_trace' in (obj.get('mask_sources') or {}).values():
        return True
    views = obj.get('views')
    if isinstance(views, dict) and any(
        isinstance(v, dict) and v.get('source') == 'maintainer_trace' for v in views.values()
    ):
        return True
    return False


def _recheck_trace_primary(primary, frame, masks, spec, *, color=None):
    row = dict(primary)
    row.pop('color_verified_by_sam', None)
    if spec.get('label'):
        row['label'] = spec['label']
    if masks:
        row['views'] = {n: evidence(m, 'maintainer_trace')[0] for n, m in masks.items()}
    elif isinstance(row.get('views'), dict):
        row['views'] = {
            n: ({**v, 'source': 'maintainer_trace'} if isinstance(v, dict) else v)
            for n, v in row['views'].items()
        }
    resolved_color = color if color is not None else appearance(frame, masks or row.get('views', {}))
    if all(k in row for k in ('xyz_m', 'size_m', 'quaternion_wxyz', 'family')):
        return annotate(row, frame, color=resolved_color, held_by=spec.get('held_by'), color_verified=False)
    row['appearance'] = resolved_color
    reasons = list((row.get('admission') or {}).get('reasons') or ())
    if label_color_conflict(row, frame, masks=masks):
        if 'label_color_conflicts_with_pixels' not in reasons:
            reasons.append('label_color_conflicts_with_pixels')
    row['admission'] = dict(state='rejected' if reasons else 'candidate', reasons=reasons)
    row['pose_valid'] = not reasons
    return row


def reconstruct(frame, masks, spec, host=None, *, known=None, primary=None, robot_masks=None):
    first = next(iter(masks))
    y, x = np.nonzero(masks[first])
    cameras = frame['public']['cameras']
    camera = cameras[first]
    uv, span = [np.median(x), np.median(y)], [np.ptp(x)+1, np.ptp(y)+1]
    multi = independent(cameras, masks)
    trace_mode = _is_trace_spec(spec)
    mask_sources = spec.get('mask_sources') or {}
    measured = {
        n: evidence(m, 'maintainer_trace' if trace_mode else mask_sources.get(n, 'sam_or_pixel_evidence'))
        for n, m in masks.items()
    }
    color = appearance(frame, masks)
    sam = frame.get('sam') if isinstance(frame, dict) else None
    if sam is None:
        sam = getattr(host, 'sam', None)
    color_verified = False
    if not trace_mode and label_color_conflict({'label': spec.get('label', ''), 'appearance': color}, frame, masks=masks):
        color_verified = _verify_label_color_with_sam(
            sam, frame, masks, spec.get('label', ''), primary=first, robot_masks=robot_masks
        )
    proxy, hint = table_plane(frame, host), spec.get('support_z_m')
    req_state = spec.get('support_state')
    req_state_explicit = bool(spec.get('support_state_explicit'))
    req_bearer_uid = spec.get('supported_by_uid')
    req_bearer_explicit = bool(spec.get('supported_by_explicit'))
    req_z_explicit = bool(spec.get('support_z_explicit'))
    known_list = list(getattr(host, 'rows', {}).values()) if known is None else list(known)
    mount_only = frame.get('table_support_z_m') is None and getattr(host,'table_support_z_m',None) is None
    if hint is not None and not np.isfinite(hint): hint = None
    # Treat a named bearer as a candidate hypothesis only — it must pass the full
    # footprint/contact/residual verification loop below before promotion to support_source='bearer'.
    if req_state in ('on_table', 'dropped') and not req_z_explicit:
        hint = None
        support = proxy
    else:
        support = validated_support(proxy, hint)
    auto = spec.get('auto_family', 'family' not in spec and not spec.get('uid'))

    def fit(z, family, free=False, local=False):
        context = dict(frame, table_support_z_m=z if local and mount_only else proxy)
        xyz, size, basis = ray_estimate(camera, uv, z, span)
        if family == 'axial' and cavity:
            size[2] = .2 * size[0]  # Shallow annulus prior, scaled by the apparent diameter.
        rim = cavity and family in ('axial', 'hole') and spec.get('family', 'box') == 'box'
        fields = dict(spec, views=dict.fromkeys(masks), support_z_m=z, family=family,
                      free_depth=free, size_guess_m=size if rim else spec.get('size_guess_m', size))
        result = measure(fields, context, None, measured=measured)
        if 'xyz_m' not in result:
            xyz[2] = max(xyz[2], center_floor(floor_z(context)))
            result.update(xyz_m=xyz, size_m=list(size), quaternion_wxyz=[1.,0.,0.,0.], quality='coarse')
        result['basis'] = basis if not multi else 'multiview silhouette fit; support height prior'
        result['support_source'] = 'proxy' if z == proxy else 'hint'
        if free:
            result.update(basis='multiview silhouette fit; unconstrained depth', support_source='multiview')
        if not multi:
            result.update(quality='coarse', depth_uncertain=True)
        annotated = annotate(result, context, color=color, held_by=spec.get('held_by'), color_verified=color_verified)
        if multi and annotated.get('pose_valid') and annotated.get('rms_px', np.inf) <= 3:
            annotated['multiview_depth'] = True
        return annotated

    def error(candidate):
        return candidate.get('rms_px', np.inf) if candidate['pose_valid'] else np.inf

    def depth_fit(family):
        if multi and spec.get('held_by'):
            return fit(support, family, free=True)
        row = fit(support, family)
        if not multi:
            return row
        # An independently observed lower surface can supersede a mount proxy, never a measured table.
        if hint is not None and hint < proxy-.12 and mount_only and not row.get('edge_censored'):
            point = triangulate(cameras, {n:p.mean(0) for n,(_,p) in measured.items()})
            if not inconsistent(point, hint) and hint <= point['xyz'][2] <= hint+.10:
                lower = fit(hint, family, local=True)
                if error(lower) <= 3 and error(lower) < error(row) and abs(world_vertices(lower)[:,2].min()-hint) <= .02:
                    return dict(lower, support_source='multiview_confirmed')
        joint = fit(support, family, free=True)
        if error(joint) > 3:
            return row
        bottom = world_vertices(joint)[:, 2].min()
        if hint is not None and hint > support and abs(bottom-hint) <= .02:
            confirmed = fit(hint, family)
            if error(confirmed) <= 3:
                return dict(confirmed, support_source='multiview_confirmed')
        if abs(error(joint)-error(row)) <= .5 and abs(np.log(joint['size_m'][2]/row['size_m'][2])) >= np.log(2):
            row['thickness_uncertain'] = joint['thickness_uncertain'] = True
        if (error(joint) + .15 < error(row) or
                abs(bottom-support) > .02 and error(joint) <= error(row) + .15):
            return joint
        return row

    family = spec.get('family', 'box')
    cavity = any(hollow(m, frame, n) for n,m in masks.items())
    row = (
        _recheck_trace_primary(primary, frame, masks, spec, color=color)
        if (primary and trace_mode)
        else (dict(primary) if primary else depth_fit(family))
    )
    if cavity and not primary:
        if family in ('ellipsoid','cylinder','frustum'):
            row = depth_fit('box')
        if family == 'box':
            rim = depth_fit('hole' if binary_fill_holes(masks[first]).sum() > 1.2*len(x) else 'axial')
            if error(rim)+.25 < error(row) and rim['size_m'][2] < .4*min(rim['size_m'][:2]):
                row = rim
    elif (not primary and not multi and family == 'axial' and hint is not None and hint < support
          and not row.get('edge_censored') and row['size_m'][2] >= 3*row['size_m'][0] and error(row) > .5):
        # A uniform prism can trade height for width after correcting a low plane.
        taper = depth_fit('tapered')
        if error(taper) + .5 < error(row) and taper['size_m'][2] > 2*taper['size_m'][0]:
            row = taper
    elif not primary and auto and row.get('rounded_silhouette'):
        curved = min((depth_fit(family) for family in ('ellipsoid', 'cylinder', 'frustum')), key=error)
        if error(curved) + .25 < error(row):
            row = dict(curved, rounded_silhouette=True)
    skip_bearer = req_state in ('on_table', 'dropped', 'in_air', 'unknown') and not req_z_explicit
    if not spec.get('held_by') and not skip_bearer and (not multi or primary or row.get('depth_uncertain') or row.get('thickness_uncertain')):
        # Compare all support hypotheses to a fixed baseline.
        base_error = error(row)
        if proxy is not None and support != proxy:
            base_error = min(base_error, error(fit(proxy, row['family'])))
        candidates = []
        for bearer in known_list:
            uid = bearer.get('uid')
            explicit_bearer = bool(req_state == 'on_object' and req_bearer_uid and uid == req_bearer_uid)
            seen_current = frame['sid'] in (bearer.get('measurement_snapshot'), bearer.get('last_seen_snapshot'))
            if explicit_bearer:
                # Relax only snapshot freshness for a validated solid bearer occluded by the upper object.
                if valid_bearer_geometry(bearer, exclude_uid=spec.get('uid'), allow_provisional=True) is None:
                    continue
            else:
                if (not usable(bearer) or bearer.get('held_by') or uid == spec.get('uid') or
                        bearer.get('identity_state') == 'unresolved' or
                        (bearer.get('attachment') or {}).get('state') in ('candidate', 'confirmed', 'suspect', 'released') or
                        not seen_current):
                    continue
            if owners(frame, masks, {uid: bearer}):
                continue
            world = world_vertices(bearer)
            top = float(world[:, 2].max())
            if proxy is not None and top <= proxy and (hint is None or abs(top-hint) > .02):
                continue
            footprint = ConvexHull(world[:, :2])
            hull = footprint.equations
            # Skip distant tracks before running a nonlinear fit for their top.
            center, _, _ = ray_estimate(camera, uv, top + row['size_m'][2]/2, span)
            if np.any(hull[:, :2] @ center[:2] + hull[:, 2] > max(row['size_m'][:2])):
                continue
            # Use local contact surface height on tilted solid bearers instead of global highest corner.
            local_top = bearer_surface_z_at(bearer, center[:2], exclude_uid=spec.get('uid'))
            if local_top is not None:
                top = local_top
                if proxy is not None and top <= proxy and (hint is None or abs(top-hint) > .02):
                    continue
            trial = fit(top, row['family'], local=True)
            child = world_vertices(trial)
            if (trial['xyz_m'][2] > top > bearer['xyz_m'][2] and abs(child[:,2].min()-top) <= .01
                    and footprint.volume >= ConvexHull(child[:, :2]).volume
                    and np.all(hull[:, :2] @ trial['xyz_m'][:2] + hull[:, 2] <= 0)
                    and error(trial) <= min(3, base_error+.25)):
                candidates.append((trial, uid))
        if candidates:
            best, best_uid = min(candidates, key=lambda item: (error(item[0]), -item[0]['support_z_m']))
            row = dict(best, basis='verified bearer top', support_source='bearer', support_state='on_object')
            if best_uid is not None:
                row['supported_by_uid'] = best_uid
    if spec.get('held_by'):
        row['support_state'] = 'in_air'
        row.pop('supported_by_uid', None)
    elif req_state_explicit and req_state in ('on_table', 'on_object', 'dropped', 'in_air', 'unknown'):
        row['support_state'] = req_state
        row['support_state_explicit'] = True
        if req_state == 'on_object':
            if req_bearer_explicit:
                row['supported_by_explicit'] = True
                if req_bearer_uid is None:
                    row['supported_by_uid'] = None
                elif row.get('support_source') == 'bearer' and row.get('supported_by_uid') is not None:
                    pass  # Keep geometrically verified bearer UID only; never stamp a rejected bearer UID.
                else:
                    row.pop('supported_by_uid', None)
        else:
            row['supported_by_uid'] = None
            row['supported_by_explicit'] = True
            if row.get('support_source') == 'bearer':
                row.pop('support_source', None)
    elif row.get('support_source') == 'bearer':
        row.setdefault('support_state', 'on_object')
    elif row.get('support_source') == 'proxy':
        row.setdefault('support_state', 'on_table')
    if req_z_explicit and hint is not None:
        row['support_z_explicit'] = True
    if req_bearer_explicit and 'supported_by_explicit' not in row:
        row['supported_by_explicit'] = True
        if req_bearer_uid is None:
            row['supported_by_uid'] = None
        elif row.get('support_source') != 'bearer':
            row.pop('supported_by_uid', None)
    if cavity:
        row['thickness_uncertain'] = True
    row['measurement_snapshot']=frame['sid']
    row['yaw_deg'] = canonical_yaw_deg(row)
    row['pose_anchor_xyz_m'] = row['xyz_m']
    return set_visibility(row,masks,frame["sid"],step=frame.get("step"))

class NoAttributablePixels(ValueError):
    pass

def search_region(frame, prompt, known):
    """Bound the searched optical frusta using public robot/object ranges as a depth prior."""
    from difflib import SequenceMatcher
    cams=frame['public']['cameras']
    arms = frame['public'].get('arms', {}).values()
    anchors=[a['control_pose']['position'] for a in arms if a.get('control_pose')]
    anchors.extend([np.asarray(a['T_world_from_root'])[:3,3] for a in arms if a.get('T_world_from_root') is not None])
    anchors.extend(r['xyz_m'] for r in known)
    corners=[]
    for cam in cams.values():
        if not anchors or cam.get('T_world_from_optical') is None or cam.get('intrinsic_K') is None:
            continue
        t=np.asarray(cam['T_world_from_optical'])
        h,w=cam['image_size']
        optical=(np.asarray(anchors)-t[:3,3])@t[:3,:3]
        depth=max(np.linalg.norm(optical,axis=1))
        corners.append(t[:3,3])
        for u,v in [(0,0),(0,h-1),(w-1,0),(w-1,h-1)]:
            ray=np.linalg.solve(cam['intrinsic_K'],[u,v,1.])
            corners.append(t[:3,3]+depth*(t[:3,:3]@ray))
    ranked=sorted(known,key=lambda r:(-SequenceMatcher(None,prompt.casefold(),r['label'].casefold()).ratio(),r['uid']))
    candidates=[{k:r[k] for k in ('uid','label','xyz_m','size_m','quaternion_wxyz','quality','source','visible_count','visible_cameras','basis','last_seen_snapshot','last_seen_cameras','steps_since_seen','uncertain') if k in r} for r in ranked[:5]]
    return dict(found=False,reason='no_attributable_pixels',score=0.,quality='search_region',
                candidates=candidates,checked_cameras=list(cams),snapshot_id=frame['sid'],
                geometry=dict(valid=False,reasons=['no_attributable_pixels']),
                search_region=None if not corners else dict(quality='search_region',min_xyz_m=np.min(corners,axis=0).tolist(),
                     max_xyz_m=np.max(corners,axis=0).tolist(),basis='union AABB of viewing frusta to measured robot and known-instance ranges'))

def object_mask(mask):
    borders = sum(edge.mean() > .25 for edge in (mask[0], mask[-1], mask[:, 0], mask[:, -1]))
    return 0 < mask.mean() <= .35 and (min(mask.shape[:2]) < 8 or borders < 2)

def alternatives(cameras, name, xyz, order, checked, cached, robot, excluded=None):
    origin = np.asarray(cameras[name]['T_world_from_optical'])[:3, 3]
    ranked = []
    for other in dict.fromkeys(order):
        if other in checked:
            continue
        cam = cameras.get(other)
        if not cam or cam.get('intrinsic_K') is None or cam.get('T_world_from_optical') is None or other not in robot:
            if excluded is not None:
                excluded[other] = 'uncalibrated'
            continue
        baseline = np.linalg.norm(np.asarray(cam['T_world_from_optical'])[:3, 3] - origin)
        if baseline <= .02:
            if excluded is not None:
                excluded[other] = 'insufficient_camera_baseline'
            continue
        pixel = project(cam, xyz)
        if pixel is None:
            if excluded is not None:
                excluded[other] = 'outside_camera_fov'
            continue
        margin = min(min(x, length-1-x)/length for x,length in zip(pixel, cam['image_size']))
        ranked.append((other not in cached, robot[other][tuple(pixel)], -baseline*(1+margin), other, pixel))
    distinct = []
    origins = []
    for *_, other, pixel in sorted(ranked):
        pos = np.asarray(cameras[other]['T_world_from_optical'])[:3, 3]
        if all(np.linalg.norm(pos-prev) > .02 for prev in origins):
            distinct.append((other, pixel))
            origins.append(pos)
        elif excluded is not None:
            excluded[other] = 'insufficient_camera_baseline'
    return distinct

def seed_orientation(spec: dict, previous: dict | None) -> dict:
    """Retain explicit declaration hints when refitting a known UID."""
    if previous:
        if (yaw := canonical_yaw_deg(previous)) is not None:
            spec.setdefault('yaw_deg', yaw)
        if previous.get('size_m') is not None:
            spec.setdefault('size_guess_m', previous['size_m'])
    return spec

def retry_support(host, frame, robot, registry, accepted):
    """Reprobe between the two depths because a rim can sit above the bearing surface."""
    revised, attempts = [], 0
    bases = [b for b in registry.values() if usable(b) and not b.get('held_by')
             and frame['sid'] in (b.get('measurement_snapshot'), b.get('last_seen_snapshot'))]
    arrivals = [b for b in bases if any(b is r for r in accepted)]
    if not bases or (host.prior or frame)['sid'] != frame['sid']:
        return []
    for row in (registry.values() if arrivals else accepted):
        if (registry.get(row['uid']) is not row or row.get('held_by') or row.get('maintainer_missing') or not row.get('pose_valid')
                or row.get('asset', {}).get('status') != 'provisional' or row.get('merged_into')):
            continue
        current = row.get('measurement_snapshot') == frame['sid']
        images = row.get('views', {}) if current else frame.get('track_masks', {}).get(row['uid'], {})
        if not images:
            continue
        masks = {n: decode(v) for n,v in images.items()} if current else images
        spec = seed_orientation({k: row[k] for k in ('label','family','uid')}, row)
        if current:
            spec['mask_sources'] = {n:v.get('source') for n,v in images.items()}
        baseline = reconstruct(frame, masks, spec, host, known=()) if not current or row.get('support_source') == 'bearer' else row
        known = bases if any(row is r for r in accepted) else arrivals
        primary = reconstruct(frame, masks, spec, host, known=known, primary=baseline)
        if primary.get('support_source') == 'bearer' and primary['pose_valid']:
            attempts += 1
            result = primary
            if robot is not None:
                result, _ = fit_declaration(frame, masks, spec, host.sam, robot, registry, host=host, primary=primary,
                                            order=frame['rgb'], checked=list(masks), probe=np.mean([primary['xyz_m'],baseline['xyz_m']], axis=0))
            if result is not primary or primary['support_z_m'] != row.get('support_z_m'):
                revised.append(align_equivalent_orientation(dict(result, uid=row['uid']), row))
            if attempts >= 4:
                break
    return revised

def fit_declaration(frame, masks, spec, client, robot_masks, registry, *, order, checked, cached=None, primary=None, probe=None,
                    min_score=0, collect_views=False, host=None, view_report=None):
    """Fit the primary evidence first. Optional cameras must independently corroborate it."""
    context = dict(known=registry.values(), host=host) if registry or host is not None else {}
    frame_ctx = frame
    if isinstance(frame, dict):
        extra_ctx = {'_sam_color_cache': {}}
        if frame.get('sam') is None and client is not None:
            extra_ctx['sam'] = client
        frame_ctx = dict(frame, **extra_ctx)
    trace_mode = _is_trace_spec(spec)
    if primary and trace_mode:
        row = _recheck_trace_primary(primary, frame_ctx, masks, spec)
    elif primary:
        row = primary
    else:
        try:
            row = reconstruct(frame_ctx, masks, spec, robot_masks=robot_masks, **context)
        except TypeError as exc:
            # Keep lightweight test/integration shims written for the pre-mask
            # signature usable while the production implementation accepts the
            # threaded robot exclusion.
            if "unexpected keyword argument 'robot_masks'" not in str(exc):
                raise
            row = reconstruct(frame_ctx, masks, spec, **context)
    name = next(iter(masks))
    excluded = {}
    def record_views():
        if view_report is not None:
            for cam_name in frame['public']['cameras']:
                if cam_name not in masks and cam_name not in excluded:
                    excluded[cam_name] = 'not_checked' if cam_name not in checked else 'no_primary_foreground'
            view_report.clear()
            view_report.update(primary_camera=name, cameras_used=list(masks), excluded_cameras=dict(excluded))
        return row, masks
    if (trace_mode or len(masks) != 1 or not row.get('pose_valid') or
            not collect_views and (spec.get('held_by') or row.get('held_by'))):
        return record_views()
    cameras = frame['public']['cameras']
    if host is not None and (len(order) < 2 or (host.prior or frame)['sid'] != frame['sid']):
        return record_views()
    allowed = owners(frame, masks, registry) or {spec.get('uid')}
    if host is not None:
        uid = next(iter(allowed))
        if len(allowed) != 1 or registry.get(uid, {}).get('held_by'):
            return record_views()
        item = host.mask_evidence.get(uid, {})
        tracked = frame.get('track_masks', {}).get(uid, {})
        if item.get('sid') == frame['sid']:
            tracked = {**item.get('masks', {}), **tracked}
        cached = {n: (mask, 0.) for n, mask in tracked.items()}
    cached = cached or {}
    views = alternatives(cameras, name, row['xyz_m'] if probe is None else probe, order, checked, cached, robot_masks, excluded=excluded)
    if not collect_views:
        views = views[:2]
    for other, pixel_other in views:
        if host is not None and (host.prior or frame)['sid'] != frame['sid']:
            break
        checked.append(other)
        if host is not None and robot_masks[other][tuple(pixel_other)]:
            excluded[other] = 'robot_occluded_projection'
            continue
        try:
            extra = (cached[other][0] if other in cached else
                     segment(client, frame['rgb'][other], point=pixel_other, min_score=min_score)[0])
            if extra is None or not object_mask(extra):
                excluded[other] = 'no_valid_segment'
                continue
            extra = material_mask(extra, robot_masks[other], point=pixel_other)
            if extra is None:
                excluded[other] = 'robot_occluded_projection' if robot_masks[other][tuple(pixel_other)] else 'robot_occluded_mask'
                continue
            rivals = owners(frame, {other: extra}, registry) - allowed
            if rivals:
                excluded[other] = 'owned_by_other_uid:' + ','.join(sorted(rivals))
                continue
            color = appearance(frame, {other: extra})
            if not compatible(row, dict(appearance=color)):
                excluded[other] = 'appearance_mismatch'
                continue
            joint = {**masks, other: extra}
            proposed = reconstruct(frame_ctx, joint, spec, **context)
        except RequestRejected:
            excluded[other] = 'reconstruction_rejected'
            continue
        except Exception as exc:
            # An optional sensor failure must leave the primary measurement intact.
            logger.exception("Multi-view reconstruction failed for camera=%s", other)
            if host := context.get('host'):
                host.log('reconstruction_exception', camera=other, error=f'{type(exc).__name__}: {exc}')
            excluded[other] = f'reconstruction_exception:{type(exc).__name__}'
            continue
        if usable(proposed) and proposed.get('rms_px', np.inf) <= 3 and compatible(row, proposed):
            row, masks = proposed, joint
            if not collect_views:
                break
        elif proposed.get('rms_px', np.inf) > 3:
            excluded[other] = 'high_reprojection_rms'
        else:
            excluded[other] = 'stereo_geometry_mismatch'
    return record_views()

def _candidates(frame, client, camera, prompt, point, min_score, order, cached, checked, previous, box, evidence):
    """Yield native masks lazily so cleanup and table rejection resume the same bounded search."""
    cameras = frame['public']['cameras']
    trace_prev = _is_trace_spec(previous)
    if trace_prev:
        # In trace mode, never invoke SAM and never recycle historical previous['views'] as fresh evidence.
        if box is not None:
            checked.append(camera)
            if camera in cached:
                mask, score = cached[camera]
                yield camera, point, mask, score, 'maintainer_trace'
            return
        for name in order:
            checked.append(name)
            if name in cached:
                mask, score = cached[name]
                pixel = point if name == camera else None
                yield name, pixel, mask, score, 'maintainer_trace'
        return
    def zoom(name, roi, pixel=None, *, padded=True):
        options = {} if padded else dict(pad_ratio=0, min_pad_px=0)
        z = zoom_segment(client, frame['rgb'][name], cameras[name], box=roi, point=pixel,
                         prompt=prompt, min_score=min_score, **options)
        evidence['zoom'] = (name, roi, pixel, z)
        x, y, u, v = z.crop_box_xyxy
        # A mask that fills the padded crop has no visible foreground boundary.
        full = z.mask is not None and z.mask[y:v+1,x:u+1].all()
        return name, pixel, None if full else z.mask, z.score, z.source
    if box is not None:
        checked.append(camera)
        if point is None and not prompt:
            point = [(box[1]+box[3])//2, (box[0]+box[2])//2]
        yield zoom(camera, box, point)
        return
    anchor = None
    if point is not None and len(order) > 1 and (plane_z := table_plane(frame)) is not None:
        anchor = ray_estimate(cameras[camera], point[::-1], plane_z, [3,3])[0]
    previous_roi = None
    for name in order:
        checked.append(name)
        cam = cameras[name]
        pixel = point if name == camera else (project(cam, anchor) if anchor is not None else None)
        if name in cached and not (point is not None and prompt):
            mask, score = cached[name]
        elif pixel is not None or prompt:
            mask, score = segment(client, frame['rgb'][name], prompt=prompt, point=pixel, min_score=min_score)
        else:
            continue
        yield name, pixel, mask, score, 'sam3_point' if pixel is not None else 'sam3_text'
        if point is not None and name == camera:
            for side in (160, 96):
                yield zoom(name, centered(point, side, cam), point, padded=False)
        elif point is None and previous and previous_roi is None:
            roi = previous.get('views', {}).get(name, {}).get('box')
            if name in cached and cached[name][0].any():
                roi = bounds(cached[name][0])
            elif not roi and cam.get('T_world_from_optical') is not None and 'quaternion_wxyz' in previous:
                projected = silhouette(previous, cam)
                if projected.any():
                    roi = bounds(projected)
            if roi:
                previous_roi = name, roi
    if point is None and previous_roi:
        yield zoom(*previous_roi)
    elif point is None and prompt and cameras[order[0]]:
        h, w = cameras[order[0]]['image_size']
        yield zoom(order[0], [w//4,h//4,w-1-w//4,h-1-h//4], padded=False)

def locate_object(frame, client, camera, prompt, point, min_score, known, robot_masks, *, order, cached, checked,
                  previous=None, collect_views=False, anchors=None, identity_guard=False, explicit_uid=True,
                  box=None, evidence=None):
    evidence = {} if evidence is None else evidence
    trace_prev = _is_trace_spec(previous)
    candidates = _candidates(frame, client, camera, prompt, point, min_score, order, cached, checked, previous, box, evidence)
    for name, pixel, mask, score, source in candidates:
        if mask is None or not object_mask(mask):continue
        mask=material_mask(mask,robot_masks[name],point=pixel)
        if mask is None:continue
        evidence['foreground'] = (name, mask, score, source, pixel)
        masks = {name: mask}
        registry = {r['uid']: r for r in known}
        mask_sources = {name: source} if source.startswith('sam3_zoom') else {}
        if trace_prev or source == 'maintainer_trace':
            mask_sources = {**((previous or {}).get('mask_sources') or {}), name: 'maintainer_trace'}
        spec = dict(label=prompt or (previous or {}).get('label','point-selected body'),
                    family=(previous or {}).get('family','box'), auto_family=not previous,
                    mask_sources=mask_sources,
                    uid=(previous or {}).get('uid'), held_by=(previous or {}).get('held_by'))
        if trace_prev or source == 'maintainer_trace':
            spec['mode'] = 'trace'
        seed_orientation(spec, previous)
        row, masks = fit_declaration(frame, masks, spec, client, robot_masks, registry, order=order,
                                     checked=checked, cached=cached, min_score=min_score, collect_views=collect_views,
                                     view_report=evidence.setdefault('view_diagnostics', {}))
        row = align_equivalent_orientation(row, previous)
        evidence['used_masks'] = masks
        size = row.get('size_m')
        if (size is not None and min(size[:2]) >= .20 and size[2] <= .025
                and (not row.get('pose_valid') or len(masks) == 1 and row.get('thickness_uncertain', True))):
            continue
        if 'xyz_m' in row:
            import os
            b9 = os.environ.get('RD_TWIN_BATCH9_GUARD', '0').strip().casefold() in ('1', 'true', 'on')
            prev_uid = (previous or {}).get('uid')
            req_uid = prev_uid if (explicit_uid or not b9) else None
            use_hint = prev_uid if b9 else None
            if use_hint and point is not None and not explicit_uid and previous:
                prev_stale = previous.get('tracking') in ('lost', 'uncertain', 'occluded') or not previous.get('pose_valid', True)
                if prev_stale and 'xyz_m' in previous and 'size_m' in previous:
                    from .identity import match_masks
                    from .validation import decode as _decode_view
                    prev_dist = float(np.linalg.norm(np.subtract(previous['xyz_m'], row['xyz_m'])))
                    prev_rad = max(.04, float(np.linalg.norm(previous['size_m'])))
                    row_views = {vn: _decode_view(vv) for vn, vv in row.get('views', {}).items() if vv.get('png')}
                    overlap_score = match_masks(frame, row_views, prev_uid, previous, xyz=row['xyz_m'], candidate=row)[0] if row_views else 0.
                    if prev_dist > prev_rad or overlap_score < .15:
                        use_hint = None
            uid=associate(frame,row,registry,req_uid, anchors=anchors, guard=identity_guard,
                          hint_uid=use_hint, relocalize_stale=b9)
            if uid:
                row['uid']=uid
                if not prompt:
                    row['label']=next(r['label'] for r in known if r['uid']==uid)
        return row,name,mask,score
    raise NoAttributablePixels('No attributable pixels for the query in any supplied view')

def contacts(rows):
    pairs=[]
    for i,a in enumerate(rows):
        for b in rows[i+1:]:
            if 'lost' in (a.get('change'),b.get('change')):continue
            low,high=sorted((a,b),key=lambda r:r['xyz_m'][2])
            lo,hi=half_extents(low),half_extents(high)
            delta=np.array(high['xyz_m'])-low['xyz_m']
            if np.all(abs(delta[:2])<lo[:2]+hi[:2]) and abs(delta[2]-lo[2]-hi[2])<=.005:
                pairs.append([low['uid'],high['uid'],'possible_support_contact'])
    return pairs
