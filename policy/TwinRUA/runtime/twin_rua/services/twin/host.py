"""Per-exposure host tracking, delta publication and latest-only semantic review."""
import hashlib
import json
import os
import threading
import time
import traceback
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from queue import Queue
import numpy as np
from PIL import Image
from .fit import vertices
from . import pose_fit
from .orientation import align_equivalent_orientation, canonical_yaw_deg
from .attachment import bearer_surface_z_at, mark_unsupported, reacquired
from .features import TwinFeatures, features
from .effects import ActionEffects
from .visibility import set_visibility,inferred,label_last_seen,pose_limitation,STALE_POSE_NEXT_EVIDENCE
from .reconstruct import contacts, fit_declaration, retry_support, seed_orientation, segment_detail
from .refine import bounds, polygon_mask, region, zoom_segment
from .store import public_frame, wire
from .assets import ObjectAssets
from .identity import ProposalRejected, associate, dominates, protected, stationary_occlusion
from .tracking import clear_missing, update, _record_stationary_head
from .validation import aperture_leak, half_extents, decode, below_floor, floor_z, geometry_status, usable, material_mask, height_collapse
from twin_rua.services.environment.contracts import RequestRejected
from twin_rua.telemetry.logging import get_logger

logger = get_logger("twin.host")

FIELDS=('uid','label','xyz_m','size_m','quaternion_wxyz','family','quality','basis','held_by','tracking','source','visible_cameras','visible_count','last_seen_snapshot','last_seen_cameras','steps_since_seen','uncertain','pose_valid','pose_rejection','fit_failures','merged_into','identity_state','pose_source','verified_stationary','reanchored_from_snapshot','prior_size_m','maintainer_revision_delta',
        'support_z_m','support_state','supported_by_uid','released_unseen','unsupported_midair','release_xyz_m','velocity_xy_m_per_step')
def declared_material(sam, rgb, outline, robot, superseded, *, mode='auto', mark=None, prompt=None,
                      box=None, trace=False, detail=None):
    from scipy.ndimage import binary_dilation, distance_transform_edt
    d = {} if detail is None else detail
    observed = outline & ~robot
    d.update(robot_exclusion_fraction=float(1-observed.sum()/max(1,outline.sum())), terminal_status='robot_exclusion')
    if not observed.any():
        return None
    def accept(mask, source):
        d.update(mask_source=source, terminal_status='accepted')
        return mask
    if mode == 'trace':
        return accept(observed, 'maintainer_trace')
    pixels = np.argwhere(observed)
    point = mark[::-1] if mark else pixels[np.argmin(np.linalg.norm(pixels-pixels.mean(0), axis=1))].tolist()
    tolerance = binary_dilation(outline, iterations=2)
    def checked(mask, seed):
        clean = material_mask(mask, robot, outline=outline, point=seed)
        if clean is not None and not (clean & ~tolerance).any():
            return clean
    d['terminal_status'] = 'material_cleanup_empty'
    if mode == 'auto':
        mask, score, status = segment_detail(sam, rgb, point=point)
        d.update(raw_sam_status=status, raw_sam_score=score)
        if mask is not None:
            if (clean := checked(mask, point)) is not None:
                return accept(clean, 'sam3_point')
            if not superseded() and (observed & ~mask).any():
                # Through an opening, only an enclosing rim may replace the first pick.
                distance = distance_transform_edt(observed & ~mask)
                seed = list(map(int, np.unravel_index(distance.argmax(), distance.shape)))
                rim, score, status = segment_detail(sam, rgb, point=seed)
                d.update(rim_status=status, rim_score=score)
                if rim is not None and rim[tuple(seed)] and aperture_leak(mask, rim & ~robot):
                    if (clean := checked(rim, seed)) is not None:
                        return accept(clean, 'sam3_rim')
    if superseded():
        d['terminal_status'] = 'stale_exposure'
        return None
    d['zoom_attempted'] = True
    zoom = zoom_segment(sam, rgb, dict(image_size=outline.shape), box=box or bounds(outline), point=point, prompt=prompt)
    d.update(zoom_status=zoom.status, zoom_score=zoom.score, crop_box_xyxy=zoom.crop_box_xyxy)
    if zoom.mask is None:
        d['terminal_status'] = zoom.status
    else:
        foreground = material_mask(zoom.mask, robot, point=point)
        if foreground is None:
            d['terminal_status'] = 'robot_exclusion' if (zoom.mask & robot).any() else 'material_cleanup_empty'
        elif (foreground & tolerance).sum() >= .5*foreground.sum():
            # A crop-sized background cannot become a valid object just by clipping it.
            clean = material_mask(foreground & tolerance, robot, outline=outline, point=point)
            if clean is not None:
                return accept(clean, zoom.source)
    if trace:
        return accept(observed, 'maintainer_trace')


def declaration_masks(sam, frame, spec, robot, outcome):
    mode, views, boxes = spec.get('mode','auto'), spec.get('views',{}), spec.get('boxes',{})
    masks = {}
    stale = bool(spec.get('uid') and frame['superseded']())
    for name in dict.fromkeys([*views, *boxes]):
        d = outcome['cameras'][name] = dict(prompt_mode=mode, raw_sam_status=None, raw_sam_score=None,
            zoom_attempted=False, zoom_status=None, robot_exclusion_fraction=None, mask_source=None)
        if stale:
            d['terminal_status'] = 'stale_exposure'
            continue
        poly, box = views.get(name), boxes.get(name)
        if name not in frame['rgb'] or mode == 'trace' and not poly:
            d['terminal_status'] = 'missing_view'
            continue
        camera = frame['public']['cameras'][name]
        if poly:
            outline = polygon_mask(poly, camera)
        else:
            x, y, u, v = region(box, camera)
            outline = np.zeros(camera['image_size'], bool)
            outline[y:v+1, x:u+1] = True
        mark = spec.get('marks', {}).get(name)
        mask = declared_material(sam, frame['rgb'][name], outline, robot[name], frame['superseded'], mode=mode,
                                 mark=mark, prompt=spec['label'], box=box, detail=d,
                                 trace=bool(poly and len(poly) - (poly[0] == poly[-1]) >= 4))
        if mask is not None:
            masks[name] = mask
    return masks

def _tips(arms):
    return {name:deepcopy(arm.get('control_pose', {}).get('position')) for name, arm in arms.items()}


def reanchor_stationary_proposal(f, current, row, robot_current, *, historical=False):
    """Check stationary material in the fixed camera before delayed admission."""
    if row.get('uid') and not historical:
        return None, 'existing_uid'
    cam_old, cam_cur = ((frame.get('public') or {}).get('cameras', {}).get('head') for frame in (f, current))
    if not cam_old or not cam_cur:
        return None, 'no_head_camera'
    if cam_old.get('image_size') != cam_cur.get('image_size'):
        return None, 'head_size_changed'
    t_old, t_cur = (cam.get('T_world_from_optical') for cam in (cam_old, cam_cur))
    if t_old is None or t_cur is None or not np.allclose(t_old, t_cur, atol=1e-4):
        return None, 'head_camera_moved'
    if historical and (any(c.get('intrinsic_K') is None for c in (cam_old,cam_cur)) or
                       not np.allclose(cam_old['intrinsic_K'], cam_cur['intrinsic_K'])):
        return None, 'calibration_changed'
    view = (row.get('views') or {}).get('head')
    if not view or not view.get('png') or 'head' not in f.get('rgb', {}) or 'head' not in current.get('rgb', {}):
        return None, 'missing_head_view'
    mask = decode(view)
    area = int(mask.sum())
    if area < 25:
        return None, 'mask_too_small'
    rmask = (robot_current or {}).get('head')
    if historical and (rmask is None or rmask.shape != mask.shape or (mask & rmask).any()):
        return None, 'unverified_visibility'
    if rmask is not None and np.count_nonzero(mask & rmask) >= .05 * area:
        return None, 'robot_occluded_in_current'
    img_old, img_cur = (np.asarray(Image.open(BytesIO(frame['rgb']['head'])).convert('RGB'), np.float32) for frame in (f,current))
    if img_old.shape != img_cur.shape or img_old.shape[:2] != mask.shape:
        return None, 'image_shape_mismatch'
    if historical:
        from scipy.ndimage import binary_dilation, binary_erosion
        band = binary_dilation(mask, iterations=2) & ~binary_erosion(mask, iterations=2)
        if np.mean(np.abs(img_cur[band] - img_old[band]).mean(axis=1) > 25) > .04:
            return None, 'boundary_changed'
    diff = np.abs(img_cur[mask] - img_old[mask]).mean(axis=1)
    mean_l1, p90_l1 = float(diff.mean()), float(np.percentile(diff, 90))
    if mean_l1 >= 12.0 or p90_l1 >= 28.0 or historical and np.mean(diff > 25) > .02:
        return None, f'pixels_changed(mean={mean_l1:.1f},p90={p90_l1:.1f})'
    keep_mv = bool(row.get('multiview_depth') and row.get('quality') in ('conditional', 'fit'))
    updated = set_visibility(dict(row, views={'head':view},
                                  quality=row['quality'] if keep_mv else 'coarse',
                                  depth_uncertain=not keep_mv,
                                  measurement_snapshot=current['sid'], reanchored_from_snapshot=f['sid']),
                             ['head'], current['sid'], step=current.get('step'))
    return updated, {'mean_l1': round(mean_l1, 2), 'p90_l1': round(p90_l1, 2), 'area_px': area}

def label_aliases(previous, label):
    names = [previous.get('label'), *previous.get('aliases', ())]
    return list({s.casefold(): s for s in names if s and s.strip() and s.casefold() != label.casefold()}.values())[:6]

def compact(row,step=None,*,evidence_at=None,stale=False):
    raw = row
    if not row.get("visible_cameras") and row.get("quality")!="inferred":row=inferred(row,step)
    result={k:row[k] for k in FIELDS if k in row}
    if row.get('attachment'):
        result['attachment']={k:row['attachment'][k] for k in ('state','arm','confirmed_step','release_step','slip_detected') if k in row['attachment']}
        if reason := row['attachment'].get('contact_conflict'):
            result['attachment'].update(contact_conflict=reason)
            if result['attachment'].get('state') == 'confirmed':
                result['attachment']['state'] = 'unverified'
                result.pop('held_by', None)
    result.setdefault('visible_cameras',[])
    result['visible_count']=len(result['visible_cameras'])
    if row.get('asset',{}).get('revision'):
        result['asset']={k:row['asset'][k] for k in ('revision','geometry_quality','status','decision')}
    if result['visible_count']:
        result.pop('last_seen_snapshot',None)
        result.pop('last_seen_cameras',None)
    if evidence_at is not None:
        from .answers import object_evidence
        snapshot, now = evidence_at
        result['geometry_evidence'] = object_evidence(
            dict(raw, **result), snapshot, step, now, geometry_status(raw)['reasons'])
    if raw.get('identity_limitation'):
        result['identity_limitation'] = raw['identity_limitation']
        result['identity_next_evidence'] = 'reobserve_from_another_calibrated_view'
    if stale:
        label_last_seen(result, raw, step)
    return result

BLOCK_BYTES=4096
# Bytes kept free of changes and relations for object rows when RD_TWIN_ROW_BUDGET is on.
ROW_RESERVE_BYTES=1536
SHORT_FIELDS=('uid','label','xyz_m','held_by','tracking','pose_valid','pose_limitation','last_seen_step')

def short_row(row):
    """The fields an action needs to target an object; twin_query returns the rest."""
    return {k:row[k] for k in SHORT_FIELDS if k in row}

def budget_rows(block,append,total,first,deferred):
    """Keep at least one object row and report what the byte cap left out."""
    if first is not None and not block['objects']:
        # Changes and relations give way, last first, until one short row fits.
        first=short_row(first)
        for key in ('relations','changes'):
            while block[key] and not append('objects',first):
                block[key].pop()
            if block['objects']:break
    for key,rest in deferred:
        for item in rest:
            if not append(key,item):break
    if total>len(block['objects']):
        # The count itself must fit: the trailing relation, change or extra row gives way.
        while True:
            block['objects_omitted']=total-len(block['objects'])
            if len(json.dumps(block).encode())<=BLOCK_BYTES:break
            key=next((k for k in ('relations','changes','objects') if block[k] and (k!='objects' or len(block[k])>1)),None)
            if key is None:
                block.pop('objects_omitted');break
            block[key].pop()

class HostTwin:
    def __init__(self,directory,instruction,image_reader,model,sam,robot,artifacts=None):
        self.directory=Path(directory)
        self.directory.mkdir(parents=True,exist_ok=True)
        if any(self.directory.glob('v[0-9]*.json')):
            raise ValueError('Twin history already exists; use a new episode output directory.')
        from twin_rua.artifacts.store import ArtifactStore
        self.owns_asset_store=artifacts is None
        self.asset_store=artifacts if artifacts is not None else ArtifactStore(self.directory/'assets')
        self.assets=ObjectAssets(self.asset_store)
        self.instruction,self.reader,self.model,self.sam=instruction,image_reader,model,sam
        self.cv, self.writer, self.queue = threading.Condition(), threading.RLock(), Queue()
        self.ids, self.actions, self.times, self.exposures = {}, {}, {}, {}
        self.rows, self.best_evidence, self.operator_steps, self.absence = {}, {}, {}, {}
        self.features = TwinFeatures.from_environment()
        self.appearance_references = {}
        self.burst_attempts = set()
        self.object_history,self.history_start,self.history_frames = {},None,[]
        self.effects = ActionEffects() if self.features.effects else None
        self.covered=self.version=self.counter=0
        self.sync_blocked_at = self.host_error = None
        self.snapshot_id = self.state_version = self.native_step = None
        self.changed, self.change_history, self.relations = [], [], []
        self.robot, self.stamps, self.misses, self.track_states = robot, {}, {}, {}
        self.contact_since_fit, self.mask_evidence, self.recovery_steps = set(), {}, {}
        self.arm_path, self.last_disturbance, self.last_track_loss, self.motion_tracks = [], {}, {}, {}
        self.last_gray = self.prior = self.mail = None
        self.closing=False
        self.threads=[threading.Thread(target=f,daemon=True) for f in (self._host,self._review)]
        for t in self.threads:t.start()

    def log(self,event,**values):
        with (self.directory/'metrics.jsonl').open('a') as f:
            print(wire(dict(event=event,at=time.time(),**values)),file=f)

    def frame(self,m):
        rgb={}
        for n,c in m['cameras'].items():
            b=self.reader(c['rgb']['artifact_id'])
            if hashlib.sha256(b).hexdigest()!=c['rgb']['sha256']:raise ValueError('bad RGB digest')
            rgb[n]=b
        public = public_frame(m,self.instruction)
        for side, arm in public['arms'].items():
            model = (getattr(self, 'robot', None) or {}).get('arms', {}).get(side, {}).get('hand', {}).get('opening_model', {})
            arm.update({k:model[k] for k in ('min_opening_m','max_opening_m') if k in model})
        return dict(public=public,rgb=rgb,captured_at=m.get('captured_at'),
                    action=self.actions.get(m['snapshot_id']),
                    rgb_refs={n:c['rgb'] for n,c in m['cameras'].items()},
                    sid=m['snapshot_id'],state=m['state_version'],step=m['state'].get('native_steps'))

    def offer(self,m,*,action=None):
        if m is None:return
        sid=m['snapshot_id']
        with self.cv:
            if action is not None:
                if action.state_version != m['state_version']:
                    raise ValueError('Twin action evidence must belong to the offered exposure.')
                # Aggregate tool publication repeats the final primitive; keep
                # its identity without replaying this snapshot or its motion.
                self.actions.setdefault(sid,action.to_dict())
            if sid not in self.ids:
                seq=self.ids[sid]=len(self.ids)+1
                # Preserve measured sweeps even if the host coalesces RGB work.
                self.arm_path.append((m['state_version'], _tips(m.get('state', {}).get('arms', {}))))
                self.times[seq]=time.monotonic()
                self.queue.put((seq,m))
            return self.ids[sid]

    def sync(self,force=False):
        limits=dict(sync_lag=2,sync_age_s=3,sync_timeout_s=120)
        limits.update(self.controls())
        with self.cv:
            lag=len(self.ids)-self.covered
            age=time.monotonic()-self.times[self.covered+1] if lag else 0
            if not lag or (not force and lag<=limits['sync_lag'] and age<=limits['sync_age_s']):
                return {}
            if getattr(self, "sync_blocked_at", None) == self.covered:
                return {"sync_wait_skipped": True, "lag_at_return": lag}
            start=time.monotonic()
            ok=self.cv.wait_for(lambda:self.covered>=len(self.ids) or self.closing,timeout=limits['sync_timeout_s'])
            if not ok:
                self.sync_blocked_at = self.covered
            result=dict(wait_s=round(time.monotonic()-start,4),sync_timeout=not ok,lag_at_return=len(self.ids)-self.covered)
        self.log('wait',**result)
        return result

    def focus(self, uids, step=None):
        with self.cv:
            self.operator_steps.update((u, step if step is not None else self.native_step or 0) for u in uids if u in self.rows)

    def _admit(self, f, row):
        reasons = row.get('admission', {}).get('reasons', [])
        if below_floor(f, row):
            reasons = ['below_scene_floor']
        elif row.get('admission', {}).get('state') != 'rejected':
            return
        record = self.assets.reject(row, f, reasons, self.version)
        self.log('proposal_rejected', artifact_id=record, reasons=reasons)
        raise ProposalRejected('Object candidate rejected: '+', '.join(reasons), reasons=reasons)

    def publish(self,f,updates,event,seq=None,tracked=(), *, outcomes=None):
        # Writers hold writer across association and commit; readers only borrow the immutable result.
        rows=dict(self.rows)
        counter=self.counter
        contact = set(self.contact_since_fit)
        references = self.appearance_references.copy()
        changes=[]
        proposals, updates = updates, []
        observed = rows | {r.get('uid') or i:r for i,r in enumerate(proposals) if r.get('measurement_snapshot') == f['sid']}
        committed = []
        for index, r in enumerate(proposals):
            uid=r.get('uid')
            verified = r.get('identity_verified_snapshot') == f['sid']
            reanchoring = event == 'stationary_reanchor'
            proposal_event = 'reconstruction' if reanchoring else 'geometry_recovery' if r.get('geometry_recovery') else event
            if uid not in rows:
                self._admit(f, r)
            elif below_floor(f, r):
                continue
            missing = (event == 'identity' and 'maintainer_missing' in r and r.get('tracking') in ('lost','occluded')
                       and (r['maintainer_missing'].get('snapshot') == f['sid'] or not verified and r.get('measurement_snapshot') != f['sid']))
            active = (event == 'identity' and uid in rows and uid not in contact and not rows[uid].get('held_by')
                      and rows[uid].get('tracking') != 'lost' and (f.get('step') or 0) - self.operator_steps.get(uid, -100) <= 64)
            if active and missing and r['tracking'] == 'lost':
                old, sid = rows[uid], r['maintainer_missing'].get('snapshot', f['sid'])
                if any(old.get(k) == sid for k in ('last_seen_snapshot','identity_verified_snapshot','measurement_snapshot')):
                    continue
                if self.absence.setdefault(uid, sid) == sid and self.misses.get(uid, 0) < 2:
                    r = dict(old, tracking='occluded', maintainer_missing=r['maintainer_missing'])
            if missing:
                r = dict(r, visible_cameras=[], visible_count=0)
                if r['tracking'] == 'lost':
                    r.update(identity_state='unresolved', pose_valid=False)
                self.track_states[uid] = r['tracking']
                self.mask_evidence.pop(uid, None)
            semantic = proposal_event in ('identity', 'reconstruction','geometry_recovery') and not missing
            previous = rows.get(uid)
            if (event == 'identity' and not missing and previous
                    and previous.get('measurement_snapshot') == f['sid']
                    and (previous.get('quality') in ('conditional', 'fit') or previous.get('multiview_depth'))
                    and r.get('quality') == 'coarse' and len(r.get('views', {})) == 1):
                continue
            if (semantic or event == 'host' and r.get('measurement_snapshot') == f['sid']) and stationary_occlusion(f, previous, r, observed):
                rows[uid] = dict(previous, tracking='occluded', visible_cameras=[], visible_count=0)
                if height_collapse(previous, r): rows[uid]['thickness_uncertain'] = True
                self.track_states[uid] = 'occluded'
                self.mask_evidence.pop(uid, None)
                f.get('track_masks', {}).pop(uid, None)
                updates.append(rows[uid])
                changes.append([uid, 'occluded'])
                continue
            best = self.best_evidence.get((uid, f['sid']), previous)
            try:
                if semantic and protected(f, r, rows, self.best_evidence):
                    continue
            except RequestRejected as exc:
                if event == 'reconstruction':
                    raise
                self.log('identity_rejected',reason=str(exc))
                continue
            if uid not in rows and not reanchoring:
                counter+=1
                uid=f'i{counter:04d}'
                r=dict(r,uid=uid)
            change='new'
            refit = uid in rows and semantic
            release_observed = False
            decl_state_explicit = bool(r.pop('support_state_explicit', False))
            decl_bearer_explicit = bool(r.pop('supported_by_explicit', False))
            decl_z_explicit = bool(r.pop('support_z_explicit', False))
            decl_support_state = r.get('support_state') if decl_state_explicit else None
            decl_supported_by = r.get('supported_by_uid') if decl_bearer_explicit else None
            # Follow merged bearer identity and reject post-association self-support on BOTH new and refit rows.
            def _canonical_bearer(cand_uid):
                if cand_uid is None:
                    return None
                seen_b = set()
                cur = cand_uid
                while cur in rows and rows[cur].get('merged_into') and cur not in seen_b:
                    seen_b.add(cur)
                    cur = rows[cur]['merged_into']
                return None if cur == uid else cur
            decl_supported_by = _canonical_bearer(decl_supported_by)
            raw_b = r.get('supported_by_uid')
            if raw_b is not None:
                canon_raw = _canonical_bearer(raw_b)
                if canon_raw is None:
                    r.pop('supported_by_uid', None)
                    if r.get('support_source') == 'bearer':
                        r.pop('support_source', None)
                        r.pop('support_z_m', None)
                        r.pop('release_support_z_m', None)
                else:
                    r['supported_by_uid'] = canon_raw
            else:
                r.pop('supported_by_uid', None)
            decl_support_z = r.get('support_z_m')
            decl_support_source = r.get('support_source')
            def _apply_declared_support(target_row):
                if target_row.get('held_by'):
                    return
                if decl_bearer_explicit and decl_supported_by is None:
                    target_row.pop('supported_by_uid', None)
                    if target_row.get('support_source') == 'bearer':
                        target_row.pop('support_source', None)
                        target_row.pop('support_z_m', None)
                        target_row.pop('release_support_z_m', None)
                if decl_support_state in ('on_table', 'dropped'):
                    target_row.update(support_state=decl_support_state, support_state_explicit=True)
                    target_row.pop('supported_by_uid', None)
                    target_row.pop('release_support_z_m', None)
                    if decl_z_explicit and decl_support_z is not None and np.isfinite(decl_support_z):
                        z_val = round(float(decl_support_z), 5)
                        target_row.update(support_z_m=z_val, release_support_z_m=z_val, support_source='hint')
                    else:
                        target_row.pop('support_z_m', None)
                        if target_row.get('support_source') in ('bearer', 'hint', 'reacquired_elevated'):
                            target_row.pop('support_source', None)
                elif decl_support_state == 'on_object':
                    target_row['support_state'] = 'on_object'
                    bearer_row = rows.get(decl_supported_by) if decl_supported_by and decl_supported_by != uid else None
                    # Verify local footprint contact on the named bearer rather than trusting global max vertex Z.
                    xy_ref = target_row.get('xyz_m')
                    b_local_z = (
                        bearer_surface_z_at(bearer_row, xy_ref[:2], exclude_uid=uid)
                        if bearer_row is not None and isinstance(xy_ref, (list, tuple)) and len(xy_ref) >= 2
                        else None
                    )
                    if b_local_z is not None:
                        b_top = round(b_local_z, 5)
                        target_row.update(supported_by_uid=decl_supported_by, release_support_z_m=b_top,
                                          support_z_m=b_top, support_source='bearer')
                        target_row.pop('unsupported_midair', None)
                    else:
                        # Do not retain stale bearer metadata or stamp a rejected/unverified bearer.
                        if target_row.get('support_source') == 'bearer':
                            target_row.pop('support_source', None)
                            target_row.pop('support_z_m', None)
                            target_row.pop('release_support_z_m', None)
                        target_row.pop('supported_by_uid', None)
                        if (not decl_bearer_explicit
                                and decl_support_source == 'bearer'
                                and decl_support_z is not None and np.isfinite(decl_support_z)):
                            z_val = round(float(decl_support_z), 5)
                            target_row.update(release_support_z_m=z_val, support_z_m=z_val, support_source='bearer')
                        elif decl_z_explicit and decl_support_z is not None and np.isfinite(decl_support_z):
                            z_val = round(float(decl_support_z), 5)
                            target_row.update(release_support_z_m=z_val, support_z_m=z_val, support_source='hint')
                elif decl_support_state in ('in_air', 'unknown'):
                    target_row['support_state'] = decl_support_state
                    target_row.pop('supported_by_uid', None)
                    target_row.pop('release_support_z_m', None)
                    if target_row.get('support_source') == 'bearer':
                        target_row.pop('support_source', None)
                    if decl_z_explicit and decl_support_z is not None and np.isfinite(decl_support_z):
                        z_val = round(float(decl_support_z), 5)
                        target_row.update(support_z_m=z_val, release_support_z_m=z_val, support_source='hint')
                    elif not decl_z_explicit:
                        target_row.pop('support_z_m', None)
                elif decl_z_explicit and decl_support_z is not None and np.isfinite(decl_support_z):
                    z_val = round(float(decl_support_z), 5)
                    target_row.update(release_support_z_m=z_val, support_z_m=z_val, support_source='hint')
            if event not in ('asset_restore','identity_resolution') and not missing:
                if refit and not reanchoring:
                    r=dict(r)
                    for key in ('attachment','identity_state','pose_source'):
                        if key in previous:r[key]=deepcopy(previous[key])
                    release_observed = r.pop('release_observed', False)
                    if release_observed:
                        r.pop('held_by',None)
                        if r.get('attachment'):
                            r['attachment'].update(state='released',release_snapshot=f['sid'],release_step=f.get('step'))
                    elif 'held_by' not in r and previous.get('held_by'):r['held_by']=previous['held_by']
                    if previous.get('attachment',{}).get('state') in ('candidate','confirmed','suspect','released'):
                        # Shape proposals cannot bypass the gripper correction bounds, nor corrupt a held object's label across colors.
                        from .identity import _primary_color_conflict
                        keep_label = previous.get('label') if (previous.get('held_by') and _primary_color_conflict(previous, r)) else r['label']
                        seed = dict(previous, attachment=r['attachment'], label=keep_label)
                        if not r.get('held_by'):seed.pop('held_by',None)
                        else:seed['held_by']=r['held_by']
                        _apply_declared_support(seed)
                        if release_observed:
                            mark_unsupported(seed, f, rows)
                            if decl_support_state == 'on_object' and seed.get('unsupported_midair') and not decl_z_explicit:
                                seed['support_state'] = 'on_object'
                        r = pose_fit.fit_pose(seed, f, r.get('views', {}), host=self)
                if previous and r.get('quaternion_wxyz') is not None:
                    r = align_equivalent_orientation(r, previous)
                candidate=r
                r=self.assets.maintain(r,previous,f,proposal_event,self.version+1)
                decision = r['asset']['decision']
                mv_recovery = proposal_event == 'geometry_recovery' and bool(candidate.get('multiview_depth'))
                if refit and not reanchoring and (decision == 'shape_retained' or (decision == 'pose_or_evidence_update'
                              and not mv_recovery
                              and (len(r.get('views', {})) == 1 or r.get('edge_censored')) and r.get('support_source') != 'bearer')):
                    from .identity import _primary_color_conflict
                    keep_label = previous.get('label') if (previous.get('held_by') and _primary_color_conflict(previous, r)) else r['label']
                    seed=dict(previous, label=keep_label)
                    if release_observed:
                        seed.update(attachment=r['attachment'])
                    if not r.get('held_by'):seed.pop('held_by',None)
                    else:seed['held_by']=r['held_by']
                    _apply_declared_support(seed)
                    if release_observed:
                        mark_unsupported(seed, f, rows)
                        if decl_support_state == 'on_object' and seed.get('unsupported_midair') and not decl_z_explicit:
                            seed['support_state'] = 'on_object'
                    seed['thickness_uncertain'] = r.get('thickness_uncertain', previous.get('thickness_uncertain', False))
                    seed.update({k:candidate[k] for k in ('rounded_silhouette','primitive') if k in candidate})
                    if mv_recovery:
                        seed.update(multiview_depth=True, asset=r['asset'])
                    context = dict(host=self) if uid in getattr(self, 'stationary_head_ref', {}) else {}
                    if mv_recovery:
                        context['tracking_fix'] = features(self).tracking_fix
                    r = dict(pose_fit.fit_pose(seed, f, candidate.get('views', {}), **context), asset=r['asset'])
                    if mv_recovery and r.get('pose_valid', True):
                        r['multiview_depth'] = True
                        if 'historical_stereo_views' in candidate:
                            r['historical_stereo_views'] = candidate['historical_stereo_views']
                if refit:
                    r.update({k:previous[k] for k in ('appearance','pose_anchor_xyz_m') if k not in r and k in previous})
                r.pop('geometry_recovery',None)
                from .attachment import correct
                if verified:
                    r['identity_verified_snapshot'] = f['sid']
                if refit and release_observed and previous.get('held_by'):
                    mark_unsupported(r, f, rows)
                if r.get('held_by'):
                    r['support_state'] = 'in_air'
                    r.pop('supported_by_uid', None)
                elif refit and decl_state_explicit and decl_support_state in ('on_table', 'on_object', 'dropped', 'in_air', 'unknown') and not r.get('unsupported_midair'):
                    # Never overwrite geometrically verified floor/bridge results with a rejected bearer UID.
                    if decl_support_state == 'on_object':
                        if r.get('support_source') == 'bearer':
                            r['support_state'] = 'on_object'
                        elif not release_observed:
                            r['support_state'] = 'on_object'
                    else:
                        r['support_state'] = decl_support_state
                        r.pop('supported_by_uid', None)
                        if r.get('support_source') == 'bearer':
                            r.pop('support_source', None)
                if refit and decl_bearer_explicit and decl_supported_by is None:
                    r.pop('supported_by_uid', None)
                if r.get('supported_by_uid') in (None, uid):
                    if r.get('supported_by_uid') == uid and r.get('support_source') == 'bearer':
                        r.pop('support_source', None)
                        r.pop('support_z_m', None)
                        r.pop('release_support_z_m', None)
                    r.pop('supported_by_uid', None)
                measured = r.get('measurement_snapshot') == f['sid'] and r.get('pose_valid')
                if (semantic or event == 'host' and measured) and dominates(best, r, f['sid']):
                    continue
                correct(r, f, require_identity=features(self).recovery)
                if verified or r.get('measurement_snapshot') == f['sid']:
                    clear_missing(r, f['sid'], identity=event == 'identity')
                if measured and semantic and (r.get('identity_state') == 'unresolved' or r.get('tracking') in ('lost','uncertain','occluded')):
                    r.update(tracking='refitted', identity_state='observed')
            if uid in rows:
                if refit and below_floor(f, r):
                    continue
                old=rows[uid]
                if active and refit and (not np.allclose(r['size_m'], old['size_m'], rtol=.2, atol=1e-9)
                                         or np.linalg.norm(np.subtract(r['xyz_m'],old['xyz_m'])) > .012):
                    if decision != 'bearer_refinement' and (old.get('asset', {}).get('status') == 'supported' or r['asset']['status'] != 'supported'):
                        self.log('maintainer_revision_deferred', uid=uid, snapshot=f['sid'])
                        continue
                    r.update(prior_size_m=old['size_m'], maintainer_revision_delta=np.subtract(r['xyz_m'],old['xyz_m']).tolist())
                change='moved' if np.linalg.norm(np.subtract(old['xyz_m'],r['xyz_m']))>.005 else 'revised'
                if r.get('held_by')!=old.get('held_by'):change='bound' if r.get('held_by') else 'unbound'
                if r.get('tracking')=='lost':change='lost'
            r['aliases'] = label_aliases(previous or r, r.get('label', ''))
            updates.append(r)
            if outcomes and index < len(outcomes):
                committed.append((outcomes[index], uid))
            if change in ('bound','unbound'):
                contact.add(uid)
            elif event == 'reconstruction' or (semantic and measured):
                contact.discard(uid)
            r.update(source=f['sid'],tracking=r.get('tracking','fitted'))
            rows[uid]=r
            if release_observed:
                self.track_states[uid] = r['tracking']
            if features(self).recovery:
                from .recovery import remember
                remember(references, f, r)
            changes.append([uid,change])
        if proposals and not updates and seq is None:
            return [self.best_evidence.get((r['uid'], f['sid']), rows.get(r['uid'])) for r in proposals if r.get('uid') in rows]
        visibility_changes={}
        if seq is not None:
            for uid,current in list(rows.items()):
                item=self.mask_evidence.get(uid,{})
                names=list(item.get('masks',{}))
                old=self.rows.get(uid,{})
                row=set_visibility(dict(current),names,f['sid'],old,f.get('step'))
                if not names:
                    if old.get('held_by') and not row.get('held_by'):row['released_unseen']=True
                    if uid in contact:row['contact_after_sighting']=True
                row['tracking']=self.track_states.get(uid,row.get('tracking','fitted'))
                rows[uid]=row
                if item and item.get('row') is current:item['row']=row
                if old.get('visible_cameras')!=names or any(old.get(k)!=row.get(k) for k in ('tracking','released_unseen','contact_after_sighting')):
                    visibility_changes[uid]=dict(visible_cameras=names,tracking=row['tracking'],released_unseen=row.get('released_unseen',False),contact_after_sighting=row.get('contact_after_sighting',False))
            for index,row in enumerate(updates):updates[index]=rows[row['uid']]
        v=self.version+1
        delta=dict(version=v,parent=self.version,snapshot_id=f['sid'],state_version=f['state'],
                   native_step=f.get('step'),source_seq=seq,action=f.get('action'),
                   visibility=visibility_changes,updates=updates,tracked=list(tracked),changes=changes)
        path=self.directory/f'v{v}.json'
        temp=path.with_suffix('.part')
        temp.write_text(wire(delta));temp.replace(path)
        observation = None
        with self.cv:
            if seq is not None and getattr(self, 'effects', None) is not None:
                observation = self.effects.update(self.prior, f, self.rows, rows)
            self._remember(f, updates, live=seq is None)
            self.rows=rows
            for uid,r in rows.items():
                if r.get('last_seen_snapshot') == f['sid'] or r.get('measurement_snapshot') == f['sid'] and r.get('pose_valid'):
                    self.absence.pop(uid, None)
            if event == 'reconstruction':
                self.operator_steps.update((r['uid'], f.get('step') or 0) for r in updates)
            self.counter, self.version = counter, v
            disturbed = contact | {u for u,kind in changes if kind in ('moved','bound','unbound')}
            self.last_disturbance.update(dict.fromkeys(disturbed, f['state']))
            for r in updates:
                if r.get('tracking') in ('lost', 'uncertain'):
                    self.last_track_loss[r['uid']] = f['state']
                if r.get('held_by') or r.get('merged_into') or r.get('tracking') == 'lost' or r['uid'] in contact:
                    self.motion_tracks.pop(r['uid'], None)
                elif (event == 'reconstruction' and r.get('pose_valid', True)
                      and isinstance(f.get('step'), int) and not isinstance(f.get('step'), bool) and 'xyz_m' in r):
                    self.motion_tracks[r['uid']] = dict(
                        xyz_m=[float(v) for v in r['xyz_m']], step=f['step'], velocity_xy=None, samples=0,
                    )
            self.appearance_references, self.contact_since_fit = references, contact
            if features(self).history:
                from .history import observe
                observe(self,f,rows,changes,event,seq is not None)
            self.changed=changes
            if changes:self.change_history.append((v,changes))
            self.relations=contacts([r for r in rows.values() if usable(r)])
            self.stamps.update({u:f['sid'] for u in tracked})
            for r in updates:self.stamps.pop(r['uid'],None)
            if seq is not None:
                self.covered=seq
                self.snapshot_id=f['sid']
                self.state_version=f['state']
                self.native_step=f.get('step')
                self.host_error = None
            self.cv.notify_all()
        for outcome, uid in committed:
            outcome.update(terminal_status='accepted', uid=uid)
        if observation and observation['events']:
            self.log('effect_observation', **observation)
        self.log(event,version=v,locate_id=f.get('locate_id'),lag=len(self.ids)-self.covered,changed=len(changes),tracked=len(tracked),
                 new=sum(k=='new' for _,k in changes),refit=sum(k!='new' for _,k in changes),
                 coarse=sum(r['quality']=='coarse' for r in updates))
        return updates

    def dispute_hold(self, sid, uid, arm, reason):
        """Publish late jaw evidence only against the exposure and binding that produced it."""
        with self.writer:
            row = self.rows.get(uid, {})
            if self.prior and self.prior['sid'] == sid and row.get('held_by') == arm:
                binding = dict(row.get('attachment', {}), state='unresolved', contact_conflict=reason)
                update = dict(row, attachment=binding, pose_valid=False, pose_source='attachment_hypothesis')
                update.pop('held_by')
                mark_unsupported(update, self.prior, self.rows)
                self.track_states[uid] = update.get('tracking', 'uncertain')
                self.publish(self.prior, [update], 'contact_conflict')

    def action_effect(self, before, after, before_step, after_step, uncertain=False):
        with self.cv:
            seq = self.ids.get(after)
            wait_s, overrun, outcome = 0., 0., 'none'
            if seq is not None and self.covered < seq and before_step < after_step:
                limit = float(self.controls().get('sync_timeout_s', 120))
                wait = max(0., min(10., float(os.getenv('RD_ACTION_EFFECT_WAIT_S', 10.)), limit))
                start = time.monotonic()
                self.cv.wait_for(lambda: self.covered >= seq or self.closing, timeout=wait)
                elapsed = time.monotonic() - start
                wait_s, overrun = min(wait, elapsed), max(0., elapsed - wait)
                outcome = 'ready' if self.covered >= seq else 'timeout'
            covered = self.covered
            summary, events = self.effects.receipt(before, after, before_step, after_step, uncertain)
        self.log('action_effect', **dict(summary, events=events, wait_s=wait_s, wait_overrun_s=overrun, wait_outcome=outcome, covered_seq=covered))
        return summary

    @staticmethod
    def _is_boundary_exposure(prev_m, cand_m):
        """Return True if cand_m marks a gripper state transition or initial/locate boundary."""
        if prev_m is None or not isinstance(cand_m, dict):
            return False
        if cand_m.get('locate_id') is not None:
            return True
        prev_arms, cand_arms = ((m.get('state') or {}).get('arms') or {} for m in (prev_m, cand_m))
        def changed(a, b, limit):
            return a is not None and b is not None and abs(float(a) - float(b)) > limit
        for arm_name, ca in cand_arms.items():
            pa = prev_arms.get(arm_name) or {}
            if not isinstance(ca, dict) or not isinstance(pa, dict):
                continue
            if changed(ca.get('gripper_command'), pa.get('gripper_command'), .05):
                return True
            co, po = ((arm.get('metadata') or {}).get('gripper_opening_m') for arm in (ca, pa))
            if changed(co, po, .008):
                return True
        return False

    def _host(self):
        from queue import Empty
        while True:
            entry=self.queue.get()
            if entry is None:return
            seq,m=entry
            if features(self).queue_coalesce:
                skipped, from_seq = 0, seq
                prev_hosted = getattr(self, '_last_hosted_manifest', None)
                # Drain stale intermediate exposures so Twin never falls hundreds of frames behind,
                # while never dropping an exposure that marks a gripper open/close transition.
                while True:
                    if self._is_boundary_exposure(prev_hosted, m) and self.queue.qsize() <= 8:
                        break
                    try:
                        nxt = self.queue.get_nowait()
                    except Empty:
                        break
                    if nxt is None:
                        self.queue.task_done()
                        self.queue.put(None)
                        break
                    nseq, nm = nxt
                    boundary = self._is_boundary_exposure(m, nm) and self.queue.qsize() <= 8
                    self.queue.task_done()
                    with self.cv:
                        self.covered = max(self.covered, seq)
                    skipped += 1
                    seq, m = nseq, nm
                    if boundary:
                        break
                if skipped:
                    with self.cv:
                        self.cv.notify_all()
                    self.log('queue_coalesced', skipped=skipped, from_seq=from_seq, to_seq=seq)
            try:
                f=self.frame(m)
                with self.writer:
                    if features(self).history:
                        from .history import remember_frame
                        remember_frame(self,f)
                    prev_lost={u:r.get('last_seen_snapshot') for u,r in self.rows.items() if r.get('tracking')=='lost'}
                    updates,tracked,regions=self.track(f)
                    self._burst_post_release(f, updates, tracked)
                    self.publish(f,updates,'host',seq,tracked)
                    self.prior=f
                    self._last_hosted_manifest=m
                    with self.cv:
                        self.host_error = None
                        # Pending changes survive replacement of their old exposure; ignore repeat unchanged lost rows.
                        pending=set(self.mail[1]) if self.mail else set()
                        pending.update(r['uid'] for r in updates if not (r.get('tracking')=='lost' and r['uid'] in prev_lost and r.get('last_seen_snapshot')==prev_lost[r['uid']]))
                        if pending or regions or self.mail:
                            self.mail=(f,pending,regions or bool(self.mail and self.mail[2]))
                            self.cv.notify_all()
            except Exception as exc:
                error = type(exc).__name__
                message = str(exc)
                tb = traceback.format_exc()
                logger.exception("HostTwin._host failed at seq=%s", seq)
                with self.cv:
                    self.covered = max(self.covered, seq)
                    self.host_error = {"error": error, "message": message, "seq": seq}
                    self.cv.notify_all()
                self.log("host_error", error=error, message=message, traceback=tb, seq=seq)
            finally:self.queue.task_done()

    def _burst_post_release(self, f, updates, tracked):
        """Resolve releases before this exposure becomes visible to readers or effects."""
        from .relocate import release_candidates, release_search
        from .validation import overlap, silhouette

        rows = self.rows | {row['uid']: row for row in updates}
        ready = release_candidates(self, f, rows)
        if not ready:
            return
        self.burst_attempts.add(f['sid'])
        for uid, departure, fitted, masks in release_search(self, f, rows, ready):
            row = dict(rows[uid])
            retry = row.pop('pending_post_release_burst', False)
            row.pop('pending_burst_arm_pos', None)
            row.update(pose_valid=False, quality='release_unverified', released_unseen=True)
            if fitted is not None:
                row.update(fitted, tracking='refitted', pose_valid=True)
                reacquired(row, f['sid'], floor=floor_z(f))
                clear_missing(row, f['sid'])
                self.misses[uid] = 0
                self.contact_since_fit.discard(uid)
                outcome = 'reacquired'
            elif departure == 'empty':
                row.update(tracking='lost', identity_state='unresolved', unsupported_midair=True)
                self.misses[uid] = self.controls().get('lost_frames', 3)
                outcome = 'lost'
            elif departure == 'occluded':
                row.update(tracking='occluded', unsupported_midair=True)
                if not retry and ready[uid] is not None:
                    row.update(pending_post_release_burst=True, pending_burst_arm_pos=list(ready[uid]))
                outcome = 'deferred_occluded'
            else:
                row.update(tracking='uncertain')
                outcome = 'still_present'
            self.track_states[uid] = row['tracking']
            if masks:
                scores = {n:overlap(m, silhouette(row, f['public']['cameras'][n])) for n,m in masks.items()}
                self.mask_evidence[uid] = dict(row=row, masks=masks, iou=scores, scores={}, visible={},
                                               sid=f['sid'], version=self.version+1, state='refitted')
                f.setdefault('track_masks', {})[uid] = masks
            else:
                row.update(visible_cameras=[], visible_count=0)
                self.mask_evidence.pop(uid, None)
                f.get('track_masks', {}).pop(uid, None)
            if uid in tracked:
                tracked.remove(uid)
            updates[:] = [r for r in updates if r['uid'] != uid]
            updates.append(row)
            self.log('burst_post_release', snapshot=f['sid'], uid=uid, outcome=outcome)

    def track(self,f):
        return update(self,f,self.controls())

    def controls(self):
        try:
            return json.loads(Path(os.environ['TWIN_RUA_TWIN_CONTROL']).read_text())
        except (KeyError,OSError,ValueError):
            return {}

    def _review(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda:self.mail or self.closing)
                if self.closing:return
                f,uids,discovery=self.mail
                self.mail=None
                # Identity context includes all known bodies, not only dirty ones.
            outcomes = []
            review_error = {}
            start=len(self.model.usage());started_at=time.monotonic()
            compacts_before = self.model.compaction_count() if hasattr(self.model, 'compaction_count') else 0
            try:
                observed_rows,_,_,_=self.rows_at(f['sid'],f['state'])
                rows=[compact(r) for r in observed_rows.values() if not r.get('merged_into')]
                review = dict(f, sam=self.sam, public=dict(f['public'], check_new_regions=discovery),
                              superseded=lambda sid=f['sid']: self.closing or self.snapshot_id != sid)
                specs=self.model.observe(review,rows)
                outcomes = [dict(ref=s.get('ref', str(i)), snapshot=f['sid'], cameras={}, terminal_status='fit_rejected')
                            for i, s in enumerate(specs)]
                missing=getattr(getattr(self.model,'functions',None),'missing',{})
                # SAM and shape fitting happen outside the writer lock. Publication
                # rechecks exposure freshness instead of blocking the control path.
                from .projection import projected
                _,robot,_=projected(f,{},self.robot,visual_exclusion=features(self).robot_visual_mask)
                proposals=[]
                for s, outcome in zip(specs, outcomes):
                    try:
                        masks = declaration_masks(self.sam, review, s, robot, outcome)
                        details = outcome['cameras']
                        if not masks:
                            outcome['terminal_status'] = next((d['terminal_status'] for d in details.values()), 'missing_view')
                            continue
                        sources = {n:details[n]['mask_source'] for n in masks if details[n]['mask_source'] != 'sam3_point'}
                        spec = seed_orientation(dict(s, mask_sources=sources), observed_rows.get(s.get('uid')))
                        row,_=fit_declaration(f,masks,spec,self.sam,robot,observed_rows,host=self,
                                              order=f['rgb'],checked=list(masks))
                        self._admit(f, row)
                        outcome['terminal_status'] = 'identity_rejected'
                        uid=associate(f,row,observed_rows,s.get('uid'),guard=features(self).identity_guard)
                    except RequestRejected as exc:
                        outcome['reason'] = str(exc)
                        continue
                    except (ValueError, RuntimeError, OSError, np.linalg.LinAlgError) as exc:
                        logger.exception("HostTwin._review proposal failed on snapshot=%s", f.get('sid'))
                        outcome['terminal_status'] = 'internal_error'
                        outcome['error_type'] = type(exc).__name__
                        outcome['error'] = str(exc)
                        outcome['reason'] = str(exc)
                        continue
                    if uid:row['uid']=uid
                    if s.get('release_observed') and uid and observed_rows[uid].get('held_by'):
                        row['release_observed'] = True
                    proposals.append((row, outcome))
                with self.writer:
                    current=self.prior or f
                    updates=[]
                    batch_rows=dict(self.rows)
                    robot_current=None
                    publications = []
                    for row, outcome in proposals:
                        uid=row.get('uid')
                        # Only a verified stationary discovery can cross exposures.
                        if f['sid']!=current['sid']:
                            outcome['terminal_status'] = 'stale_exposure'
                            if features(self).stationary_reanchor and not uid:
                                if robot_current is None:
                                    from .projection import projected
                                    _,robot_current,_=projected(current,{},self.robot,
                                                                visual_exclusion=features(self).robot_visual_mask)
                                reanchored, info = reanchor_stationary_proposal(f, current, row, robot_current)
                                if reanchored is None:
                                    self.log('stale_review_rejected',snapshot=f['sid'],current=current['sid'],reason=info);continue
                                row = reanchored
                                self.log('stationary_review_reanchored',from_snapshot=f['sid'],to_snapshot=current['sid'],
                                         label=row.get('label',''),**info)
                            else:
                                self.log('stale_review_rejected',snapshot=f['sid'],current=current['sid']);continue
                        outcome['terminal_status'] = 'identity_rejected'
                        try:
                            uid=associate(current,row,batch_rows,uid,
                                          anchors=self.appearance_references if features(self).recovery else None,
                                          guard=features(self).identity_guard)
                        except RequestRejected as exc:
                            outcome['reason'] = str(exc)
                            self.log('identity_rejected',reason=str(exc));continue
                        if uid and (uid.startswith('pending:') or any(r.get('uid')==uid for r in updates)):
                            self.log('duplicate_proposal_rejected',uid=uid);continue
                        if uid:row['uid']=uid
                        # Semantic proposals cannot certify contact or bypass
                        # the host's causal attachment evidence.
                        row.pop('held_by', None)
                        if current['sid'] != f['sid']:
                            row.pop('release_observed', None)
                        publications.append(outcome)
                        updates.append(row)
                        # Reserve masks within this batch, including not-yet-issued UIDs.
                        batch_rows[uid or 'pending:'+str(len(updates))]=row
                    track_iou = self.controls().get('track_iou', 0.7) if missing else 0.7
                    for uid,verdict in missing.items():
                        row=self.rows.get(uid)
                        obs=observed_rows.get(uid,{})
                        if (not isinstance(verdict,dict) or not row or row.get('merged_into') or row.get('held_by')
                                or batch_rows[uid] is not row or (row.get('last_seen_step') or -1) > (f.get('step') or 0)):
                            continue
                        if (any(row.get(k)!=obs.get(k) for k in ('last_seen_snapshot','identity_verified_snapshot','measurement_snapshot','tracking','xyz_m','yaw_deg','rpy_deg','orientation','asset'))
                                or (current['sid']!=f['sid'] and any(row.get(k)==current['sid']
                                    for k in ('last_seen_snapshot','identity_verified_snapshot','measurement_snapshot')))):
                            continue
                        ev=self.mask_evidence.get(uid)
                        ev_iou=ev.get('iou') if isinstance(ev,dict) else None
                        ev_vis=ev.get('visible') if isinstance(ev,dict) else None
                        if (row.get('pose_valid', True) and self.track_states.get(uid)=='tracked'
                                and isinstance(ev,dict) and ev.get('sid') in (f['sid'], current['sid'])
                                and isinstance(ev_iou,dict) and isinstance(ev_vis,dict)
                                and any(isinstance(v,(int,float)) and v >= track_iou
                                        and isinstance(ev_vis.get(cam),(int,float)) and ev_vis[cam] >= 0.3
                                        for cam,v in ev_iou.items())):
                            self.log('missing_rejected_tracked', uid=uid, status=verdict.get('status'),
                                     snapshot=f['sid'], current=current['sid'], iou=ev_iou)
                            continue
                        status=verdict['status']
                        if status=='occluded' and uid in self.contact_since_fit:continue
                        update=dict(row,tracking=status,maintainer_missing=dict(status=status,reason=verdict['reason'],snapshot=f['sid']))
                        if status=='lost':update.update(identity_state='unresolved',pose_valid=False)
                        else:self.misses[uid]=0
                        updates.append(update)
                    accepted = self.publish(current,updates,'identity', outcomes=publications) if updates else []
                    registry = self.rows
                # Retry once against committed geometry, without holding the writer across SAM.
                if current['sid'] == f['sid'] and accepted:
                    revised = retry_support(self, f, robot, registry, accepted)
                    with self.writer:
                        if revised and self.rows is registry and (self.prior or f)['sid'] == f['sid']:
                            self.publish(f, revised, 'identity')
                status='published'
            except Exception as exc:
                if self.closing:return
                status=type(exc).__name__
                tb=traceback.format_exc()
                review_error=dict(error=f"{status}: {exc}", traceback=tb)
                logger.exception("HostTwin._review failed on snapshot=%s", f.get("sid"))
                self.log("review_error", snapshot=f.get("sid"), **review_error)
            finally:
                for outcome in outcomes:
                    self.log('declaration_outcome', **outcome)
            usage=self.model.usage()[start:]
            compacts = (self.model.compaction_count() - compacts_before) if hasattr(self.model, 'compaction_count') else 0
            self.log('maintainer',status=status,snapshot=f['sid'],elapsed_s=time.monotonic()-started_at,
                     functions=dict(getattr(getattr(self.model,'functions',None),'counts',{})),
                     exchanges=len(usage),function_calls=getattr(getattr(self.model,'functions',None),'calls',0),
                     **({'compactions': compacts} if compacts else {}),usage=usage,**review_error)

    def associate(self,f,row,masks):
        anchors = self.appearance_references if features(self).recovery else None
        return associate(f, row, self.rows, row.get('uid'), anchors=anchors, guard=features(self).identity_guard)

    def block(self,arms,event,selection=None,preferred=None,since=None,locate_meta=None,estimate=None,reach=None,source=None):
        with self.cv:
            source = source or selection or {}
            sid = source.get('snapshot_id')
            if sid and (sid != self.snapshot_id or source.get('superseded') or source.get('state_version', self.state_version) != self.state_version
                        or source.get('snapshots_used') or source.get('live_state', self.state_version) != self.state_version):
                timing = getattr(self, 'exposures', {}).get(sid, {})
                pending = self.snapshot_id is None or self.ids.get(sid, 0) > self.covered
                scope = 'multiple_exposures' if source.get('snapshots_used') else 'pending' if pending else 'historical'
                return dict(snapshot_id=sid, version=selection.get('version') if selection else timing.get('version'),
                            historical=not pending, twin_scope=scope, **{k:timing.get(k, source.get(k))
                            for k in ('state_version', 'captured_at', 'native_steps')})
            if source.get('unavailable') or (not sid and source.get('live_state', self.state_version) != self.state_version):
                return dict(twin_scope='unavailable')
            active={u:r for u,r in self.rows.items() if not r.get('merged_into')}
            block=dict(version=self.version,target_version=len(self.ids),covered_version=self.covered,
                       lag=len(self.ids)-self.covered,snapshot_id=self.snapshot_id,state_version=self.state_version,native_steps=self.native_step,
                       joints={s:[round(x,4) for x in a['joints']] for s,a in arms.items()},
                       count=len(active),found=bool(active),geometry={'valid':any(usable(r) for r in active.values()),'reasons':['see_instance_quality']},objects=[],changes=[],relations=[])
            if self.host_error:
                block['host_error'] = self.host_error
            if locate_meta:block.update(locate_meta)
            budget=features(self).row_budget
            short=bool(selection and budget and not selection['objects'] and active)
            if short:block['objects_scope']='scene_short_rows'
            if selection:
                block.update({k:selection[k] for k in ('found','geometry','snapshot_id','version')})
                if len(json.dumps(block).encode()) > BLOCK_BYTES:
                    block['geometry'] = dict(valid=selection['geometry'].get('valid'), reasons=['see_query_geometry'])
            def append(key,v,limit=BLOCK_BYTES):
                block[key].append(v)
                if len(json.dumps(block).encode())>limit:
                    block[key].pop();return False
                return True
            changes=self.changed if since is None else list(dict.fromkeys(tuple(v) for version,events in self.change_history
                    if version>since for v in events))
            # With the row budget on, changes and relations leave room for object rows;
            # whatever they could not fit is offered again after the objects.
            reserve=ROW_RESERVE_BYTES if budget and active else 0
            deferred=[]
            for key,items in [('changes',changes),('relations',self.relations)]:
                for index,item in enumerate(items[:16]):
                    if not append(key,item,BLOCK_BYTES-reserve):
                        if budget:deferred.append((key,items[index:16]))
                        break
            items=list(active.items())
            changed={u for u,_ in changes}
            stale=features(self).stale_pose
            # With stale-pose labels on, current rows go before unsupported ones within each group,
            # so the byte cap drops last-seen rows first.
            items.sort(key=lambda item:(item[0]!=preferred,not item[1].get('held_by'),item[0] not in changed)
                       +((pose_limitation(compact(item[1],self.native_step)) is not None,) if stale else ())
                       +((not item[1].get('visible_cameras'),) if budget else ()))
            first=None
            if selection and not short:
                items=[(row['uid'],row) for row in selection['objects']]
            for uid,row in items[:16]:
                if estimate and uid==preferred:row=estimate
                r = compact(row, self.native_step)
                if r.get('quality')!='inferred':r.pop('basis',None)
                if not selection and r.get('quality')!='inferred' and uid in self.stamps and self.stamps[uid]==block['snapshot_id']:r.update(tracking=self.track_states.get(uid,'tracked'),source=self.snapshot_id)
                # One block-level hint instead of one per row keeps more objects under the byte cap.
                hint=stale and label_last_seen(r,row,self.native_step,hint=False).get('pose_limitation') and 'pose_next_evidence' not in block
                if hint:block['pose_next_evidence']=STALE_POSE_NEXT_EVIDENCE
                if reach and uid in reach:r['reach']=reach[uid]
                if first is None:first=r
                if budget and short:r=short_row(r)
                if not append('objects',r):
                    if hint:block.pop('pose_next_evidence')
                    if not budget:break
                    if not short:
                        # Degrade to short rows instead of dropping every remaining object.
                        short=True
                        r=short_row(r)
                        if append('objects',r):continue
                    if features(self).compact_budget:
                        # Compact already-added non-focal rows so all scene objects fit without omission.
                        compacted=False
                        for idx,existing in enumerate(block['objects']):
                            if existing.get('uid')==preferred or existing.get('held_by'):continue
                            shrunk=short_row(existing)
                            if len(shrunk)<len(existing):
                                block['objects'][idx]=shrunk
                                compacted=True
                        if compacted:
                            r=short_row(r)
                            if append('objects',r):continue
                    break
            if budget:
                budget_rows(block,append,len(items),first,deferred)
            if features(self).history:
                from .history import annotate
                annotate(self,block,preferred,bool(selection),BLOCK_BYTES)
        return block

    def rows_at(self,snapshot_id=None,state=None):
        with self.cv:
            last = version = self.version
            sid, step = self.snapshot_id, self.native_step
            rows = {} if (snapshot_id and sid != snapshot_id) else deepcopy(self.rows)
        if snapshot_id and sid!=snapshot_id:
            history, found = {}, False
            for v in range(1,last+1):
                d=json.loads((self.directory/f'v{v}.json').read_bytes())
                # Once the exposure is reached, replay only its own publications.
                if found and d['snapshot_id']!=snapshot_id:continue
                if not d.get('historical'):
                    history.update({r['uid']:r for r in d['updates']})
                    if d.get('source_seq') is not None:
                        for key,old in list(history.items()):
                            vis=d.get('visibility',{}).get(key,{})
                            row=dict(old,**vis)
                            history[key]=set_visibility(row,row.get('visible_cameras',[]),d['snapshot_id'],old,d.get('native_step'))
                if d['snapshot_id']==snapshot_id:
                    if d.get('historical'):
                        if not found:history.clear()  # No original publication to branch from.
                        history.update({r['uid']:r for r in d['updates']})
                    rows=history
                    sid=snapshot_id;version=v;found=True;step=d.get('native_step')
            if not found and state is not None:return {}, None, None, None
            if not found and state is None:
                raise RequestRejected('Use a snapshot_id returned by capture_scene, or omit it to query the latest twin.')
        return rows,sid,version,step

    def lookup(self,uid=None,label=None,term=None,snapshot_id=None,include_vertices=False,
               include_asset=False,asset_history_limit=5,now=None):
        from twin_rua.tools.presentation import round_physical
        rows,sid,version,step=self.rows_at(snapshot_id)
        if include_asset and not uid:
            raise RequestRejected('Supply one uid with include_asset=true.')
        evidence_now = self.native_step if now is None else now
        evidence_at = (sid, evidence_now) if features(self).geometry else None
        selected, others = [], []
        for r in rows.values():
            if term and not any(term.casefold() in s.casefold() for s in (r['label'], r['uid'], *r.get('aliases', ()))):
                if not r.get('merged_into') and len(others) < 12:
                    others.append({k:r.get(k) for k in ('uid','label','size_m')})
            elif (uid == r['uid'] if uid else not r.get('merged_into')) and (not label or label.casefold() == r['label'].casefold()):
                selected.append(compact(r,step,evidence_at=evidence_at,stale=features(self).stale_pose))
        if (uid or label or term) and sid == self.snapshot_id and hasattr(self, 'focus'):
            self.focus(r['uid'] for r in selected)
        if include_vertices:
            for r in selected:r['local_vertices_m']=(vertices(r['family'])*r['size_m']).tolist()
        if include_asset:
            for r in selected:r['asset']=self.assets.inspect(rows[r['uid']],asset_history_limit)
        if uid and selected and usable(rows[uid]) and rows[uid].get('identity_state') != 'unresolved':
            from .reach import _current_rotation, _site
            if (axes := _current_rotation(rows[uid])) is not None:
                selected[0].update(euler_xyz_rad=_site(np.zeros(3), axes)[3:], axes_world=dict(zip('xyz', axes.T.tolist())))
        assessments=[geometry_status(rows[r['uid']]) for r in selected]
        return round_physical(dict(version=version,snapshot_id=sid,found=bool(selected),objects=selected,
                                  **(dict(native_steps=step) if step is not None else {}),
                                  **(dict(other_scene_objects=others) if others else {}),
                                  geometry=dict(valid=bool(selected) and all(a['valid'] for a in assessments),
                                                reasons=list(dict.fromkeys(x for a in assessments for x in a['reasons'])) if selected else ['no_matching_uid_or_label'],
                                                scope='estimated_exterior',contact_ready=False)))

    def query(self,uid=None):
        with self.cv:
            if uid:self.focus([uid])
            rows=[compact(r,self.native_step,stale=features(self).stale_pose) for u,r in self.rows.items() if (uid or not r.get('merged_into')) and (uid is None or u==uid)]
            if uid and rows:
                r=rows[0];r['local_vertices_m']=(vertices(r['family'])*r['size_m']).round(5).tolist()
            if features(self).history:
                from .history import summary
                for r in rows:
                    h=summary(self,r['uid'])
                    if h:r['history']=h
            return dict(version=self.version,objects=rows,relations=self.relations)

    def observe_snapshot(self,m):
        sid=m['snapshot_id']
        with self.cv:
            current = self.exposures.get(self.snapshot_id, {}).get('captured_at')
            captured = m.get('captured_at')
            historical = self.state_version is not None and (m['state_version'] < self.state_version or
                m['state_version'] == self.state_version and sid != self.snapshot_id and
                (sid in self.exposures or current is not None and captured is not None and captured < current))
        if historical:
            f=self.frame(m)
            with self.writer:
                self.commit_history(f,[], 'historical_observation')
        else:
            self.offer(m)
            return self.sync(force=True)

    def _remember(self, frame, rows, live=False):
        timing = self.exposures.setdefault(frame['sid'], {})
        timing.update(state_version=frame['state'], version=self.version+1,
                      captured_at=frame.get('captured_at', timing.get('captured_at')), native_steps=frame.get('step'))
        for row in rows:
            key = row['uid'], frame['sid']
            if (row.get('measurement_snapshot') == key[1] and row.get('pose_valid', True) and row.get('views')
                    and not dominates(self.best_evidence.get(key), row, key[1])):
                self.best_evidence[key] = row
                if live and row['views'].get('head', {}).get('png'):
                    _record_stationary_head(self, frame, row['uid'], row, decode(row['views']['head']))

    def commit_history(self,f,rows,event,search=None):
        # Historical reads publish a branch delta without moving the physical state backwards.
        v=self.version+1
        for index,row in enumerate(rows):
            rows[index]=self.assets.maintain(row,None,f,event,v)
        path=self.directory/f'v{v}.json'
        temp=path.with_suffix('.part')
        temp.write_text(wire(dict(version=v,parent=self.version,snapshot_id=f['sid'],historical=True,native_step=f.get('step'),
                                  updates=rows,changes=[],tracked=[],**({"search":search} if search else {}))))
        temp.replace(path)
        with self.cv:
            self._remember(f, rows)
            self.version=v
        self.log(event,version=v,locate_id=f.get('locate_id'),changed=len(rows),coarse=sum(r['quality']=='coarse' for r in rows))

    def reanchor_locate(self, old, row, historical):
        """Under the writer lock, publish a separate live observation only after positive verification."""
        from .projection import projected
        current, uid = self.prior, row['uid']
        live = self.rows.get(uid, {})
        if (not current or current['sid'] != self.snapshot_id or old['state'] > current['state']
                or self.host_error or not row.get('pose_valid') or row.get('measurement_snapshot') != old['sid']
                or uid in self.contact_since_fit or self.last_disturbance.get(uid, -1) > old['state']
                or any(r.get('held_by') or r.get('merged_into') or r.get('attachment', {}).get('state') in
                       ('candidate','confirmed','suspect','released') for r in (row, historical.get(uid, {}), live))
                or live.get('contact_after_sighting') or live.get('measurement_snapshot') == current['sid']
                or live.get('tracking') == 'tracked' or uid in current.get('track_masks', {})
                or live and live.get('tracking') not in ('lost','occluded','uncertain','untracked') and live.get('visible_cameras')):
            return False
        with self.cv:
            if len(self.ids) != self.covered or self.ids.get(old['sid'], 0) > self.covered:
                return False
            path = [tips for state, tips in self.arm_path if old['state'] < state <= current['state']]
        before = _tips(old['public']['arms'])
        center, extent = np.asarray(row['xyz_m']), half_extents(row) + .04
        for after in [*path, _tips(current['public']['arms'])]:
            if before.keys() != after.keys():
                return False
            for arm, tip in after.items():
                start = before[arm]
                if (start is None or tip is None or not np.isfinite([start, tip]).all() or
                    np.all(np.maximum(start,tip) >= center-extent) and np.all(np.minimum(start,tip) <= center+extent)):
                    return False
            before = after
        _, robot, _ = projected(current, {}, self.robot, visual_exclusion=features(self).robot_visual_mask)
        candidate, _ = reanchor_stationary_proposal(old, current, row, robot, historical=True)
        if candidate is None:
            return False
        # Keep the historical UID reserved by commit_history, never create a second owner.
        candidate.update(tracking='refitted', pose_source='reanchored_stationary', verified_stationary=True)
        candidate.pop('asset', None)
        candidate.pop('attachment', None)
        if live:
            candidate = align_equivalent_orientation(candidate, live)
        expected = uid if live else None
        if associate(current, candidate, self.rows, expected, guard=True) != expected:
            return False
        self._admit(current, candidate)
        with self.cv:
            if len(self.ids) != self.covered:
                return False
            self.publish(current, [candidate], 'stationary_reanchor')
            published = self.rows.get(uid, {})
            return (published.get('measurement_snapshot') == current['sid'] and
                    published.get('reanchored_from_snapshot') == old['sid'])

    def burst_multiview_upgrade(self, env, uids, snapshot_id=None):
        """Zero-step multi-view upgrade for stationary objects using current or historical wrist views."""
        if self.sam is None or env is None or not uids:
            return {}
        from scipy.ndimage import binary_dilation, binary_erosion
        from .projection import projected
        from .reconstruct import alternatives, object_mask, project, reconstruct
        from .validation import appearance, compatible, independent
        from .identity import owners

        with self.cv:
            if (self.closing or self.host_error or self.prior is None or self.snapshot_id is None
                    or len(self.ids) != self.covered or (snapshot_id is not None and self.snapshot_id != snapshot_id)):
                return {}
            current = self.prior
            cur_sid, cur_state = current['sid'], current['state']
            attempted = self.__dict__.setdefault('_burst_attempted', set())
            if len(attempted) > 512:
                attempted.clear()
            targets = []
            for uid in dict.fromkeys(uids):
                if not isinstance(uid, str) or uid not in self.rows:
                    continue
                row = self.rows[uid]
                att_state = (row.get('attachment') or {}).get('state')
                needs_mv = (not row.get('multiview_depth') or row.get('quality') in ('coarse', 'weak'))
                key = (uid, cur_sid)
                if (key in attempted or not needs_mv or row.get('merged_into') or row.get('held_by')
                        or att_state in ('candidate', 'confirmed', 'suspect', 'released')
                        or not row.get('pose_valid', True) or 'xyz_m' not in row
                        or row.get('identity_state') == 'unresolved'):
                    continue
                targets.append((uid, deepcopy(row)))
            targets = targets[:3]
            for uid, _ in targets:
                attempted.add((uid, cur_sid))
            if not targets:
                return {}
            exposures_list = sorted(
                self.exposures.items(),
                key=lambda kv: (kv[1].get('state_version') if isinstance(kv[1], dict) and kv[1].get('state_version') is not None else -1, kv[0]),
            )
            arm_path_copy = list(self.arm_path)
            contact_set = set(self.contact_since_fit)
            loss_map = getattr(self, 'last_track_loss', {})
            disturb_map = {u: max(self.last_disturbance.get(u, -1), loss_map.get(u, -1)) for u, _ in targets}
            mask_ev = {u: dict(self.mask_evidence[u]) for u, _ in targets if u in self.mask_evidence}
            known_rows = deepcopy(self.rows)

        def _batch_points(images_map, points_map):
            if hasattr(self.sam, 'frame_points'):
                return self.sam.frame_points(images_map, points_map)
            out = {}
            for cname, pts in points_map.items():
                out[cname] = [self.sam.segment(images_map[cname], query=__import__('twin_rua.services.perception.contracts', fromlist=['PointQuery']).PointQuery(point=p), min_score=0) for p in pts]
            return out

        def _robot_masks(frame_obj):
            if isinstance(self.robot, dict) and 'arms' in self.robot:
                return projected(frame_obj, {}, self.robot, visual_exclusion=features(self).robot_visual_mask)[1]
            return {n: np.zeros(c['image_size'], bool)
                    for n, c in frame_obj.get('public', {}).get('cameras', {}).items() if c.get('image_size')}

        try:
            robot_cur = _robot_masks(current)
            cams_cur = current.get('public', {}).get('cameras', {})
            rgb_cur = current.get('rgb', {})
            img_cur_head = (np.asarray(Image.open(BytesIO(rgb_cur['head'])).convert('RGB'), np.float32)
                            if 'head' in rgb_cur else None)
            def _cam_calibrated(cam_obj):
                return bool(isinstance(cam_obj, dict) and cam_obj.get('intrinsic_K') is not None and cam_obj.get('T_world_from_optical') is not None)

            upgraded = []
            for uid, row in targets[:3]:
                primary_masks = {}
                if row.get('measurement_snapshot') == cur_sid and row.get('views'):
                    primary_masks = {n: decode(v) for n, v in row['views'].items()
                                     if isinstance(v, dict) and v.get('png') and _cam_calibrated(cams_cur.get(n))}
                if not primary_masks and mask_ev.get(uid, {}).get('sid') == cur_sid:
                    primary_masks = {n: m for n, m in (mask_ev[uid].get('masks') or {}).items()
                                     if _cam_calibrated(cams_cur.get(n)) and m is not None and np.any(m)}
                if not primary_masks and 'head' in cams_cur and 'head' in rgb_cur:
                    hcam = cams_cur['head']
                    if _cam_calibrated(hcam):
                        px = project(hcam, row['xyz_m'])
                        if px is not None and not robot_cur.get('head', np.zeros((1, 1), bool))[tuple(px)]:
                            m, _, _ = segment_detail(self.sam, rgb_cur['head'], point=px)
                            if m is not None and object_mask(m):
                                clean = material_mask(m, robot_cur['head'], point=px)
                                if (clean is not None and not (owners(current, {'head': clean}, known_rows) - {uid})
                                        and compatible(row, dict(appearance=appearance(current, {'head': clean})))):
                                    primary_masks = {'head': clean}
                if not primary_masks:
                    continue

                spec = dict(uid=uid, label=row['label'], family=row.get('family', 'box'),
                            support_z_m=row.get('support_z_m'), yaw_deg=canonical_yaw_deg(row))
                prev_size = np.asarray(row.get('size_m'), float) if row.get('size_m') is not None else np.zeros(0)
                if (not row.get('thickness_uncertain') and prev_size.shape == (3,)
                        and np.isfinite(prev_size).all() and float(prev_size.min()) > 0
                        and (row.get('multiview_depth') or float(prev_size[:2].max()) >= 1.5 * float(prev_size[:2].min()))):
                    spec['size_guess_m'] = prev_size.tolist()
                best_row = None

                # Phase A: Check live calibrated views in the current snapshot first (0 robot steps).
                if independent(cams_cur, primary_masks):
                    cand = reconstruct(current, primary_masks, spec, host=self, known=known_rows.values())
                    cand = align_equivalent_orientation(cand, row)
                    if (cand.get('pose_valid') and cand.get('rms_px', np.inf) <= 3.0
                            and compatible(row, cand) and not height_collapse(row, cand)):
                        cand['uid'] = uid
                        cand['multiview_depth'] = True
                        best_row = cand
                else:
                    first_cam = next(iter(primary_masks))
                    alts = alternatives(cams_cur, first_cam, row['xyz_m'], list(rgb_cur),
                                        list(primary_masks), {}, robot_cur)[:2]
                    live_imgs, live_pts = {}, {}
                    for ocam, opx in alts:
                        if not robot_cur[ocam][tuple(opx)] and ocam in rgb_cur:
                            live_imgs[ocam] = rgb_cur[ocam]
                            live_pts[ocam] = [opx]
                    if live_pts:
                        seg_res = _batch_points(live_imgs, live_pts)
                        joint = dict(primary_masks)
                        for ocam, res_list in seg_res.items():
                            m = res_list[0].mask if res_list and res_list[0].status == 'matched' else None
                            if m is None or not object_mask(m):
                                continue
                            clean = material_mask(m, robot_cur[ocam], point=live_pts[ocam][0])
                            if clean is None or (owners(current, {ocam: clean}, known_rows) - {uid}):
                                continue
                            if not compatible(row, dict(appearance=appearance(current, {ocam: clean}))):
                                continue
                            joint[ocam] = clean
                        if len(joint) > len(primary_masks) and independent(cams_cur, joint):
                            cand = reconstruct(current, joint, spec, host=self, known=known_rows.values())
                            cand = align_equivalent_orientation(cand, row)
                            if (cand.get('pose_valid') and cand.get('rms_px', np.inf) <= 3.0
                                    and compatible(row, cand) and not height_collapse(row, cand)):
                                cand['uid'] = uid
                                cand['multiview_depth'] = True
                                best_row = cand

                # Phase B: Check stationary historical calibrated wrist cameras from same-episode snapshots.
                if (best_row is None and 'head' in primary_masks and img_cur_head is not None
                        and uid not in contact_set and hasattr(env, 'snapshot')):
                    head_mask = primary_masks['head']
                    area = int(head_mask.sum())
                    hcam_cur = cams_cur.get('head', {})
                    rmask_cur = robot_cur.get('head')
                    if (area >= 25 and hcam_cur.get('T_world_from_optical') is not None
                            and hcam_cur.get('intrinsic_K') is not None
                            and (rmask_cur is None or np.count_nonzero(head_mask & rmask_cur) < .05 * area)):
                        head_origin = np.asarray(hcam_cur['T_world_from_optical'])[:3, 3]
                        band = binary_dilation(head_mask, iterations=2) & ~binary_erosion(head_mask, iterations=2)
                        min_safe_state = disturb_map.get(uid, -1)
                        center, extent = np.asarray(row['xyz_m'], float), half_extents(row) + .035
                        hist_candidates = []
                        checked_snaps = 0
                        for hsid, hmeta in reversed(exposures_list):
                            hstate = hmeta.get('state_version')
                            if hsid == cur_sid or hstate is None or hstate > cur_state:
                                continue
                            if hstate <= min_safe_state:
                                break
                            checked_snaps += 1
                            if checked_snaps > 20:
                                break
                            # Abort older history if an arm swept near the object's bounding box since hstate.
                            path_slice = [tips for st, tips in arm_path_copy if hstate <= st <= cur_state]
                            swept = False
                            for idx in range(len(path_slice) - 1):
                                a0, a1 = path_slice[idx], path_slice[idx + 1]
                                for aname, t1 in a1.items():
                                    t0 = a0.get(aname)
                                    if t0 is None or t1 is None or not np.isfinite([t0, t1]).all():
                                        continue
                                    if (np.all(np.maximum(t0, t1) >= center - extent)
                                            and np.all(np.minimum(t0, t1) <= center + extent)):
                                        swept = True
                                        break
                                if swept:
                                    break
                            if swept:
                                break
                            hm = env.snapshot(hsid)
                            if not isinstance(hm, dict) or hm.get('snapshot_id') != hsid:
                                continue
                            hcams = hm.get('cameras') or {}
                            wrist_hits = []
                            for wname, wcam in hcams.items():
                                if 'wrist' not in wname.casefold():
                                    continue
                                if wcam.get('intrinsic_K') is None or wcam.get('T_world_from_optical') is None:
                                    continue
                                worigin = np.asarray(wcam['T_world_from_optical'])[:3, 3]
                                if float(np.linalg.norm(worigin - head_origin)) <= .05:
                                    continue
                                wpx = project(wcam, row['xyz_m'])
                                if wpx is None:
                                    continue
                                wh, ww = wcam['image_size']
                                if not (10 <= wpx[0] < wh - 10 and 10 <= wpx[1] < ww - 10):
                                    continue
                                wrist_hits.append((wname, wpx, worigin))
                            if not wrist_hits:
                                continue
                            hf = self.frame(hm)
                            hcam_old = hf['public']['cameras'].get('head', {})
                            if (hcam_old.get('T_world_from_optical') is None or hcam_old.get('intrinsic_K') is None
                                    or 'head' not in hf.get('rgb', {})
                                    or not np.allclose(hcam_old['T_world_from_optical'], hcam_cur['T_world_from_optical'], atol=1e-4)
                                    or not np.allclose(hcam_old['intrinsic_K'], hcam_cur['intrinsic_K'], atol=1e-4)):
                                continue
                            robot_hist = _robot_masks(hf)
                            hrmask = robot_hist.get('head')
                            img_old_head = np.asarray(Image.open(BytesIO(hf['rgb']['head'])).convert('RGB'), np.float32)
                            if img_old_head.shape != img_cur_head.shape:
                                continue
                            head_occluded = hrmask is not None and np.count_nonzero(head_mask & hrmask) >= .05 * area
                            if head_occluded:
                                continue
                            diff = np.abs(img_cur_head[head_mask] - img_old_head[head_mask]).mean(axis=1)
                            mean_l1, p90_l1 = float(diff.mean()), float(np.percentile(diff, 90))
                            band_changed = bool(band.any() and np.mean(np.abs(img_cur_head[band] - img_old_head[band]).mean(axis=1) > 25) > .06)
                            if mean_l1 >= 12.0 or p90_l1 >= 28.0 or band_changed:
                                # Object moved between hsid and cur_sid; stop searching older snapshots.
                                break
                            for wname, wpx, worigin in wrist_hits:
                                if wname in hf['rgb'] and not robot_hist.get(wname, np.zeros((1, 1), bool))[tuple(wpx)]:
                                    if all(float(np.linalg.norm(worigin - prev_o)) > .03 for *_, prev_o in hist_candidates):
                                        hist_candidates.append((f'{wname}@{hsid}', hf, wname, wpx, robot_hist[wname], worigin))
                                        if len(hist_candidates) >= 2:
                                            break
                            if len(hist_candidates) >= 2:
                                break

                        if hist_candidates:
                            b_imgs = {alias: hf['rgb'][wn] for alias, hf, wn, *_ in hist_candidates}
                            b_pts = {alias: [wpx] for alias, _, _, wpx, *_ in hist_candidates}
                            seg_res = _batch_points(b_imgs, b_pts)
                            synth_cams = dict(cams_cur)
                            synth_rgb = dict(rgb_cur)
                            joint_masks = dict(primary_masks)
                            used_aliases = []
                            for alias, hf, wn, wpx, wrob, _ in hist_candidates:
                                rlist = seg_res.get(alias) or []
                                m = rlist[0].mask if rlist and rlist[0].status == 'matched' else None
                                if m is None or not object_mask(m):
                                    continue
                                clean = material_mask(m, wrob, point=wpx)
                                if clean is None:
                                    continue
                                if not compatible(row, dict(appearance=appearance(hf, {wn: clean}))):
                                    continue
                                synth_cams[alias] = hf['public']['cameras'][wn]
                                synth_rgb[alias] = hf['rgb'][wn]
                                joint_masks[alias] = clean
                                used_aliases.append(alias)
                            if used_aliases:
                                base_frame = {k: v for k, v in current.items() if not str(k).startswith('_')}
                                synth_frame = dict(base_frame, rgb=synth_rgb,
                                                   public=dict(current['public'], cameras=synth_cams))
                                cand = reconstruct(synth_frame, joint_masks, spec, host=self, known=known_rows.values())
                                cand = align_equivalent_orientation(cand, row)
                                if (cand.get('pose_valid') and cand.get('rms_px', np.inf) <= 3.0
                                        and compatible(row, cand) and not height_collapse(row, cand)):
                                    live_views = {k: v for k, v in cand.get('views', {}).items() if k in cams_cur}
                                    cand = set_visibility(dict(cand, views=live_views, uid=uid, multiview_depth=True,
                                                               measurement_snapshot=cur_sid,
                                                               historical_stereo_views=used_aliases),
                                                          live_views, cur_sid, row, current.get('step'))
                                    best_row = cand

                if best_row is not None:
                    upgraded.append(best_row)

            if not upgraded:
                return {}
            with self.writer:
                if (self.closing or self.prior is None or self.prior['sid'] != cur_sid
                        or self.snapshot_id != cur_sid or len(self.ids) != self.covered):
                    return {}
                committable = []
                for cand in upgraded:
                    live = self.rows.get(cand['uid'])
                    if (live and not live.get('merged_into') and not live.get('held_by')
                            and (live.get('attachment') or {}).get('state') not in ('candidate', 'confirmed', 'suspect', 'released')):
                        try:
                            self._admit(current, cand)
                        except (ProposalRejected, RequestRejected):
                            continue
                        if cand.get('pose_valid') and cand.get('admission', {}).get('state') != 'rejected':
                            committable.append(cand)
                if not committable:
                    return {}
                published = self.publish(current, committable, 'geometry_recovery')
                self.log('burst_multiview_upgrade', snapshot=cur_sid, upgraded=[r['uid'] for r in published])
                return {r['uid']: r for r in published}
        except Exception as exc:
            logger.exception("HostTwin.burst_multiview_upgrade failed on snapshot=%s", cur_sid)
            self.log('burst_multiview_error', snapshot=cur_sid, error=f'{type(exc).__name__}: {exc}',
                     traceback=traceback.format_exc())
            return {}

    def commit_locate(self,f,row):
        if self.snapshot_id is not None and f['sid'] != self.snapshot_id:
            self._admit(f, row)
            history = self.rows_at(f['sid'], f['state'])[0]
            if stationary_occlusion(f, hist := history.get(row.get('uid')), row, history):
                return dict(hist, tracking='occluded', visible_cameras=[], visible_count=0)
            if previous := protected(f, row, history, self.best_evidence):
                return previous
            counter = self.counter
            if not row.get('uid'):
                counter += 1
                row = dict(row, uid=f'i{counter:04d}')
            row.update(source=f['sid'],tracking='historical', aliases=label_aliases(history.get(row['uid'], {}), row['label']))
            records=[row]
            self.commit_history(f,records,'reconstruction')
            self.counter = counter
            row=records[0]
        else:
            if row.get('uid') in self.rows:
                self._admit(f, row)
            row=self.publish(f,[row],'reconstruction')[0]
            self.focus([row['uid']], f.get('step'))
            if usable(row) and (revised := retry_support(self, f, None, self.rows, [row])):
                self.publish(f, revised, 'identity')
        return row

    def restore_asset(self,uid,revision,snapshot_id,expected_asset_revision,reason,now=None):
        with self.writer:
            if snapshot_id!=self.snapshot_id or len(self.ids)!=self.covered:
                raise RequestRejected('Refresh the latest snapshot before restoring an asset.')
            row=self.rows.get(uid)
            if row and row.get('merged_into'):raise RequestRejected('Query the active UID or unmerge this identity first.')
            if not row or row.get('asset',{}).get('revision')!=expected_asset_revision:
                raise RequestRejected('Asset changed or is unknown; query its current revision first.')
            f=dict(sid=self.snapshot_id,state=self.state_version,step=self.native_step)
            restored=self.assets.restore(row,revision,reason,f,self.version+1)
            self.publish(f,[restored],'asset_restore')
            self.mask_evidence.pop(uid,None)
            self.motion_tracks.pop(uid,None)
            self.track_states[uid]='uncertain'
            self.contact_since_fit.add(uid)
            return self.lookup(uid=uid,include_asset=True,now=now)

    def resolve_identity(self,uid,action,snapshot_id,expected_scene_version,reason,target_uid=None,now=None):
        """Reversible aliasing; preserve both immutable asset histories and poses."""
        from .identity import _stale_for_merge, verify_merge
        with self.writer:
            if (snapshot_id!=self.snapshot_id or self.version!=expected_scene_version
                    or len(self.ids)!=self.covered):
                raise RequestRejected('Refresh the current scene before resolving identity.')
            if not reason.strip() or uid not in self.rows:
                raise RequestRejected('Supply a known UID and a reason.')
            row=dict(self.rows[uid])
            publish_updates=[row]
            promoted=None
            if action=='merge':
                target=self.rows.get(target_uid)
                if not target or uid==target_uid or row.get('merged_into') or target.get('merged_into'):
                    raise RequestRejected('Select two distinct active UIDs.')
                current_frame = self.prior if self.prior and self.prior.get('sid') == snapshot_id else None
                verify_merge(row,target,snapshot_id,frame=current_frame,rows=self.rows,
                             anchors=self.appearance_references,
                             head_refs=(getattr(self,'stationary_head_ref',None),getattr(self,'head_samples',None)))
                promote = ((not _stale_for_merge(row, snapshot_id) and _stale_for_merge(target, snapshot_id))
                           or (row.get('measurement_snapshot') == snapshot_id and target.get('measurement_snapshot') != snapshot_id))
                if promote:
                    promoted = dict(target)
                    aligned = align_equivalent_orientation(row, target)
                    for key in ('xyz_m', 'pose_anchor_xyz_m', 'quaternion_wxyz',
                                'yaw_deg', 'size_m', 'support_z_m',
                                'support_source', 'support_state', 'supported_by_uid',
                                'thickness_uncertain', 'quality', 'pose_valid', 'pose_source',
                                'pose_rms_px', 'pose_rejection', 'tracking', 'identity_state', 'views',
                                'visible_cameras', 'visible_count', 'last_seen_cameras', 'last_seen_snapshot',
                                'last_seen_step', 'measurement_snapshot', 'identity_verified_snapshot', 'appearance'):
                        if key in aligned:
                            promoted[key] = deepcopy(aligned[key])
                    if 'supported_by_uid' not in aligned:
                        promoted.pop('supported_by_uid', None)
                    if 'release_support_z_m' not in aligned:
                        promoted.pop('release_support_z_m', None)
                    if (aligned.get('support_state') in ('on_table', 'dropped', 'in_air', 'unknown')
                            or ('support_source' in aligned and aligned['support_source'] != 'bearer')):
                        if aligned.get('supported_by_uid') is None:
                            promoted.pop('supported_by_uid', None)
                        if aligned.get('support_source') != 'bearer' and promoted.get('support_source') == 'bearer':
                            promoted.pop('support_source', None)
                            if 'support_z_m' not in aligned:
                                promoted.pop('support_z_m', None)
                    if promoted.get('supported_by_uid') in (uid, target_uid, None):
                        if promoted.get('supported_by_uid') in (uid, target_uid) and promoted.get('support_source') == 'bearer':
                            promoted.pop('support_source', None)
                            promoted.pop('support_z_m', None)
                            promoted.pop('release_support_z_m', None)
                        promoted.pop('supported_by_uid', None)
                    # Reacquisition needs the target's airborne history before the observed row clears it.
                    if (target.get('unsupported_midair') or target.get('released_unseen')) and not _stale_for_merge(row, snapshot_id):
                        reacquired(promoted, snapshot_id, floor=floor_z(current_frame) if current_frame is not None else None)
                    for flag in ('maintainer_missing', 'contact_after_sighting', 'released_unseen',
                                 'unsupported_midair', 'pending_post_release_burst', 'pending_burst_arm_pos'):
                        if not row.get(flag):
                            promoted.pop(flag, None)
                    promoted['aliases'] = label_aliases(target, row.get('label', ''))
                    publish_updates.append(promoted)
                row.update(merged_into=target_uid,tracking='merged')
            elif action=='unmerge':
                if not row.get('merged_into') or target_uid is not None:
                    raise RequestRejected('Select a merged UID; omit target_uid when unmerging.')
                row.pop('merged_into')
                row.update(tracking='lost',identity_state='unresolved',pose_valid=False,visible_cameras=[],visible_count=0,
                           pose_rejection=['identity_restored_requires_observation'])
            else:raise RequestRejected('Use action merge or unmerge.')
            row['identity_resolution']=dict(action=action,reason=reason,snapshot_id=snapshot_id,
                                           version=self.version+1,target_uid=target_uid)
            f=dict(sid=snapshot_id,state=self.state_version,step=self.native_step)
            self.publish(f,publish_updates,'identity_resolution')
            if action=='merge' and promoted is not None:
                if ev := self.mask_evidence.pop(uid, None):
                    self.mask_evidence[target_uid] = dict(ev, row=promoted)
                self.track_states[target_uid] = promoted.get('tracking', 'fitted')
                if uid not in self.contact_since_fit:
                    self.contact_since_fit.discard(target_uid)
                self.contact_since_fit.discard(uid)
            elif action=='merge':
                self.contact_since_fit.discard(uid)
            self.mask_evidence.pop(uid,None)
            self.motion_tracks.pop(uid,None)
            if action=='merge' and target_uid:
                self.motion_tracks.pop(target_uid,None)
            self.track_states[uid]=row['tracking']
            return self.lookup(uid=uid,include_asset=True,now=now)

    def close(self):
        with self.cv:self.closing=True;self.cv.notify_all()
        while True:
            try:self.queue.get_nowait();self.queue.task_done()
            except __import__('queue').Empty:break
        self.queue.put(None)
        try:
            if getattr(self.model,'sdk',None):
                try:self.model.sdk.close()
                except Exception:pass
            for t in self.threads:t.join(timeout=5)
        finally:
            try:self.model.close()
            finally:
                if self.owns_asset_store:self.asset_store.close()
