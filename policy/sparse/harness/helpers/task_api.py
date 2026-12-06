"""Sandbox-side task tools (fixed layer): task.segment_part, task.measure_parts.

Segmentation runs on the host (SAM3) and is reached through a file RPC under /work/.task_rpc, so the
sandbox keeps --network=none. Geometry runs here (task_geom). Every call is logged to /work/task_calls.
Offline evaluation uses the same code with transport='http'.
"""
import base64
import json
import os
import re
import time
import uuid
from pathlib import Path

import numpy as np

import observation_io as _obs
import task_geom as _g

CAMERAS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')
_CFG = {'transport': 'rpc', 'rpc_dir': '/work/.task_rpc', 'http_url': 'http://127.0.0.1:18800',
        'timeout_s': 20.0, 'log_dir': '/work/task_calls'}
_SEQ = [0]


def configure(**kw):
    _CFG.update(kw)


# ----------------------------------------------------------------------------- logging
def _log(kind, args, result, t0):
    d = Path(_CFG['log_dir'])
    try:
        d.mkdir(parents=True, exist_ok=True)
        _SEQ[0] += 1
        rec = {'seq': _SEQ[0], 'kind': kind, 'args': args, 'timing_ms': round((time.time() - t0) * 1e3, 1),
               'result': result}
        (d / f'{_SEQ[0]:04d}_{kind}.json').write_text(json.dumps(rec, default=_jsonable)[:2_000_000])
    except OSError:
        pass


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return str(x)


# ----------------------------------------------------------------------------- segmentation transport
def _unpack(bits, shape):
    flat = np.unpackbits(np.frombuffer(base64.b64decode(bits), np.uint8))[: shape[0] * shape[1]]
    return flat.reshape(shape).astype(bool)


PLAN_CHECK_TIMEOUT_S = 95.0


def check_plan(groups):
    """Ask the controller, without moving, whether it would accept these one or two action groups (the same
    `groups` you would submit) and how many control steps they would use.

    Returns {'ok', 'groups': [{'index', 'ok', 'rejection' (the exact refusal: not reachable, rotation detour,
    sweep, inter-arm clearance ...), 'motion_steps', 'gripper_steps', 'max_convergence_steps', 'path'}],
    'steps_motion_and_gripper', 'steps_upper_with_convergence'} or {'ok': False, 'error'}.
    A second group is checked from the first group's planned end. Contact, arrival mismatch and tracking
    deviation during execution are not predicted. Takes a few seconds (IK + path search); costs no steps.
    Use it for long moves, large rotations, two-arm moves near each other and the route home."""
    t0 = time.time()
    groups = groups.get('groups', groups) if isinstance(groups, dict) else groups
    groups = groups if isinstance(groups, list) else [groups]
    if _CFG['transport'] == 'http':
        out = {'ok': False, 'error': 'check_plan needs the live controller (not available offline)'}
    else:
        base = Path(_CFG['rpc_dir'])
        (base / 'req').mkdir(parents=True, exist_ok=True)
        (base / 'resp').mkdir(parents=True, exist_ok=True)
        rid = uuid.uuid4().hex
        tmp = base / 'req' / f'.{rid}.tmp'
        tmp.write_text(json.dumps({'kind': 'plan_check', 'groups': groups}, default=lambda o: np.asarray(o).tolist()))
        tmp.replace(base / 'req' / f'{rid}.json')
        resp, out = base / 'resp' / f'{rid}.json', None
        deadline = time.time() + PLAN_CHECK_TIMEOUT_S
        while time.time() < deadline:
            if resp.exists():
                try:
                    out = json.loads(resp.read_text()); resp.unlink(missing_ok=True); break
                except json.JSONDecodeError:
                    pass
            time.sleep(0.05)
        if out is None:
            out = {'ok': False, 'error': f'plan check timeout after {PLAN_CHECK_TIMEOUT_S:.0f} s'}
    _log('check_plan', {'n_groups': len(groups)}, out, t0)
    return out


def _request_segment(req):
    if _CFG['transport'] == 'http':
        import urllib.request
        r = urllib.request.Request(_CFG['http_url'] + '/segment', data=json.dumps(req).encode(),
                                   headers={'Content-Type': 'application/json'})
        try:
            return json.load(urllib.request.urlopen(r, timeout=_CFG['timeout_s']))
        except Exception as exc:  # noqa: BLE001 - report, never raise into the agent's code
            return {'error': repr(exc)[:300]}
    base = Path(_CFG['rpc_dir'])
    (base / 'req').mkdir(parents=True, exist_ok=True)
    (base / 'resp').mkdir(parents=True, exist_ok=True)
    rid = uuid.uuid4().hex
    tmp = base / 'req' / f'.{rid}.tmp'
    tmp.write_text(json.dumps(req))
    tmp.replace(base / 'req' / f'{rid}.json')
    resp = base / 'resp' / f'{rid}.json'
    deadline = time.time() + _CFG['timeout_s']
    while time.time() < deadline:
        if resp.exists():
            try:
                out = json.loads(resp.read_text())
                resp.unlink(missing_ok=True)
                return out
            except json.JSONDecodeError:
                pass
        time.sleep(0.02)
    return {'error': f'segmentation timeout after {_CFG["timeout_s"]:.0f} s'}


def segment_part(camera, prompt, box_hint=None, mode=None, threshold=0.4, max_masks=5, observation_id=None, points=None):
    """SAM3 masks for `prompt` in one camera of the current (or given) observation.

    box_hint: optional [x0,y0,x1,y1] in original pixels. mode: 'full' (default without a box), 'crop'
    (default with a box: crop+upscale, best for small parts) or 'box' (box as a positive prompt).
    points: optional [{"uv": [u, v], "label": 1|0}] positive / negative points (at most 8): select instances among
    the text masks (1 = keep and rank first, 0 = drop). They are not sent to SAM3: it reads a point as an example of
    the concept and, with a positive point on one object, can return other similar objects and not that one.
    Returns {'masks': [{'mask': HxW bool, 'score', 'box_xyxy', 'area_px', 'n_components', 'touches_border'}],
    'cache_hit', 'timing_ms', 'needs_agent': [...]}.
    """
    t0 = time.time()
    path, m = _obs.manifest(observation_id)
    if camera not in m['cameras']:
        raise ValueError('Unknown camera; available: ' + ', '.join(m['cameras']))
    mode = mode or ('crop' if box_hint is not None else 'full')
    req = {'observation_id': m['observation_id'], 'camera': camera, 'prompt': str(prompt),
           'box_xyxy': [float(x) for x in box_hint] if box_hint is not None else None, 'mode': mode,
           'threshold': float(threshold), 'max_masks': int(max_masks)}
    sel_points = [{'uv': [float(p['uv'][0]), float(p['uv'][1])], 'label': int(p.get('label', 1))} for p in points][:8] \
        if points else []
    if points:  # ask for more masks so the pointed instance is among them
        req['max_masks'] = max(int(max_masks), 8)
    if _CFG['transport'] == 'http':  # offline: the evaluator has direct file access
        req['image_path'] = str(path.parent / m['files'][camera + '_rgb']['name'])
    raw = _request_segment(req)
    out = {'camera': camera, 'prompt': prompt, 'observation_id': m['observation_id'], 'masks': [],
           'needs_agent': []}
    if 'error' in raw:
        out['needs_agent'].append('segmentation failed: ' + raw['error'])
    else:
        shape = tuple(raw['shape'])
        from scipy import ndimage as _nd
        for mk in raw['masks']:
            mask = _unpack(mk['bits'], shape)
            out['masks'].append({'mask': mask, 'score': mk['score'], 'box_xyxy': mk['box_xyxy'], 'area_px': mk['area_px'],
                                 'n_components': int(_nd.label(mask)[1]), 'touches_border': _g.touches_border(mask)})
        out['cache_hit'] = bool(raw.get('cached'))
        out['timing_ms'] = raw.get('timing_ms')
        if points:
            # SAM3 reads geometric prompts as examples of the concept, not as "this instance" (a negative point on a
            # block keeps that block): the instance meaning is applied here. A mask touching a negative point (3 px)
            # is dropped; masks containing positive points come first.
            pos = [p['uv'] for p in sel_points if p['label'] == 1]
            neg = [p['uv'] for p in sel_points if p['label'] == 0]
            def hits(mk, uv):
                u, v = int(round(uv[0])), int(round(uv[1]))
                H_, W_ = mk['mask'].shape
                return bool(mk['mask'][max(0, v - 3):min(H_, v + 4), max(0, u - 3):min(W_, u + 4)].any())
            before = len(out['masks'])
            out['masks'] = [mk for mk in out['masks'] if not any(hits(mk, uv) for uv in neg)]
            for mk in out['masks']:
                mk['positive_points_inside'] = sum(hits(mk, uv) for uv in pos)
            out['masks'].sort(key=lambda mk: (-mk['positive_points_inside'], -mk['score']))
            out['point_selection'] = {'dropped_by_negative': before - len(out['masks']),
                                      'with_positive': sum(1 for mk in out['masks'] if mk['positive_points_inside'])}
            if pos and not out['point_selection']['with_positive'] and out['masks']:
                out['needs_agent'].append('no mask contains the positive point(s): check the pixel (original image '
                                          'coordinates) or reword the prompt')
        if not out['masks']:
            out['needs_agent'].append(f'no mask for "{prompt}" in {camera}; try another wording, a box_hint, '
                                      'or another camera')
    _log('segment_part', dict({k: v for k, v in req.items() if k != 'image_path'}, points=sel_points or None),
         {'n_masks': len(out['masks']), 'masks': [{k: v for k, v in x.items() if k != 'mask'} for x in out['masks']],
          'needs_agent': out['needs_agent'], 'server_timing_ms': raw.get('timing_ms')}, t0)
    return out


# ----------------------------------------------------------------------------- measurement
def _view(camera, observation_id):
    st = _obs.state(observation_id)
    cal = st['calibration'][camera]
    if not _obs._has_tool_depth(camera, observation_id):
        return None, st
    return {'depth': _obs._tool_depth(camera, observation_id), 'K': cal['K'], 'c2w': cal['camera_to_world']}, st


MEMORY_NOTE = ('position from remembered wrist-camera measurements (this camera did not measure now): good to a few mm '
               'if the part has not moved since; for a tight fit measure it with a wrist camera that has just moved')


def _from_memory(camera, st):
    """True when this camera's depth in the observation is remembered (measured earlier by a wrist camera)."""
    src = ((st.get('depth_sources') or {}).get(camera) or {}).get('source') or ''
    return src.startswith('remembered')


def _centre_in_box(mk, box, scale=1.0):
    """Mask centre (from its bbox) inside the box enlarged by `scale` about its centre."""
    x0, y0, x1, y1 = mk['box_xyxy']
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bx0, by0, bx1, by1 = box
    hw, hh = (bx1 - bx0) * scale / 2, (by1 - by0) * scale / 2
    bcx, bcy = (bx0 + bx1) / 2, (by0 + by1) / 2
    return abs(cx - bcx) <= hw and abs(cy - bcy) <= hh


def _pick(masks, box_hint, expect_area_px=None):
    """Best mask: highest score, preferring overlap with box_hint and, among touching look-alikes (blocks, nuts),
    the one centred nearest the box centre: the agent draws its box around the object it means."""
    if not masks:
        return None
    def key(mk):
        s = mk['score']
        if box_hint is not None:
            x0, y0, x1, y1 = mk['box_xyxy']
            bx0, by0, bx1, by1 = box_hint
            ix = max(0, min(x1, bx1) - max(x0, bx0)) * max(0, min(y1, by1) - max(y0, by0))
            s += ix / max(1.0, (x1 - x0) * (y1 - y0))
            half_diag = max(1.0, 0.5 * np.hypot(bx1 - bx0, by1 - by0))
            s -= 1.5 * np.hypot((x0 + x1 - bx0 - bx1) / 2, (y0 + y1 - by0 - by1) / 2) / half_diag
        s += 10.0 * mk.get('positive_points_inside', 0)  # a positive point marks the instance the agent means
        return s
    return max(masks, key=key)


NO_DEPTH_HINT = ('some cameras have no depth in this observation (the head camera never has; a wrist camera only after it moved '
                 'sideways): get a coarse position with task.locate_on_table(prompt), then view = task.look_at(arm, point), '
                 'plan [task.side_view(arm, view)] then [view], and measure with cameras=["cam_<arm>_wrist"]')


def measure_parts(parts, cameras=CAMERAS, observation_id=None, exclude_grippers=True):
    """Measure parts in the current observation from SAM3 masks and depth.

    parts: list of str (prompt) or dict {'name', 'prompt', 'box_hint': {camera: [x0,y0,x1,y1]} or [..],
           'count': 1 (instances expected), 'cameras': [...], 'mode', 'threshold'}.
    Returns {'observation_id', 'parts': {name: PartGeometry or [PartGeometry,...]}, 'needs_agent': [...],
             'unknowns': [...]} where PartGeometry has center_xy, top_z, support_z, thickness_mm, axes,
             extent_mm, width_profile, major_endpoints, sigma, cameras, valid, needs_agent.
    """
    t0 = time.time()
    _, m = _obs.manifest(observation_id)
    oid = m['observation_id']
    result = {'observation_id': oid, 'parts': {}, 'needs_agent': [], 'unknowns': []}
    spec_parts = {}
    chosen_masks = {}  # cam -> [(name, mask)] for the overlap check between parts
    for spec in parts:
        if isinstance(spec, str) and spec in spec_parts:
            import task_flow
            spec = dict({k: task_flow._val(v) for k, v in spec_parts[spec].items()}, name=spec)
        spec = {'name': spec, 'prompt': spec} if isinstance(spec, str) else dict(spec)
        name, prompt = spec.get('name') or spec['prompt'], spec['prompt']
        count = int(spec.get('count', 1))
        cams = spec.get('cameras') or cameras
        hint = spec.get('box_hint')
        per_cam_candidates = {}
        boxed_cams = set()
        ambiguous = {}
        for cam in cams:
            view, st = _view(cam, observation_id)
            if view is None:
                result['unknowns'].append(f'{name}: no depth in {cam}')
                if NO_DEPTH_HINT not in result['needs_agent']:
                    result['needs_agent'].append(NO_DEPTH_HINT)
                continue
            h = hint.get(cam) if isinstance(hint, dict) else hint
            prompts = prompt if isinstance(prompt, list) else [prompt]
            mode = spec.get('mode') or ('auto' if h is not None else 'full')
            pts_spec = spec.get('points')
            seg_kw = dict(threshold=spec.get('threshold', 0.4), max_masks=max(5, 2 * count), observation_id=observation_id,
                          points=pts_spec.get(cam) if isinstance(pts_spec, dict) else pts_spec)

            def run(m, box):
                s = [segment_part(cam, pr, box_hint=box, mode=m, **seg_kw) for pr in prompts]
                a = [segment_part(cam, pr, box_hint=box, mode=m, **seg_kw) for pr in spec.get('prompt_any') or []]
                return s, a

            if mode == 'auto' and h is None:  # auto without a box in this camera = plain text segmentation
                segs, any_segs = run('full', None)
            elif mode == 'auto':
                # The agent's box says WHICH object and roughly WHERE. Text segmentation (validated per part) is
                # tried first and only masks centred in the box are kept; if none, the box itself prompts SAM3.
                # (a box as the prompt helps some shapes and hurts others, so text is tried first.)
                def inside(s_list):
                    out = []
                    for s in s_list:
                        s = dict(s, masks=[mk for mk in s['masks'] if _centre_in_box(mk, h, 1.25)])
                        out.append(s)
                    return out
                segs, any_segs = run('full', None)
                segs, any_segs = inside(segs), inside(any_segs)
                if not any(s['masks'] for s in segs + any_segs):
                    segs, any_segs = run('box', h)
                    segs, any_segs = inside(segs), inside(any_segs)
                boxed_cams.add(cam)
            else:
                segs, any_segs = run(mode, h)
            if count > 1:
                masks = list(segs[0]['masks'])
                for s in any_segs:  # add masks that do not overlap one already kept
                    for mk in s['masks']:
                        if all((mk['mask'] & k['mask']).sum() < 0.5 * min(mk['mask'].sum(), k['mask'].sum()) for k in masks):
                            masks.append(mk)
            elif any_segs:
                pool = [m for s in segs + any_segs for m in s['masks']]
                masks = [_pick(pool, h)] if pool else []
            elif len(segs) == 1:
                masks = [_pick(segs[0]['masks'], h)] if segs[0]['masks'] else []
            else:  # composite part: union of each prompt's best mask that touches the growing union
                bests = sorted((_pick(s['masks'], h) for s in segs if s['masks']), key=lambda m: -m['score'])
                masks = []
                if bests:
                    union = bests[0]['mask'].copy()
                    for mk in bests[1:]:
                        if (_g.dilate(union, 5) & mk['mask']).any():
                            union |= mk['mask']
                    masks = [{'mask': union, 'score': bests[0]['score']}]
            # another, separate mask scoring almost as high = ambiguous target; not when a box or a positive point
            # inside the chosen mask already says which instance is meant
            if count == 1 and masks and h is None and not masks[0].get('positive_points_inside'):
                pool = [x for s in segs + any_segs for x in s['masks']]
                best = masks[0]
                rivals = [x for x in pool if x is not best and x['score'] >= 0.9 * best['score']
                          and (x['mask'] & best['mask']).sum() < 0.3 * min(x['mask'].sum(), best['mask'].sum())]
                if rivals:
                    ambiguous[cam] = round(float(max(x['score'] for x in rivals)), 3)
            arms = [st['state']['left'], st['state']['right']] if exclude_grippers else None
            cands = []
            for mk in masks:
                mask = mk['mask']
                if mask.sum() < 30:  # doc 4.3: empty or < 30 px -> this view is not usable
                    continue
                geo = _g.locate_part({cam: dict(view, mask=mask)}, arm_states=arms)
                if not geo['valid'] and spec.get('method', 'auto') in ('auto', 'plane'):
                    geo = _plane_fallback(cam, mask, view, spec, observation_id)  # method B (doc 3.2)
                if geo['valid']:
                    cands.append({'cam': cam, 'mask': mask, 'view': view, 'score': mk['score'], 'geo': geo,
                                  'n_components': mk.get('n_components'), 'area_px': int(mask.sum()),
                                  'box_xyxy': mk.get('box_xyxy')})
            per_cam_candidates[cam] = cands
        # Associate instances across cameras by horizontal proximity (15 mm), then fuse each group.
        groups = []
        for cam, cands in per_cam_candidates.items():
            for c in sorted(cands, key=lambda c: -c['score']):
                cxy = np.array(c['geo']['center_xy'])
                for g in groups:
                    if cam not in g and np.linalg.norm(np.array(g['_xy']) - cxy) < 0.015:
                        g[cam] = c
                        break
                else:
                    groups.append({cam: c, '_xy': cxy.tolist(), '_score': c['score']})
        # the instance the agent boxed comes first; then more views, then score
        st_m = _obs.state(observation_id)
        mem_only = lambda g: all(_from_memory(c, st_m) for c in g if not c.startswith('_'))
        for g in groups:      # measured now beats remembered: drop remembered views of an instance a camera measures now
            if not mem_only(g):
                for c in [c for c in g if not c.startswith('_') and _from_memory(c, st_m)]:
                    del g[c]
        groups.sort(key=lambda g: (-any(c in boxed_cams for c in g if not c.startswith('_')), mem_only(g), -(len(g) - 2), -g['_score']))
        fused = []
        for g in groups[:count]:
            views = {cam: dict(c['view'], mask=c['mask']) for cam, c in g.items() if not cam.startswith('_')}
            arms = None
            st = _obs.state(observation_id)
            if exclude_grippers:
                arms = [st['state']['left'], st['state']['right']]
            plane_only = all(c['geo'].get('method') == 'plane' for cam, c in g.items() if not cam.startswith('_'))
            geo = next(c['geo'] for cam, c in g.items() if not cam.startswith('_')) if plane_only else \
                _g.locate_part(views, arm_states=arms)
            geo['name'], geo['prompt'], geo['score'] = name, prompt, g['_score']
            geo['views_used'] = sorted(views)
            geo['depth_from_memory'] = bool(views) and all(_from_memory(c_, st) for c_ in views)
            _enrich(geo, {cam: c for cam, c in g.items() if not cam.startswith('_')}, spec, st, count, observation_id)
            for cam, c in g.items():
                if not cam.startswith('_'):
                    chosen_masks.setdefault(cam, []).append((name, c['mask'], geo))
            if geo['depth_from_memory']:
                geo.setdefault('issues', []).append(MEMORY_NOTE)
                cov = min(float(np.isfinite(np.asarray(v_['depth'])[v_['mask']]).mean()) for v_ in views.values())
                geo['memory_coverage'] = round(cov, 2)
                if cov < 0.5:      # a centre from a part of the outline is biased toward that part
                    geo['valid'] = False
                    geo.setdefault('needs_agent', []).append(
                        f'only {cov:.0%} of this part is covered by remembered depth: centre and size are biased; use '
                        'locate_on_table for a coarse position or measure it with a wrist camera that has just moved')
            if ambiguous:
                geo['needs_agent'].append(f'ambiguous: another separate mask scored nearly as high in {ambiguous}; '
                                          'give a box_hint around the one you mean')
            fused.append(geo)
        if not fused and spec.get('method') == 'parallax' or (not fused and spec.get('history_observation')):
            geo = _parallax(spec, cams, observation_id)  # method C (doc 3.2): the same part in an earlier frame
            if geo.get('valid'):
                geo['name'], geo['prompt'] = name, prompt
                fused.append(geo)
        if not fused:
            result['needs_agent'].append(f'{name}: not found by SAM3 in {list(cams)} with prompt "{prompt}"')
        elif len(fused) < count:
            result['needs_agent'].append(f'{name}: found {len(fused)} of {count} expected instances')
        for geo in fused:
            result['needs_agent'] += [f'{name}: {x}' for x in geo.get('needs_agent', [])]
        result['parts'][name] = fused if count > 1 else (fused[0] if fused else None)
    for cam, items in chosen_masks.items():  # doc 4.3: masks of two different parts overlapping (IoU > 0.5)
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                (n1, m1, g1), (n2, m2, g2) = items[i], items[j]
                if n1 == n2:
                    continue
                iou = (m1 & m2).sum() / max(1, (m1 | m2).sum())
                if iou > 0.5:
                    msg = f'{cam}: masks of {n1} and {n2} overlap (IoU {iou:.2f}): possibly the same object'
                    g1['issues'].append(msg); g2['issues'].append(msg)
                    if iou > 0.8:  # the same mask under two names: geometry of at least one is another object's
                        for g in (g1, g2):
                            g.setdefault('needs_agent', []).append(msg + '; give each part its own box_hint')
                    result['needs_agent'].append(msg)
    try:
        result['overlay_path'] = _parts_overlay(chosen_masks, observation_id)
    except Exception:  # noqa: BLE001 - the overlay is a convenience
        result['overlay_path'] = None
    _log('measure_parts', {'parts': parts, 'cameras': list(cameras), 'observation_id': oid},
         {'parts': {k: _summary(v) for k, v in result['parts'].items()}, 'needs_agent': result['needs_agent'],
          'unknowns': result['unknowns'], 'overlay_path': result.get('overlay_path')}, t0)
    return result


def _gripper_pixels(st, cal):
    pts = []
    for a in ('left', 'right'):
        g, R = _ops.state_frame(st['state'][a])
        pts += [g, g + R @ _ops.FRONT_TIP]
    uv, d = _g.project(np.array(pts), cal['K'], cal['camera_to_world'])
    return [(u, v) for (u, v), dd in zip(uv, d) if dd > 0 and np.isfinite(u)]


def _ray(cal, u, v):
    K, c2w = cal['K'], np.asarray(cal['camera_to_world'], float)
    d = np.array([(u - K[0][2]) / K[0][0], -(v - K[1][2]) / K[1][1], -1.0]) @ c2w[:3, :3].T
    return c2w[:3, 3], d / np.linalg.norm(d)


def _triangulate(rays):
    """Least-squares point closest to all rays [(origin, unit dir)]; also the widest angle between rays."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for o, d in rays:
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ o
    p = np.linalg.lstsq(A, b, rcond=None)[0]
    ang = max(np.degrees(np.arccos(np.clip(abs(rays[i][1] @ rays[j][1]), -1, 1)))
              for i in range(len(rays)) for j in range(i + 1, len(rays)))
    return p, float(ang)


MIN_AXIS_TILT_FOR_ENDS = np.sin(np.radians(20))  # top/bottom_point follow the axis ends only for clearly raised parts
MAX_VALID_SIGMA_MM = 20.0   # ... or 10% of the part's length: a position this uncertain is not a measurement
MAX_VALID_SPREAD_MM = 50.0  # ... or 25% of its length: camera centres this far apart = different objects per view


def axis_ends(geo):
    """(low_end, high_end) of a part's trusted 3-D long axis, or None. Features axis_low_end / axis_high_end: the tip
    of a held elongated part whatever its tilt (for a part held near horizontal the centre-based bottom_point lies
    mid-body, not at the tip)."""
    a3 = geo.get('axes3d') or {}
    ends = a3.get('major_endpoints')
    if not a3.get('reliable_major') or not ends:
        return None
    e0, e1 = (np.asarray(e, float) for e in ends)
    return (e0, e1) if e0[2] <= e1[2] else (e1, e0)


def _extreme_point(geo, high):
    """top / bottom point on the axis for an elongated part raised > 20 deg (upright tube); None otherwise: a board
    held flat keeps the point under / over its centre (its ends would offset a placement by half its length)."""
    ae = axis_ends(geo)
    a3 = geo.get('axes3d') or {}
    if ae is None or abs(float(a3['major'][2])) < MIN_AXIS_TILT_FOR_ENDS:
        return None
    return (ae[1] if high else ae[0]).tolist()


def _stretched_along_rays(geo, per_view, st, min_cos=0.9):
    """True when the part's height comes from points stretched along a viewing ray (background mixed in), not from a
    long part: its 3-D long axis is near-parallel to the ray of the camera that contributed most of its pixels.
    A thin flat part seen edge-on has its axis along that ray (|cos| near 1); a real long part does not.
    Without a usable 3-D axis the height cannot be explained: stretched."""
    a3 = geo.get('axes3d') or {}
    if not a3.get('major') or not per_view:
        return True
    cam = max(per_view, key=lambda k: per_view[k].get('area_px') or 0)
    cal = (st.get('calibration') or {}).get(cam)
    if not cal:
        return True
    m = np.asarray(a3['major'], float)
    c = np.r_[geo['center_xy'], geo.get('center_z_est', geo.get('top_z', 0.0))]
    ray = c - np.asarray(cal['camera_to_world'], float)[:3, 3]
    return abs(float(m @ ray)) / max(np.linalg.norm(ray), 1e-9) >= min_cos


def _nd_fill(mask):
    from scipy import ndimage as _nd
    return _nd.binary_fill_holes(mask)


def _enrich(geo, view_cands, spec, st, count, observation_id):
    """Doc 2 / 4.3: per-view evidence, consistency checks, features and the PartGeometry field names."""
    geo.setdefault('issues', [])
    geo.setdefault('needs_agent', [])
    per_view = {}
    for cam, c in view_cands.items():
        cal = st['calibration'][cam]
        mask = c['mask']
        near = _g.dilate(mask, 8)
        occ = any(0 <= int(v) < mask.shape[0] and 0 <= int(u) < mask.shape[1] and near[int(v), int(u)]
                  for u, v in _gripper_pixels(st, cal))
        ev = {'score': c['score'], 'area_px': c.get('area_px', int(mask.sum())), 'bbox': c.get('box_xyxy'),
              'n_components': c.get('n_components'), 'touches_border': _g.touches_border(mask), 'occluded_by_gripper': bool(occ)}
        if ev['n_components'] and ev['n_components'] > max(count, 1) + 1:
            geo['issues'].append(f'{cam}: mask has {ev["n_components"]} pieces: may include other objects')
        if ev['touches_border']:
            geo['issues'].append(f'{cam}: touches_border (part cut off by the image edge)')
        if occ:
            geo['issues'].append(f'{cam}: occluded_by_gripper')
        if geo.get('valid'):  # reprojection of the 3D result into this view must land on its mask
            # the visible top (from depth) rather than the top/support midpoint: for a held or stacked part the
            # support under it is not known and the midpoint is far off even when x, y are right
            z = geo.get('top_z', geo.get('center_z_est'))
            uv, d = _g.project(np.r_[geo['center_xy'], z][None], cal['K'], cal['camera_to_world'])
            u, v = uv[0]
            inside = d[0] > 0 and np.isfinite(u) and 0 <= int(v) < mask.shape[0] and 0 <= int(u) < mask.shape[1] \
                and _g.dilate(_nd_fill(mask), 10)[int(v), int(u)]   # filled: a ring's centre is on it
            ev['reprojection_on_mask'] = bool(inside)
            # coarser test used by the validity gate: inside the mask's bounding box (+10%). A board under a stacked
            # block has its centre hidden but inside its box; a wrong result (another surface) lands outside.
            ys, xs = np.nonzero(mask)
            in_box = False
            if len(xs) and d[0] > 0 and np.isfinite(u):
                mx, my = 0.1 * (xs.max() - xs.min()) + 3, 0.1 * (ys.max() - ys.min()) + 3
                in_box = bool(xs.min() - mx <= u <= xs.max() + mx and ys.min() - my <= v <= ys.max() + my)
            ev['reprojection_in_box'] = in_box
            if not inside:
                geo['issues'].append(f'{cam}: the 3D result reprojects outside this view\'s mask'
                                     + ('' if in_box else ' and its bounding box'))
        per_view[cam] = ev
    geo['per_view'] = per_view
    # Validity gate (a thin held part can otherwise come out with a degenerate or stretched size and still be
    # valid): the 3D result must land on the mask in at least one view, and a part covering many pixels cannot be
    # a millimetre long.
    if geo.get('valid'):
        reps = [ev['reprojection_in_box'] for ev in per_view.values() if 'reprojection_in_box' in ev]
        ext = geo.get('extent_mm') or {}
        big = max((ev.get('area_px') or 0 for ev in per_view.values()), default=0)
        why = None
        if reps and not any(reps):
            why = 'the 3D result reprojects outside the part in every view (depth from another surface)'
        elif (ext.get('major') or 0) < 1.5 and big > 150:
            why = f'degenerate size ({ext.get("major", 0):.1f} mm long from a {big} px mask)'
        # Seen with valid=True before these gates: a held thin part with top_z exactly on the table and a large sigma,
        # a raised part measured at table height, a flat part's body far too tall, camera centres far apart.
        elif (geo.get('sigma') or {}).get('center_xy_mm', 0) > max(MAX_VALID_SIGMA_MM, 0.1 * (ext.get('major') or 0)):
            why = f'position uncertain (sigma {geo["sigma"]["center_xy_mm"]:.0f} mm for a {ext.get("major", 0):.0f} mm part)'
        elif geo.get('top_z') is not None and geo['top_z'] < _g.TABLE_Z + 0.0005 and (ext.get('major') or 0) > 3 and (
                geo.get('state') != 'resting' or any(ev.get('occluded_by_gripper') for ev in per_view.values())):
            # a held/raised part or one at a gripper cannot have its top on the table; a resting
            # flat region can (a table patch measured as a support)
            why = 'its top is on the table plane: the depth is the table seen through or beside the part'
        elif (geo.get('camera_center_spread_mm') or 0) > max(MAX_VALID_SPREAD_MM, 0.25 * (ext.get('major') or 0)):
            why = f'camera centres {geo["camera_center_spread_mm"]:.0f} mm apart: the views measured different objects'
        elif geo.get('state') in ('held', 'elevated') and (ext.get('visible_height') or 0) > max(
                60.0, 2.5 * (ext.get('major') or 0)) and _stretched_along_rays(geo, per_view, st):
            why = (f'visible height {ext["visible_height"]:.0f} mm is far larger than its size '
                   f'({ext.get("major", 0):.0f} mm): background points mixed in')
        if why:
            geo['valid'] = False
            at_gripper = any(ev.get('occluded_by_gripper') for ev in per_view.values())
            geo['needs_agent'].append(f'not measured reliably: {why}; ' + (
                'it is at a gripper: for a held part use measure_held / the held transform '
                '(measure_work_relation does this), or view it from another camera' if at_gripper else
                'try another camera, a box_hint or a closer view'))
    # A resting part whose thickness is several times its footprint: if it sits on another part (a nut on a bolt, a
    # block on a block) the support under it was not seen.
    th, ext = geo.get('thickness_mm'), geo.get('extent_mm') or {}
    if geo.get('valid') and th and th > max(40.0, 3 * (ext.get('major') or 0)) and geo.get('state') == 'resting':
        geo['thickness_reliable'] = False
        geo['needs_agent'].append(f'thickness {th:.0f} mm is > 3x its {ext.get("major", 0):.0f} mm footprint: if it '
                                  'rests on another part the support was not seen; check the height from depth')
    if geo.get('valid') and geo.get('state') == 'elevated' and any(
            ev.get('occluded_by_gripper') for ev in per_view.values()):
        geo['needs_agent'].append('elevated state with a gripper occluding it: the support under it may be the '
                                  'gripper or a hidden lower face; confirm from another view before trusting thickness')
    if geo.get('valid') and len(view_cands) >= 2:  # method A cross-check: triangulated mask centroids
        rays = []
        for cam, c in view_cands.items():
            vv, uu = np.nonzero(c['mask'])
            rays.append(_ray(st['calibration'][cam], uu.mean() + 0.5, vv.mean() + 0.5))
        p, ang = _triangulate(rays)
        diff = float(np.linalg.norm(p[:2] - np.asarray(geo['center_xy'])) * 1000)
        geo['multiview_check'] = {'diff_mm': diff, 'ray_angle_deg': ang, 'point': p.tolist()}
        small = (geo.get('extent_mm') or {}).get('major', 99) < 20
        sig = (geo.get('sigma') or {}).get('center_xy_mm', 2.0)
        if small and ang >= 3 and diff > max(2 * sig, 5.0):
            geo['issues'].append(f'multiview centroid differs from the depth result by {diff:.1f} mm (> 2 sigma)')
    exp = spec.get('expect') or {}
    rng = exp.get('size_mm') if isinstance(exp, dict) else None
    if geo.get('valid') and rng and len(rng) == 2:
        size = geo['extent_mm']['major']
        if size < rng[0] / 2 or size > rng[1] * 2:
            geo['issues'].append(f'size {size:.0f} mm is more than 2x outside the expected {rng} mm')
    feats = set(spec.get('features') or [])
    if geo.get('valid') and 'opening_center' in feats:  # long_axis alone = the part's own axis, no opening search
        best = []
        for cam, c in view_cands.items():
            v = c['view']
            best += [dict(o, camera=cam) for o in _g.find_openings(v['depth'], v['K'], v['c2w'], c['mask'])]
        best.sort(key=lambda o: -o['n_px'])
        geo['openings'] = best[:4]
        if not best:
            geo['needs_agent'].append('no opening found in this part: view its top more directly')
    if geo.get('valid') and 'ring_fit' in feats:
        pts = _g.part_points(geo)
        if pts is not None and len(pts) > 20:
            rim = pts[pts[:, 2] > geo['top_z'] - 0.003]
            if len(rim) >= 10:
                x, y = rim[:, 0], rim[:, 1]
                A = np.c_[2 * x, 2 * y, np.ones(len(x))]
                cx, cy, cc = np.linalg.lstsq(A, x ** 2 + y ** 2, rcond=None)[0]
                r = float(np.sqrt(max(cc + cx ** 2 + cy ** 2, 0)))
                res = float(np.std(np.hypot(x - cx, y - cy) - r))
                geo['ring'] = {'center': [float(cx), float(cy), geo['top_z']], 'radius_mm': r * 1000, 'normal': [0, 0, 1.0],
                               'sigma_m': max(res, 0.001), 'n_points': int(len(rim))}
    if geo.get('valid'):  # doc 2 field names, alongside the existing ones
        z = geo.get('center_z_est', geo['top_z'])
        geo['position'] = {'value': [*geo['center_xy'], z], 'unit': 'm', 'frame': 'world',
                           'sigma': (geo.get('sigma') or {}).get('center_xy_mm', 2.0) / 1000, 'source': geo.get('method', 'depth'),
                           'evidence': {'views': geo.get('views_used'), 'n_points': geo.get('n_points'),
                                        'cross_camera_center_diff_mm': geo.get('camera_center_spread_mm'),
                                        'multiview_check': geo.get('multiview_check')}}
        a3 = geo.get('axes3d') or {}
        geo['axes'] = dict(geo['axes'], long=geo['axes']['major'], short=geo['axes']['minor'],
                           normal=a3['normal'] if a3.get('reliable_normal') else [0, 0, 1.0],
                           normal_source='measured (3-D plane fit)' if a3.get('reliable_normal') else 'assumed vertical')
        geo['size_mm'] = {'long': geo['extent_mm']['major'], 'short': geo['extent_mm']['minor'],
                          'height': geo.get('thickness_mm', geo['extent_mm'].get('visible_height'))}
        # top / bottom point: for an elongated, tilted part the ends of its 3-D long axis (a held part's tip; a
        # centre-based point would sit mid-body); otherwise the centre's x, y at the
        # top / visible bottom height as before.
        geo['top_point'] = _extreme_point(geo, high=True) or [*geo['center_xy'], geo['top_z']]
        geo['bottom_point'] = _extreme_point(geo, high=False) or \
            [*geo['center_xy'], geo.get('visible_bottom_z', geo.get('support_z', geo['top_z']))]
        geo.setdefault('method', 'depth')
        _view_features_px(geo, view_cands, st)


def _view_features_px(geo, view_cands, st):
    """Doc 2 ViewEvidence: mask_path (PNG next to the call log) and features_px {name: [u, v]} in each view."""
    pts = {'center': geo['position']['value'], 'top_point': geo['top_point'], 'bottom_point': geo['bottom_point']}
    for i, e in enumerate(geo.get('major_endpoints') or []):
        e = list(e)
        pts[f'axis_endpoint_{i}'] = e if len(e) == 3 else [*e[:2], geo['top_z']]
    for i, o in enumerate(geo.get('openings') or []):
        if o.get('center') is not None:
            pts[f'opening_center_{i}'] = o['center']
    if geo.get('ring'):
        pts['ring_center'] = geo['ring']['center']
    names = list(pts)
    P = np.array([pts[n] for n in names], float)
    d = Path(_CFG['log_dir']) / 'masks'
    safe = re.sub(r'[^A-Za-z0-9_-]+', '_', str(geo.get('name', 'part')))[:40]
    for cam, c in view_cands.items():
        ev = (geo.get('per_view') or {}).get(cam)
        if ev is None:
            continue
        cal = st['calibration'][cam]
        uv, dep = _g.project(P, cal['K'], cal['camera_to_world'])
        H, W = c['mask'].shape
        ev['features_px'] = {n: [round(float(u), 1), round(float(v), 1)] for n, (u, v), z in zip(names, uv, dep)
                             if np.isfinite(u) and z > 0 and 0 <= u < W and 0 <= v < H}
        try:
            import cv2
            d.mkdir(parents=True, exist_ok=True)
            p = d / f'{_SEQ[0] + 1:04d}_{safe}_{cam}.png'
            cv2.imwrite(str(p), c['mask'].astype(np.uint8) * 255)
            ev['mask_path'] = str(p)
        except Exception:  # noqa: BLE001 - the saved mask is a convenience
            ev['mask_path'] = None


def _plane_fallback(cam, mask, view, spec, observation_id):
    """Method B (doc 3.2): mask centroid ray intersected with a horizontal support plane, when depth is unusable."""
    sp = spec.get('support_plane', 'table')
    z = _g.TABLE_Z if sp in (None, 'table') else float(sp)
    cal = _obs.state(observation_id)['calibration'][cam]
    vv, uu = np.nonzero(mask)
    o, d = _ray(cal, uu.mean() + 0.5, vv.mean() + 0.5)
    if abs(d[2]) < np.sin(np.radians(10)):
        return {'valid': False, 'needs_agent': [f'{cam}: ray nearly parallel to the support plane'], 'unknowns': []}
    t = (z - o[2]) / d[2]
    if t <= 0:
        return {'valid': False, 'needs_agent': [], 'unknowns': []}
    p = o + t * d
    ys, xs = np.nonzero(mask)
    span = max(np.ptp(xs), np.ptp(ys), 1)
    mmpx = _g.mm_per_pixel(cal['K'], t)
    return {'valid': True, 'method': 'plane', 'center_xy': p[:2].tolist(), 'centroid_xy': p[:2].tolist(), 'top_z': float(z),
            'axes': {'major': [1.0, 0.0], 'minor': [0.0, 1.0]}, 'extent_mm': {'major': span * mmpx, 'minor': span * mmpx},
            'sigma': {'center_xy_mm': float(max(2.0, 0.5 * span * mmpx))}, 'needs_agent': [],
            'unknowns': ['height (plane method: the part is assumed to lie on the support plane)'], 'issues': []}


def _parallax(spec, cams, observation_id):
    """Method C (doc 3.2): the same static part segmented in an earlier frame whose wrist camera was elsewhere;
    mask-centroid rays from the two frames are triangulated (baseline >= 2 cm)."""
    hist = spec.get('history_observation')
    if not hist:
        return {'valid': False}
    st_now, st_old = _obs.state(observation_id), _obs.state(hist)
    prompt = spec['prompt'] if isinstance(spec['prompt'], str) else spec['prompt'][0]
    for cam in cams:
        rays = []
        for oid_, st_ in ((observation_id, st_now), (hist, st_old)):
            s = segment_part(cam, prompt, box_hint=None, mode='full', threshold=spec.get('threshold', 0.4), observation_id=oid_)
            if not s['masks']:
                break
            vv, uu = np.nonzero(s['masks'][0]['mask'])
            rays.append(_ray(st_['calibration'][cam], uu.mean() + 0.5, vv.mean() + 0.5))
        if len(rays) == 2 and np.linalg.norm(rays[0][0] - rays[1][0]) >= 0.02:
            p, ang = _triangulate(rays)
            if ang >= 3:
                return {'valid': True, 'method': 'parallax', 'center_xy': p[:2].tolist(), 'top_z': float(p[2]),
                        'axes': {'major': [1.0, 0.0], 'minor': [0.0, 1.0]}, 'extent_mm': {'major': 0.0, 'minor': 0.0},
                        'sigma': {'center_xy_mm': 5.0}, 'needs_agent': [], 'issues': [],
                        'unknowns': ['size (parallax gives a point only)'], 'parallax': {'camera': cam, 'ray_angle_deg': ang}}
    return {'valid': False}


def _parts_overlay(chosen_masks, observation_id, max_edge=768):
    """Doc 4.3 step 7: mask outlines and 3D-result reprojections of every measured part, head + wrist views."""
    import cv2
    st = _obs.state(observation_id)
    tiles = []
    for cam in CAMERAS:
        items = chosen_masks.get(cam)
        if not items:
            continue
        img = _obs.image(cam, observation_id)[:, :, ::-1].copy()
        cal = st['calibration'][cam]
        for i, (name, mask, geo) in enumerate(items):
            col = [(0, 220, 0), (0, 160, 255), (255, 120, 0), (200, 0, 200)][i % 4]
            cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cnts, -1, col, 1)
            if geo.get('valid'):
                uv, d = _g.project(np.r_[geo['center_xy'], geo.get('center_z_est', geo['top_z'])][None], cal['K'], cal['camera_to_world'])
                u, v = uv[0]
                if d[0] > 0 and np.isfinite(u):
                    cv2.drawMarker(img, (int(u), int(v)), col, cv2.MARKER_CROSS, 10, 1)
                    cv2.putText(img, name, (int(u) + 5, int(v) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
        tiles.append(img)
    if not tiles:
        return None
    mosaic = np.concatenate(tiles, 1)
    s = max_edge / max(mosaic.shape[:2])
    mosaic = cv2.resize(mosaic, (int(mosaic.shape[1] * s), int(mosaic.shape[0] * s)))
    d = Path(_CFG['log_dir'])
    d.mkdir(parents=True, exist_ok=True)
    path = d / f'{_SEQ[0] + 1:04d}_parts.jpg'
    cv2.imwrite(str(path), mosaic)
    return str(path)


# ----------------------------------------------------------------------------- holding-motion check
DEFAULT_HOLDING_LIMITS = {'max_rotation_deg_per_group': 45.0, 'max_linear_speed_mps': 0.12,
                          'max_angular_speed_dps': 90.0, 'source': 'fixed-layer default (design doc 7.2)'}


def holding_limits():
    """No limits unless the caller passes an explicit `limits=` argument.

    Limits are meant only for thin or slippery parts. Applying DEFAULT_HOLDING_LIMITS to every
    held part slows all motion about 2x and uses up the control steps, so the defaults
    are only a reference value."""
    return {'source': 'none: no holding_limits are set'}


def _frame_from_target(t):
    p0, p1 = np.asarray(t['target_points'][0], float), np.asarray(t['target_points'][1], float)
    mid = (p0 + p1) / 2
    x = mid - np.asarray(t['orientation_point'], float)
    x /= np.linalg.norm(x)
    y = (p1 - p0) - ((p1 - p0) @ x) * x
    y /= np.linalg.norm(y)
    return mid, np.stack([x, y, np.cross(x, y)], 1)


def _frame_from_state(s):
    x = np.asarray(s['tool_axis'], float); y = np.asarray(s['jaw_axis'], float)
    return np.asarray(s['grasp_point'], float), np.stack([x, y, np.cross(x, y)], 1)


def check_group(groups, holding=None, limits=None, observation_id=None, clearance=True, exclude_parts=None):
    """Check one or two action groups (as for submit_trajectory) against the holding-motion limits.

    holding: {'left': bool, 'right': bool}; default = arm is closed with a held_width_estimate_mm > 0.
    Returns per-group, per-arm translation/rotation, violations and a recommended duration_s.
    duration_s = 0 lets the controller pick its own (fast) timing, so it is flagged while holding.
    """
    t0 = time.time()
    groups = groups if isinstance(groups, list) else [groups]
    st = _obs.state(observation_id)
    lim = dict(holding_limits(), **(limits or {}))
    cur = {a: _frame_from_state(st['state'][a]) for a in ('left', 'right')}
    if holding is None:
        holding = {a: bool((st['state'][a].get('held_width_estimate_mm') or 0) > 0) for a in ('left', 'right')}
    report = {'limits': lim, 'holding': holding, 'groups': [], 'ok': True}
    moved = set()  # arms commanded away in this or an earlier group: their current gripper is no obstacle
    for gi, g in enumerate(groups):
        entry = {'index': gi, 'arms': {}, 'violations': []}
        moved |= {a for a in ('left', 'right') if g.get(a)}
        duration = float(g.get('duration_s') or 0)
        if (g.get('active_arms') in (None, 'none') or not (g.get('left') or g.get('right'))) and duration <= 0:
            entry['violations'].append('stationary group (active_arms none): sparse requires a positive duration_s '
                                       '(e.g. 0.04 s for a gripper-only open); 0 is rejected at submission')
            report['ok'] = False
        need = 0.0
        for a in ('left', 'right'):
            t = g.get(a)
            if not t:
                continue
            p, R = _frame_from_target(t)
            pc, Rc = cur[a]
            trans = float(np.linalg.norm(p - pc))
            ang = float(np.degrees(np.arccos(np.clip((np.trace(Rc.T @ R) - 1) / 2, -1, 1))))
            entry['arms'][a] = {'translation_mm': trans * 1000, 'rotation_deg': ang}
            if clearance:
                gcmd = (g.get('grippers') or {}).get(a) or {}
                gap = gcmd.get('width_mm') if gcmd.get('command') == 'width' and gcmd.get('when') == 'before' else None
                if gap is None:
                    gap = st['state'][a].get('held_width_estimate_mm') or st['state'][a].get('commanded_gap_mm') or 0
                excl = [_ops.part_box(x) for x in (exclude_parts or []) if x]
                pts = scene_points(observation_id)
                held_w = st['state'][a].get('held_width_estimate_mm') or st['state'][a].get('commanded_gap_mm') or 0
                pts = pts[~_ops.between_fingers(pts, pc, Rc, max(float(held_w), float(gap)) / 1000)]
                own = np.zeros(len(pts), bool)  # what the gripper overlaps where it is now: its own body or contact
                for _n, c_, Rb_, h_ in _ops.gripper_boxes(pc, Rc, float(gap) / 1000):
                    own |= _ops.points_to_box(pts, c_, Rb_, h_ + 0.01) <= 0
                pts = pts[~own]
                b = 'right' if a == 'left' else 'left'
                if b in moved:  # the other gripper leaves its current pose before or while this arm arrives
                    sb = dict(st['state'][b], collision_gap_range_mm=[_ops.MAX_GAP_MM, _ops.MAX_GAP_MM])
                    pts = pts[~_g.gripper_exclusion(pts, [sb]) & (np.linalg.norm(pts - np.asarray(sb['grasp_point']), axis=1) > 0.10)]
                # Only the final approach (last 5 cm, target orientation) and the target pose are checked: that is
                # where fingers meet scene objects. Interpolating orientation over a whole transfer swings the hand
                # through space the real arm does not visit; transfers stay with the controller + intermediate poses.
                d = p - pc
                dist = float(np.linalg.norm(d))
                start = p - (d / dist) * min(0.05, dist) if dist > 1e-6 else p
                cl = _ops.clearance(pts, _ops.interpolate_targets((start, R), (p, R), 8), float(gap) / 1000, exclude=excl)
                entry['arms'][a]['min_clearance_mm'] = cl['min_clearance_mm']
                entry['arms'][a]['clearance_box'] = cl['box']
                # Advisory (not validated as a predictor of blocked moves): < 3 mm is a warning,
                # only a clear penetration (< -5 mm) is a violation.
                if cl['min_clearance_mm'] is not None and cl['min_clearance_mm'] < 3.0:
                    msg = (f"{a}: {cl['box']} passes {cl['min_clearance_mm']:.1f} mm from visible scene geometry; "
                           'check the images (the other arm or a fixture?) or add an intermediate pose')
                    (entry['violations'] if cl['min_clearance_mm'] < -5.0 else entry.setdefault('warnings', [])).append(msg)
            cur[a] = (p, R)
            if not holding.get(a) or (trans < 0.005 and ang < 3.0):  # small corrections are not checked
                continue
            # speed limits apply only when the task spec (or the caller) sets them
            if lim.get('max_linear_speed_mps'):
                need = max(need, trans / lim['max_linear_speed_mps'])
            if lim.get('max_angular_speed_dps'):
                need = max(need, ang / lim['max_angular_speed_dps'])
            if lim.get('max_rotation_deg_per_group') and ang > lim['max_rotation_deg_per_group']:
                k = int(np.ceil(ang / lim['max_rotation_deg_per_group']))
                entry['violations'].append(f'{a}: rotates {ang:.0f} deg while holding (> {lim["max_rotation_deg_per_group"]:.0f}); '
                                           f'split into {k} groups or rounds')
        if need > 0:
            rec = round(need, 2)
            entry['recommended_duration_s'] = rec
            if duration < rec:
                entry['violations'].append(f'duration_s {duration:g} is shorter than {rec:g} s needed to stay within the '
                                           f'task holding limits ({lim.get("source")})'
                                           + (' (0 lets the controller choose a fast speed)' if duration == 0 else ''))
        report['ok'] &= not entry['violations']
        report['groups'].append(entry)
    _log('check_group', {'groups': groups, 'holding': holding}, report, t0)
    return report


def measure_openings(host, cameras=CAMERAS, observation_id=None, min_length_mm=3.0, max_length_mm=150.0):
    """Openings (slot, keyhole, socket, rack hole) in the top surface of a host part.

    host: a part spec as in measure_parts (e.g. {'name': 'bank', 'prompt': 'piggy bank'}). The host is
    segmented in each camera; openings are depth drops inside its silhouette, positioned on their rim plane.
    Openings from different cameras within 8 mm are merged (closest-camera estimate kept, others averaged
    into 'views'). Returns {'openings': [{'center', 'rim_z', 'long_axis', 'length_mm', 'width_mm', 'views'}],
    'needs_agent': [...]}.
    """
    t0 = time.time()
    spec = {'name': host, 'prompt': host} if isinstance(host, str) else dict(host)
    found = []
    for cam in (spec.get('cameras') or cameras):
        view, _ = _view(cam, observation_id)
        if view is None:
            continue
        h = spec.get('box_hint')
        h = h.get(cam) if isinstance(h, dict) else h
        # as measure_parts mode auto: text first (prompt, then prompt_any), masks centred in the box; the box as the
        # prompt only if text finds nothing there (a box-crop prompt alone can miss the object entirely)
        kw = dict(threshold=spec.get('threshold', 0.4), observation_id=observation_id)
        masks = []
        for pr in [spec['prompt']] + list(spec.get('prompt_any') or []):
            ms = segment_part(cam, pr, box_hint=None, mode='full', **kw)['masks']
            masks = [m for m in ms if h is None or _centre_in_box(m, h, 1.25)]
            if masks:
                break
        if not masks and h is not None:
            masks = segment_part(cam, spec['prompt'], box_hint=h, mode='box', **kw)['masks']
        mk = _pick(masks, h)
        if mk is None:
            continue
        for o in _g.find_openings(view['depth'], view['K'], view['c2w'], mk['mask']):
            if min_length_mm <= o['length_mm'] <= max_length_mm:
                o['camera'] = cam
                o['depth_from_memory'] = _from_memory(cam, _)
                found.append(o)
    merged = []
    for o in sorted(found, key=lambda o: (o['depth_from_memory'], o['mm_per_px'])):   # measured now before remembered
        for m in merged:  # the same opening seen by another camera (two slots of one socket stay separate)
            near = min(0.008, 0.5 * max(1.0, min(m['length_mm'], o['length_mm'])) / 1000)
            if o['camera'] not in {v['camera'] for v in m['views']} and \
                    np.linalg.norm(np.subtract(m['center'][:2], o['center'][:2])) < near:
                m['views'].append({k: o[k] for k in ('camera', 'center', 'length_mm', 'width_mm')})
                break
        else:
            merged.append(dict(o, views=[{k: o[k] for k in ('camera', 'center', 'length_mm', 'width_mm')}]))
    merged.sort(key=lambda o: -o['length_mm'] * o['width_mm'])
    res = {'host': spec['prompt'], 'openings': merged, 'needs_agent': [] if merged else
           [f'no opening found in "{spec["prompt"]}": view the top surface more directly (wrist camera) or give a box_hint']}
    if merged and all(o.get('depth_from_memory') for o in merged):
        res['notes'] = ['openings ' + MEMORY_NOTE]
    _log('measure_openings', {'host': spec}, res, t0)
    return res


# ----------------------------------------------------------------------------- grasp, clearance, held, stages
import task_ops as _ops  # noqa: E402

_SCENE = {}


ROBOT_BASE_EXCLUSION_M = 0.12  # radius around each arm base (x, y) whose points are the robot itself
# Arm base in the supplied home grasp frame (tool, jaw, tool x jaw), from controller/calibration/X5A.urdf at zero
# joints (= the home pose). The task tools run in the agent sandbox
# without the controller, so the offset is a constant here. Bases come out at (+-0.30, -0.45, 0.765).
BASE_IN_HOME_FRAME_M = (-0.2427, 0.0005, -0.1565)


def _arm_bases(st):
    """World position of each arm's base from its supplied home pose (empty when the home pose is missing)."""
    out = []
    for a in ('left', 'right'):
        s = st['state'].get(a) or {}
        if not (s.get('home_grasp_point') and s.get('home_tool_axis') and s.get('home_jaw_axis')):
            continue
        x, y = np.asarray(s['home_tool_axis'], float), np.asarray(s['home_jaw_axis'], float)
        out.append(np.asarray(s['home_grasp_point'], float)
                   + np.stack([x, y, np.cross(x, y)], 1) @ np.asarray(BASE_IN_HOME_FRAME_M))
    return out


def scene_points(observation_id=None, cameras=CAMERAS, max_range_m=1.2, voxel_m=0.004, max_z=0.95):
    """World point cloud of everything visible (all cameras, grippers and the table plane removed), cached."""
    _, m = _obs.manifest(observation_id)
    key = (m['observation_id'], tuple(cameras))
    if key in _SCENE:
        return _SCENE[key]
    st = _obs.state(observation_id)
    arms = [st['state']['left'], st['state']['right']]
    pts = []
    for cam in cameras:
        view, _ = _view(cam, observation_id)
        if view is None:
            continue
        d = view['depth']
        p, _pix = _g.backproject(np.where(d < max_range_m, d, np.inf), view['K'], view['c2w'])
        pts.append(p)
    pts = np.concatenate(pts) if pts else np.zeros((0, 3))
    pts = pts[(pts[:, 2] > _g.TABLE_Z + 0.002) & (pts[:, 2] < max_z)]  # workspace band; above it is robot links
    pts = pts[~_g.gripper_exclusion(pts, arms)]
    for b in _arm_bases(st):  # the robot's own shoulders/upper arms
        pts = pts[np.hypot(pts[:, 0] - b[0], pts[:, 1] - b[1]) > ROBOT_BASE_EXCLUSION_M] if len(pts) else pts
    if len(pts):
        keys = np.floor(pts / voxel_m).astype(np.int64)
        _, idx = np.unique(keys, axis=0, return_index=True)
        pts = pts[idx]
    _SCENE.clear()
    _SCENE[key] = pts
    return pts


def grasp_pose(work_point, approach_axis, jaw_axis, region='distal_pad', opening_mm=None):
    """sparse three-point target placing a finger region at work_point (see task_tools.md)."""
    return _ops.grasp_pose(work_point, approach_axis, jaw_axis, region, opening_mm)


def finger_clearance(ee_target, opening_mm, arm=None, mode='final_segment', waypoints=None, held_part=None,
                     exclude_parts=(), approach_m=0.05, observation_id=None):
    """Minimum distance between gripper (+ held part) and the visible scene along a path, in mm.

    mode 'final_segment': from approach_m behind the target (along its tool axis) to the target.
    mode 'path': current pose of `arm` -> waypoints -> target. Parts in exclude_parts (PartGeometry) are ignored
    (e.g. the part being grasped). Unseen geometry is not checked: None means nothing was observable nearby.
    """
    t0 = time.time()
    pts = scene_points(observation_id)
    ref, R = _ops.target_frame(ee_target)
    if mode == 'path':
        st = _obs.state(observation_id)
        poses_ = [_ops.state_frame(st['state'][arm])] + [_ops.target_frame(w) for w in (waypoints or [])] + [(ref, R)]
        poses = []
        for a, b in zip(poses_[:-1], poses_[1:]):
            n = max(2, int(np.linalg.norm(b[0] - a[0]) / 0.005), int(_ops.rotation_deg(a[1], b[1]) / 3))
            poses += _ops.interpolate_targets(a, b, min(n, 60))
    else:
        poses = _ops.interpolate_targets((ref - R[:, 0] * approach_m, R), (ref, R), 8)
    held_box = None
    if held_part is not None and arm is not None:
        st = _obs.state(observation_id)
        c, Rb, h = _ops.part_box(held_part)
        g, Rg = _ops.state_frame(st['state'][arm])
        held_box = (Rg.T @ (c - g), Rg.T @ Rb, h)
        exclude_parts = list(exclude_parts) + [held_part]
    excl = [_ops.part_box(p) for p in exclude_parts if p]
    own = [_g.part_points(p) for p in exclude_parts if p]  # their own surfaces too (a long held handle leaves its box)
    own = [o for o in own if o is not None and len(o)]
    out = _ops.clearance(pts, poses, opening_mm / 1000, held_box, excl,
                         exclude_points=np.concatenate(own) if own else None, exclude_radius=0.008)
    out['mode'] = mode
    out['note'] = ('only geometry visible in the current depth images is checked; arm links above the wrist are not. '
                   'Pass every part that moves with the hand (e.g. the handle AND the head of a tool) as held_part / exclude_parts')
    _log('finger_clearance', {'mode': mode, 'opening_mm': opening_mm, 'arm': arm}, out, t0)
    return out


def propose_grasp(part, arm, observation_id=None, **options):
    """Grasp candidates for a measured part (task_ops.grasp_candidates) with clearance against the scene."""
    t0 = time.time()
    st = _obs.state(observation_id)
    res = _ops.grasp_candidates(part, scene_points(observation_id), st['state'][arm], own_points=_g.part_points(part), **options)
    _log('propose_grasp', {'arm': arm, 'part': _summary(part), 'options': options},
         {'n': len(res['candidates']), 'top': res['candidates'][:2], 'rejected': [r.get('rejected_because') for r in res['rejected']],
          'needs_agent': res['needs_agent']}, t0)
    return res


def _grip(cmd, when='before', width=None, held=None):
    g = {'command': cmd, 'when': when, 'width_mm': width}
    if held is not None:
        g['held_width_mm'] = held
    return g


def grasp_plan(candidate, arm, other_gripper='keep', descend_s=0.8):
    """Two-group draft: open to the candidate opening and go to the pregrasp (checkpoint), then descend and close.
    The agent decides whether to submit it as is."""
    other = 'right' if arm == 'left' else 'left'
    g1 = {'active_arms': arm, arm: candidate['pregrasp'], other: None,
          'grippers': {arm: _grip('width', 'before', round(min(candidate['opening_mm'], _ops.MAX_GAP_MM), 1)),
                       other: _grip(other_gripper)},
          'duration_s': 0, 'checkpoint': True,
          'expectation': (f"The {arm} gripper is open about {candidate['opening_mm']:.0f} mm, directly above the part, jaw "
                          'across the chosen segment, with nothing between the fingers and the part.')}
    g2 = {'active_arms': arm, arm: candidate['ee_target'], other: None,
          'grippers': {arm: _grip('close', 'after', None, candidate['held_width_mm']), other: _grip(other_gripper)},
          'duration_s': descend_s}
    return [g1, g2]


def hold_signature(arm, observation_id=None):
    """Depth points in the space between this gripper's fingers, in the gripper frame (no segmentation needed).

    Returns n points and percentiles of their tool-axis coordinate (how far along the fingers the held material
    sits). A part carried firmly keeps the same signature through a lift; a slipping part moves along the tool
    axis; a lost part leaves the space empty.
    """
    st = _obs.state(observation_id)
    s = st['state'][arm]
    g, R = _ops.state_frame(s)
    gap = max(float(s.get('held_width_estimate_mm') or 0), float(s.get('commanded_gap_mm') or 0), 10.0) / 1000
    xs = []
    for cam in CAMERAS:
        view, _ = _view(cam, observation_id)
        if view is None:
            continue
        p, _pix = _g.backproject(view['depth'], view['K'], view['c2w'])
        local = (p - g) @ R
        # only the span of the fingers (beyond the tips is whatever lies below: table, holder) and off the table
        sel = (local[:, 0] > -0.015) & (local[:, 0] < _ops.FRONT_TIP[0] + 0.0015) & (p[:, 2] > _g.TABLE_Z + 0.002) & (np.abs(local[:, 1]) < gap / 2 + 0.002) & (np.abs(local[:, 2]) < 0.02)
        # drop the fingers themselves (pads are at |y| >= gap/2 - 1 mm)
        sel &= np.abs(local[:, 1]) < max(gap / 2 - 0.0015, 0.001)
        xs.append(local[sel, 0])
    x = np.concatenate(xs) if xs else np.zeros(0)
    if len(x) < 10:
        return {'n': int(len(x))}
    return {'n': int(len(x)), 'x_p10_mm': float(np.percentile(x, 10) * 1000), 'x_med_mm': float(np.median(x) * 1000),
            'x_p90_mm': float(np.percentile(x, 90) * 1000), 'gripper_point': g.tolist()}


def measure_held(arm, part, observation_id=None):
    """Held relation (part centre/top and axis in the gripper frame) plus the between-finger depth signature."""
    out = _ops.measure_held(_obs.state(observation_id)['state'][arm], part) if part and part.get('valid') else {}
    if part and part.get('valid'):  # also kept for measure_work_relation when the part is occluded later
        import task_flow
        task_flow.remember_hold(arm, part, observation_id)
    if part and part.get('valid') and out.get('offset_local') is not None:
        st_ = _obs.state(observation_id)['state'][arm]
        g_, R_ = _ops.state_frame(st_)
        ends = []
        for e in part.get('major_endpoints') or []:
            e = list(e)
            e = e if len(e) == 3 else [e[0], e[1], float(part.get('top_z') or g_[2])]
            ends.append((R_.T @ (np.asarray(e, float) - g_)).round(5).tolist())
        out['ends_local'] = ends
        out['measured_in'] = part.get('observation_id') or _obs.manifest(observation_id)[1]['observation_id']
    out['signature'] = hold_signature(arm, observation_id)
    prompt = (part or {}).get('prompt')
    if isinstance(prompt, str):      # depth-free signature: the outline in the own wrist camera
        try:
            out['outline'] = held_outline(arm, prompt, observation_id)
        except Exception:  # noqa: BLE001
            pass
    if 'gripper_point' not in out:
        out['gripper_point'] = _obs.state(observation_id)['state'][arm]['grasp_point']
    return out


def held_pose(arm, reference, observation_id=None):
    """Where the held part is NOW, from where it was when the gripper closed on it.

    `reference` = `measure_held(arm, part, observation_id=<observation right after closing, before lifting>)` with
    `part` measured while it still lay there (the wrist camera measures it on the approach; no depth exists for a
    part once it is held). The part is assumed not to have moved in the fingers since: check with `held_shift`.
    Returns {'center', 'top_z', 'axis', 'ends' (world, at this observation), 'low_end', 'gripper_moved_mm'}."""
    st = _obs.state(observation_id)['state'][arm]
    g, R = _ops.state_frame(st)
    c = g + R @ np.asarray(reference['offset_local'], float)
    ax = R @ np.asarray(reference['axis_local'], float)
    ends = [(g + R @ np.asarray(e, float)).round(5).tolist() for e in reference.get('ends_local') or []]
    out = {'center': c.round(5).tolist(), 'axis': ax.round(4).tolist(), 'ends': ends,
           'top_z': float((g + R @ np.r_[np.asarray(reference['offset_local'], float)[:2], reference['top_local_z']])[2]),
           'low_end': min(ends, key=lambda e: e[2]) if ends else None,
           'gripper_moved_mm': float(np.linalg.norm(g - np.asarray(reference.get('gripper_point', g), float)) * 1000)}
    return out


def verify_hold(arm, part, reference, max_shift_mm=3.0, max_tilt_deg=5.0, observation_id=None):
    """Did the part stay put in the hand since `reference` (from measure_held)? held: True / False / None.

    Primary evidence: the between-finger depth signature (segmentation-free): lost if fewer than 30% of the
    reference points remain, slipped if its median moved > max_shift_mm along the tool axis. The part-relation
    check (centre/top/axis in the gripper frame) is reported as secondary evidence.
    """
    t0 = time.time()
    st = _obs.state(observation_id)['state'][arm]
    moved = float(np.linalg.norm(np.subtract(st['grasp_point'], reference.get('gripper_point', st['grasp_point']))) * 1000)
    out = {'gripper_motion_mm': moved}
    if moved < 5.0:
        out.update(held=None, unknowns=['hold not tested: the gripper has not moved since the reference (lift first)'])
    else:
        ref_sig, now_sig = reference.get('signature') or {}, hold_signature(arm, observation_id)
        out['signature'] = now_sig
        if ref_sig.get('n', 0) >= 20 and 'x_med_mm' in ref_sig:
            if now_sig.get('n', 0) < 0.3 * ref_sig['n'] or 'x_med_mm' not in now_sig:
                out.update(held=False, reason=f"between-finger points {now_sig.get('n', 0)} vs {ref_sig['n']} at reference: part lost")
            else:
                shift = now_sig['x_med_mm'] - ref_sig['x_med_mm']
                out.update(held=bool(abs(shift) <= max_shift_mm), signature_shift_mm=shift,
                           reason=f'held material moved {shift:+.1f} mm along the fingers')
        else:
            out.update(held=None, unknowns=['between-finger region not observed at the reference'])
        ref_out = reference.get('outline') or {}
        if ref_out.get('valid') and ref_out.get('prompt'):      # no depth needed: outline in the own wrist camera
            sh = held_shift(arm, ref_out['prompt'], ref_out, observation_id, max_shift_mm, max_tilt_deg)
            out['outline_shift'] = {k: v for k, v in sh.items() if k != 'now'}
            if out['held'] is None and sh.get('held') is not None:
                out.update(held=bool(sh['held'] and not sh.get('moved')), reason=sh.get('reason'))
                out.pop('unknowns', None)
        if part and part.get('valid') and 'offset_local' in reference:
            out['relation'] = _ops.verify_hold(st, part, reference, max_shift_mm, max_tilt_deg)
            if out['held'] is None:
                out['held'] = out['relation'].get('held')
    _log('verify_hold', {'arm': arm}, out, t0)
    return out


def lift_test(arm, lift_mm=15.0, speed_mps=0.05, observation_id=None):
    """Group draft for a small slow lift with checkpoint (follow it with verify_hold on the next observation)."""
    return _ops.lift_group(arm, _obs.state(observation_id)['state'][arm], lift_mm, speed_mps)


def work_pose_to_ee(arm, held, work_point_local, target_point, target_axis=None, work_axis_local=None, observation_id=None,
                    spin_axis_local=None, spin_deg=0.0, spin_toward=None):
    """task_ops.work_pose_to_ee on the current arm state (see there for the free spin about the jaw)."""
    return _ops.work_pose_to_ee(_obs.state(observation_id)['state'][arm], held, work_point_local, target_point,
                                target_axis, work_axis_local, spin_axis_local, spin_deg, spin_toward)


relations = {'point_offset': _ops.point_offset, 'axis_angle': _ops.axis_angle, 'containment': _ops.containment,
             'height_above': _ops.height_above, 'pair_alignment': _ops.pair_alignment}


def stage(method, arm, observation_id=None, **kw):
    """Stage methods on the current arm state: align_above, guarded_insert_step,
    place_on_support, rotate_about_axis (see task_ops for arguments)."""
    fn = {'align_above': _ops.align_above, 'guarded_insert_step': _ops.guarded_insert_step,
          'place_on_support': _ops.place_on_support,
          'rotate_about_axis': _ops.rotate_about_axis}[method]
    t0 = time.time()
    out = fn(_obs.state(observation_id)['state'][arm], **kw)
    _log('stage_' + method, {'arm': arm, **{k: v for k, v in kw.items() if k != 'held'}}, out, t0)
    return out


def _summary(v):
    if v is None:
        return None
    if isinstance(v, list):
        return [_summary(x) for x in v]
    keys = ('valid', 'center_xy', 'top_z', 'support_z', 'thickness_mm', 'extent_mm', 'sigma', 'views_used', 'score')
    return {k: v.get(k) for k in keys}


# ----------------------------------------------------------------------------- doc 5-7 entry points
from task_flow import (TargetProposal, load_spec, measure_work_relation, propose_work_target,  # noqa: E402,F401
                       resolve_params, operate, SHARED_METHODS as STAGE_METHODS)


# ----------------------------------------------------------------------------- point / region / two-view tools
def _pixel_rays(K, c2w, uv):
    """Camera centre and world directions (unit optical depth) for pixel coordinates uv (N,2)."""
    uv = np.atleast_2d(np.asarray(uv, float))
    d = np.stack([(uv[:, 0] - K[0][2]) / K[0][0], -(uv[:, 1] - K[1][2]) / K[1][1], -np.ones(len(uv))], 1)
    T = np.asarray(c2w, float)
    return T[:3, 3], d @ T[:3, :3].T


def _as_mask(region, shape):
    if region is None:
        return None
    a = np.asarray(region)
    if a.ndim == 2 and a.shape == tuple(shape):
        return a.astype(bool)
    x0, y0, x1, y1 = [int(round(float(x))) for x in np.asarray(region).reshape(-1)[:4]]
    m = np.zeros(shape, bool)
    m[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
    return m


def point_3d(camera, pixels, observation_id=None, mask=None, radius_px=3, search_px=15, interpolate=False):
    """World position of image points [[u, v], ...] (pixel coordinates of that camera's image).

    Depth is estimated from the images and is not available everywhere. For each point:
      'measured'      a reliable depth at the pixel; sigma_mm from the spread of its neighbours on the same surface;
      'interpolated'  only with interpolate=True: a plane (in inverse depth) fitted to the nearest reliable pixels within
                      search_px, inside `mask` (HxW bool or [x0,y0,x1,y1]) when given so that it stays on one part;
      None            nothing reliable nearby (smooth single-colour or glossy surface, the camera has not moved, or a
                      part held by this arm): `reason` says so. Use another camera, triangulate_points, or a shape.
    `near_depth_edge` marks a point whose neighbourhood spans more than 8 mm (outline of a part: may be the background).
    `low_texture` marks a smooth single-colour spot: there the estimate can lie behind the true surface (by up to about
    half the part's thickness on a round glossy part); prefer textured spots, edges, or a second view.
    Returns {'camera', 'observation_id', 'points': [{'uv', 'xyz', 'source', 'sigma_mm', 'near_depth_edge', 'reason'}],
             'needs_agent': [...]}."""
    t0 = time.time()
    _, m = _obs.manifest(observation_id)
    view, st = _view(camera, observation_id)
    uv = np.atleast_2d(np.asarray(pixels, float))
    out = {'camera': camera, 'observation_id': m['observation_id'], 'points': [], 'needs_agent': []}
    if view is None:
        out['needs_agent'].append(f'no depth for {camera} in this observation (the camera has not moved sideways, or it is '
                                  'the head camera): use triangulate_points or point_on_plane')
        out['points'] = [{'uv': [float(u), float(v)], 'xyz': None, 'source': None, 'sigma_mm': None,
                          'near_depth_edge': None, 'reason': 'no depth for this camera'} for u, v in uv]
        _log('point_3d', {'camera': camera, 'n': len(uv)}, out, t0)
        return out
    D = np.asarray(view['depth'], np.float64)
    H, W = D.shape
    known = np.isfinite(D) & (D > 0)
    region = _as_mask(mask, D.shape)
    C, dirs = _pixel_rays(view['K'], view['c2w'], np.floor(uv) + 0.5)
    kv_all, ku_all = np.nonzero(known & region) if region is not None else np.nonzero(known)
    grey = _obs.image(camera, observation_id).astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    for (u, v), d in zip(uv, dirs):
        iu, iv = int(np.floor(u)), int(np.floor(v))
        rec = {'uv': [float(u), float(v)], 'xyz': None, 'source': None, 'sigma_mm': None, 'near_depth_edge': None,
               'low_texture': None, 'reason': None}
        if not (0 <= iu < W and 0 <= iv < H):
            rec['reason'] = 'outside the image'
            out['points'].append(rec)
            continue
        y0, y1, x0, x1 = max(0, iv - radius_px), min(H, iv + radius_px + 1), max(0, iu - radius_px), min(W, iu + radius_px + 1)
        win = D[y0:y1, x0:x1]
        rec['low_texture'] = bool(grey[y0:y1, x0:x1].std() < 3.0)
        wk = known[y0:y1, x0:x1]
        vals = win[wk]
        if known[iv, iu]:
            z = float(D[iv, iu])
            same = vals[np.abs(vals - z) < 0.004]
            sig = 1.4826 * float(np.median(np.abs(same - np.median(same)))) * 1000 if len(same) >= 3 else 1.0
            rec.update(xyz=(C + z * d).tolist(), source='measured', sigma_mm=round(max(0.3, sig), 2),
                       near_depth_edge=bool(len(vals) and (vals.max() - vals.min()) > 0.008) or bool(wk.mean() < 0.6))
        elif not interpolate:
            rec['reason'] = 'no reliable depth at this pixel (smooth, glossy or unmatched surface, an outline, or a part moving with this camera)'
        else:
            dist2 = (ku_all - iu) ** 2 + (kv_all - iv) ** 2
            near = np.nonzero(dist2 <= search_px ** 2)[0]
            if len(near) < 8:
                rec['reason'] = (f'no reliable depth within {search_px} px' + (' inside the mask' if region is not None else '') +
                                 ' (smooth, glossy or unmatched surface, or a part moving with this camera)')
            else:
                near = near[np.argsort(dist2[near])[:80]]
                ku, kv = ku_all[near].astype(float), kv_all[near].astype(float)
                inv = 1.0 / D[kv_all[near], ku_all[near]]
                A = np.stack([ku - iu, kv - iv, np.ones(len(ku))], 1)
                w = np.ones(len(ku))
                for _ in range(3):
                    c, *_ = np.linalg.lstsq(A * w[:, None], inv * w, rcond=None)
                    res = inv - A @ c
                    s = 1.4826 * np.median(np.abs(res)) + 1e-9
                    w = 1.0 / np.maximum(1.0, np.abs(res) / (2 * s))
                z = 1.0 / max(float(c[2]), 1e-6)
                res_mm = 1.4826 * float(np.median(np.abs(res))) * z * z * 1000
                p90_mm = float(np.percentile(np.abs(res), 90)) * z * z * 1000
                gap_px = float(np.sqrt(dist2[near].min()))
                quads = len({(bool(a >= iu), bool(b >= iv)) for a, b in zip(ku, kv)})
                if gap_px > 6 or quads < 4 or p90_mm > 1.0:
                    rec['reason'] = ('no reliable depth at this pixel and the surrounding reliable pixels do not bracket it on one '
                                     f'smooth surface (nearest {gap_px:.0f} px away, {quads} of 4 sides, plane misfit {p90_mm:.1f} mm)')
                else:
                    rec.update(xyz=(C + z * d).tolist(), source='interpolated',
                               sigma_mm=round(max(0.5, 2 * res_mm) + 0.3 * gap_px, 2), near_depth_edge=None,
                               reason=f'interpolated from {len(near)} reliable pixels, nearest {gap_px:.0f} px away')
        out['points'].append(rec)
    n_none = sum(p['xyz'] is None for p in out['points'])
    if n_none:
        out['needs_agent'].append(f'{n_none} of {len(uv)} points have no position: see each reason')
    _log('point_3d', {'camera': camera, 'n': len(uv), 'mask': mask is not None}, out, t0)
    return out


def region_points(camera, region, observation_id=None, fill=False, max_points=20000):
    """World points of an image region: `region` is [x0, y0, x1, y1] or an HxW bool mask (for example your own colour
    mask). Only pixels with a reliable depth are returned unless fill=True, which completes the unknown pixels inside the
    region from the known ones (linear in inverse depth: right for one flat face, wrong across separate surfaces).
    Returns {'points': (N,3) array, 'pixels_uv': (N,2), 'known_fraction', 'filled', 'needs_agent': [...]}."""
    t0 = time.time()
    _, m = _obs.manifest(observation_id)
    view, st = _view(camera, observation_id)
    out = {'camera': camera, 'observation_id': m['observation_id'], 'points': np.zeros((0, 3)), 'pixels_uv': np.zeros((0, 2), int),
           'known_fraction': 0.0, 'filled': False, 'needs_agent': []}
    if view is None:
        out['needs_agent'].append(f'no depth for {camera} in this observation: use triangulate_points or point_on_plane')
        _log('region_points', {'camera': camera}, {k: v for k, v in out.items() if k not in ('points', 'pixels_uv')}, t0)
        return out
    D = np.asarray(view['depth'], np.float64)
    mask = _as_mask(region, D.shape)
    known = mask & np.isfinite(D) & (D > 0)
    out['known_fraction'] = round(float(known.sum()) / max(1, int(mask.sum())), 3)
    if fill:
        D, _ = _g.complete_in_mask(D, mask)
        out['filled'] = bool((np.isfinite(D) & mask).sum() > known.sum())
    pts, pix = _g.backproject(D, view['K'], view['c2w'], mask)
    if len(pts) > max_points:
        idx = np.random.default_rng(0).choice(len(pts), max_points, replace=False)
        pts, pix = pts[idx], pix[idx]
    out['points'], out['pixels_uv'] = pts, pix[:, ::-1]
    if out['known_fraction'] < 0.5:
        out['needs_agent'].append(f"only {out['known_fraction']:.0%} of the region has a reliable depth: the rest is smooth, glossy, "
                                  'occluded or moving with the camera; a centroid of these points is biased toward the known part')
    _log('region_points', {'camera': camera, 'fill': fill}, {k: v for k, v in out.items() if k not in ('points', 'pixels_uv')}
         | {'n_points': int(len(pts))}, t0)
    return out


def triangulate_points(camera_a, pixels_a, camera_b, pixels_b, observation_a=None, observation_b=None):
    """World position of the same physical points seen in two views (two cameras, or one camera in two observations
    between which the scene did not move). pixels_a[i] and pixels_b[i] must show the same point. No depth is used.
    Each result: 'xyz', 'ray_gap_mm' (how far the two rays miss each other: a large value means the two pixels are not
    the same point, or something moved), 'parallax_deg' (angle between the rays: below ~3 deg the depth is weak),
    'ok'. One pixel of error is about distance / focal length (0.4-0.6 mm at 15-25 cm from a wrist camera, ~2 mm from
    the head camera)."""
    t0 = time.time()
    ca = _obs.state(observation_a)['calibration'][camera_a]
    cb = _obs.state(observation_b)['calibration'][camera_b]
    Ca, da = _pixel_rays(ca['K'], ca['camera_to_world'], np.atleast_2d(np.asarray(pixels_a, float)))
    Cb, db = _pixel_rays(cb['K'], cb['camera_to_world'], np.atleast_2d(np.asarray(pixels_b, float)))
    if len(da) != len(db):
        raise ValueError('pixels_a and pixels_b need the same number of points')
    out = {'points': [], 'needs_agent': []}
    for a, b in zip(da, db):
        A = np.stack([a, -b], 1)
        s, *_ = np.linalg.lstsq(A, Cb - Ca, rcond=None)
        pa, pb = Ca + s[0] * a, Cb + s[1] * b
        gap = float(np.linalg.norm(pa - pb) * 1000)
        par = float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))
        ok = bool(gap < 3.0 and par > 3.0 and s[0] > 0 and s[1] > 0)
        # error of the position for ~1.5 px of pointing error in each view: move each pixel coordinate by 1.5 px,
        # see how far the point moves, and add the contributions; a ray gap (the two pixels disagree) is added
        P0 = (pa + pb) / 2
        cov = np.eye(3) * (gap / 2) ** 2
        for cal_, C_, d_, other in ((ca, Ca, a, (Cb, b)), (cb, Cb, b, (Ca, a))):
            Rm = np.asarray(cal_['camera_to_world'], float)[:3, :3]
            for col in (0, 1):
                d2 = d_ + 1.5 / float(cal_['K'][col][col]) * Rm[:, col]
                s2, *_ = np.linalg.lstsq(np.stack([d2, -other[1]], 1), other[0] - C_, rcond=None)
                dv = ((C_ + s2[0] * d2 + other[0] + s2[1] * other[1]) / 2 - P0) * 1000
                cov += np.outer(dv, dv)
        sig = float(np.sqrt(np.linalg.eigvalsh(cov)[-1]))
        out['points'].append({'xyz': P0.tolist(), 'ray_gap_mm': round(gap, 2), 'parallax_deg': round(par, 1),
                              'sigma_mm': round(sig, 2), 'cov_mm2': np.round(cov, 4).tolist(), 'ok': ok})
    bad = sum(not p['ok'] for p in out['points'])
    if bad:
        out['needs_agent'].append(f'{bad} of {len(da)} points are unreliable (ray gap > 3 mm or parallax < 3 deg)')
    _log('triangulate_points', {'camera_a': camera_a, 'camera_b': camera_b, 'n': len(da)}, out, t0)
    return out


def measure_gap(a, b, along=(0.0, 0.0, 1.0)):
    """Distance between two measured points and how well it is known. `a`, `b`: a point result of `point_3d` or
    `triangulate_points` (a dict with 'xyz' and 'sigma_mm'), or a bare [x, y, z] (then pass your own error as
    {'xyz': ..., 'sigma_mm': ...}). `along`: the direction the condition is stated in (default: up).
    Returns 'distance_mm', 'along_mm' (b minus a along that direction: positive when b is further along it),
    'across_mm', 'sigma_mm' (one sigma of along_mm), 'low_mm' / 'high_mm' (along_mm -/+ 2 sigma).
    A condition "more than T" is shown only when low_mm > T; "less than T" only when high_mm < T. If neither holds,
    the measurement cannot decide: go further past the condition rather than moving an arm only to measure."""
    t0 = time.time()
    def _pt(v):
        if isinstance(v, dict):
            if v.get('xyz') is None:
                raise ValueError('point has no position: ' + str(v.get('reason', '')))
            sg = float(v.get('sigma_mm') or 2.0)
            return np.asarray(v['xyz'], float), (np.asarray(v['cov_mm2'], float) if v.get('cov_mm2') else np.eye(3) * sg ** 2)
        return np.asarray(v, float), np.eye(3) * 4.0
    pa, sa = _pt(a)
    pb, sb = _pt(b)
    u = np.asarray(along, float)
    u = u / np.linalg.norm(u)
    d = (pb - pa) * 1000
    al = float(d @ u)
    sig = float(np.sqrt(u @ (sa + sb) @ u))
    out = {'distance_mm': round(float(np.linalg.norm(d)), 2), 'along_mm': round(al, 2),
           'across_mm': round(float(np.linalg.norm(d - al * u)), 2), 'sigma_mm': round(sig, 2),
           'low_mm': round(al - 2 * sig, 2), 'high_mm': round(al + 2 * sig, 2)}
    _log('measure_gap', {'along': u.tolist()}, out, t0)
    return out


def point_on_plane(camera, pixels, plane_z, observation_id=None):
    """Where the viewing rays of image points meet the horizontal plane z = plane_z (for example the table, or a known
    top surface). Exact for points that really lie on that plane; a point h above the plane lands h * tan(view angle)
    too far from the camera. No depth is used."""
    t0 = time.time()
    cal = _obs.state(observation_id)['calibration'][camera]
    C, d = _pixel_rays(cal['K'], cal['camera_to_world'], np.atleast_2d(np.asarray(pixels, float)))
    s = (float(plane_z) - C[2]) / d[:, 2]
    out = {'points': [{'xyz': (C + si * di).tolist() if si > 0 else None} for si, di in zip(s, d)]}
    _log('point_on_plane', {'camera': camera, 'plane_z': float(plane_z)}, out, t0)
    return out


# ----------------------------------------------------------------------------- side view for wrist-camera depth
def side_view(arm, target, offset_mm=30.0, observation_id=None, side='auto'):
    """A waypoint to pass through just before `target`, so that the wrist camera sees the scene from a second position.

    Depth for a wrist camera exists only where that camera has looked at the scene from two places a few centimetres
    apart, displaced SIDEWAYS relative to its viewing direction; moving along the viewing direction gives none.
    This returns `target` shifted by offset_mm perpendicular to the wrist camera's viewing direction, same
    orientation. Put it in the plan as its own group right before the group that goes to `target`: one extra short
    move (about 6-8 control steps), after which task.point_3d / region_points / measure_parts / measure_openings
    (cameras=[that wrist camera]) have depth for what the camera sees at `target`.

    side: 'auto' = the side the arm is coming from; or 'jaw+', 'jaw-', 'up', 'down' (camera image directions) when the
    planner cannot reach the automatic one. target: single-arm action dict. Returns the same kind of dict.
    """
    t0 = time.time()
    st = _obs.state(observation_id)
    g, R = _ops.state_frame(st['state'][arm])
    Tc = np.asarray(st['calibration'][f'cam_{arm}_wrist']['camera_to_world'], float)
    ref, Rt = _ops.target_frame(target)
    view = Rt @ (R.T @ (-Tc[:3, 2]))                 # camera viewing direction at the target pose
    right, down = Rt @ (R.T @ Tc[:3, 0]), Rt @ (R.T @ (-Tc[:3, 1]))
    if side == 'auto':
        v = g - ref
        v = v - (v @ view) * view
        if np.linalg.norm(v) < 0.01:
            v = right
    else:
        v = {'jaw+': right, 'jaw-': -right, 'down': down, 'up': -down}[side]
    d = v / np.linalg.norm(v) * float(np.clip(offset_mm, 15.0, 80.0)) / 1000.0
    out = {'target_points': (np.asarray(target['target_points'], float) + d).round(5).tolist(),
           'orientation_point': (np.asarray(target['orientation_point'], float) + d).round(5).tolist(),
           'contact_constraint': target.get('contact_constraint')}
    _log('side_view', {'arm': arm, 'offset_mm': offset_mm, 'side': side}, {'shift_mm': (d * 1000).round(1).tolist()}, t0)
    return out

# ----------------------------------------------------------------------------- held part from two views (no depth)
def _project(cal, X):
    K, T = np.asarray(cal['K'], float), np.asarray(cal['camera_to_world'], float)
    Xc = (np.linalg.inv(T) @ np.r_[np.asarray(X, float), 1.0])[:3]
    z = -Xc[2]
    if z <= 1e-6:
        return None
    return np.array([K[0, 0] * Xc[0] / z + K[0, 2], -K[1, 1] * Xc[1] / z + K[1, 2]])


def _mask_ends(mask):
    ys, xs = np.nonzero(mask)
    P = np.c_[xs, ys].astype(float) + 0.5
    c = P.mean(0)
    w, v = np.linalg.eigh(np.cov((P - c).T))
    s = (P - c) @ v[:, 1]
    lo, hi = P[s <= np.percentile(s, 3)].mean(0), P[s >= np.percentile(s, 97)].mean(0)
    return lo, hi, float(np.sqrt(w[1] / max(w[0], 1e-9)))


def _pixel_ray(cal, uv):
    K, T = np.asarray(cal['K'], float), np.asarray(cal['camera_to_world'], float)
    d = T[:3, :3] @ np.array([(uv[0] - K[0, 2]) / K[0, 0], -(uv[1] - K[1, 2]) / K[1, 1], -1.0])
    return T[:3, 3], d / np.linalg.norm(d)


def held_end_points(arm, prompt, cameras=CAMERAS, observation_id=None, max_ray_gap_mm=4.0):
    """Where the two ends of the part held by `arm` are, without depth.

    A part in the gripper does not move relative to that arm's wrist camera, so that camera gives no depth for it.
    This segments the part (`prompt`) in the head camera and the other wrist camera, takes the two ends of its outline
    along its long direction, and locates each end by
      'two_view': triangulation between two cameras (when both see the whole part and their rays meet), else
      'jaw_plane': the camera ray intersected with the gripper's mid-plane (the plane through the grasp point that
                   contains the tool axis and is perpendicular to the jaw axis; a pinched elongated part lies in it).
    Works for elongated parts (tube, key, stick, peg); for a compact part the 'ends' are just two outline points.

    Returns {'far': end farther from the grasp point, 'near': the other end}, each {'xyz', 'local' (gripper frame: tool,
    jaw, tool x jaw), 'method', 'sigma_mm', 'cameras'}, plus 'axis' (unit, near -> far), 'length_mm', 'views',
    'needs_agent'. Compare 'far'['local'] with the value recorded right after the grasp to detect a slip.
    """
    t0 = time.time()
    st = _obs.state(observation_id)
    g, R = _ops.state_frame(st['state'][arm])
    jaw = R[:, 1]
    own = f'cam_{arm}_wrist'
    views, needs = {}, []
    for cam in cameras:
        if cam == own:
            continue                              # too close: the part fills the image and its ends leave the frame
        cal = st['calibration'][cam]
        pg = _project(cal, g)
        if pg is None:
            continue
        seg = segment_part(cam, prompt, max_masks=6, observation_id=observation_id)
        best = None
        for mk in seg['masks']:
            m = mk['mask']
            if m.sum() < 40 or mk.get('touches_border'):
                continue
            ys, xs = np.nonzero(m)
            d = float(np.min(np.hypot(xs + 0.5 - pg[0], ys + 0.5 - pg[1])))
            if best is None or d < best[0]:
                best = (d, m)
        if best is None or best[0] > 25:
            continue
        lo, hi, elong = _mask_ends(best[1])
        if np.linalg.norm(lo - pg) > np.linalg.norm(hi - pg):
            lo, hi = hi, lo                       # lo = near the grasp point, hi = far end
        views[cam] = {'near': lo, 'far': hi, 'elongation': elong, 'px': int(best[1].sum())}
    out = {'views': {c: {'near_px': v['near'].round(1).tolist(), 'far_px': v['far'].round(1).tolist(),
                         'elongation': round(v['elongation'], 1)} for c, v in views.items()}}
    if not views:
        needs.append('the held part was not found next to the gripper in the head or the other wrist camera')
    cams = list(views)
    for end in ('far', 'near'):
        res = None
        if len(cams) == 2:
            a, b = cams
            r = triangulate_points(a, [views[a][end]], b, [views[b][end]], observation_a=observation_id,
                                   observation_b=observation_id)['points'][0]
            if r['xyz'] is not None and r['ray_gap_mm'] <= max_ray_gap_mm and r['parallax_deg'] >= 8:
                res = {'xyz': np.asarray(r['xyz'], float), 'method': 'two_view', 'sigma_mm': max(1.0, float(r['ray_gap_mm'])),
                       'cameras': [a, b]}
        if res is None:
            cand = []
            for cam in cams:
                cal = st['calibration'][cam]
                C, d = _pixel_ray(cal, views[cam][end])
                c = abs(float(d @ jaw))
                if c < 0.25:
                    continue                      # ray almost inside the plane: intersection is ill-conditioned
                X = C + ((g - C) @ jaw) / (d @ jaw) * d
                px_mm = np.linalg.norm(X - C) / float(np.asarray(cal['K'])[0][0]) * 1000
                cand.append((2.0 * px_mm / c, X, cam))
            if cand:
                sig, X, cam = min(cand, key=lambda t_: t_[0])
                res = {'xyz': X, 'method': 'jaw_plane', 'sigma_mm': float(sig), 'cameras': [cam]}
        if res is None:
            out[end] = None
            if views:
                needs.append(f'{end} end: no camera sees it at a usable angle')
            continue
        X = res['xyz']
        out[end] = {'xyz': X.round(5).tolist(), 'local': (R.T @ (X - g)).round(5).tolist(), 'method': res['method'],
                    'sigma_mm': round(res['sigma_mm'], 1), 'cameras': res['cameras']}
    if out.get('far') and out.get('near'):
        d = np.subtract(out['far']['xyz'], out['near']['xyz'])
        out['length_mm'] = float(np.linalg.norm(d) * 1000)
        out['axis'] = (d / max(np.linalg.norm(d), 1e-9)).round(4).tolist()
    out['needs_agent'] = needs
    _log('held_end_points', {'arm': arm, 'prompt': prompt}, {k: v for k, v in out.items() if k != 'views'}, t0)
    return out


# ----------------------------------------------------------------------------- held part geometry (estimated depth)
def _fit_cylinder(P, cams):
    """Axis line and radius of a roughly cylindrical part from surface points seen from one or two sides.
    P: (N,3); cams: (N,3) camera centre of each point. Returns (point on axis, unit axis, radius, rms) or None."""
    from scipy.optimize import least_squares
    if len(P) > 2500:
        idx = np.random.default_rng(0).choice(len(P), 2500, replace=False)
        P, cams = P[idx], cams[idx]
    c = P.mean(0)
    w, v = np.linalg.eigh(np.cov((P - c).T))
    ax0 = v[:, 2]
    if w[2] < 6 * w[1]:
        return None                               # not elongated
    r0 = float(np.clip(1.2 * np.sqrt(w[1]) * 1.6, 0.004, 0.03))
    away = (P - cams).mean(0)
    away = away - (away @ ax0) * ax0
    away /= max(np.linalg.norm(away), 1e-9)
    e1 = np.cross(ax0, [1.0, 0, 0]) if abs(ax0[0]) < 0.9 else np.cross(ax0, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(ax0, e1)

    def unpack(x):
        d = ax0 + x[2] * e1 + x[3] * e2
        d /= np.linalg.norm(d)
        return c + r0 * away + x[0] * e1 + x[1] * e2, d, abs(x[4])

    def res(x):
        q, d, r = unpack(x)
        rel = P - q
        return np.linalg.norm(rel - np.outer(rel @ d, d), axis=1) - r
    try:
        sol = least_squares(res, [0, 0, 0, 0, r0], loss='soft_l1', f_scale=0.0015, max_nfev=60)
    except Exception:
        return None
    q, d, r = unpack(sol.x)
    rr = res(sol.x)
    rms = float(np.sqrt(np.median(rr ** 2)) * 1.4826)
    if not 0.003 <= r <= 0.04 or rms > 0.002:
        return None
    return q, d, float(r), rms


def held_part(arm, prompt, observation_id=None, min_points=40):
    """Geometry of the part held by `arm`, measured while it is in the gripper.

    The holding arm's own wrist camera gives no depth for a held part (it moves with the camera). The head camera and
    the other wrist camera do, once the holding arm has moved a few centimetres sideways in front of them since the
    grasp (carrying the part normally does this). This segments the part (`prompt`) in those cameras and returns its
    measured surface points.

    Returns {'valid', 'n_points', 'points' (world, (N,3)), 'center', 'axis' (unit long direction), 'length_mm',
    'far' / 'near' (ends along the axis; far = farther from the grasp point) each {'xyz', 'local'},
    'center_local', 'axis_local' (gripper frame: tool, jaw, tool x jaw), 'cameras', 'spread_mm', 'fit', 'needs_agent'}.
    For a round elongated part (tube, rod, peg) a cylinder is fitted to the surface points: then 'fit' == 'cylinder',
    'axis' / 'far' / 'near' / 'center' lie on the part's centre line (not on its visible side) and 'radius_mm' is given;
    'far' / 'near' are the ends of the measured stretch along it. Compare far['local'] / axis_local with the values right after the grasp to
    detect a slip; use far['xyz'] and 'axis' as the working tip and direction of a held tube, key, plug or stick.
    """
    t0 = time.time()
    st = _obs.state(observation_id)
    g, R = _ops.state_frame(st['state'][arm])
    pts, used, needs, seen, cam_of = [], [], [], 0, []
    for cam in CAMERAS:
        if cam == f'cam_{arm}_wrist':
            continue
        D = _obs._held_depth(cam, arm, observation_id)
        if D is None:
            continue
        seen += 1
        cal = st['calibration'][cam]
        pg = _project(cal, g)
        if pg is None:
            continue
        best = None
        for mk in segment_part(cam, prompt, max_masks=6, observation_id=observation_id)['masks']:
            m = mk['mask']
            if m.sum() < 40:
                continue
            ys, xs = np.nonzero(m)
            d = float(np.min(np.hypot(xs + 0.5 - pg[0], ys + 0.5 - pg[1])))
            if best is None or d < best[0]:
                best = (d, m)
        if best is None or best[0] > 30:
            continue
        P, _ = _g.backproject(np.where(best[1], D, np.inf), cal['K'], cal['camera_to_world'], best[1] & np.isfinite(D))
        if len(P) >= 15:
            pts.append(P)
            cam_of.append(np.repeat(np.asarray(cal['camera_to_world'], float)[:3, 3][None], len(P), 0))
            used.append({'camera': cam, 'mask_px': int(best[1].sum()), 'points': int(len(P))})
    out = {'valid': False, 'cameras': used, 'needs_agent': needs}
    for u in used:
        u['coverage'] = round(u['points'] / max(1, u['mask_px']), 2)
    if used and max(u['coverage'] for u in used) < 0.4:
        needs.append('less than 40 % of the part outline has depth: centre, ends and axis describe only the measured '
                     'patch; move the holding arm a few centimetres sideways and measure again before relying on them')
    if seen == 0:
        needs.append('no held-part depth in this observation: the arm must hold something and have moved a few '
                     'centimetres sideways in front of the head or the other wrist camera since the grasp')
    P = np.concatenate(pts) if pts else np.zeros((0, 3))
    if len(P) >= min_points:
        c = np.median(P, 0)
        CO = np.concatenate(cam_of)
        keep_ = np.linalg.norm(P - c, axis=1) < np.percentile(np.linalg.norm(P - c, axis=1), 97) + 1e-9
        P, CO = P[keep_], CO[keep_]
        c = P.mean(0)
        w, v = np.linalg.eigh(np.cov((P - c).T))
        ax = v[:, 2]
        s_ = (P - c) @ ax
        lo, hi = np.percentile(s_, 2), np.percentile(s_, 98)
        e0 = c + lo * ax + np.median((P - c - np.outer(s_, ax))[s_ <= np.percentile(s_, 8)], 0)
        e1 = c + hi * ax + np.median((P - c - np.outer(s_, ax))[s_ >= np.percentile(s_, 92)], 0)
        far, near = (e0, e1) if np.linalg.norm(e0 - g) > np.linalg.norm(e1 - g) else (e1, e0)
        ax = (far - near) / max(np.linalg.norm(far - near), 1e-9)
        cyl = _fit_cylinder(P, CO)
        if cyl is not None:      # surface points lie on one side of the part: use the fitted axis line instead
            q_, d_, r_, rms_ = cyl
            t_ = (P - q_) @ d_
            e0, e1 = q_ + np.percentile(t_, 2) * d_, q_ + np.percentile(t_, 98) * d_
            far, near = (e0, e1) if np.linalg.norm(e0 - g) > np.linalg.norm(e1 - g) else (e1, e0)
            ax = (far - near) / max(np.linalg.norm(far - near), 1e-9)
            c = (far + near) / 2
            out.update(fit='cylinder', radius_mm=r_ * 1000, fit_residual_mm=rms_ * 1000)
        else:
            out.update(fit='points')
            needs.append('no cylinder fit: centre, ends and axis are those of the visible surface patch (offset toward the camera by up to the part radius)')
        loc = lambda X: (R.T @ (np.asarray(X) - g)).round(5).tolist()
        out.update(valid=True, n_points=int(len(P)), points=P, center=c.round(5).tolist(), axis=ax.round(4).tolist(),
                   length_mm=float(np.linalg.norm(far - near) * 1000), spread_mm=float(2000 * np.sqrt(max(w[1], 0))),
                   far={'xyz': far.round(5).tolist(), 'local': loc(far)}, near={'xyz': near.round(5).tolist(), 'local': loc(near)},
                   center_local=loc(c), axis_local=(R.T @ ax).round(4).tolist())
    elif seen:
        needs.append(f'only {len(P)} measured points on the held part: it was not found next to the gripper, or the gripper '
                     'has not moved enough sideways in front of the cameras since the grasp')
    _log('held_part', {'arm': arm, 'prompt': prompt}, {k: v for k, v in out.items() if k != 'points'}, t0)
    return out


# ----------------------------------------------------------------------------- looking with a wrist camera; coarse table positions
def look_at(arm, point, distance_mm=150.0, tool_axis=(0, 0, -1), jaw_axis=None, observation_id=None):
    """Target that points `arm`'s WRIST CAMERA (not the gripper) at a world point from distance_mm.

    The wrist camera sits beside the gripper and looks about 30 degrees off the tool axis, so a pose 'above the part'
    usually does not have the part in the wrist image. This keeps the gripper orientation you give (tool_axis,
    jaw_axis; jaw_axis=None picks the yaw that keeps the hand closest to where it is now) and solves the position so
    that the camera's optical axis passes through `point`.
    Use: view = task.look_at(arm, p); plan groups [task.side_view(arm, view)] then [view]; then measure with the
    wrist camera (point_3d / region_points / measure_parts / measure_openings with cameras=[that wrist camera]).
    Returns a single-arm action dict.
    """
    t0 = time.time()
    st = _obs.state(observation_id)
    g, R = _ops.state_frame(st['state'][arm])
    Tc = np.asarray(st['calibration'][f'cam_{arm}_wrist']['camera_to_world'], float)
    c_loc, a_loc = R.T @ (Tc[:3, 3] - g), R.T @ (-Tc[:3, 2])      # camera centre and optical axis in the gripper frame
    def solve(jaw):
        Rt = _ops.frame(tool_axis, jaw)
        cam = np.asarray(point, float) - float(distance_mm) / 1000.0 * (Rt @ a_loc)
        return cam - Rt @ c_loc, Rt
    if jaw_axis is None:      # the camera is off to one side of the gripper: pick the yaw that needs the least reach
        tool = _ops.unit(tool_axis)
        e1 = _ops.unit(np.cross(tool, [0, 0, 1.0]) if abs(tool[2]) < 0.9 else np.cross(tool, [0, 1.0, 0]))
        e2 = np.cross(tool, e1)
        cands = [solve(np.cos(a_) * e1 + np.sin(a_) * e2) for a_ in np.radians(np.arange(0, 360, 30))]
        ref, Rt = min(cands, key=lambda c_: np.linalg.norm((c_[0] - g)[:2]))
    else:
        ref, Rt = solve(jaw_axis)
    out = _ops.target_dict(ref, Rt)
    out = {k: (np.round(v, 5).tolist() if v is not None else None) for k, v in out.items()}
    _log('look_at', {'arm': arm, 'point': np.round(point, 4).tolist(), 'distance_mm': distance_mm}, out, t0)
    return out


def locate_on_table(prompt, count=1, height_mm=None, plane_z=None, camera='cam_head', observation_id=None, threshold=None):
    """Coarse position of parts RESTING on the table (or on a known plane) from one camera, without depth.

    The head camera has no depth. For a part lying on a plane its position still follows from its outline: the ray
    through the outline centre is intersected with the plane raised by half the part's height. height_mm: the part's
    height above the plane if you know it; default = its narrow outline width (right for a lying tube, rod, key or
    any part about as high as it is wide). plane_z: the supporting plane (default the table).
    Returns {'parts': [{'center' (xyz), 'axis' (unit, long direction in the plane), 'length_mm', 'width_mm',
    'height_assumed_mm', 'sigma_mm', 'mask_px', 'touches_border'}], 'needs_agent'}; good to about sigma_mm
    (typically 3-6 mm from the head camera). Use it to choose where to look with a wrist camera (look_at), not for
    final alignment.
    """
    t0 = time.time()
    st = _obs.state(observation_id)
    cal = st['calibration'][camera]
    z0 = _g.TABLE_Z if plane_z is None else float(plane_z)
    kw = {} if threshold is None else {'threshold': threshold}
    seg = segment_part(camera, prompt, max_masks=max(4, 2 * int(count)), observation_id=observation_id, **kw)
    K, T = np.asarray(cal['K'], float), np.asarray(cal['camera_to_world'], float)
    C = T[:3, 3]

    def hit(uv, z):
        d = (np.c_[(uv[:, 0] - K[0, 2]) / K[0, 0], -(uv[:, 1] - K[1, 2]) / K[1, 1], -np.ones(len(uv))]) @ T[:3, :3].T
        return C + ((z - C[2]) / d[:, 2])[:, None] * d
    parts, needs = [], list(seg.get('needs_agent') or [])
    for mk in seg['masks']:
        m = mk['mask']
        if m.sum() < 40 or len(parts) >= int(count):
            continue
        ys, xs = np.nonzero(m)
        uv = np.c_[xs + 0.5, ys + 0.5]
        h = None if height_mm is None else float(height_mm) / 1000.0
        for _ in range(3 if h is None else 1):
            P = hit(uv, z0 + (h or 0.0) / 2)
            c2 = P[:, :2].mean(0)
            w, v = np.linalg.eigh(np.cov((P[:, :2] - c2).T))
            minor = (P[:, :2] - c2) @ v[:, 0]
            width = float(np.percentile(minor, 97) - np.percentile(minor, 3))
            if height_mm is None:
                # seen obliquely, a part's outline across its axis spans its width plus its height's shadow
                h = min(width, 0.08)
        major = (P[:, :2] - c2) @ v[:, 1]
        centre = hit(uv.mean(0)[None], z0 + h / 2)[0]
        mm_px = float(np.linalg.norm(centre - C) / K[0, 0] * 1000)
        parts.append({'center': centre.round(5).tolist(), 'axis': np.r_[v[:, 1], 0.0].round(4).tolist(),
                      'length_mm': float((np.percentile(major, 99) - np.percentile(major, 1)) * 1000), 'width_mm': width * 1000,
                      'height_assumed_mm': h * 1000, 'sigma_mm': round(1.5 * mm_px + (0.0 if height_mm is not None else 0.25 * h * 1000), 1),
                      'mask_px': int(m.sum()), 'touches_border': bool(mk.get('touches_border')), 'score': mk.get('score')})
    if not parts:
        needs.append(f'{prompt}: not found in {camera}')
    out = {'parts': parts, 'needs_agent': needs}
    _log('locate_on_table', {'prompt': prompt, 'camera': camera, 'count': count, 'height_mm': height_mm}, out, t0)
    return out


# ----------------------------------------------------------------------------- held part axis from outlines (no depth, no motion)
def _outline_view(arm, cam, prompt, observation_id):
    """Outline of the part held by `arm` in one camera of one observation: the plane through the camera centre and
    the part's image centre line, and the rays to the outline ends, all in that observation's GRIPPER frame (a held
    part does not move in that frame, so views from different observations of one hold can be combined)."""
    st = _obs.state(observation_id)
    g, R = _ops.state_frame(st['state'][arm])
    cal = st['calibration'][cam]
    own = cam == f'cam_{arm}_wrist'
    pg = _project(cal, g)
    if not own and pg is None:
        return None
    best = None
    tries = [dict()]
    if not own:      # a small held part next to the gripper: also look in an enlarged window around the hand
        H0, W0 = _obs.image(cam, observation_id).shape[:2]
        bx = [int(max(0, pg[0] - 110)), int(max(0, pg[1] - 110)), int(min(W0, pg[0] + 110)), int(min(H0, pg[1] + 110))]
        if bx[2] - bx[0] > 40 and bx[3] - bx[1] > 40:
            tries.append(dict(box_hint=bx, mode='crop'))
    for kw in tries:
        try:
            masks = segment_part(cam, prompt, max_masks=6, observation_id=observation_id, **kw)['masks']
        except Exception:
            masks = []
        for mk in masks:
            m = mk['mask']
            if m.sum() < 60:
                continue
            ys, xs = np.nonzero(m)
            d = 0.0 if own else float(np.min(np.hypot(xs + 0.5 - pg[0], ys + 0.5 - pg[1])))
            key = (-m.sum(),) if own else (d,)
            if best is None or key < best[0]:
                best = (key, m, d)
        if best is not None and (own or best[2] <= 30):
            break
    if best is None or (not own and best[2] > 30):
        return None
    ys, xs = np.nonzero(best[1])
    P = np.c_[xs, ys].astype(float) + 0.5
    c = P.mean(0)
    w, v = np.linalg.eigh(np.cov((P - c).T))
    if w[1] < 4.0 * w[0]:
        return None                                # not elongated in this view (seen end-on or mostly hidden)
    u = v[:, 1]
    s_ = (P - c) @ u
    C, r0 = _pixel_ray(cal, c)
    _, r1 = _pixel_ray(cal, c + 40.0 * u)
    n = np.cross(r0, r1)
    n /= np.linalg.norm(n)
    H_, W_ = best[1].shape
    ends = []
    for q in (np.percentile(s_, 1), np.percentile(s_, 99)):
        e = c + q * u
        ends.append((R.T @ _pixel_ray(cal, e)[1], bool(3 < e[0] < W_ - 3 and 3 < e[1] < H_ - 3)))
    return {'cam': cam, 'own': own, 'C': R.T @ (C - g), 'n': R.T @ n, 'ends': ends, 'px': int(best[1].sum()),
            'elong': float(np.sqrt(w[1] / max(w[0], 1e-9))), 'obs': st.get('observation_id')}


def held_axis(arm, prompt, observation_id=None, cameras=CAMERAS, min_plane_angle_deg=40.0, history=0):
    """Centre line and ends of a straight, elongated part held by `arm` (tube, rod, key, peg, stick), from its OUTLINE
    in the cameras. No depth and no extra motion.

    In each camera the part's outline gives the image line of its centre line; that line and the camera centre span a
    plane; planes seen from different sides meet in the 3-D centre line. A held part does not move in the gripper
    frame, so besides the cameras of this observation the head and other-wrist outlines of up to `history` earlier
    observations of the same hold are used (the arm has turned or travelled in between, which gives the head camera
    other sides of the part). `history=0` uses this observation only.
    Returns {'valid', 'point' (on the line), 'axis' (unit, from 'high' to 'low' end), 'low' / 'high' {'xyz', 'local'}
    (lower / higher end in world z; 'local' = gripper frame), 'length_mm', 'tilt_from_vertical_deg',
    'plane_angle_deg' (conditioning: larger is better), 'residual_mm' (disagreement between the views), 'views'
    (how many outlines were used, and from which observations), 'cameras', 'needs_agent'}. 'valid' needs views from
    different enough sides (plane angle >= min_plane_angle_deg). The ends are less exact than the line (hidden
    outline, tapered tip): use the line for alignment and your own look at the images for the tip.
    Use it for the working tip and direction of a held part before and during an insertion, and compare
    'low'['local'] between observations to detect a slip in the fingers.
    """
    t0 = time.time()
    _, m = _obs.manifest(observation_id)
    oid = m['observation_id']
    st = _obs.state(observation_id)
    g, R = _ops.state_frame(st['state'][arm])
    needs = []
    views = [v_ for v_ in (_outline_view(arm, cam, prompt, observation_id) for cam in cameras) if v_ is not None]
    for v_ in views:
        v_['now'] = True
    used_obs = [oid]
    if history:
        cmd = st['state'][arm].get('commanded_gap_mm')
        poses = [(g, R)]
        k, tried = int(oid[4:]) - 1, 0
        while k >= 0 and tried < 3 * history and len(used_obs) <= history:
            pid = f'obs_{k:05d}'
            k -= 1
            tried += 1
            try:
                ps = _obs.state(pid)
            except Exception:
                break
            a_ = ps['state'][arm]
            if not (a_.get('held_width_estimate_mm') or 0) > 0 or a_.get('commanded_gap_mm') != cmd:
                break                                   # before the grasp (or the gripper was reopened): another hold
            pg_, pR = _ops.state_frame(a_)
            if any(np.linalg.norm(pg_ - q[0]) < 0.01 and _ops.rotation_deg(pR, q[1]) < 3.0 for q in poses):
                continue                                # the hand has not moved: the same views again
            poses.append((pg_, pR))
            got = False
            for cam in cameras:
                if cam == f'cam_{arm}_wrist':
                    continue                            # fixed to the gripper: always the same plane
                try:
                    v_ = _outline_view(arm, cam, prompt, pid)
                except Exception:
                    v_ = None
                if v_ is not None:
                    v_['now'], v_['obs'] = False, pid
                    views.append(v_)
                    got = True
            if got:
                used_obs.append(pid)
    out = {'valid': False, 'cameras': sorted({v_['cam'] for v_ in views}), 'needs_agent': needs,
           'views': {'n': len(views), 'observations': used_obs}}
    if len(views) < 2:
        needs.append('the held part was found as an elongated outline in fewer than two views; try another wording, or '
                     'turn the hand so that the head camera sees the part from the side')
        _log('held_axis', {'arm': arm, 'prompt': prompt}, out, t0)
        return out

    def fit(vs):
        N = np.array([v_['n'] for v_ in vs])
        d = np.linalg.svd(N)[2][-1]
        d /= np.linalg.norm(d)
        A = np.vstack([N, d[None]])
        b = np.r_[[v_['n'] @ v_['C'] for v_ in vs], 0.0]
        X0 = np.linalg.lstsq(A, b, rcond=None)[0]
        return N, d, X0, np.abs(N @ X0 - b[:-1]) * 1000, np.degrees(np.arcsin(np.clip(np.abs(N @ d), 0, 1)))
    N, d, X0, res_mm, res_deg = fit(views)
    while len(views) > 3:      # drop the view that disagrees most (a wrong mask), never one of the current observation's
        bad = [(max(res_deg[i] / 4.0, res_mm[i] / 4.0), i) for i, v_ in enumerate(views) if not v_.get('now')]
        if not bad or max(bad)[0] <= 1.0:
            break
        views.pop(max(bad)[1])
        N, d, X0, res_mm, res_deg = fit(views)
    ang = max(float(np.degrees(np.arcsin(min(1.0, np.linalg.norm(np.cross(N[i], N[j]))))))
              for i in range(len(N)) for j in range(i + 1, len(N)))
    resid = float(res_mm.max()) if len(views) > 2 else None
    lo_t, hi_t = [], []
    for v_ in views:
        ts = []
        for r, inside in v_['ends']:
            if not inside or abs(float(r @ d)) > 0.87:      # looking almost along the part: its end is not located
                continue
            w0 = X0 - v_['C']
            a_, b_, c_ = d @ d, d @ r, r @ r
            den = a_ * c_ - b_ * b_
            if abs(den) < 1e-9:
                continue
            ts.append(float((b_ * (r @ w0) - c_ * (d @ w0)) / den))
        if len(ts) == 2:
            lo_t.append(min(ts)); hi_t.append(max(ts))
    world = lambda Xg: g + R @ np.asarray(Xg)
    out['views'] = {'n': len(views), 'observations': sorted({v_.get('obs') or oid for v_ in views})}
    if ang < min_plane_angle_deg:
        needs.append(f'the views see the part from nearly the same side (plane angle {ang:.0f} deg): the line is uncertain '
                     'along the viewing direction')
    if not lo_t:
        needs.append('the ends of the outline leave the images: only the line is known')
        out.update(point=world(X0).round(5).tolist(), axis=(R @ d).round(4).tolist(), plane_angle_deg=ang, residual_mm=resid)
        _log('held_axis', {'arm': arm, 'prompt': prompt}, out, t0)
        return out
    # the far ends: the longest extent any view shows is the least hidden one
    e0, e1 = world(X0 + min(lo_t) * d), world(X0 + max(hi_t) * d)
    low, high = (e0, e1) if e0[2] < e1[2] else (e1, e0)
    ax = (low - high) / max(np.linalg.norm(low - high), 1e-9)
    loc = lambda X: (R.T @ (np.asarray(X) - g)).round(5).tolist()
    out.update(valid=bool(ang >= min_plane_angle_deg), point=world(X0).round(5).tolist(), axis=ax.round(4).tolist(),
               low={'xyz': low.round(5).tolist(), 'local': loc(low)}, high={'xyz': high.round(5).tolist(), 'local': loc(high)},
               length_mm=float(np.linalg.norm(low - high) * 1000),
               tilt_from_vertical_deg=float(np.degrees(np.arccos(min(1.0, abs(ax[2]))))),
               plane_angle_deg=ang, residual_mm=resid, axis_local=(R.T @ ax).round(4).tolist())
    _log('held_axis', {'arm': arm, 'prompt': prompt}, out, t0)
    return out



def depth_status(observation_id=None):
    """Which cameras have depth in this observation, for how much of the image, and where it comes from. Instant.
    Returns {camera: {'has_depth', 'known_fraction', 'source'}} plus 'held' {camera: known pixels} for a held part.
    A wrist camera measures by itself whenever it has moved a few centimetres (not straight along its viewing
    direction) since it last saw the scene. The head camera never moves: its depth is what the wrist cameras
    measured earlier and is still there ('remembered'), so it grows as the hands move over the table."""
    out = {}
    _, m = _obs.manifest(observation_id)
    src = _obs.state(observation_id).get('depth_sources') or {}
    for cam in CAMERAS:
        if _obs._has_tool_depth(cam, observation_id):
            D = _obs._tool_depth(cam, observation_id)
            out[cam] = {'has_depth': True, 'known_fraction': round(float(np.isfinite(D).mean()), 2),
                        'source': (src.get(cam) or {}).get('source', 'measured')}
        else:
            out[cam] = {'has_depth': False, 'known_fraction': 0.0}
    out['held'] = {k.replace('_depth', ''): int(np.isfinite(_obs._held_depth(k.split('_held_')[0], k.split('_held_')[1].replace('_depth', ''), observation_id)).sum())
                   for k in m['files'] if '_held_' in k}
    return out


def _colour_region(rgb, seed_px, chroma=0.045, lo=0.6, hi=1.7, not_scene=None):
    """Connected region of the image that has the colour of the pixel `seed_px` (shading may differ: chromaticity close,
    brightness within a factor). Returns a bool mask or None."""
    from scipy import ndimage as _nd
    a = rgb[..., :3].astype(np.float32)
    img = _nd.uniform_filter(a, size=(3, 3, 1))
    H, W = img.shape[:2]
    u, v = int(round(seed_px[0])), int(round(seed_px[1]))
    if not (0 <= u < W and 0 <= v < H):
        return None
    c = np.median(img[max(0, v - 2):v + 3, max(0, u - 2):u + 3].reshape(-1, 3), 0)
    s1, s0 = img.sum(-1) + 30.0, float(c.sum() + 30.0)
    ratio = s1 / s0
    cand = (np.abs(img / s1[..., None] - c / s0).max(-1) < chroma) & (ratio > lo) & (ratio < hi)
    if not_scene is not None:      # pixels with a measured scene depth are not the held part
        cand &= ~not_scene
        cand[max(0, v - 2):v + 3, max(0, u - 2):u + 3] = True
    lab, _n = _nd.label(cand)
    if lab[v, u] == 0:
        return None
    return _nd.binary_fill_holes(lab == lab[v, u])


def held_outline(arm, prompt=None, observation_id=None, seed_px=None):
    """Outline of the part in `arm`'s gripper as that arm's OWN wrist camera sees it. No depth, no motion.

    Give `seed_px=[u, v]`, a pixel you pick well inside the part in the arm's own wrist image: the outline is the
    connected region of that colour (works for a key, a coin, a plug where a text prompt finds nothing); or a `prompt`.
    The own wrist camera is fixed to the gripper, so a part that sits still in the fingers keeps exactly the same
    outline in this image whatever the arm does; any change is the part moving in the hand. Once the arm has moved a
    few centimetres after the grasp a matt part can also be found by exactly that, without a prompt (what stays fixed
    in the image; used when `prompt` is missing or finds nothing; 'approximate': True). The part is large in this
    image (about 0.2-0.3 mm per pixel at the fingers). Returns {'valid', 'camera', 'centroid_px', 'tip_px' (outline end
    farther from the fingers), 'near_px', 'axis_deg' (direction of the outline in the image, 0-180), 'length_px',
    'width_px', 'area_px', 'mm_per_px' (at the distance of the grasp point), 'fingers_dir_px' (image direction of the
    tool axis), 'touches_border', 'observation_id'}. Keep it after the grasp and give it to held_shift later."""
    t0 = time.time()
    _, m = _obs.manifest(observation_id)
    st = _obs.state(observation_id)
    cam = f'cam_{arm}_wrist'
    cal = st['calibration'][cam]
    g, R = _ops.state_frame(st['state'][arm])
    K, T = np.asarray(cal['K'], float), np.asarray(cal['camera_to_world'], float)
    dist = float(-(np.linalg.inv(T) @ np.r_[g, 1.0])[2])
    pg = _project(cal, g)
    p2 = _project(cal, g + 0.03 * np.asarray(st['state'][arm]['tool_axis'], float))
    out = {'valid': False, 'camera': cam, 'observation_id': m['observation_id'], 'needs_agent': []}
    fixed = None
    try:
        fixed = _obs._held_mask(cam, observation_id)
    except Exception:  # noqa: BLE001
        fixed = None
    masks = []
    if seed_px is not None:      # the agent points at the part in the wrist image: grow the region of that colour
        scene = np.isfinite(_obs._tool_depth(cam, observation_id)) if _obs._has_tool_depth(cam, observation_id) else None
        reg = _colour_region(_obs.image(cam, observation_id), seed_px, not_scene=scene)
        if reg is None or reg.sum() < 80:
            out['needs_agent'].append(f'no region of one colour around seed_px {list(seed_px)} in {cam}: pick a pixel well inside the part')
        elif reg.mean() > 0.4:
            out['needs_agent'].append('the region grown from seed_px runs into the background (same colour): pick another spot or use a prompt')
        else:
            masks = [{'mask': reg}]
            out['source'] = 'colour region grown from seed_px'
            out['seed_px'] = [float(seed_px[0]), float(seed_px[1])]
    if not masks and prompt:
        try:
            masks = [mk for mk in segment_part(cam, prompt, max_masks=6, observation_id=observation_id)['masks'] if mk['mask'].sum() >= 80]
            if pg is not None:
                masks = [mk for mk in masks if np.min(np.hypot(np.nonzero(mk['mask'])[1] + 0.5 - pg[0], np.nonzero(mk['mask'])[0] + 0.5 - pg[1])) <= 60]
            out['source'] = 'segmentation by prompt'
        except Exception as exc:  # noqa: BLE001
            out['needs_agent'].append('segmentation failed: ' + repr(exc)[:80])
    if not masks and fixed is not None and fixed.sum() >= 80:
        # fallback without wording: what stayed fixed in this camera's image while the arm moved (matt parts only;
        # a glossy part changes its shading and is found only in patches)
        masks = [{'mask': fixed}]
        out['source'] = 'fixed in the wrist image during the hold'
        out['approximate'] = True
    best = None
    for mk in masks:
        mask = mk['mask']
        if mask.sum() < 80:
            continue
        ys, xs = np.nonzero(mask)
        d = float(np.min(np.hypot(xs + 0.5 - pg[0], ys + 0.5 - pg[1]))) if pg is not None else 0.0
        if 'score' not in mk:
            d = 0.0
        key = (d > 60, -int(mask.sum()))
        if best is None or key < best[0]:
            best = (key, mask, d)
    if best is None or best[0][0]:
        out['needs_agent'].append(f'the held part was not found at the fingers in {cam}: no fixed region yet (the arm must move a few cm after the grasp)' + (f' and "{prompt}" was not segmented: try the wording that fits the close-up' if prompt else '; give a prompt'))
        _log('held_outline', {'arm': arm, 'prompt': prompt}, out, t0)
        return out
    ys, xs = np.nonzero(best[1])
    P = np.c_[xs, ys].astype(float) + 0.5
    c = P.mean(0)
    w, v = np.linalg.eigh(np.cov((P - c).T))
    u = v[:, 1]
    s_ = (P - c) @ u
    lo, hi = c + np.percentile(s_, 1) * u, c + np.percentile(s_, 99) * u
    ref = pg if pg is not None else np.array([K[0, 2], K[1, 2] * 2])
    tip, near = (lo, hi) if np.linalg.norm(lo - ref) > np.linalg.norm(hi - ref) else (hi, lo)
    fd = None
    if pg is not None and p2 is not None and np.linalg.norm(p2 - pg) > 1e-6:
        fd = ((p2 - pg) / np.linalg.norm(p2 - pg)).round(4).tolist()
    out.update(valid=True, centroid_px=c.round(1).tolist(), tip_px=tip.round(1).tolist(), near_px=near.round(1).tolist(),
               axis_deg=float(np.degrees(np.arctan2(u[1], u[0])) % 180.0), length_px=float(np.ptp(np.percentile(s_, [1, 99]))),
               width_px=float(4.0 * np.sqrt(max(w[0], 0.0))), area_px=int(best[1].sum()),
               mm_per_px=float(dist / K[0, 0] * 1000) if dist > 0.02 else None, fingers_dir_px=fd,
               touches_border=bool(_g.touches_border(best[1])), prompt=prompt)
    _log('held_outline', {'arm': arm, 'prompt': prompt}, out, t0)
    return out


def held_shift(arm, prompt, reference, observation_id=None, max_shift_mm=3.0, max_turn_deg=5.0, seed_px=None):
    """Has the part moved in `arm`'s fingers since `reference` (a held_outline result from an earlier observation of
    the same hold)? Compares the outlines in the arm's own wrist camera: no depth, no motion needed.

    Returns {'held' (False: the part is gone from the fingers; None: cannot tell), 'moved' (True / False),
    'shift_mm' (of the outline centre), 'along_fingers_mm' (+ = toward the fingertips: slipping out) and
    'across_mm', 'tip_shift_mm', 'turn_deg', 'area_ratio'}. Millimetres assume the part is at the distance of the
    grasp point (true for what is between the fingers; the far tip of a long part can be nearer or farther)."""
    t0 = time.time()
    seed = seed_px
    if seed is None and (reference or {}).get('seed_px') is not None and reference.get('valid'):
        seed = reference['centroid_px']      # the same spot of the image as before; the camera is fixed to the gripper
    now = held_outline(arm, prompt, observation_id, seed_px=seed)
    if not now['valid'] and seed is not None and seed_px is None:
        now = held_outline(arm, prompt, observation_id)
    out = {'held': None, 'moved': None, 'now': {k: now.get(k) for k in ('centroid_px', 'tip_px', 'axis_deg', 'area_px', 'observation_id')}}
    if not (reference or {}).get('valid'):
        out['unknowns'] = ['no valid reference outline: call held_outline right after the grasp and keep the result']
    elif not now['valid']:
        out.update(held=False if not now['needs_agent'] or 'not found' in now['needs_agent'][0] else None,
                   reason='the part is no longer seen at the fingers in the own wrist camera (check the image: lost, or hidden)')
    else:
        mm = now.get('mm_per_px') or reference.get('mm_per_px') or 0.3
        dc = np.subtract(now['centroid_px'], reference['centroid_px']) * mm
        dt = np.subtract(now['tip_px'], reference['tip_px']) * mm
        turn = abs(now['axis_deg'] - reference['axis_deg']) % 180.0
        turn = min(turn, 180.0 - turn)
        ratio = now['area_px'] / max(1, reference['area_px'])
        fd = now.get('fingers_dir_px') or reference.get('fingers_dir_px')
        along = float(dc @ np.asarray(fd)) if fd else None
        across = float(dc @ np.array([-fd[1], fd[0]])) if fd else None
        shift = float(np.linalg.norm(dc))
        elong = reference['length_px'] > 2.0 * max(reference['width_px'], 1.0)
        moved = shift > max_shift_mm or (elong and turn > max_turn_deg) or ratio < 0.5 or ratio > 2.0
        if now.get('approximate') or reference.get('approximate'):      # outlines without a prompt are rough
            moved = True if shift > 3 * max_shift_mm else None
            out['note'] = 'outline found without a prompt (rough): only a large shift is reported as moved'
        out.update(held=bool(ratio >= 0.3) if not (now.get('approximate') or reference.get('approximate')) else True, moved=moved, shift_mm=shift, along_fingers_mm=along, across_mm=across,
                   tip_shift_mm=float(np.linalg.norm(dt)), turn_deg=float(turn) if elong else None, area_ratio=float(ratio),
                   reason=(f'outline centre moved {shift:.1f} mm' + (f', turned {turn:.1f} deg' if elong else '') +
                           f', area x{ratio:.2f} since {reference.get("observation_id")}'))
    _log('held_shift', {'arm': arm, 'prompt': prompt}, out, t0)
    return out
