"""Fixed-layer flow (interface doc 5-7): task.measure_work_relation, task.propose_work_target, the shared stage methods
and the agent-option rules.

measure_work_relation(relation, parts, work_end=None, target=None, stage=None, arm=None) -> RelationResult (dict)
propose_work_target(stage, parts, relations=None, arm=None, options=None) -> TargetProposal (dict with .as_group()
    and .as_plan())

Everything is pure geometry on the current observation; nothing is submitted. Results are plain JSON-able dicts.
No task-specific methods or constants are loaded.
"""
import copy
import json
import re
import time
from pathlib import Path

import numpy as np

import observation_io as _obs
import task_geom as _g
import task_ops as _ops

ARMS = ('left', 'right')
# Arm bases fitted from sparse's URDF kinematics at the home pose.
ARM_BASE = {'left': np.array([-0.3, -0.45, 0.765]), 'right': np.array([0.3, -0.45, 0.765])}
_HELD = {}       # arm -> last valid held relation: features of the held part in the gripper frame
WRIST_ROLL_REGRASP_DEG = 150.0  # rotate_about_axis: beyond this wrist roll from home, plan a regrasp

# Fixed-layer defaults of every stage parameter: value and the range an agent may choose (doc 6.5).
# Tolerances may only be tightened: their allowed upper bound is the default.
METHOD_DEFAULTS = {
    'grasp_two_faces': {'approach': {'value': 'top', 'allowed': ['top', 'side', 'any']},
                        'margin_mm': {'value': 12.0, 'allowed': [6, 25]}, 'min_overlap_mm': {'value': 6.0, 'allowed': [3, 14]},
                        'support_clear_mm': {'value': 3.0, 'allowed': [2, 10]}, 'pregrasp_mm': {'value': 60.0, 'allowed': [30, 120]},
                        'side_height_frac': {'value': 0.5, 'allowed': [0.2, 0.8]}, 'n_candidates': {'value': 5, 'allowed': [1, 10]}},
    'grasp_thin_from_top': {'margin_mm': {'value': 12.0, 'allowed': [6, 25]}, 'support_clear_mm': {'value': 3.0, 'allowed': [2, 10]},
                            'pregrasp_mm': {'value': 60.0, 'allowed': [30, 120]}, 'n_candidates': {'value': 5, 'allowed': [1, 10]}},
    'lift_test': {'lift_mm': {'value': 15.0, 'allowed': [8, 25]}, 'speed_mps': {'value': 0.05, 'allowed': [0.02, 0.15]},
                  'tolerance': {'max_shift_mm': {'value': 3.0, 'allowed': [1, 3]}, 'max_tilt_deg': {'value': 5.0, 'allowed': [2, 5]}}},
    'align_above': {'standoff_mm': {'value': 25.0, 'allowed': [10, 60]}, 'spin_deg': {'value': 0.0, 'allowed': [-90, 90]},
                    'tolerance': {'lateral_mm': {'value': 2.0, 'allowed': [0.5, 2.0]}, 'axis_deg': {'value': 8.0, 'allowed': [2, 8]}}},
    'guarded_insert_step': {'step_mm': {'value': 8.0, 'allowed': [2, 15]}, 'depth_mm': {'value': 0.0, 'allowed': [0, 40]},
                            'stop_margin_mm': {'value': 2.0, 'allowed': [0, 5]},
                            'tolerance': {'lateral_mm': {'value': 2.0, 'allowed': [0.5, 2.0]}}},
    'place_on_support': {'clearance_mm': {'value': 3.0, 'allowed': [0, 15]}},
    'rotate_about_axis': {'angle_deg': {'value': 30.0, 'allowed': [-180, 180]}, 'max_step_deg': {'value': 45.0, 'allowed': [10, 90]}},
}
CLEARANCE_DEFAULTS = {'clearance_margin_mm': 3.0, 'max_replacements': 4}


def _api():
    import task_api
    return task_api


def _now_ms(t0):
    return round((time.time() - t0) * 1000, 1)


def _val(x):
    return x['value'] if isinstance(x, dict) and 'value' in x else x


def load_spec(task=None):
    """No task-specific spec is used: always empty."""
    return {}


def resolve_params(method, stage_spec, options):
    """Doc 6.5: spec values override fixed defaults; agent options apply only inside a declared allowed range.
    Out-of-range or undeclared options are rejected (never clipped); tolerances only tighten."""
    decl = copy.deepcopy(METHOD_DEFAULTS.get(method, {}))

    def merge(dst, src):
        for k, v in (src or {}).items():
            if k in ('method', 'part', 'relation', 'parts', 'keep_visible', 'align', 'held_by', 'receiver_lift_test_first', 'exit'):
                continue
            if isinstance(v, dict) and 'value' not in v and isinstance(dst.get(k), dict) and 'value' not in dst.get(k, {}):
                merge(dst.setdefault(k, {}), v)
            else:
                dst[k] = v if isinstance(v, dict) else {'value': v}
    merge(decl, stage_spec)
    applied, rejected = {}, []

    def flat(d, prefix=''):
        for k, v in d.items():
            if isinstance(v, dict) and 'value' not in v:
                yield from flat(v, f'{prefix}{k}.')
            else:
                yield f'{prefix}{k}', v
    table = dict(flat(decl))
    for k, v in (options or {}).items():
        key = k if k in table else (f'tolerance.{k}' if f'tolerance.{k}' in table else None)
        if key is None:
            rejected.append({'key': k, 'value': v, 'reason': 'not a declared parameter of this stage'}); continue
        d = table[key]
        allowed = d.get('allowed')
        if allowed is None:
            rejected.append({'key': k, 'value': v, 'reason': 'fixed by the task spec (no allowed range)'}); continue
        ok = (v in allowed) if allowed and isinstance(allowed[0], str) else \
            (isinstance(v, (int, float)) and allowed[0] <= v <= allowed[1])
        if key.startswith('tolerance.') and isinstance(v, (int, float)) and v > _val(d):
            ok = False
        if not ok:
            rejected.append({'key': k, 'value': v, 'allowed': allowed, 'reason': 'out of allowed range'
                             + (' (tolerances may only be tightened)' if key.startswith('tolerance.') else '')}); continue
        table[key] = dict(d, value=v)
        applied[key] = v
    params = {k: _val(v) for k, v in table.items()}
    return params, applied, rejected


# ============================================================================= features and work ends
def _parts_dict(parts):
    if parts is None:
        return {}
    return parts.get('parts', parts) if isinstance(parts, dict) else {}


def _one(p):
    return p[0] if isinstance(p, list) and p else p


def part_feature(p, feature='center'):
    """World point (3,) and sigma (m) of a named feature of a PartGeometry, or (None, None)."""
    p = _one(p)
    if not p or not p.get('valid'):
        return None, None
    sig = (p.get('sigma') or {}).get('center_xy_mm', 2.0) / 1000
    c = np.asarray(p['center_xy'], float)
    if feature in ('center', None):
        z = p.get('center_z_est', p['top_z'])
        return np.r_[c, z], sig
    if feature == 'top_point':  # measure_parts puts it where the highest points are (a tube's upper end)
        return (np.asarray(p['top_point'], float) if p.get('top_point') else np.r_[c, p['top_z']]), sig
    if feature == 'bottom_point':  # ... and the lowest points (a tilted tube's tip)
        if p.get('bottom_point'):
            return np.asarray(p['bottom_point'], float), sig
        return np.r_[c, p.get('visible_bottom_z', p.get('support_z', p['top_z']))], sig
    if feature == 'centroid':
        return np.r_[p.get('centroid_xy', c), p.get('center_z_est', p['top_z'])], sig + 0.002
    if feature in ('axis_low_end', 'axis_high_end'):  # ends of the trusted 3-D long axis (a held tube's tip)
        ae = _api().axis_ends(p)
        if ae is None:
            return None, None
        return np.asarray(ae[0] if feature == 'axis_low_end' else ae[1], float), sig
    m = re.fullmatch(r'axis_endpoint:?([01])', str(feature))
    a3 = p.get('axes3d') or {}
    if m and a3.get('reliable_major') and a3.get('major_endpoints'):  # an upright tube: its ends differ in height
        return np.asarray(a3['major_endpoints'][int(m.group(1))], float), sig
    if m and p.get('major_endpoints'):
        return np.r_[p['major_endpoints'][int(m.group(1))], p['top_z']], sig
    if feature in ('opening_center', 'long_axis_center') and p.get('openings'):
        return np.asarray(p['openings'][0]['center'], float), 0.0015
    if feature == 'ring_center' and p.get('ring'):
        return np.asarray(p['ring']['center'], float), p['ring'].get('sigma_m', 0.002)
    return None, None


def part_axis(p, which='major'):
    """Axis of a part. major / long: the 3-D long axis when the part's points are elongated enough to trust it
    (axes3d.reliable_major; an upright tube or a held key), else the horizontal one. major2d / major3d force one.
    normal: the measured plane normal when the points are flat enough (axes3d.reliable_normal), else vertical."""
    p = _one(p)
    if not p or not p.get('valid'):
        return None
    a3 = p.get('axes3d') or {}
    if which == 'major3d':
        return np.asarray(a3['major'], float) if a3.get('major') else None
    if which == 'major2d':
        return np.r_[p['axes']['major'], 0.0]
    if which in ('normal', 'z', 'up'):
        if p.get('ring'):
            return np.asarray(p['ring'].get('normal', [0, 0, 1.0]), float)
        return np.asarray(a3['normal'], float) if a3.get('reliable_normal') else np.array([0, 0, 1.0])
    if which in ('long_axis', 'opening_long') and p.get('openings'):
        return np.asarray(p['openings'][0]['long_axis'], float)
    if which in ('major', 'long', 'plane', 'long_axis'):
        if a3.get('reliable_major'):
            return np.asarray(a3['major'], float)
        return np.r_[p['axes']['major'], 0.0]
    if which in ('minor', 'short'):
        return np.r_[p['axes']['minor'], 0.0]
    return None


def _arm_frame(arm, oid=None):
    return _ops.state_frame(_obs.state(oid)['state'][arm])


def remember_hold(arm, part, oid=None):
    """Store the held part's features in the gripper frame (doc 3.3 measure_held; used when the part is occluded)."""
    g, R = _arm_frame(arm, oid)
    feats = {}
    for f in ('center', 'top_point', 'bottom_point', 'axis_endpoint:0', 'axis_endpoint:1', 'axis_low_end', 'axis_high_end'):
        pt, _ = part_feature(part, f)
        if pt is not None:
            feats[f] = (R.T @ (pt - g)).tolist()
    ax = part_axis(part, 'major')
    _HELD[arm] = {'features_local': feats, 'axis_local': (R.T @ ax).tolist() if ax is not None else None,
                  'observation_id': _obs.manifest(oid)[1]['observation_id'], 'gripper_point': g.tolist()}
    return _HELD[arm]


def resolve_work_end(we, parts, oid=None):
    """Work end -> {'point', 'axis', 'sigma_m', 'source', 'unknowns', 'local'(gripper frame, when held)}. Doc 5.2."""
    we = dict(we or {})
    kind = we.get('type', 'part')
    out = {'unknowns': [], 'type': kind}
    if kind == 'fingers':
        g, R = _arm_frame(we['arm'], oid)
        pt = g + R @ _ops.FRONT_TIP if we.get('feature') == 'fingertip_center' else g
        out.update(point=pt, axis=R[:, 0], sigma_m=0.001, source='state', local=(R.T @ (pt - g)))
        return out
    pd = _parts_dict(parts)
    name = we.get('part')
    p = _one(pd.get(name)) if name else None
    feat = we.get('feature', 'center')
    if kind == 'held_part':
        arm = we['arm']
        g, R = _arm_frame(arm, oid)
        st_arm = _obs.state(oid)['state'][arm]
        holding = (st_arm.get('held_width_estimate_mm') or 0) > 0
        pt, sig = part_feature(p, feat)
        # possession first (otherwise a released object far from an empty hand is turned into a held
        # transform and got carry/place candidates): no hold, or the part far from this hand -> not a held part
        # the part's nearest point to this hand (a tool's head is far from the hand that holds its handle)
        near_d = None
        if pt is not None:
            pp = _g.part_points(p)
            near_d = float(np.min(np.linalg.norm(pp - g, axis=1))) if pp is not None and len(pp) else \
                float(np.linalg.norm(np.asarray(pt) - g)) - 0.2
        if not holding:
            out['unknowns'].append(f'not_held: the {arm} hand holds nothing (held width 0); a released part is not a '
                                   'held part')
            if pt is not None:
                out.update(point=pt, axis=part_axis(p, we.get('axis', 'major')), sigma_m=sig, source='depth (not held)')
            return out
        if near_d is not None and near_d > 0.06:  # fine for a tool end; suspicious for a pinched part
            out['unknowns'].append(f'far_from_hand: nearest point {near_d * 1000:.0f} mm from the {arm} grasp point '
                                   '(expected for a tool end; otherwise check that this part is the one held)')
        if pt is not None:
            remember_hold(arm, p, oid)
            out.update(point=pt, axis=part_axis(p, we.get('axis', 'major')), sigma_m=sig, source='depth',
                       local=R.T @ (pt - g))
            return out
        h = _HELD.get(arm)
        if h and feat in h['features_local']:
            loc = np.asarray(h['features_local'][feat])
            out.update(point=g + R @ loc, axis=(R @ np.asarray(h['axis_local'])) if h.get('axis_local') else None,
                       sigma_m=0.004, source='held_transform', local=loc)
            out['unknowns'].append('slip_unverified')
            return out
        out['unknowns'].append(f'{name}.{feat}: not measured and no held relation recorded (measure it once while visible)')
        return out
    pt, sig = part_feature(p, feat)
    if pt is None:
        out['unknowns'].append(f'{name}.{feat}: not measured')
        return out
    out.update(point=pt, axis=part_axis(p, we.get('axis', 'major')), sigma_m=sig, source='depth')
    return out


def _target_frame(tg, parts):
    pd = _parts_dict(parts)
    p = _one(pd.get(tg.get('part')))
    pt, sig = part_feature(p, tg.get('feature', 'center'))
    if pt is None and 'point' in tg:
        pt, sig = np.asarray(tg['point'], float), tg.get('sigma_m', 0.002)
    if pt is None:
        return None
    z = tg.get('axis', 'normal')
    z = np.asarray(z, float) if isinstance(z, (list, tuple)) else part_axis(p, z)
    z = _ops.unit(z if z is not None else [0, 0, 1.0])
    xa = tg.get('long_axis')
    x = np.asarray(xa, float) if isinstance(xa, (list, tuple)) else (part_axis(p, xa) if xa else None)
    if x is None or abs(_ops.unit(x) @ z) > 0.95:
        x = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = _ops.unit(x - (x @ z) * z)
    return {'origin': pt, 'x': x, 'y': np.cross(z, x), 'z': z, 'sigma_m': sig, 'part': p,
            'defined_by': f"{tg.get('part')}.{tg.get('feature', 'center')}/{tg.get('long_axis')}/{tg.get('axis', 'normal')}"}


# ============================================================================= measure_work_relation (doc 5)
def _m(value, unit, sigma=None, source=None):
    v = value.tolist() if isinstance(value, np.ndarray) else value
    return {'value': v, 'unit': unit, 'sigma': sigma, 'source': source}


def _tri(value, sigma, tol):
    """within_tolerance: True / False / None (None when the uncertainty is larger than the tolerance)."""
    if value is None or tol is None:
        return None
    if sigma is not None and sigma > tol:
        return None
    return bool(abs(value) <= tol)


def measure_work_relation(relation, parts, work_end=None, target=None, stage=None, arm=None, observation_id=None):
    """Relation between a work end and a target in the target's local frame (doc 5).

    relation: a dict {work_end, target, measures}.
      work_end: {type: fingers|held_part|part, arm, part, feature (center|top_point|bottom_point|centroid|
                 axis_endpoint:0|1|fingertip_center), axis: major|minor|normal}
      target:   {part, feature (center|top_point|opening_center|ring_center|...), axis: normal|[x,y,z],
                 long_axis: long_axis|major|minor|[x,y,z]}
      measures: point_offset | axis_angle {work: <part>.major|tool|jaw, target: x|z|<part>.long_axis, period_deg}
                | pair_alignment {work: [we1, we2], target: [tg1, tg2]} | gap_vs_width {arm, part}
                | height_above {plane_z or part} | containment {half_x_mm, half_y_mm or radius_mm}
                | visibility {camera} | hold_shift {arm, part, reference}
    Values are expressed in the target frame (origin = target feature, z = target axis, x = target long axis).
    within_tolerance is True / False / None (None: uncertainty larger than the tolerance). stage selects tolerances.
    """
    t0 = time.time()
    oid = observation_id
    spec = load_spec()
    res = {'relation': relation if isinstance(relation, str) else 'inline', 'stage': stage, 'values': {},
           'within_tolerance': {}, 'unknowns': [], 'needs_agent': []}
    if spec.get('_errors'):
        res['needs_agent'] += ['spec rejected: ' + e for e in spec['_errors'][:3]]
    rdef = copy.deepcopy((spec.get('relations') or {}).get(relation, {})) if isinstance(relation, str) else copy.deepcopy(relation)
    if isinstance(relation, str) and not rdef and work_end is None:
        res['needs_agent'].append(f'unknown relation {relation!r}: pass a dict with work_end/target')
        _api()._log('measure_work_relation', {'relation': relation}, res, t0)
        return res
    we = dict(rdef.get('work_end') or {}, **(work_end or {}))
    if arm and 'arm' not in we and we.get('type') in ('held_part', 'fingers'):
        we['arm'] = arm
    tg = dict(rdef.get('target') or {}, **(target or {}))
    measures = rdef.get('measures') or ['point_offset']
    w = resolve_work_end(we, parts, oid) if we else {'unknowns': []}
    res['unknowns'] += w['unknowns']
    fr = _target_frame(tg, parts) if tg else None
    if fr is not None:
        res['frame'] = {'origin': fr['origin'].tolist(), 'x': fr['x'].tolist(), 'y': fr['y'].tolist(), 'z': fr['z'].tolist(),
                        'defined_by': fr['defined_by']}
    elif tg:
        res['unknowns'].append(f"target {tg.get('part')}.{tg.get('feature', 'center')}: not measured")
    if w.get('point') is not None:
        res['work_end'] = {'point': np.asarray(w['point']).tolist(), 'source': w['source'], 'type': w['type'], 'part': we.get('part'),
                           'local': None if w.get('local') is None else np.asarray(w['local']).tolist(),
                           'axis': None if w.get('axis') is None else np.asarray(w['axis']).tolist()}
    tol_spec = ((spec.get('stages') or {}).get(stage) or {}).get('tolerance') or {}
    meth = ((spec.get('stages') or {}).get(stage) or {}).get('method', stage)
    tol = {k: _val(v) for k, v in (METHOD_DEFAULTS.get(meth, {}).get('tolerance') or {}).items()}
    tol.update({k: _val(v) for k, v in tol_spec.items()})
    sig = None
    if w.get('point') is not None and fr is not None:
        sig = float(np.hypot(w.get('sigma_m') or 0, fr['sigma_m'] or 0) * 1000)
    for mdef in measures:
        name, args = (mdef, {}) if isinstance(mdef, str) else next(iter(mdef.items()))
        args = args or {}
        try:
            if name == 'point_offset':
                if w.get('point') is None or fr is None:
                    continue
                d = np.asarray(w['point']) - fr['origin']
                lat = [float(d @ fr['x'] * 1000), float(d @ fr['y'] * 1000)]
                res['values']['lateral_mm'] = _m(lat, 'mm', sig, w['source'])
                res['values']['lateral_norm_mm'] = _m(float(np.hypot(*lat)), 'mm', sig, w['source'])
                res['values']['axial_mm'] = _m(float(d @ fr['z'] * 1000), 'mm', sig, w['source'])
                res['within_tolerance']['lateral_mm'] = _tri(float(np.hypot(*lat)), sig, tol.get('lateral_mm'))
                if 'axial_mm' in tol:
                    res['within_tolerance']['axial_mm'] = _tri(float(d @ fr['z'] * 1000), sig, tol['axial_mm'])
            elif name == 'axis_angle':
                a = _axis_from(args.get('work', 'work'), w, parts, oid, we)
                b = _axis_from(args.get('target', 'z'), None, parts, oid, None, fr)
                if a is None or b is None:
                    res['unknowns'].append('axis_angle: axis not measured'); continue
                period = float(_val(args.get('period_deg', 180)))
                tilt = _ops.axis_angle(a, b, symmetric=True)
                key = args.get('name', f"{args.get('work', 'work')}_vs_{args.get('target', 'z')}_deg".replace('.', '_'))
                res['values'][key] = _m(tilt, 'deg', 3.0, w.get('source'))
                res['values']['tilt_deg'] = res['values'][key]
                if fr is not None:  # roll about the target axis, with symmetry period (hex nut: 60)
                    ap = a - (a @ fr['z']) * fr['z']
                    if np.linalg.norm(ap) > 1e-6:
                        roll = float(np.degrees(np.arctan2(ap @ fr['y'], ap @ fr['x'])))
                        roll = (roll + period / 2) % period - period / 2
                        res['values'][key.replace('_deg', '_roll_deg')] = _m(roll, 'deg', 3.0, w.get('source'))
                        res['values']['roll_deg'] = dict(res['values'][key.replace('_deg', '_roll_deg')], period_deg=period)
                        rkey = key.replace('_deg', '_roll_deg')
                        rtol = tol.get(rkey, tol.get('roll_deg'))
                        if rtol is not None:
                            res['within_tolerance']['roll_deg'] = _tri(abs(roll), 3.0, float(_val(rtol)))
                # the most specific tolerance wins: this measure's own name, then tilt_deg, then the method's axis_deg
                ttol = tol.get(key, tol.get('tilt_deg', args.get('tolerance_deg', tol.get('axis_deg'))))
                # a part's long axis against a (near-)vertical target needs a trusted 3-D axis; a horizontal-only
                # axis would report ~90 deg for an upright tube
                wspec = str(args.get('work', 'work'))
                wpart = wspec.split('.', 1)[0] if '.' in wspec else (we or {}).get('part')
                a3 = (_one(_parts_dict(parts).get(wpart)) or {}).get('axes3d') or {} if wpart else {}
                sig_ang = float(a3.get('sigma_deg', 3.0)) if a3.get('reliable_major') else 3.0
                if wpart and wspec.endswith(('.major', '.long')) and abs(float(b[2])) > 0.7 and not a3.get('reliable_major'):
                    res['unknowns'].append(f'axis3d_unreliable: {wpart} long axis is horizontal-only (3-D elongation '
                                           f'{a3.get("elongation")}); view it from the side (wrist camera) to measure tilt')
                    sig_ang = 1e9
                res['values'][key]['sigma'] = sig_ang if sig_ang < 1e8 else None
                res['within_tolerance'][key] = _tri(tilt, sig_ang, None if ttol is None else float(_val(ttol)))
                res['within_tolerance']['tilt_deg'] = res['within_tolerance'][key]
            elif name == 'pair_alignment':
                wps = [resolve_work_end(x, parts, oid).get('point') for x in args.get('work', [])]
                tps = [(_target_frame(x, parts) or {}).get('origin') for x in args.get('target', [])]
                if len(wps) != 2 or len(tps) != 2 or any(p is None for p in wps + tps):
                    res['unknowns'].append('pair_alignment: a point of a pair is not measured'); continue
                pa = _ops.pair_alignment(wps, tps)
                res['values']['pair_lateral_mm'] = _m(pa['lateral_mm'], 'mm', sig)
                res['values']['pair_yaw_deg'] = _m(pa['yaw_deg'], 'deg', 3.0)
                res['values']['spacing_error_mm'] = _m(pa['spacing_diff_mm'], 'mm', sig)
                res['values']['pair_vertical_mm'] = _m(pa['vertical_mm'], 'mm', sig)
                res['within_tolerance']['pair_lateral_mm'] = _tri(pa['lateral_mm'], sig, tol.get('lateral_mm'))
                if 'yaw_deg' in tol:
                    res['within_tolerance']['pair_yaw_deg'] = _tri(abs(pa['yaw_deg']), 3.0, tol['yaw_deg'])
                if 'spacing_mm' in tol:
                    res['within_tolerance']['spacing_error_mm'] = _tri(abs(pa['spacing_diff_mm']), sig, tol['spacing_mm'])
            elif name == 'gap_vs_width':
                a_ = args.get('arm', we.get('arm', arm))
                p = _one(_parts_dict(parts).get(args.get('part', we.get('part'))))
                if not p or not p.get('valid') or not a_:
                    res['unknowns'].append('gap_vs_width: part or arm missing'); continue
                axis = args.get('across', 'minor')
                width = p['extent_mm'][axis] / 0.9
                gap = float(_obs.state(oid)['state'][a_].get('commanded_gap_mm') or 0)
                res['values']['object_width_mm'] = _m(width, 'mm', (p.get('sigma') or {}).get('center_xy_mm'), 'depth')
                res['values']['commanded_gap_mm'] = _m(gap, 'mm', None, 'command echo (not a measured opening)')
                res['values']['gap_margin_mm'] = _m(gap - width, 'mm', None, 'command echo minus measured width')
                res['values']['margin_mm'] = res['values']['gap_margin_mm']
                if 'min_margin_mm' in args or 'margin_mm' in tol:
                    need = float(_val(args.get('min_margin_mm', tol.get('margin_mm'))))
                    res['within_tolerance']['margin_mm'] = bool(gap - width >= need)
            elif name == 'height_above':
                if w.get('point') is None:
                    continue
                if 'plane_z' in args:
                    pz = float(_val(args['plane_z']))
                elif args.get('part'):
                    pz = _one(_parts_dict(parts).get(args['part']) or {}).get('top_z')
                else:
                    pz = fr['origin'][2] if fr is not None else None
                if pz is None:
                    res['unknowns'].append('height_above: plane not measured'); continue
                h = (float(np.asarray(w['point'])[2]) - pz) * 1000
                res['values']['height_above_mm'] = _m(h, 'mm', sig, w['source'])
                if 'min_height_mm' in args:
                    res['within_tolerance']['height_above_mm'] = None if sig and sig > 5 else bool(h >= float(_val(args['min_height_mm'])))
            elif name == 'containment':
                if w.get('point') is None or fr is None:
                    continue
                d = np.asarray(w['point']) - fr['origin']
                dx, dy = float(d @ fr['x'] * 1000), float(d @ fr['y'] * 1000)
                p = fr['part']
                op = (p or {}).get('openings', [None])[0] if p else None
                hx = float(_val(args.get('half_x_mm', args.get('radius_mm', (op or {}).get('length_mm', 20) / 2))))
                hy = float(_val(args.get('half_y_mm', args.get('radius_mm', (op or {}).get('width_mm', 20) / 2))))
                if 'radius_mm' in args:
                    margin = hx - float(np.hypot(dx, dy))
                    res['values']['containment_margin_mm'] = _m(margin, 'mm', sig)
                else:
                    sides = {'+x': hx - dx, '-x': hx + dx, '+y': hy - dy, '-y': hy + dy}
                    margin = min(sides.values())
                    res['values']['containment_margins_mm'] = _m({'x': hx - abs(dx), 'y': hy - abs(dy), 'sides': sides},
                                                                 'mm', sig)
                res['values']['inside'] = _m(bool(margin >= 0), 'bool', sig)
                res['within_tolerance']['inside'] = None if sig and sig > abs(margin) else bool(margin >= 0)
            elif name == 'visibility':
                cam = args.get('camera', 'cam_head')
                vis = {}
                for nm, pt in (('work', w.get('point')), ('target', None if fr is None else fr['origin'])):
                    vis[nm] = None if pt is None else point_visible(cam, pt, oid)
                res['values'][f'visible_in_{cam}'] = _m(vis, 'bool', None, 'projection + depth')
                res['within_tolerance'][f'visible_in_{cam}'] = (None if None in vis.values() else bool(all(vis.values())))
            elif name == 'hold_shift':
                a_ = args.get('arm', we.get('arm', arm))
                p = _one(_parts_dict(parts).get(args.get('part', we.get('part'))))
                ref = args.get('reference')
                if ref is None:
                    res['unknowns'].append('hold_shift: no reference (call task.measure_held at grasp time)'); continue
                v = _api().verify_hold(a_, p, ref, observation_id=oid)
                res['values']['hold'] = _m({k: v.get(k) for k in ('held', 'signature_shift_mm', 'gripper_motion_mm')}, 'mixed', None, 'verify_hold')
                if v.get('relation'):
                    res['values']['shift_mm'] = _m(v['relation'].get('shift_mm'), 'mm', 2.0)
                    res['values']['tilt_deg'] = _m(v['relation'].get('tilt_deg'), 'deg', 3.0)
                res['within_tolerance']['held'] = v.get('held')
                res['unknowns'] += v.get('unknowns', [])
            else:
                res['needs_agent'].append(f'unknown relation type {name!r}')
        except Exception as exc:  # noqa: BLE001 - report, never raise into the agent's code
            res['needs_agent'].append(f'{name}: {type(exc).__name__}: {exc}')
    _identity_gate(res, we, tg, parts)
    for k, v in res['within_tolerance'].items():
        if v is False:
            res.setdefault('outside_tolerance', []).append(k)
    _api()._log('measure_work_relation', {'relation': relation, 'stage': stage, 'work_end': we, 'target': tg}, res, t0)
    return res


def _identity_gate(res, we, tg, parts):
    """A relation between two parts whose masks are the same object, or built on a flagged part, is not a pass
    (two masks of the same object give the same top and a relation 'within tolerance')."""
    pd = _parts_dict(parts) if parts is not None else {}
    names = [n for n in ((we or {}).get('part'), (tg or {}).get('part')) if n]
    probs = []
    if len(names) == 2 and names[0] != names[1]:
        a, b = (_one(pd.get(n)) or {} for n in names)
        if any('possibly the same object' in i and names[1] in i for i in a.get('issues') or []):
            probs.append(f'{names[0]} and {names[1]} masks overlap (possibly the same object): the relation compares '
                         'a part with itself; re-measure with a box per part')
    for n in names:  # an invalid part (the validity gate) cannot certify a relation either
        p = _one(pd.get(n)) or {}
        if p and p.get('valid') is False:
            probs.append(f'{n}: not valid ({"; ".join(p.get("needs_agent") or [])[:140]})')
    if probs:
        res['needs_agent'] += probs
        for k, v in list(res['within_tolerance'].items()):
            if v is True:
                res['within_tolerance'][k] = None  # unknown, not a pass
        res['identity_gate'] = 'tolerances set to None: ' + '; '.join(probs)[:300]


def _axis_from(spec_, w, parts, oid, we=None, fr=None):
    if isinstance(spec_, (list, tuple)):
        return _ops.unit(spec_)
    s = str(spec_)
    if s == 'work':
        return None if (w is None or w.get('axis') is None) else _ops.unit(w['axis'])
    if fr is not None and s in ('x', 'y', 'z'):
        return fr[s]
    if s in ('tool', 'jaw') and we and we.get('arm'):
        g, R = _arm_frame(we['arm'], oid)
        return R[:, 0] if s == 'tool' else R[:, 1]
    if '.' in s:
        name, which = s.split('.', 1)
        if which in ('x', 'y', 'z') and fr is not None:
            return fr[which]
        return part_axis(_parts_dict(parts).get(name), which)
    return None


def point_visible(camera, point, oid=None, tol_m=0.02):
    """True if the point projects inside the image and nothing visible is in front of it (depth), None if no depth."""
    st = _obs.state(oid)
    cal = st['calibration'][camera]
    uv, d = _g.project(np.asarray(point, float)[None], cal['K'], cal['camera_to_world'])
    u, v = np.asarray(uv).reshape(-1)[:2]
    if not (np.isfinite(u) and np.isfinite(v)) or d[0] <= 0:
        return False
    img = _obs.image(camera, oid)
    H, W = img.shape[:2]
    if not (0 <= u < W and 0 <= v < H):
        return False
    if not _obs._has_tool_depth(camera, oid):
        return None
    dm = float(_obs._tool_depth(camera, oid)[int(v), int(u)])
    return bool(not np.isfinite(dm) or dm >= d[0] - tol_m)


# ============================================================================= TargetProposal (doc 6.4)
class TargetProposal(dict):
    """dict (JSON-able) + as_group / as_plan helpers. Candidates: id, work_target, ee_target, steps, predicted,
    rationale, checks. Nothing is submitted: the agent decides whether to use a draft."""

    def _cand(self, cid):
        cid = cid if cid is not None else self.get('recommended')
        c = next((c for c in self['candidates'] if c['id'] == cid), None)
        if c is None:
            raise ValueError(f'no candidate {cid!r}; ids: {[c["id"] for c in self["candidates"]]}')
        return c

    def _group(self, c, step, grippers=None, duration_s=None):
        arm = self['arm']
        other = 'right' if arm == 'left' else 'left'
        g = {'active_arms': arm, arm: copy.deepcopy(step['ee_target']), other: None,
             'grippers': {arm: dict(step.get('gripper') or {'command': 'keep', 'when': 'before', 'width_mm': None}),
                          other: {'command': 'keep', 'when': 'before', 'width_mm': None}},
             'duration_s': step.get('duration_s', 0) if duration_s is None else duration_s}
        for a, cmd in (grippers or {}).items():
            g['grippers'][a] = dict({'command': 'keep', 'when': 'before', 'width_mm': None}, **cmd)
        for a in ARMS:
            g['grippers'][a].setdefault('width_mm', None)
        return g

    def as_group(self, candidate_id=None, grippers=None, duration_s=None, step=-1):
        """One GROUP (runtime/protocol.py schema) for one step of a candidate (default: its final step)."""
        c = self._cand(candidate_id)
        return self._group(c, c['steps'][step], grippers, duration_s)

    def as_plan(self, candidate_id=None, grippers=None, then=None):
        """{'groups': [...]} draft: one group, or two when the method gives two steps (the first carries
        checkpoint: true and an expectation written from the relation thresholds). Longer step lists: the first two.
        then: one group (dict) the agent wants after this draft (e.g. the carry after lift_test); the draft's group
        then carries the checkpoint and expectation (sparse allows two groups per plan)."""
        c = self._cand(candidate_id)
        if then is not None:
            if isinstance(then, list):
                if len(then) != 1:
                    raise ValueError('then: one group (a plan holds at most two groups)')
                then = then[0]
            s = c['steps'][0]
            g0 = self._group(c, s, grippers)
            g0['checkpoint'] = True
            g0['expectation'] = s.get('expectation') or c.get('expectation') or c['rationale']
            return {'groups': [g0, copy.deepcopy(then)]}   # only the GROUP schema keys: submittable as is
        steps = c['steps'][-2:] if len(c['steps']) > 2 and c.get('prefer_last_two') else c['steps'][:2]
        groups = [self._group(c, s, grippers if i == len(steps) - 1 else None) for i, s in enumerate(steps)]
        if len(groups) == 2:
            groups[0]['checkpoint'] = True
            groups[0]['expectation'] = steps[0].get('expectation') or c.get('expectation') or c['rationale']
        # steps beyond the first two are not in the plan (it must pass sparse's schema as is); remaining_steps(id) says
        # how many follow (they become the next plan's draft after the checkpoint observation)
        return {'groups': groups}

    def remaining_steps(self, candidate_id=None):
        """Steps of a candidate that as_plan leaves for a later plan."""
        c = self._cand(candidate_id)
        return max(0, len(c['steps']) - 2)


# ============================================================================= stage methods (doc 6.2)
class Ctx:
    def __init__(self, stage, method, parts, relations, arm, params, stage_spec, spec, oid):
        self.stage, self.method, self.parts, self.relations = stage, method, _parts_dict(parts), relations or {}
        self.arm, self.params, self.stage_spec, self.spec, self.oid = arm, params, stage_spec or {}, spec, oid
        self.state = _obs.state(oid)['state'][arm] if arm else None
        self.needs_agent, self.unknowns, self.notes = [], [], []
        self.extra_obstacles = None  # world points the scene lacks (the donor gripper in a handover)

    def part(self, name=None):
        name = name or self.stage_spec.get('part') or self.params.get('part')
        if name is None and len(self.parts) == 1:
            name = next(iter(self.parts))
        return name, _one(self.parts.get(name))

    def relation(self, name=None):
        name = name or self.stage_spec.get('relation')
        if name and name in self.relations:
            return self.relations[name]
        return next(iter(self.relations.values()), None) if self.relations else None


def _step(ee_target, gripper=None, duration_s=0, expectation=None):
    s = {'ee_target': ee_target, 'duration_s': duration_s}
    if gripper:
        s['gripper'] = gripper
    if expectation:
        s['expectation'] = expectation
    return s


def _grasp_steps(c, arm):
    open_ = {'command': 'width', 'when': 'before', 'width_mm': round(min(c['opening_mm'], _ops.MAX_GAP_MM), 1)}
    close = {'command': 'close', 'when': 'after', 'width_mm': None, 'held_width_mm': c.get('held_width_mm')}
    return [_step(c['pregrasp'], open_, 0, f"{arm} gripper open about {c['opening_mm']:.0f} mm, directly in front of the "
                  'chosen segment along the approach, nothing between the fingers and the part'),
            _step(c['ee_target'], close, 0.8)]


TABLE_SURFACE_Z = 0.765   # sparse controller/robot_geometry.py: TOOL_TABLE_GUARD_Z = TABLE_SURFACE_Z
MAX_JAW_FACE_DEG = 10.0   # doc 6.2.1 rule 2: jaw axis vs the normal of the two opposite faces


def finger_geometry(ee_target, gap_mm):
    """Predicted fingertip points and pad centres (world) at a target with the jaw at gap_mm."""
    ref, R = _ops.target_frame(ee_target)
    h = (gap_mm or 0) / 2000
    tips = [ref + R @ np.array([_ops.FRONT_TIP[0], s * h, _ops.FRONT_TIP[2]]) for s in (-1, 1)]
    pads = [ref + R @ np.array([_ops.PAD_CENTER[0], s * h, 0.0]) for s in (-1, 1)]
    return {'fingertips': [t.tolist() for t in tips], 'finger_pads': [p.tolist() for p in pads],
            'lowest_fingertip_z': float(min(t[2] for t in tips))}


def _face_normal(p, across):
    """Normal of the two opposite faces the jaw closes on: the 3-D short/long axis when measured, else the 2-D one."""
    ax = p.get('axes') or {}
    key3 = {'minor': 'short', 'major': 'long'}[across]
    v = ax.get(key3)
    if isinstance(v, dict):
        v = v.get('vector') or v.get('axis')
    if v is not None and len(v) == 3:
        return _ops.unit(v)
    return _ops.unit(np.r_[ax[across], 0.0])


MIN_PAD_CONTACT_MM = 1.0  # a candidate whose pads would barely touch the part is not a grasp (6.2.1 rule 2)


def _grasp_hard_checks(p, c):
    """Doc 6.2.1 rule 2 conditions not covered inside the generators: sparse's table guard (fingertip line above the
    table surface, at the grasp and the pregrasp), the jaw axis within 10 deg of the face normal, and real pad
    contact (overlap >= 1 mm; a handover grasp in the air reported 0 mm)."""
    reasons = []
    ov = (c.get('predicted') or {}).get('pad_overlap_mm')
    if ov is not None and ov < MIN_PAD_CONTACT_MM:
        reasons.append(f'pad overlap {ov:.1f} mm: the pads would not hold the part')
    for nm in ('ee_target', 'pregrasp'):
        geo = finger_geometry(c[nm], c['opening_mm'])
        if geo['lowest_fingertip_z'] < TABLE_SURFACE_Z + 0.001:
            reasons.append(f"{nm}: fingertip z {geo['lowest_fingertip_z']:.4f} below the table guard {TABLE_SURFACE_Z} "
                           '(the controller refuses it)')
    across = 'major' if c['jaw'].endswith('major') else 'minor'
    jaw = _ops.target_frame(c['ee_target'])[1][:, 1]
    ang = _ops.axis_angle(jaw, _face_normal(p, across), symmetric=True)
    c['predicted']['jaw_vs_face_normal_deg'] = round(float(ang), 1)
    if ang > MAX_JAW_FACE_DEG:
        reasons.append(f'jaw {ang:.0f} deg from the face normal (> {MAX_JAW_FACE_DEG:.0f})')
    c['predicted'].update(finger_geometry(c['ee_target'], c.get('held_width_mm') or c['opening_mm']))
    return reasons


def m_grasp_two_faces(ctx):
    """Two opposite faces (doc 6.2): top-down candidates over the part's segments (6.2.1) and, with approach side/any,
    horizontal side grasps. A part held by the other arm (handover, 6.2.1 rule 5) is grasped in the air: the donor's
    fingers are treated as obstacles."""
    name, p = ctx.part()
    if not p or not p.get('valid'):
        ctx.needs_agent.append(f'part {name!r} not measured'); return []
    P = ctx.params
    api = _api()
    scene = api.scene_points(ctx.oid)
    own = _g.part_points(p)
    held_by = ctx.stage_spec.get('held_by') or P.get('held_by')
    p_side = p
    if held_by:  # handover: support = just below the part; donor gripper boxes become obstacle points
        vb = p.get('visible_bottom_z', p['top_z'] - 0.03)
        p = dict(p, support_z=vb - 0.03)  # top grasps: fingertips may pass below a part held in the air
        # side grasps choose their height between support and top: keep it on the material (with the support far
        # below the part, side candidates would otherwise land under it)
        p_side = dict(p, support_z=vb - 0.001)
        g2, R2 = _arm_frame(held_by, ctx.oid)
        st2 = _obs.state(ctx.oid)['state'][held_by]
        gap2 = float(st2.get('held_width_estimate_mm') or st2.get('commanded_gap_mm') or 10) / 1000
        donor = _ops.box_points(_ops.gripper_boxes(g2, R2, gap2))
        ctx.extra_obstacles = donor  # also for _check: scene_points removes both grippers from the scene
        scene = np.concatenate([scene, donor]) if len(scene) else donor
        ctx.notes.append(f'handover: part held by the {held_by} arm; its fingers are obstacles. Sequence: the receiver '
                         'closes on the part; the donor opens in place without moving (no pull against a closed '
                         'receiver); after the donor has moved clear, the receiver runs lift_test + verify_hold.')
    out = []
    kw = dict(margin_mm=P['margin_mm'], min_overlap_mm=P['min_overlap_mm'], support_clear_mm=P['support_clear_mm'],
              pregrasp_m=P['pregrasp_mm'] / 1000, n_max=int(P['n_candidates']))
    clr = (ctx.spec.get('clearance') or {})
    margin = float(_val(clr.get('clearance_margin_mm', CLEARANCE_DEFAULTS['clearance_margin_mm'])))
    if P['approach'] in ('top', 'any'):
        # clearance is judged by _check (with the doc 6.3 replacement chain), not inside the generator
        r = _ops.grasp_candidates(p, scene, ctx.state, own_points=own, clearance_margin_mm=-1e9, **kw)
        for c in r['candidates']:
            bad = _grasp_hard_checks(p, c)
            if bad:
                ctx.notes.append(f"rejected top: {c['segment']} {c['jaw']}: {'; '.join(bad)}"); continue
            out.append({'kind': 'grasp', 'source': c, 'work_target': {'point': _ops.target_frame(c['ee_target'])[0].tolist(),
                        'approach_axis': [0, 0, -1], 'jaw': c['jaw'], 'opening_mm': c['opening_mm']},
                        'ee_target': c['ee_target'], 'steps': _grasp_steps(c, ctx.arm), 'predicted': c['predicted'],
                        'rationale': c['rationale'], 'score': c['score']})
        ctx.needs_agent += [x for x in r['needs_agent'] if P['approach'] == 'top']
        ctx.notes += [f"rejected top: {c['segment']} {c['jaw']}: {'; '.join(c['rejected_because'])}" for c in r['rejected'][:4]]
    if P['approach'] in ('side', 'any'):
        r = _ops.side_grasp_candidates(p_side, scene, ctx.state, own_points=own, height_frac=P['side_height_frac'],
                                       arm_base=ARM_BASE[ctx.arm], clearance_margin_mm=-1e9, **kw)
        for c in r['candidates']:
            bad = _grasp_hard_checks(p_side, c)
            if bad:
                ctx.notes.append(f"rejected side: {c['segment']}: {'; '.join(bad)}"); continue
            out.append({'kind': 'grasp', 'source': c, 'work_target': {'point': _ops.target_frame(c['ee_target'])[0].tolist(),
                        'approach_axis': _ops.target_frame(c['ee_target'])[1][:, 0].tolist(), 'jaw': c['jaw'],
                        'opening_mm': c['opening_mm']}, 'ee_target': c['ee_target'], 'steps': _grasp_steps(c, ctx.arm),
                        'predicted': c['predicted'], 'rationale': c['rationale'], 'score': c['score']})
        if P['approach'] == 'side':
            ctx.needs_agent += r['needs_agent']
        ctx.notes += [f"rejected side: {c['segment']}: {'; '.join(c['rejected_because'])}" for c in r['rejected'][:4]]
    if not out and not ctx.needs_agent:
        ctx.needs_agent.append('no grasp candidate passed the checks (see notes for the reasons)')
    return out


def m_grasp_thin_from_top(ctx):
    """Thin parts from above (doc 6.2): the fingertips must reach support + thickness/2 without touching the support.
    If that is impossible (a coin lying flat), no candidate: needs_agent (6.2.1 rule 4). Upright thin parts (a coin in
    a holder) and thicker plates get top-down two-face candidates."""
    name, p = ctx.part()
    if not p or not p.get('valid'):
        ctx.needs_agent.append(f'part {name!r} not measured'); return []
    ctx.notes.append('A closed gripper or its width estimate does not prove possession: confirm with lift_test and verify_hold.')
    thick = (p.get('thickness_mm') or 0) / 1000
    sig = ((p.get('sigma') or {}).get('thickness_mm') or 1.0) / 1000
    vis_h = (p.get('extent_mm') or {}).get('visible_height', 0) / 1000
    upright = vis_h > 2.5 * p['extent_mm']['minor'] / 1000
    if p.get('support_z') is None:
        ctx.needs_agent.append('no support height: cannot check the fingertip height'); return []
    need_tip = p['support_z'] + thick / 2
    min_tip = p['support_z'] + ctx.params['support_clear_mm'] / 1000
    if not upright and (thick < 0.003 or thick < 2 * sig + 0.001 or need_tip < min_tip):
        ctx.needs_agent.append(f'thin flat part ({thick * 1000:.1f} mm, sigma {sig * 1000:.1f} mm): parallel pinch infeasible '
                               f'(fingertips would need z {need_tip:.4f} < support + {ctx.params["support_clear_mm"]:.0f} mm); '
                               'consider pushing it to an edge, tilting, or another strategy')
        return []
    sub = Ctx(ctx.stage, 'grasp_two_faces', ctx.parts, ctx.relations, ctx.arm,
              dict(ctx.params, approach='top', min_overlap_mm=min(6.0, max(2.0, 0.5 * thick * 1000)),
                   side_height_frac=0.5), ctx.stage_spec, ctx.spec, ctx.oid)
    out = m_grasp_two_faces(sub)
    if not upright:  # lying plate: squeeze its edges (jaw in the plate's plane = across its short side)
        out = [c for c in out if c['source'].get('jaw') == 'across_minor'] or out
    ctx.needs_agent += sub.needs_agent
    ctx.notes += sub.notes
    return out


def m_lift_test(ctx):
    """Small slow lift with checkpoint (doc 6.2, 7.2); verify_hold on the next observation decides."""
    P = ctx.params
    g = _ops.lift_group(ctx.arm, ctx.state, P['lift_mm'], P['speed_mps'])
    exp = (g['expectation'] + f" Allowed: shift <= {P['tolerance.max_shift_mm']:.0f} mm, tilt <= "
           f"{P['tolerance.max_tilt_deg']:.0f} deg (verify_hold).")
    ref, R = _ops.target_frame(g[ctx.arm])
    return [{'kind': 'move', 'work_target': {'point': ref.tolist()}, 'ee_target': g[ctx.arm],
             'steps': [_step(g[ctx.arm], None, g['duration_s'], exp)], 'expectation': exp,
             'predicted': {'lift_mm': P['lift_mm']}, 'rationale': f"lift {P['lift_mm']:.0f} mm at {P['speed_mps']} m/s, then verify_hold",
             'score': 0.0}]


def _work_local(ctx):
    rel = ctx.relation()
    we = (rel or {}).get('work_end') or {}
    if we.get('local') is None or rel is None or 'frame' not in rel:
        ctx.needs_agent.append('this stage needs a relation from measure_work_relation with a held_part or fingers work end '
                               'and a measured target')
        return None, None, None
    return rel, np.asarray(we['local'], float), {k: np.asarray(v, float) for k, v in rel['frame'].items() if k != 'defined_by'}


def m_align_above(ctx):
    """Working point standoff above the target along its axis; when the relation's work end has an axis, it is turned
    onto the target axis z (doc 6.2), or onto another target axis with align: {target: x}; align: false keeps the
    orientation. A free spin about the jaw (spin_deg) for reach."""
    rel, loc, fr = _work_local(ctx)
    if rel is None:
        return []
    P = ctx.params
    goal = fr['origin'] + fr['z'] * P['standoff_mm'] / 1000
    align = ctx.stage_spec.get('align')
    g, R = _ops.state_frame(ctx.state)
    tgt_axis, work_axis_local = None, None
    w_axis = (rel.get('work_end') or {}).get('axis')
    if align is not False and w_axis is not None:
        # doc 6.2: the work-end axis is turned onto the target axis (z) unless the stage spec names another one
        # (align: {target: x} for a coin plane along a slot) or disables it (align: false)
        tgt_axis = fr.get((align or {}).get('target', 'z') if isinstance(align, dict) else 'z')
        work_axis_local = R.T @ np.asarray(w_axis, float)
        if tgt_axis is not None and (R @ work_axis_local) @ tgt_axis < 0:  # axes are unsigned: never flip the part
            tgt_axis = -tgt_axis
    out = []
    spins = [P['spin_deg']] if P['spin_deg'] else [0.0]
    for sp in spins:
        away = np.r_[goal[:2] - ARM_BASE[ctx.arm][:2], 0.0]  # lean away from the arm's own base
        t, info = _ops.work_pose_to_ee(ctx.state, {'axis_local': work_axis_local}, loc, goal, tgt_axis,
                                       None, [0, 1, 0] if sp else None, sp, away if sp else None)
        out.append({'kind': 'move', 'work_target': {'point': goal.tolist(), 'axis': None if tgt_axis is None else tgt_axis.tolist()},
                    'ee_target': t, 'steps': [_step(t, None, 0, None)], 'predicted': dict(info, work_point=goal.tolist()),
                    'rationale': f"working point {P['standoff_mm']:.0f} mm above the target along its axis"
                                 + (f", work axis aligned with the target {(align or {}).get('target', 'z') if isinstance(align, dict) else 'z'} axis"
                                    if tgt_axis is not None else '')
                                 + (f', spun {sp:.0f} deg about the jaw' if sp else ''),
                    'expectation': f"working point about {P['standoff_mm']:.0f} mm above the target, lateral error <= "
                                   f"{P['tolerance.lateral_mm']:.1f} mm", 'score': -info['translation_mm'] / 100})
    return out


def m_guarded_insert_step(ctx):
    rel, loc, fr = _work_local(ctx)
    if rel is None:
        return []
    P = ctx.params
    work_world = np.asarray(rel['work_end']['point'], float)
    r = _ops.guarded_insert_step(ctx.state, work_world, fr['origin'], fr['z'], P['step_mm'], P['tolerance.lateral_mm'],
                                 P['stop_margin_mm'], P['depth_mm'])
    return [{'kind': 'move', 'work_target': {'point': (work_world + _ops.target_frame(r['ee_target'])[0]
                                                       - _ops.state_frame(ctx.state)[0]).tolist()},
             'ee_target': r['ee_target'], 'steps': [_step(r['ee_target'], None, 0.6, None)],
             'predicted': {'relation': r['relation']}, 'rationale': r['rationale'], 'score': 0.0, 'intended_contact': True}]


def m_place_on_support(ctx):
    """Doc 6.2: drop point centred on the support, the held part's long edge parallel to the support's long axis
    (target x; turned about the vertical by the smaller angle, period 180), bottom a small height above the surface.
    align: false keeps the orientation."""
    rel, loc, fr = _work_local(ctx)
    if rel is None:
        return []
    P = ctx.params
    st = ctx.state
    bottom = np.asarray(rel['work_end']['point'], float)
    yaw = 0.0
    w_axis = (rel.get('work_end') or {}).get('axis')
    if ctx.stage_spec.get('align') is not False and w_axis is not None:
        a = np.asarray(w_axis, float)
        a = a - a[2] * np.array([0, 0, 1.0])
        x = fr['x'] - fr['x'][2] * np.array([0, 0, 1.0])
        if np.linalg.norm(a) > 1e-6 and np.linalg.norm(x) > 1e-6:
            yaw = float(np.degrees(np.arctan2(np.cross(a, x)[2], a @ x)))
            yaw = (yaw + 90) % 180 - 90           # long edges are unsigned
    if abs(yaw) > 0.5:
        r_ = _ops.rotate_about_axis(st, bottom, [0, 0, 1.0], yaw)   # turn about a vertical line through the bottom
        ref, R = _ops.target_frame(r_['ee_target'])
        st = dict(st, grasp_point=ref.tolist(), tool_axis=R[:, 0].tolist(), jaw_axis=R[:, 1].tolist())
    r = _ops.place_on_support(st, bottom, fr['origin'], P['clearance_mm'])
    why = r['rationale'].replace(', orientation kept', '') + (f', long edge turned {yaw:+.0f} deg parallel to the support'
                                                               if abs(yaw) > 0.5 else ', long edge already parallel')
    return [{'kind': 'move', 'work_target': {'point': fr['origin'].tolist(), 'long_axis': fr['x'].tolist()},
             'ee_target': r['ee_target'], 'steps': [_step(r['ee_target'], None, 0.6, None)],
             'predicted': {'yaw_deg': round(yaw, 1), 'bottom_above_support_mm': P['clearance_mm']},
             'rationale': why, 'score': 0.0, 'intended_contact': True}]


def m_rotate_about_axis(ctx):
    """Rotate about the target axis (nut, key): steps of at most max_step_deg; beyond that the agent regrasps."""
    rel = ctx.relation()
    if not rel or 'frame' not in rel:
        ctx.needs_agent.append('rotate_about_axis needs a relation with a measured target axis'); return []
    fr = {k: np.asarray(v, float) for k, v in rel['frame'].items() if k != 'defined_by'}
    P = ctx.params
    total = P['angle_deg']
    n = max(1, int(np.ceil(abs(total) / P['max_step_deg'])))
    step = total / n
    st, steps = copy.deepcopy(ctx.state), []
    for i in range(n):
        r = _ops.rotate_about_axis(st, fr['origin'], fr['z'], step)
        steps.append(_step(r['ee_target'], None, 0.6, f'rotated {step * (i + 1):+.0f} deg about the axis'))
        ref, R = _ops.target_frame(r['ee_target'])
        st = dict(st, grasp_point=ref.tolist(), tool_axis=R[:, 0].tolist(), jaw_axis=R[:, 1].tolist())
    if n > 1:
        ctx.notes.append(f'{total:+.0f} deg needs {n} steps of {step:+.0f} deg; regrasp between steps if the wrist limits it')
    # regrasp needed? (doc 6.2) estimated from the wrist roll away from home: the jaw turned about the tool axis
    roll_home = None
    hj, ht = ctx.state.get('home_jaw_axis'), ctx.state.get('home_tool_axis')
    if hj is not None and ht is not None:
        _ref, Rf = _ops.target_frame(steps[-1]['ee_target'])
        Rh = _ops.frame(ht, hj)
        Rrel = Rh.T @ Rf
        roll_home = float(np.degrees(np.arctan2(Rrel[2, 1] - Rrel[1, 2], Rrel[1, 1] + Rrel[2, 2])))
    regrasp = None if roll_home is None else bool(abs(roll_home) > WRIST_ROLL_REGRASP_DEG)
    if regrasp:
        ctx.notes.append(f'wrist roll {roll_home:+.0f} deg from home after this turn (> {WRIST_ROLL_REGRASP_DEG:.0f}): '
                         'plan a regrasp (open, turn back, close) before continuing')
    return [{'kind': 'move', 'work_target': {'axis_point': fr['origin'].tolist(), 'axis': fr['z'].tolist()},
             'ee_target': steps[-1]['ee_target'], 'steps': steps, 'intended_contact': True,
             'predicted': {'steps': n, 'per_step_deg': round(step, 1), 'wrist_roll_from_home_deg': roll_home,
                           'regrasp_needed': regrasp},
             'rationale': f'rotate {total:+.0f} deg about the target axis in {n} step(s) of {step:+.0f} deg'
                          + ('; regrasp needed after it' if regrasp else ''), 'score': 0.0}]


SHARED_METHODS = {'grasp_two_faces': m_grasp_two_faces, 'grasp_thin_from_top': m_grasp_thin_from_top,
                  'lift_test': m_lift_test, 'align_above': m_align_above, 'guarded_insert_step': m_guarded_insert_step,
                  'place_on_support': m_place_on_support,
                  'rotate_about_axis': m_rotate_about_axis}


# ============================================================================= checks and replacement (doc 6.3)
def _workspace(arm, ref):
    base = ARM_BASE[arm]
    r = float(np.linalg.norm(np.asarray(ref)[:2] - base[:2]))
    z = float(np.asarray(ref)[2])
    issues = []
    if not 0.12 <= r <= 0.70:
        issues.append(f'{r:.2f} m from the {arm} arm base (common range 0.12-0.70)')
    if not 0.77 <= z <= 1.20:
        issues.append(f'height {z:.2f} m outside the common range 0.77-1.20')
    return issues


def _drop_held_surfaces(pts, ctx, grasp_point, near_m=0.008):
    """Scene points on a part held by this hand move with it: they are not obstacles (otherwise the held part
    itself reports a negative 'clearance')."""
    if not len(pts):
        return pts
    from scipy.spatial import cKDTree
    for p in (ctx.parts or {}).values():
        for q in (p if isinstance(p, list) else [p]):
            if not q or q.get('state') != 'held':
                continue
            own = _g.part_points(q)
            if own is None or not len(own):
                continue
            if float(np.min(np.linalg.norm(own - np.asarray(grasp_point), axis=1))) > 0.06:
                continue  # held by the other hand: an obstacle for this one
            d, _ = cKDTree(own).query(pts, k=1, distance_upper_bound=near_m)
            pts = pts[~np.isfinite(d)]
    return pts


def _path_clearance(ctx, cand, gap_m, exclude_points, held_box, exclude_boxes=()):
    """Clearance along current pose -> steps (doc 6.3); only the final 5 cm of each step and the step pose itself."""
    api = _api()
    pts = api.scene_points(ctx.oid)
    for c_, Rb, h in exclude_boxes:
        pts = pts[_ops.points_to_box(pts, c_, Rb, h) > 0] if len(pts) else pts
    if len(pts):  # what is between the fingers now (a held part) and the held part's own box travel with the hand
        g0, R0 = _ops.state_frame(ctx.state)
        pts = pts[~_ops.between_fingers(pts, g0, R0, max(gap_m, 0.01))]
        if held_box is not None:
            c_l, R_l, h = held_box
            pts = pts[_ops.points_to_box(pts, g0 + R0 @ c_l, R0 @ R_l, h + 0.005) > 0]
        pts = _drop_held_surfaces(pts, ctx, g0)
    if getattr(ctx, "extra_obstacles", None) is not None and len(ctx.extra_obstacles):
        pts = np.concatenate([pts, ctx.extra_obstacles]) if len(pts) else ctx.extra_obstacles
    poses = [_ops.state_frame(ctx.state)] + [_ops.target_frame(s['ee_target']) for s in cand['steps']]
    worst = {'min_clearance_mm': None}
    for i, (a, b) in enumerate(zip(poses[:-1], poses[1:])):
        d = b[0] - a[0]
        dist = float(np.linalg.norm(d))
        start = (b[0] - d / dist * min(0.05, dist), b[1]) if dist > 1e-6 else b
        cl = _ops.clearance(pts, _ops.interpolate_targets(start, b, 8), gap_m, held_box, exclude_points=exclude_points)
        cl['segment'] = i
        if cl['min_clearance_mm'] is not None and (worst['min_clearance_mm'] is None or cl['min_clearance_mm'] < worst['min_clearance_mm']):
            worst = cl
    return worst


def _replacements(ctx, cand):
    """Doc 6.3 replacement order: (1) raised waypoint before the failing segment, (2) tilt the approach about the jaw
    (+-20 deg), (2b) turn the jaw +-90 deg about the work axis when that roll is free. (3) for grasps = the other
    segment / face pair, which are already separate candidates."""
    g, R = _ops.state_frame(ctx.state)
    final_ref, final_R = _ops.target_frame(cand['steps'][-1]['ee_target'])
    pts = _api().scene_points(ctx.oid)
    lo = np.minimum(g[:2], final_ref[:2]) - 0.05
    hi = np.maximum(g[:2], final_ref[:2]) + 0.05
    inside = pts[(pts[:, 0] > lo[0]) & (pts[:, 0] < hi[0]) & (pts[:, 1] > lo[1]) & (pts[:, 1] < hi[1])] if len(pts) else pts
    top = float(np.percentile(inside[:, 2], 99)) if len(inside) > 20 else final_ref[2]
    # (2b) turn the jaw about the work-end axis: free for an empty hand (about the tool axis) or when the stage spec
    # says the held part's roll is free (free_roll: true, e.g. a tube); a grasp instead tries its other face pair /
    # segment, which are separate candidates already (6.2.1)
    held = (ctx.state.get('held_width_estimate_mm') or 0) > 0
    jaw_ok = cand['kind'] != 'grasp' and (not held or ctx.stage_spec.get('free_roll'))
    # a candidate whose work axis was aligned with the target axis must keep it: no tilt (the jaw turn keeps it)
    aligned = (cand.get('work_target') or {}).get('axis') is not None
    kinds = ('raised_waypoint',) + (() if aligned else ('tilt+20', 'tilt-20')) + (('jaw+90', 'jaw-90') if jaw_ok else ())
    for kind in kinds:
        c = copy.deepcopy(cand)
        if kind.startswith('jaw'):
            ang = 90.0 if kind == 'jaw+90' else -90.0
            rel = ctx.relation() or {}
            w_ax = (rel.get('work_end') or {}).get('axis')
            if held and w_ax is not None:
                axis_w = R.T @ np.asarray(w_ax, float)          # work axis in the gripper frame: travels with the hand
                piv_l = R.T @ (np.asarray(rel['work_end']['point'], float) - g)
            else:
                axis_w, piv_l = np.array([1.0, 0, 0]), _ops.FRONT_TIP
            new_steps = []
            for s in c['steps']:
                ref, Rs = _ops.target_frame(s['ee_target'])
                piv = ref + Rs @ piv_l
                Q = _ops.rodrigues(Rs @ axis_w, np.radians(ang))
                new_steps.append(dict(s, ee_target=_ops.target_dict(piv + Q @ (ref - piv), Q @ Rs)))
            c['steps'] = new_steps
            c['ee_target'] = new_steps[-1]['ee_target']
            c['rationale'] += f'; jaw turned {ang:+.0f} deg about the work axis'
        elif kind == 'raised_waypoint':
            via_z = max(top + 0.06, g[2], final_ref[2] + 0.05)
            via = _ops.target_dict(np.r_[(g[:2] + final_ref[:2]) / 2, via_z], R)
            c['steps'] = [_step(via, None, 0, 'hand raised above the highest visible obstacle on the way')] + c['steps']
            c['prefer_last_two'] = False
            c['rationale'] += f'; added a waypoint at z {via_z:.3f} (obstacle top {top:.3f} + 6 cm)'
        else:
            ang = 20.0 if kind == 'tilt+20' else -20.0
            Q = _ops.rodrigues(final_R[:, 1], np.radians(ang))
            new_steps = []
            for s in c['steps']:
                ref, Rs = _ops.target_frame(s['ee_target'])
                piv = final_ref + final_R @ _ops.FRONT_TIP  # keep the fingertips where they were
                s2 = dict(s, ee_target=_ops.target_dict(piv + Q @ (ref - piv), Q @ Rs))
                new_steps.append(s2)
            c['steps'] = new_steps
            c['ee_target'] = new_steps[-1]['ee_target']
            c['rationale'] += f'; approach tilted {ang:+.0f} deg about the jaw'
        c['replacement'] = kind
        yield c


def _has_body(p):
    """A measured body (box-able), not a point feature such as a held-transform lip/base."""
    return all(k in p for k in ('center_xy', 'axes', 'top_z', 'extent_mm')) and 'major' in (p.get('extent_mm') or {})


def _check(ctx, cand, margin, own_points):
    """Workspace (rough), clearance with replacement chain, holding-motion durations, visibility. Returns (cand, ok)."""
    checks = {'ik': 'checked_by_controller_on_submit'}
    issues = []
    for s in cand['steps']:
        issues += _workspace(ctx.arm, _ops.target_frame(s['ee_target'])[0])
    checks['workspace'] = issues or 'ok (rough)'
    st = ctx.state
    gap = float(st.get('held_width_estimate_mm') or st.get('commanded_gap_mm') or 0) / 1000
    if cand['kind'] == 'grasp':
        gap = cand['source']['opening_mm'] / 1000
    excl = own_points
    if cand.get('intended_contact'):  # insert/place: the contacted target part is not an obstacle
        rel = ctx.relation()
        tp = (rel or {}).get('frame', {}).get('origin')
        intended = (ctx.spec.get('clearance') or {}).get('intended_contact') or {}
        names = intended.get(ctx.stage) or []
        pts = [_g.part_points(_one(ctx.parts.get(n))) for n in names if _one(ctx.parts.get(n))]
        pts = [p for p in pts if p is not None and len(p)]
        if pts:
            excl = np.concatenate(pts + ([own_points] if own_points is not None and len(own_points) else []))
        elif tp is not None:
            checks['intended_contact'] = 'target point region excluded (6 cm)'
            scene = _api().scene_points(ctx.oid)
            near = scene[np.linalg.norm(scene - np.asarray(tp), axis=1) < 0.06] if len(scene) else scene
            excl = near if own_points is None else np.concatenate([near, own_points])
    sup_boxes = []
    if cand['kind'] == 'grasp':  # the support right under the part is touched on purpose (as in grasp_candidates)
        _n, p = ctx.part()
        if p and p.get('support_z') is not None:
            sup_boxes.append((np.r_[p['center_xy'], p['support_z'] - 0.01], np.eye(3), np.array([0.3, 0.3, 0.0105])))
    held_box, hp = None, None
    if cand['kind'] != 'grasp' and (st.get('held_width_estimate_mm') or 0) > 0:
        g, R = _ops.state_frame(st)
        held = _HELD.get(ctx.arm)
        rel = ctx.relation() or {}
        hp = _one(ctx.parts.get(((rel.get('work_end') or {}).get('part')) or '')) if rel else None
        if hp is None:  # the held part named in the stage spec's relation
            rname = ctx.stage_spec.get('relation')
            rdef = ((ctx.spec.get('relations') or {}).get(rname) or {}) if rname else {}
            hp = _one(ctx.parts.get((rdef.get('work_end') or {}).get('part', '')))
        if hp and not _has_body(hp) and hp.get('host'):  # a point feature (e.g. a virtual lip): use its host body
            hp = _one(ctx.parts.get(hp['host']))
        if hp and hp.get('valid') and _has_body(hp):  # measured now: its own oriented box, in the gripper frame
            c, Rb, h = _ops.part_box(hp, margin=0.002)
            held_box = (R.T @ (c - g), R.T @ Rb, h)
        elif held and held['features_local']:
            loc = np.array(list(held['features_local'].values()))
            c_l = loc.mean(0)
            h = np.maximum(np.abs(loc - c_l).max(0), 0.004) + 0.002
            held_box = (c_l, np.eye(3), h)
    tried, best = [cand], None
    n_max = int(_val((ctx.spec.get('clearance') or {}).get('max_replacements', CLEARANCE_DEFAULTS['max_replacements'])))
    queue = list(_replacements(ctx, cand))[:n_max]
    c = cand
    while True:
        cl = _path_clearance(ctx, c, gap, excl, held_box, sup_boxes)
        c['checks'] = dict(checks, clearance={k: cl.get(k) for k in ('min_clearance_mm', 'box', 'segment', 'point')},
                           clearance_margin_mm=margin)
        if cl['min_clearance_mm'] is None:
            c['checks']['clearance_unverified'] = 'nothing observable near the path; move the free wrist camera to look'
            ok = True
        else:
            ok = cl['min_clearance_mm'] >= margin
        if ok or not queue:
            break
        c = queue.pop(0)
        tried.append(c)
    if not ok:
        c['rejected_because'] = (f"clearance: {cl.get('box')} at segment {cl.get('segment')}, {cl['min_clearance_mm']:.1f} mm "
                                 f"< {margin} mm after {len(tried) - 1} replacement(s)")
    # holding-motion check: only when the task spec sets holding_limits (doc 7.2)
    lim = _api().holding_limits()
    applies = _holding_applies(ctx, hp if cand['kind'] != 'grasp' and held_box is not None else None)
    if (st.get('held_width_estimate_mm') or 0) > 0 and applies and lim.get('max_rotation_deg_per_group'):
        c['steps'], n_split = _split_rotations(st, c['steps'], lim['max_rotation_deg_per_group'])
        if n_split:
            c['rationale'] += (f"; {n_split} step(s) split: held part, rotation per group <= "
                               f"{lim['max_rotation_deg_per_group']:.0f} deg (holding_limits)")
            c['prefer_last_two'] = False
    if (st.get('held_width_estimate_mm') or 0) > 0 and applies and (lim.get('max_linear_speed_mps') or lim.get('max_angular_speed_dps')):
        prev = _ops.state_frame(st)
        for s in c['steps']:
            ref, Rs = _ops.target_frame(s['ee_target'])
            need = 0.0
            if lim.get('max_linear_speed_mps'):
                need = max(need, np.linalg.norm(ref - prev[0]) / lim['max_linear_speed_mps'])
            if lim.get('max_angular_speed_dps'):
                need = max(need, _ops.rotation_deg(prev[1], Rs) / lim['max_angular_speed_dps'])
            s['duration_s'] = round(max(s.get('duration_s') or 0, need), 2)
            prev = (ref, Rs)
        c['checks']['holding_limits'] = lim.get('source')
    # visibility (spec keep_visible: {camera, points: [work, target]})
    kv = ctx.stage_spec.get('keep_visible')
    if kv:
        tgt = (c.get('work_target') or {}).get('point')
        c['checks']['visible'] = None if tgt is None else predicted_visible(ctx, kv.get('camera', 'cam_head'),
                                                                          c['steps'][-1]['ee_target'], tgt)
    # doc 6.4 predicted fields: fingertips, finger pads, min clearance, held part pose at the final step
    pr = c.setdefault('predicted', {})
    final = c['steps'][-1]['ee_target']
    if 'fingertips' not in pr:
        pr.update(finger_geometry(final, gap * 1000))
    pr['min_clearance_mm'] = (c['checks'].get('clearance') or {}).get('min_clearance_mm')
    if held_box is not None:
        ref, Rf = _ops.target_frame(final)
        c_l, R_l, h = held_box
        pr['held_part_pose'] = {'center': (ref + Rf @ c_l).tolist(), 'axes': (Rf @ R_l).T.tolist(),
                                'half_extents_m': np.asarray(h).tolist(), 'source': 'measured box' if hp else 'held_transform'}
    return c, ok


def _holding_applies(ctx, held_part):
    """Doc 7.2 applies_to: {thickness_mm_below, or_parts}. Without applies_to the spec limits apply to every hold."""
    at = ((ctx.spec.get('holding_limits') or {}).get('applies_to')) or None
    if not at:
        return True
    names = set(at.get('or_parts') or [])
    rel = ctx.relation() or {}
    pname = (rel.get('work_end') or {}).get('part')
    if pname in names or (held_part or {}).get('name') in names:
        return True
    th = _val(at.get('thickness_mm_below'))
    t = (held_part or {}).get('thickness_mm') or ((held_part or {}).get('extent_mm') or {}).get('minor')
    if th is not None and t is not None and t < float(th):
        return True
    return held_part is None and pname is None  # unknown held part: stay on the safe side


def _split_rotations(state, steps, max_deg):
    """Split any step whose rotation from the previous pose exceeds max_deg into equal sub-steps (doc 7.2)."""
    prev = _ops.state_frame(state)
    out, n_split = [], 0
    for s in steps:
        ref, Rs = _ops.target_frame(s['ee_target'])
        ang = _ops.rotation_deg(prev[1], Rs)
        k = int(np.ceil(ang / max_deg)) if ang > max_deg else 1
        if k > 1:
            n_split += 1
            Rrel = Rs @ prev[1].T
            w = np.array([Rrel[2, 1] - Rrel[1, 2], Rrel[0, 2] - Rrel[2, 0], Rrel[1, 0] - Rrel[0, 1]])
            th = np.radians(ang)
            axis = w / (2 * np.sin(th)) if np.sin(th) > 1e-6 else np.array([0, 0, 1.0])
            if np.sin(th) <= 1e-6:  # ~180 deg: axis from the symmetric part
                M = (Rrel + np.eye(3)) / 2
                axis = _ops.unit(M[:, int(np.argmax(np.diag(M)))])
            for i in range(1, k + 1):
                Ri = _ops.rodrigues(axis, th * i / k) @ prev[1]
                pi = prev[0] + (ref - prev[0]) * i / k
                sub = dict(s, ee_target=_ops.target_dict(pi, Ri))
                g_when = (s.get('gripper') or {}).get('when', 'after')
                if (g_when == 'before' and i > 1) or (g_when != 'before' and i < k):
                    sub.pop('gripper', None)
                if i < k:
                    sub['expectation'] = f'held part still between the fingers after {ang * i / k:.0f} of {ang:.0f} deg'
                out.append(sub)
        else:
            out.append(s)
        prev = (ref, Rs)
    return out, n_split


def predicted_visible(ctx, camera, ee_target, point):
    """Will `point` be inside `camera` at the planned pose? Wrist cameras move rigidly with their gripper."""
    st = _obs.state(ctx.oid)
    cal = st['calibration'][camera]
    c2w = np.asarray(cal['camera_to_world'], float)
    if camera.endswith('_wrist'):
        arm = camera.split('_')[1]
        if arm == ctx.arm:
            g, R = _ops.state_frame(st['state'][arm])
            T_cam_g = np.eye(4)
            T_cam_g[:3, :3] = R.T @ c2w[:3, :3]
            T_cam_g[:3, 3] = R.T @ (c2w[:3, 3] - g)
            ref, Rt = _ops.target_frame(ee_target)
            c2w = np.eye(4)
            c2w[:3, :3] = Rt @ T_cam_g[:3, :3]
            c2w[:3, 3] = ref + Rt @ T_cam_g[:3, 3]
    uv, d = _g.project(np.asarray(point, float)[None], cal['K'], c2w)
    u, v = np.asarray(uv).reshape(-1)[:2]
    H, W = _obs.image(camera, ctx.oid).shape[:2]
    return bool(d[0] > 0 and 0 <= u < W and 0 <= v < H)


# ============================================================================= propose_work_target (doc 6)
SEVERE_UNKNOWN = ('not_held', 'axis3d_unreliable', 'slip_unverified')


def _measurement_flags(ctx, method):
    """Problems in the measurements a proposal is built on (ambiguous masks, implausible geometry
    and camera disagreement must not pass as valid=True with needs_agent=[] while proposals are built on them)."""
    flags = []
    names = set()
    if method.startswith('grasp'):
        n, _p = ctx.part()
        if n:
            names.add(n)
    rel = ctx.relation()
    if rel:
        for side in ('work_end', 'target'):
            pn = ((rel.get(side) or {}).get('part'))
            if pn:
                names.add(pn)
        flags += [f'relation: {u}' for u in rel.get('unknowns') or [] if str(u).startswith(SEVERE_UNKNOWN)]
        flags += [f'relation: {x}' for x in rel.get('needs_agent') or []]
        rdef = ((ctx.spec.get('relations') or {}).get(ctx.stage_spec.get('relation')) or {})
        for side in ('work_end', 'target'):
            pn = (rdef.get(side) or {}).get('part')
            if pn:
                names.add(pn)
    for n in sorted(names):
        p = _one(ctx.parts.get(n))
        if p is None:
            continue
        if not p.get('valid'):
            flags.append(f'{n}: not valid' + (f" ({'; '.join(p.get('needs_agent') or [])[:160]})" if p.get('needs_agent') else ''))
            continue
        for x in p.get('needs_agent') or []:
            if method == 'grasp_thin_from_top' and 'thin flat part' in x:
                continue  # expected for this method; it decides itself
            flags.append(f'{n}: {x}')
    seen, out = set(), []
    for f in flags:
        if f not in seen:
            seen.add(f)
            out.append(f[:300])
    return out


def propose_work_target(stage, parts, relations=None, arm=None, options=None, observation_id=None):
    """Candidate work-end targets for a stage, checked and ranked, as sparse three-point targets (doc 6).

    stage: a shared method name: grasp_two_faces,
      grasp_thin_from_top, lift_test, align_above, guarded_insert_step, place_on_support,
      rotate_about_axis.
    parts: measure_parts result (or {name: PartGeometry}); relations: {name: measure_work_relation result};
    options: agent parameter choices, applied only inside the spec's allowed ranges (rejected otherwise, listed in
      rejected_options); tolerances may only be tightened.
    Each candidate: id, work_target, ee_target, steps (each with ee_target, gripper, duration_s), predicted, checks
    (workspace, clearance with up to max_replacements replacements, holding limits, visibility), rationale.
    Use prop.as_group(id) / prop.as_plan(id) for submit_trajectory drafts. Nothing is submitted.
    """
    t0 = time.time()
    oid = observation_id
    task = _obs.state(oid).get('task')
    spec = load_spec(task)
    res = TargetProposal(stage=stage, arm=arm, candidates=[], rejected=[], recommended=None, needs_agent=[], unknowns=[],
                         notes=[], applied_options={}, rejected_options=[])
    if spec.get('_errors'):
        res['needs_agent'] += ['spec rejected: ' + e for e in spec['_errors'][:3]]
        spec = {}
    stage_spec = dict((spec.get('stages') or {}).get(stage) or {})
    options = dict(options or {})
    for k in ('part', 'relation', 'held_by', 'align', 'keep_visible', 'receiver_lift_test_first', 'free_roll'):  # selectors
        if k in options:
            stage_spec[k] = options.pop(k)
    method = stage_spec.get('method', stage)
    res['method'] = method
    if arm not in ARMS:
        res['needs_agent'].append('arm must be "left" or "right"')
        return res
    params, applied, rejected = resolve_params(method, stage_spec, options)
    res['applied_options'], res['rejected_options'] = applied, rejected
    fn = SHARED_METHODS.get(method)
    res['method_source'] = 'shared'
    if fn is None:
        res['needs_agent'].append(f'unknown stage/method {method!r}; shared methods: {sorted(SHARED_METHODS)}')
        _api()._log('propose_work_target', {'stage': stage, 'arm': arm}, dict(res), t0)
        return res
    ctx = Ctx(stage, method, parts, relations, arm, params, stage_spec, spec, oid)
    try:
        raw = fn(ctx) or []
    except Exception as exc:  # noqa: BLE001
        import traceback
        res['needs_agent'].append(f'{method} raised {type(exc).__name__}: {exc}')
        res['notes'].append(traceback.format_exc(limit=3)[-800:])
        raw = []
    flags = _measurement_flags(ctx, method)
    margin = float(_val((spec.get('clearance') or {}).get('clearance_margin_mm', CLEARANCE_DEFAULTS['clearance_margin_mm'])))
    name, part = ctx.part() if method.startswith('grasp') else (None, None)
    own = _g.part_points(part) if part else None
    for i, c in enumerate(raw):
        c.setdefault('steps', [_step(c['ee_target'])])
        c, ok = _check(ctx, c, margin, own)
        c['id'] = f'c{i}'
        (res['candidates'] if ok else res['rejected']).append(c)
    if not res['candidates'] and res['rejected']:
        res['needs_agent'].append('all candidates failed the clearance check: ' + res['rejected'][0]['rejected_because'])
    # rank (doc 6.3 step 3): passed workspace first, then the method score (motion from the current pose is part of
    # it), then fewer replacements, then the larger clearance margin
    def key(c):
        ws = 0 if c['checks'].get('workspace') == 'ok (rough)' else 1
        mc = (c['checks'].get('clearance') or {}).get('min_clearance_mm')
        return (ws, -round(float(c.get('score') or 0), 1), 1 if c.get('replacement') else 0, -(mc if mc is not None else 0))
    res['candidates'].sort(key=key)
    for i, c in enumerate(res['candidates']):
        c['id'] = f'c{i}'
        c.pop('source', None)
    for c in res['rejected']:
        c.pop('source', None)
    for k in ('candidates', 'rejected'):  # plain JSON types (the agent may json.dumps the proposal)
        res[k] = json.loads(json.dumps(res[k], default=_api()._jsonable))
    res['recommended'] = res['candidates'][0]['id'] if res['candidates'] else None
    if flags:  # the proposal stands on these measurements: say so on the result and on every candidate
        res['measurement_flags'] = flags
        res['needs_agent'] += [f'measurement: {f}' for f in flags]
        for c in res['candidates'] + res['rejected']:
            c['measurement_flags'] = flags
    res['needs_agent'] += ctx.needs_agent
    res['unknowns'] += ctx.unknowns
    res['notes'] += ctx.notes
    try:
        res['overlay_path'] = _overlay(res, arm, oid)
    except Exception:  # noqa: BLE001 - the overlay is a convenience
        res['overlay_path'] = None
    _api()._log('propose_work_target', {'stage': stage, 'method': method, 'arm': arm, 'options': options},
                {k: v for k, v in res.items() if k != 'candidates'} | {'candidates': [
                    {k: c.get(k) for k in ('id', 'rationale', 'checks', 'predicted')} for c in res['candidates']]}, t0)
    return res


def _brief_part(p):
    p = _one(p)
    if not p:
        return {'found': False}
    out = {k: p.get(k) for k in ('valid', 'state', 'thickness_mm') if p.get(k) is not None}
    if p.get('valid'):
        out['center'] = [round(float(x), 4) for x in p['position']['value']] if p.get('position') else None
        out['top_z'] = round(float(p['top_z']), 4)
    issues = list(p.get('needs_agent') or []) + list(p.get('issues') or [])
    if issues:
        out['issues'] = [str(x)[:140] for x in issues[:4]]
    return out


def _brief_value(v):
    if isinstance(v, dict) and 'value' in v:
        val = v['value']
        if isinstance(val, float):
            val = round(val, 2)
        elif isinstance(val, list):
            val = [round(x, 2) if isinstance(x, float) else x for x in val]
        return val if v.get('sigma') is None else {'v': val, 'sigma': round(float(v['sigma']), 2)}
    return v


def operate(stage, arm, parts=None, options=None, relation=None, observation_id=None):
    """One operation in one call (design 0.2 steps 2-5): measure the stage's parts, measure its relation, propose,
    and draft the plan. Saves model round trips (three to four run_python calls per operation triple the cost).

    stage: a shared method name with parts/relation given. parts: None = the parts the
    stage and its relation name in the spec (measured now), a list of part specs for measure_parts, or a
    measure_parts result already taken this observation. relation: override the stage's relation (name or dict).
    Returns {'summary': short dict to print, 'plan': as_plan draft of the recommended candidate or None,
    'proposal', 'relation', 'parts'} (the last three are the full results). Nothing is submitted.
    """
    oid = observation_id
    spec = load_spec()
    st = dict((spec.get('stages') or {}).get(stage) or {})
    rel_name = relation if relation is not None else st.get('relation')
    rdef = ((spec.get('relations') or {}).get(rel_name) or {}) if isinstance(rel_name, str) else (rel_name or {})
    if parts is None or isinstance(parts, list):
        names = parts
        if names is None:
            names = []
            for n in (st.get('part'), (rdef.get('work_end') or {}).get('part'), (rdef.get('target') or {}).get('part')):
                if n and n not in names:
                    names.append(n)
        r = _api().measure_parts(names, observation_id=oid) if names else {'parts': {}, 'needs_agent': []}
    else:
        r = parts
    rels = {}
    if rel_name:
        key = rel_name if isinstance(rel_name, str) else 'relation'
        rels[key] = measure_work_relation(rel_name, r, arm=arm, stage=stage, observation_id=oid)
    prop = propose_work_target(stage, r, rels, arm=arm, options=options, observation_id=oid)
    plan = None
    if prop.get('recommended'):
        try:
            plan = prop.as_plan(prop['recommended'])
        except Exception as exc:  # noqa: BLE001
            prop['needs_agent'].append(f'as_plan failed: {exc}')
    rel = next(iter(rels.values()), None)
    summary = {'stage': stage, 'method': prop.get('method'),
               'parts': {n: _brief_part(p) for n, p in (r.get('parts') or {}).items()}}
    if rel is not None:
        summary['relation'] = {'values': {k: _brief_value(v) for k, v in rel['values'].items()},
                               'within_tolerance': rel['within_tolerance'], 'unknowns': rel['unknowns'][:4]}
    summary['candidates'] = [{'id': c['id'], 'rationale': c['rationale'][:160], 'n_steps': len(c['steps']),
                              'clearance_mm': (c['checks'].get('clearance') or {}).get('min_clearance_mm')}
                             for c in prop['candidates'][:3]]
    summary['rejected'] = [c.get('rejected_because', '')[:140] for c in prop['rejected'][:2]]
    summary['recommended'] = prop.get('recommended')
    if prop.get('recommended'):
        summary['steps_after_this_plan'] = prop.remaining_steps(prop['recommended'])
    summary['needs_agent'] = list(dict.fromkeys((r.get('needs_agent') or []) + prop['needs_agent']))[:6]
    summary['overlay'] = prop.get('overlay_path')
    return {'summary': summary, 'plan': plan, 'proposal': prop, 'relation': rel, 'parts': r}


def _overlay(res, arm, oid):
    """Head + active wrist images with the current grasp point (white) and each candidate's final target (numbered)."""
    import cv2
    api = _api()
    st = _obs.state(oid)
    tiles = []
    for cam in ('cam_head', f'cam_{arm}_wrist'):
        img = _obs.image(cam, oid)[:, :, ::-1].copy()
        cal = st['calibration'][cam]
        g = np.asarray(st['state'][arm]['grasp_point'], float)
        pts = [('now', g, (255, 255, 255))] + [(c['id'], _ops.target_frame(c['steps'][-1]['ee_target'])[0], (0, 220, 0))
                                              for c in res['candidates']] + \
              [(c.get('id', 'x'), _ops.target_frame(c['steps'][-1]['ee_target'])[0], (0, 0, 230)) for c in res['rejected'][:3]]
        for label, p, col in pts:
            uv, d = _g.project(p[None], cal['K'], cal['camera_to_world'])
            u, v = np.asarray(uv).reshape(-1)[:2]
            if d[0] > 0 and np.isfinite(u) and 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
                cv2.circle(img, (int(u), int(v)), 5, col, 2)
                cv2.putText(img, label, (int(u) + 6, int(v) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        tiles.append(img)
    mosaic = np.concatenate(tiles, 1)
    s = 768 / max(mosaic.shape[:2])
    mosaic = cv2.resize(mosaic, (int(mosaic.shape[1] * s), int(mosaic.shape[0] * s)))
    d = Path(api._CFG['log_dir'])
    d.mkdir(parents=True, exist_ok=True)
    path = d / f'{api._SEQ[0] + 1:04d}_proposal.jpg'
    cv2.imwrite(str(path), mosaic)
    return str(path)
