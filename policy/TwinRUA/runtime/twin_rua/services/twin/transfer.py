"""End-pose-first grasp search using only measured Twin geometry and native previews."""
from dataclasses import dataclass
from itertools import zip_longest
from math import hypot
import numpy as np
from scipy.spatial.transform import Rotation
from twin_rua.services.environment.contracts import JointCommand, JointTarget, PreviewRequest, RequestRejected
from twin_rua.tools.gripper.opening import native_opening
from twin_rua.tools.gripper.provider import MAX_PREVIEW_CANDIDATES
from .grasp import _approach_axes, _site, closure_blocked, finger_bounds, projected_width
from .validation import usable

MIN_MIDAIR_HANDOVER_LENGTH_M = 0.12
THIN_MIDAIR_MAX_THICKNESS_M = 0.006
THIN_MIDAIR_MIN_SPAN_M = 0.020
MIN_MIDAIR_HANDOVER_SEPARATION_M = 0.010
MIN_MIDAIR_HANDOVER_END_MARGIN_M = 0.004
TABLE_RELAY_GUIDANCE = (
    "Default to 2-stage tabletop relay (mid-air handover is reserved strictly for confirmed quality='fit' "
    "elongated spans >= 0.12 m, or thin-profile planar parts <= 0.006 m thick whose standing grasp profile "
    "is unstable if laid flat on support): pick an unobstructed central tabletop relay pose [x≈0,y,z,0,0,yaw] in OBJECT frame "
    "reachable by both arms, run coupled pick-place (uid+place_pose) to place there and withdraw clear, "
    "locate on the post-release snapshot, then run coupled pick-place with the other arm to the final target."
)

@dataclass(eq=False)
class Grip:
    arm: str
    offset: np.ndarray
    axes: np.ndarray
    gap: float
    width: float
    interval: tuple
    bounds: np.ndarray

    def tcp(self, xyz, rotation):
        return _site(xyz + rotation @ self.offset, rotation @ self.axes)

    def above(self, xyz, rotation, support):
        low = (self.bounds * (rotation @ self.axes)[2]).min(axis=1).sum(axis=1).min()
        return xyz[2] + rotation[2] @ self.offset + low >= support + .002

def _usable_for_transfer(row, *, advisory=False, is_ultra_thin=False):
    if usable(row, advisory=advisory):
        return True
    if not is_ultra_thin:
        return False
    if (not row or row.get('merged_into') or row.get('admission', {}).get('state') == 'rejected'
            or not row.get('pose_valid', True) or row.get('edge_censored')
            or row.get('tracking') in ('lost', 'uncertain', 'occluded', 'historical')
            or not row.get('visible_cameras') or row.get('quality') not in ('conditional', 'fit')):
        return False
    return bool(row.get('multiview_depth') or len(row.get('views') or {}) >= 2
                or (row.get('asset') or {}).get('status') == 'supported')

def _grip_3d_clearance(a: Grip, b: Grip) -> float:
    def _aabbs(g: Grip):
        corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])
        boxes = []
        for seg in g.bounds:
            pts_tcp = np.column_stack([seg[corners[:, d], d] for d in range(3)])
            pts_obj = pts_tcp @ g.axes.T + g.offset
            boxes.append((pts_obj.min(axis=0), pts_obj.max(axis=0)))
        return boxes
    ba, bb = _aabbs(a), _aabbs(b)
    if not ba or not bb:
        return 0.0
    best = np.inf
    for lo1, hi1 in ba:
        for lo2, hi2 in bb:
            gap_vec = np.maximum(0.0, np.maximum(lo1 - hi2, lo2 - hi1))
            best = min(best, float(np.linalg.norm(gap_vec)))
    return float(best)

def transfer(ep, req, rows, free, options, state, sid):
    row = rows.get(req['uid'], {})
    size = np.asarray(row.get('size_m'), float)
    center, goal = np.asarray(row.get('xyz_m'), float), np.asarray(req['target_pose'], float)
    size_valid = size.shape == (3,) and np.isfinite(size).all() and min(size) > 0
    is_ultra_thin = bool(
        size_valid
        and min(size) <= THIN_MIDAIR_MAX_THICKNESS_M
        and float(size.max()) >= THIN_MIDAIR_MIN_SPAN_M
        and float(np.median(size)) >= 0.014
    )
    thin_confirmed = bool(
        is_ultra_thin
        and not row.get('edge_censored')
        and (row.get('multiview_depth') or len(row.get('views') or {}) >= 2
             or (row.get('asset') or {}).get('status') == 'supported')
        and row.get('quality') in ('conditional', 'fit')
        and row.get('pose_valid', True) is not False
    )
    advisory = (
        not thin_confirmed
        and (row.get('quality') in ('coarse', 'weak')
             or (row.get('quality') == 'conditional' and not row.get('edge_censored')
                 and (row.get('asset') or {}).get('status') == 'provisional'))
        and row.get('measurement_snapshot') == sid
        and req['uid'] not in getattr(ep.twin, 'contact_since_fit', ())
    )
    if (not _usable_for_transfer(row, advisory=advisory, is_ultra_thin=is_ultra_thin)
            or row.get('held_by') or row.get('identity_state') == 'unresolved'
            or (row.get('attachment') or {}).get('state') in ('candidate', 'confirmed', 'suspect')
            or not size_valid or center.shape != (3,) or not np.isfinite(center).all()
            or goal.shape != (6,) or not np.isfinite(goal).all() or req.get('arm') and req['arm'] not in ep.state.arms):
        raise RequestRejected('Use a measured, unheld object, a finite goal and an available arm name.')
    try:
        quat = np.asarray(row.get('quaternion_wxyz'), float)
        if quat.shape != (4,) or not np.isfinite(quat).all():
            raise ValueError
        norm = hypot(*quat)
        if not 1e-9 < norm < np.inf:
            raise ValueError
        initial = Rotation.from_quat(quat / norm, scalar_first=True).as_matrix()
    except (TypeError, ValueError, OverflowError):
        raise RequestRejected('Measure the current object orientation first.') from None
    final = Rotation.from_euler('xyz', goal[3:]).as_matrix()
    support = row.get('support_z_m')
    if support is None:
        support = getattr(ep.twin, 'table_support_z_m', None)
    if support is None:
        support = center[2] - abs(initial[2]) @ size/2
    k = size.argmax()
    long, length = np.eye(3)[k], size[k]
    clear = np.asarray(req.get('keep_clear_axis', long), float)
    if clear.shape != (3,) or not np.isfinite(clear).all() or abs(clear[k]) <= .99*np.linalg.norm(clear):
        raise RequestRejected('keep_clear_axis must point along the signed object-local long axis.')
    sign = np.sign(clear[k])
    reserve = req.get('clearance_m', .2*length) if 'keep_clear_axis' in req else 0
    tools, hands = ep.reach_tools, (getattr(ep.twin, 'robot', None) or {}).get('arms', {})
    models = getattr(tools, 'opening_models', {})
    results = dict(executed_native_steps=0)

    def preview(moves):
        for i in range(0, len(moves), MAX_PREVIEW_CANDIDATES):
            batch = moves[i:i+MAX_PREVIEW_CANDIDATES]
            response = tools.preview_candidates([dict(targets=m, **options) for m in batch])
            if response.get('state_version', state) != state or ep.state.state_version != state:
                raise RequestRejected('State changed during transfer preview. Recheck the current snapshot.')
            results.update({k:v for k,v in response.items() if k != 'results'})
            for move, report in zip(batch, response['results'], strict=True):
                val = (min(report.get('targets', {}).get(t['arm'], {}).get('min_margin_rad') or 0 for t in move) if report['evaluated'] and report['feasible'] else None)
                yield val, report

    def grips(arm, donor=False):
        hand = hands.get(arm, {}).get('hand', {})
        model = models.get(arm) or hand.get('opening_model', {})
        if not model.get('max_opening_m'):
            return
        # Express both goal-down and pick-down options in the object's frame.
        seen = []
        for rotation in ([initial] if donor else [final, initial]):
            direction = -rotation[2]
            jaw = np.cross(direction, long)
            if abs(direction[k]) > .9 and length >= 1.8*np.median(size):
                # Reach the side of an upright shaft without driving the palm through its end.
                origin = center if rotation is initial else goal[:3]
                toward = rotation.T @ (origin - free[arm]['control_pose']['position'])
                direction = toward - long*toward[k]
                if np.linalg.norm(direction) < 1e-6:
                    direction = np.eye(3)[(k+1)%3]
                jaw = np.cross(direction, long)
            elif np.linalg.norm(jaw) < 1e-6:
                jaw = np.eye(3)[size.argmin() if size.argmin() != k else (k+1)%3]
            # Jaw signs are interchangeable. Order side grips by world up at pickup,
            # retaining the alternate branch for reach and end-pose constraints.
            if initial[2] @ np.cross(direction, jaw) < -1e-8:
                jaw = -jaw
            for flip in (1, -1):
                axes = _approach_axes(direction, flip*jaw)
                if any(np.allclose(axes, other) for other in seen):
                    continue
                seen.append(axes)
                width = projected_width(row, axes[:, 1], size)
                gap = float(min(width + .014, model['max_opening_m']))
                if gap < width + .002 or width <= model.get('min_opening_m', 0):
                    continue
                bounds = np.concatenate([finger_bounds(hand, g) for g in (gap, width)])
                if not len(bounds) or not np.isfinite(bounds).all() or np.any(bounds[:,0] > bounds[:,1]):
                    continue
                ends = bounds * axes[k]
                low, high = ends.min(axis=1).sum(axis=1).min(), ends.max(axis=1).sum(axis=1).max()
                descent = -(initial[2] @ axes[:,0])
                pad_depth = 0.
                if abs(initial[2,k])*length/2 <= .002 and descent > .99:
                    low_z = (bounds * (initial @ axes)[2]).min(axis=1).sum(axis=1).min()
                    pads = finger_bounds(hand, width, pads=True)
                    if len(pads):
                        pad_depth = pads[:,1,0].min()
                for fraction in ((.28, -.28) if donor else (0, -.28, .28)):
                    site = long*(sign*fraction*length)
                    # A small tip-floor correction stays inside the contact pads and travels with the grip.
                    if pad_depth > 0:
                        lift = (support + .002 - center[2] - initial[2] @ site - low_z) / descent
                        if 0 < lift <= pad_depth:
                            site -= axes[:,0]*min(lift + 1e-9, pad_depth)
                    band = (site[k] + low, site[k] + high)
                    if not donor and reserve and max(sign*x for x in band) > length/2-reserve:
                        continue
                    yield Grip(arm, site, axes, gap, width, band, bounds)
        if is_ultra_thin:
            thin_idx = int(size.argmin())
            thin_axis = np.eye(3)[thin_idx]
            min_open = float(model.get('min_opening_m', 0.))
            for p_idx in range(3):
                if p_idx == thin_idx or size[p_idx] < 0.014:
                    continue
                for side_sign in (1., -1.):
                    in_dir = side_sign * np.eye(3)[p_idx]
                    for flip in (1, -1):
                        axes = _approach_axes(in_dir, flip * thin_axis)
                        if any(np.allclose(axes, other) for other in seen):
                            continue
                        seen.append(axes)
                        raw_w = projected_width(row, axes[:, 1], size)
                        width = max(raw_w, min_open + .0004)
                        gap = float(min(max(width + .016, .018), model['max_opening_m']))
                        if gap < width + .002:
                            continue
                        bounds = np.concatenate([finger_bounds(hand, g) for g in (gap, width)])
                        if not len(bounds) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] > bounds[:, 1]):
                            continue
                        ends = bounds * axes[k]
                        low, high = ends.min(axis=1).sum(axis=1).min(), ends.max(axis=1).sum(axis=1).max()
                        tip_x = float(bounds[:, 1, 0].max())
                        span_p = float(size[p_idx])
                        bite = min(0.006, 0.23 * span_p)
                        site = -(0.5 * span_p - bite + tip_x) * in_dir
                        band = (site[k] + low, site[k] + high)
                        if not donor and reserve and max(sign * x for x in band) > length / 2 - reserve:
                            continue
                        yield Grip(arm, site, axes, gap, width, band, bounds)

    def target(grip, pose, opening=True):
        if not models:
            return dict(arm=grip.arm, pose=pose, gripper=float(opening))
        return dict(arm=grip.arm, pose=pose, gripper_opening_m=grip.gap if opening else grip.width)

    # Interleave arms so a successful first batch needs only one native request.
    choices = [[g for g in grips(a) if g.above(goal, final, support)] for a in free]
    receivers = [g for group in zip_longest(*choices) for g in group if g is not None]
    reachable, plans = [], []
    batch = MAX_PREVIEW_CANDIDATES // 2
    for i in range(0, len(receivers), batch):
        group = receivers[i:i+batch]
        direct = [g for g in group if initial[2] @ g.axes[:,0] <= .01 and g.above(center, initial, support)]
        moves = [[target(g, g.tcp(goal[:3], final), False)] for g in group]
        moves.extend([target(g, g.tcp(center, initial))] for g in direct)
        scores = iter(preview(moves))
        margins = {g:next(scores)[0] for g in group}
        reachable.extend((g, margins[g]) for g in group if margins[g] is not None)
        for g, (pick, report) in zip(direct, scores):
            if closure_blocked(report, g.arm):
                continue
            if pick is not None and (end := margins[g]) is not None:
                plans.append(dict(arm=g.arm, pick_pose=g.tcp(center, initial), final_pose=g.tcp(goal[:3], final),
                                  recommended_opening_m=g.gap, min_margin_rad=min(pick, end)))
        if plans and not req.get('force_handover') and ('arm' not in req or any(p['arm'] == req['arm'] for p in plans)):
            break
    feasible = bool(plans)
    if not plans or req.get('force_handover'):
        plans = []
        geometry_confirmed = (
            not advisory
            and row.get('quality') == 'fit'
            and (row.get('asset') or {}).get('geometry_quality', 'fit') == 'fit'
            and row.get('pose_valid', True) is not False
        )
        if not is_ultra_thin and not geometry_confirmed:
            if hands and free:
                results['handover_rejected_reason'] = 'uncertain_geometry_use_table_relay'
                results['relay_guidance'] = TABLE_RELAY_GUIDANCE
        elif not is_ultra_thin and length < MIN_MIDAIR_HANDOVER_LENGTH_M:
            if hands and free:
                results['handover_rejected_reason'] = 'compact_object_use_table_relay'
                results['relay_guidance'] = TABLE_RELAY_GUIDANCE
        elif is_ultra_thin and not thin_confirmed:
            if hands and free:
                results['handover_rejected_reason'] = 'uncertain_geometry_use_table_relay'
                results['relay_guidance'] = TABLE_RELAY_GUIDANCE
        else:
            half_span_limit = 0.5 * length - MIN_MIDAIR_HANDOVER_END_MARGIN_M
            donors = [g for a in free if any(r.arm != a for r,_ in reachable) for g in grips(a, True)
                      if g.above(center, initial, support)]
            picks = preview([[target(g, g.tcp(center, initial))] for g in donors])
            pairs = []
            for first, (p, report) in zip(donors, picks):
                if p is None or closure_blocked(report, first.arm):
                    continue
                if not is_ultra_thin and (first.interval[0] < -half_span_limit - 1e-9 or first.interval[1] > half_span_limit + 1e-9):
                    continue
                for second, m in reachable:
                    if first.arm == second.arm:
                        continue
                    if not is_ultra_thin:
                        if second.interval[0] < -half_span_limit - 1e-9 or second.interval[1] > half_span_limit + 1e-9:
                            continue
                        separation = max(first.interval[0]-second.interval[1], second.interval[0]-first.interval[1])
                        if separation < MIN_MIDAIR_HANDOVER_SEPARATION_M:
                            continue
                    else:
                        axial_sep = max(first.interval[0]-second.interval[1], second.interval[0]-first.interval[1])
                        in_span = (first.interval[0] >= -half_span_limit - 1e-9 and first.interval[1] <= half_span_limit + 1e-9
                                   and second.interval[0] >= -half_span_limit - 1e-9 and second.interval[1] <= half_span_limit + 1e-9)
                        finger_sep = _grip_3d_clearance(first, second)
                        if in_span and axial_sep >= MIN_MIDAIR_HANDOVER_SEPARATION_M and finger_sep >= MIN_MIDAIR_HANDOVER_SEPARATION_M:
                            separation = float(max(axial_sep, finger_sep))
                        elif float(first.axes[:, 0] @ second.axes[:, 0]) <= 0.15 and finger_sep >= MIN_MIDAIR_HANDOVER_SEPARATION_M:
                            separation = float(finger_sep)
                        else:
                            continue
                    pairs.append((first, second, min(p,m), separation))
            pairs.sort(key=lambda x: (x[1].arm != req.get('arm'), -x[2], -x[3]))
            def _cmd(grip, opened):
                return (native_opening(grip.gap if opened else grip.width, models[grip.arm])[0] if (models or {}).get(grip.arm, {}).get('kind') == 'affine_pad_gap_v1' else float(opened))
            def _stages_ok(a, b, give, rot, rep):
                targs = (rep or {}).get('targets') or {}
                if closure_blocked(rep, b.arm):
                    return False
                qa, qb = targs.get(a.arm, {}).get('solution_joints'), targs.get(b.arm, {}).get('solution_joints')
                if qa is None or qb is None: return True
                ret = _site(np.array(give[:3]) - .05 * (rot @ a.axes)[:, 0], rot @ a.axes)
                ret_margin, rr = next(iter(preview([[target(a, ret, True)]])))
                if ret_margin is None:
                    return False
                qr = (rr or {}).get('targets', {}).get(a.arm, {}).get('solution_joints') or free[a.arm].get('joints')
                if qr is None: return False
                ac, ao, bc, bo = _cmd(a, False), _cmd(a, True), _cmd(b, False), _cmd(b, True)
                base = {
                    k: JointTarget(
                        joints=v['joints'] if isinstance(v, dict) else v.joints,
                        gripper=(v.get('gripper_command', 1.) if isinstance(v, dict) else (1. if v.gripper_command is None else v.gripper_command)),
                    )
                    for k, v in ep.state.arms.items()
                    if k not in (a.arm, b.arm) and (v.get('joints') if isinstance(v, dict) else getattr(v, 'joints', None))
                }
                cmds = [JointCommand(arms={**base, a.arm: JointTarget(joints=qa1, gripper=ag), b.arm: JointTarget(joints=qb, gripper=bg)}) for qa1, ag, bg in ((qa, ac, bo), (qa, ac, bc), (qa, ao, bc), (qr, ao, bc))]
                return all(t.get('feasible', True) for t in ep.env.preview(PreviewRequest(commands=cmds, expected_state_version=state)).get('transitions', ()))
            rots = (initial, final, Rotation.from_euler('z', np.pi/2).as_matrix() @ initial, Rotation.from_euler('z', -np.pi/2).as_matrix() @ initial, Rotation.from_euler('z', np.pi).as_matrix() @ initial, Rotation.from_euler('z', np.pi/2).as_matrix() @ initial)
            for n, rot in enumerate(rots):
                trials, moves = [], []
                for a, b, margin, clearance in pairs:
                    wrists = np.array([free[g.arm]['control_pose']['position'] for g in (a, b)])
                    middle = (center + goal[:3])/2 if n == 1 else wrists.mean(axis=0) + ([0, 0, .05] if n == 5 else 0)
                    middle[2] = max(middle[2], support + abs(rot[2]) @ size/2 + .10)
                    if not all(g.above(middle, rot, support) for g in (a,b)): continue
                    give, take = a.tcp(middle, rot), b.tcp(middle, rot)
                    pre_take = _site(np.array(take[:3]) - .035 * (rot @ b.axes)[:, 0], rot @ b.axes)
                    moves.append([target(a, give, False), target(b, take)])
                    trials.append((a, b, give, rot, dict(arm1=a.arm, arm2=b.arm, arm1_pick_pose=a.tcp(center, initial),
                        handover_obj_pose=_site(middle, rot), arm1_handover_pose=give,
                        arm2_pre_handover_pose=pre_take, arm2_handover_pose=take,
                        arm2_final_pose=b.tcp(goal[:3], final), arm1_opening_m=a.gap, arm2_opening_m=b.gap,
                        jaw_clearance_m=clearance, min_margin_rad=margin,
                        handover_mode='ultra_thin_midair' if is_ultra_thin else 'large_span_midair')))
                for (a, b, give, rmat, plan), (joint, rep) in zip(trials, preview(moves)):
                    if joint is not None and _stages_ok(a, b, give, rmat, rep):
                        plan['min_margin_rad'] = min(joint, plan['min_margin_rad']); plans.append(plan)
                    if len(plans) >= MAX_PREVIEW_CANDIDATES: break
                if plans:
                    break
            if plans:
                results['reminder'] = (
                    'Pick, trial lift, stage arm1 at arm1_handover_pose and arm2 (open to arm2_opening_m) at '
                    'arm2_pre_handover_pose (3.5 cm standoff); visually micro-adjust arm2 XY/Z in wrist/head crops '
                    'onto the actual held edge before advancing precision to arm2_handover_pose, close arm2 and verify '
                    'obstructed grip before releasing arm1, then visually micro-adjust again before final precision target engagement.'
                )
            elif hands and free:
                results['handover_rejected_reason'] = 'midair_handover_infeasible_use_table_relay'
                results['relay_guidance'] = TABLE_RELAY_GUIDANCE
    plans.sort(key=lambda p: (p.get('arm', p.get('arm2')) != req.get('arm'), -p['min_margin_rad']))
    if ep.state.state_version != state:
        raise RequestRejected('State changed during transfer preview. Recheck the current snapshot.')
    if advisory:
        results.update(advisory_only=True, source_quality=row['quality'])
    from .reach import PROFILE_NOTE, _effective_move_options
    verified_opts, _ = _effective_move_options(ep, options)
    return dict(results, mode='transfer', solver='native_path_preview', physical_steps=0, direct_single_arm_feasible=feasible,
                preview_scope='independent_paths_from_current_measured_state', verified_move_options=verified_opts,
                profile_note=PROFILE_NOTE, best=plans[0] if plans else None, candidates=plans[:3])
